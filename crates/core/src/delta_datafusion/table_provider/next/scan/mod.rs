//! Kernel-based Delta table scanning with optimized query execution.
//!
//! This module provides efficient table scanning using Delta Kernel, integrating with
//! DataFusion's query engine. It supports:
//!
//! - **Physical scan execution** ([`DeltaScanExec`]) - Reads Parquet data files and applies
//!   Delta protocol transformations (column mapping, deletion vectors, partition values)
//! - **Metadata-only scans** ([`DeltaScanMetaExec`]) - Answers queries like `COUNT(*)`
//!   using file statistics without reading data files
//! - **Predicate pushdown** - Pushes filters to both kernel file skipping and Parquet readers
//!   for efficient data pruning
//! - **Multi-store support** - Handles files across different object stores in a single query
//!
//! The scan planning process in [`plan`] determines which files to read and how to apply
//! predicates, while execution plans handle the actual data reading and transformation.

use crate::delta_datafusion::parquet_metrics::{PlanPhase, record_plan_phase};
use std::{
    collections::{HashSet, VecDeque},
    pin::Pin,
    sync::Arc,
};

use arrow::datatypes::UInt16Type;
use arrow_array::{
    ArrayRef, DictionaryArray, RecordBatch, StringArray, StringViewArray, UInt16Array,
};
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaBuilder, SchemaRef};
use dashmap::DashMap;
use datafusion::{
    catalog::Session,
    common::{
        ColumnStatistics, HashMap, Result, ScalarValue, Statistics, ToDFSchema,
        internal_datafusion_err, plan_err, stats::Precision,
    },
    datasource::physical_plan::{
        ParquetSource, parquet::metadata::DFParquetMetadata, wrap_partition_type_in_dict,
        wrap_partition_value_in_dict,
    },
    error::DataFusionError,
    execution::{cache::cache_manager::FileMetadataCache, object_store::ObjectStoreUrl},
    physical_expr::{LexOrdering, Partitioning, conjunction, expressions::Column},
    physical_plan::{
        ExecutionPlan, PhysicalExpr,
        empty::EmptyExec,
        metrics::{ExecutionPlanMetricsSet, Gauge, MetricBuilder},
        union::UnionExec,
    },
    prelude::Expr,
};
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::{
    PartitionedFile, TableSchema, compute_all_files_statistics, file::FileSource,
    file_groups::FileGroup, file_scan_config::FileScanConfigBuilder, source::DataSourceExec,
};
use datafusion_physical_expr_adapter::{
    BatchAdapter, BatchAdapterFactory, PhysicalExprAdapterFactory,
};
use delta_kernel::{
    Engine, Expression, engine::arrow_data::ArrowEngineData, expressions::StructData,
    scan::ScanMetadata, table_features::TableFeature,
};
use deltalake_kernel_executor::io::storage::to_partitioned_file;
use deltalake_kernel_executor::query::scan::expr_adapter::{
    DeltaPhysicalExprAdapterFactory, relax_schema_nested_nullability,
};
use futures::{Stream, StreamExt as _, TryStreamExt as _, future::ready};
use itertools::Itertools as _;
use object_store::{ObjectMeta, ObjectStore};
use parquet::arrow::RowNumber;
use parquet::file::metadata::ParquetMetaData;
use tracing::debug;
use url::Url;

pub use self::exec::DeltaScanExec;
use self::exec::DvExecutionState;
use self::exec_meta::DeltaScanMetaExec;
pub(crate) use self::plan::{KernelScanPlan, ProjectedScanContract, supports_filters_pushdown};
use self::replay::{ScanFileContext, ScanFileStream};
pub(crate) use self::runtime_filter::RuntimeFileFilter;
use self::runtime_filter::RuntimeScanFilePruner;
use super::{FileSelection, MissingSelectedFilePolicy, ResolvedFileSelection};
use crate::{
    DeltaTableError,
    delta_datafusion::{
        DeltaScanConfig,
        engine::{AsObjectStoreUrl as _, to_datafusion_scalar},
        file_id::wrap_file_id_value,
        table_provider::next::DeletionVectorSelection,
    },
    kernel::LogicalFileView,
};

mod exec;
mod exec_meta;
mod plan;
mod replay;
mod runtime_filter;

type ScanMetadataStream = Pin<Box<dyn Stream<Item = Result<ScanMetadata, DeltaTableError>> + Send>>;
type PublicFileIdMap = HashMap<String, String>;
type PhysicalFileIdentityMap = HashMap<String, PhysicalFileIdentity>;
const PHYSICAL_POSITION_COLUMN: &str = "__delta_rs_physical_position";

#[derive(Clone, Debug, PartialEq, Eq)]
struct PhysicalFileIdentity {
    object_store_url: ObjectStoreUrl,
    object_meta: ObjectMeta,
}

struct ReplayedScanFiles {
    files: Vec<ScanFileContext>,
    transforms: HashMap<String, Arc<Expression>>,
    dvs: HashMap<String, Vec<bool>>,
    public_file_ids: PublicFileIdMap,
    metrics: ExecutionPlanMetricsSet,
    /// The `count_files_scanned` metric in `metrics`
    files_scanned: Gauge,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execution_plan(
    config: &DeltaScanConfig,
    session: &dyn Session,
    scan_plan: KernelScanPlan,
    stream: ScanMetadataStream,
    engine: Arc<dyn Engine>,
    limit: Option<usize>,
    file_selection: Option<&ResolvedFileSelection>,
    row_ordinal_selections: Option<&std::collections::HashMap<String, Vec<u64>>>,
    runtime_filter: Option<&RuntimeFileFilter>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(selection) = file_selection
        && selection.active_file_ids.is_empty()
    {
        return Ok(Arc::new(EmptyExec::new(
            scan_plan.contract.result_schema.clone(),
        )));
    }

    let started = std::time::Instant::now();
    let replayed = replay_files(
        Arc::clone(&engine),
        &scan_plan,
        config.clone(),
        stream,
        file_selection,
    )
    .await?;
    record_plan_phase(PlanPhase::Replay, started);

    let file_id_field = scan_plan.contract.file_id_field.clone();
    if scan_plan.is_metadata_only() && !scan_plan.contract.retain_row_index {
        let map_file = |(file_index, f): (usize, &ScanFileContext)| {
            Ok((
                compact_internal_file_id(file_index),
                match &f.stats.num_rows {
                    Precision::Exact(n) => *n,
                    _ => {
                        return plan_err!(
                            "Expected exact row counts in file: {}",
                            super::redact_url_for_error(&f.meta.location)
                        );
                    }
                },
            ))
        };

        let maybe_file_rows = replayed
            .files
            .iter()
            .enumerate()
            .map(map_file)
            .try_collect::<_, VecDeque<_>, _>();
        if let Ok(file_rows) = maybe_file_rows {
            let retain_file_id = scan_plan.contract.retain_file_id;
            let ReplayedScanFiles {
                transforms,
                dvs,
                public_file_ids,
                metrics,
                ..
            } = replayed;
            let exec = DeltaScanMetaExec::new(
                Arc::new(scan_plan),
                vec![file_rows],
                Arc::new(transforms),
                Arc::new(dvs.into_iter().collect()),
                Arc::new(public_file_ids),
                retain_file_id.then_some(file_id_field),
                metrics,
            );
            return Ok(Arc::new(exec) as _);
        }
    }

    let file_pruner = runtime_filter.map(|filter| {
        Arc::new(RuntimeScanFilePruner::new(
            Arc::clone(filter),
            scan_plan.snapshot.clone(),
            config.clone(),
            engine,
            &replayed.files,
            replayed.files_scanned.clone(),
            // The file id is the partition column after the Parquet file columns
            Column::new(
                scan_plan.contract.file_id_field.name(),
                scan_plan.parquet_read_schema.fields().len(),
            ),
        ))
    });

    let started = std::time::Instant::now();
    let plan = get_data_scan_plan(
        session,
        scan_plan,
        replayed,
        limit,
        row_ordinal_selections,
        file_pruner,
    )
    .await;
    record_plan_phase(PlanPhase::Build, started);
    plan
}

/// Per-file sort-column footer stats: `(column index, (min, max, null_count))` for every
/// column of the file's declared footer ordering; `None` when some stat is unavailable.
type FooterSortStats = Option<Vec<(usize, (ScalarValue, ScalarValue, usize))>>;

/// Partition `files` by whether each one declares the scan's common ordering. Conforming
/// files carry the claim; the rest are scanned separately with no claim at all.
fn split_by_declared_ordering(
    files: Vec<PartitionedFile>,
    conforms: &[bool],
) -> (Vec<PartitionedFile>, Vec<PartitionedFile>) {
    let (conforming, rest): (Vec<_>, Vec<_>) = files
        .into_iter()
        .enumerate()
        .partition(|(idx, _)| conforms.get(*idx).copied().unwrap_or(false));
    (
        conforming.into_iter().map(|(_, file)| file).collect(),
        rest.into_iter().map(|(_, file)| file).collect(),
    )
}

/// The footer's sort order, truncated at the first sort column this scan cannot bind —
/// and only when every row group agrees on it.
///
/// DataFusion's `ordering_from_parquet_metadata` FILTERS unbindable sort columns out and
/// keeps the ones after them, which turns a short truth into a long lie: a file sorted by
/// `[timestamp, service, id]`, read under a projection without `service`, is declared
/// sorted by `[timestamp, id]` — and within one timestamp its ids do not ascend.
///
/// TimeFusion shipped exactly that lie. `SortingColumn.column_idx` indexes parquet LEAVES,
/// not fields, so every file written before 2026-09-03 names `attributes___user___email`
/// where `resource___service___name` belongs. The reader could not bind that name, dropped
/// it, and advertised `[timestamp DESC, id ASC]` over data ordered by service — the only
/// visible symptom being a nonzero `ordering_violations_delta`.
///
/// A PREFIX of a sort order is always sound (a file sorted by the full key is sorted by
/// any prefix of it); a SUBSEQUENCE is not. So stop at the first column that does not
/// bind instead of skipping it. Position 0 survives this for every file TimeFusion ever
/// wrote, because the leaf/field offset cannot accumulate before the first nested column.
fn ordering_from_footer_prefix(
    metadata: &parquet::file::metadata::ParquetMetaData,
    schema: &SchemaRef,
) -> Option<LexOrdering> {
    use arrow::compute::SortOptions;
    use datafusion::physical_expr::{PhysicalSortExpr, expressions::Column};

    // `sorting_columns` is per-row-group, so one row group's claim says nothing about the
    // file as a whole. Upstream reads only the first; require unanimity instead, which can
    // only ever shrink what we claim.
    let mut groups = metadata.row_groups().iter().map(|rg| rg.sorting_columns());
    let sorting_columns = groups.next().flatten().filter(|cols| !cols.is_empty())?;
    if !groups.all(|other| other.is_some_and(|cols| cols == sorting_columns)) {
        return None;
    }

    let parquet_schema = metadata.file_metadata().schema_descr();
    LexOrdering::new(sorting_columns.iter().map_while(|sc| {
        let name = parquet_schema.columns().get(sc.column_idx as usize)?.name();
        let (index, _) = schema.column_with_name(name)?;
        Some(PhysicalSortExpr::new(
            Arc::new(Column::new(name, index)),
            SortOptions {
                descending: sc.descending,
                nulls_first: sc.nulls_first,
            },
        ))
    }))
}

/// The longest sort prefix the files AGREE on, plus which of them carry it.
///
/// Anchors on the ordering the plurality declared, then shortens it to the longest prefix
/// every lead-sharing file also declares. Requiring exact equality instead made agreement
/// all-or-nothing: a table mid-migration holds two honest-but-different footer generations,
/// and the minority generation was isolated into an unordered sibling scan even though both
/// are sorted by the same lead column.
///
/// That is the 14/30-day cliff. Prod 2026-09-04: files written before the leaf-index footer
/// fix declare `[timestamp, id]` and files after it `[timestamp, service, id]`, so any
/// window spanning 2026-09-03 isolated one generation or the other — ~3.1 GB on a dashboard
/// query, 16.5 GB at 30 days. Both are far past `read_sort_unordered_leg_max_mb`, so the
/// read-time sort repair declined, the union lost its ordering claim, and `DedupExec` fell
/// back to its unbounded `full-set` seen-set. A 30-day `COUNT(*)` then could not finish
/// inside a 60 s statement timeout, while the same 31 days queried one at a time summed to
/// 28 s.
///
/// Shortening costs nothing when every footer already matches — the minimum IS the full
/// length — and `[timestamp]` alone is what bounded dedup and the streaming top-N need.
/// Files sharing no lead column agree on nothing and stay isolated, which is the case
/// isolation exists for.
fn agreed_ordering_prefix(per_file: &[Option<LexOrdering>]) -> Option<(LexOrdering, Vec<bool>)> {
    let mut tally: Vec<(&LexOrdering, usize)> = Vec::new();
    for ordering in per_file.iter().flatten() {
        match tally
            .iter_mut()
            .find(|(candidate, _)| *candidate == ordering)
        {
            Some((_, count)) => *count += 1,
            None => tally.push((ordering, 1)),
        }
    }
    let anchor = tally
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(ordering, _)| ordering)?;

    let prefix_len = |ordering: &LexOrdering| {
        ordering
            .iter()
            .zip(anchor.iter())
            .take_while(|(lhs, rhs)| lhs == rhs)
            .count()
    };
    // Only files that share the lead column constrain the claim; a file agreeing on
    // nothing would otherwise drag the prefix to zero and cost every file its ordering.
    let len = per_file
        .iter()
        .flatten()
        .map(&prefix_len)
        .filter(|&len| len > 0)
        .min()?;
    let common = LexOrdering::new(anchor.iter().take(len).cloned())?;
    let conforms = per_file
        .iter()
        .map(|ordering| ordering.as_ref().is_some_and(|o| prefix_len(o) >= len))
        .collect();
    Some((common, conforms))
}

/// Returns the [`LexOrdering`] the **largest set** of files agree on, plus which files
/// declare it. Previously this was all-or-nothing — every file had to declare the same
/// non-empty parquet `sorting_columns` footer or the scan lost its ordering entirely — which
/// meant one unsorted file (a compacted/Z-ordered output, or a flush whose sort was skipped)
/// cost every other file its claim. The caller now isolates the non-conforming files instead.
///
/// Alongside the ordering, returns each file's sort-column min/max/null-count extracted from
/// the **same** footers (indexed like `files`) — the ordering only survives DataFusion's
/// stats-based validation when per-file stats back it, and pulling them out here keeps all
/// footer reads in this one bounded, cache-backed pass (no further plan-time IO).
async fn derive_common_ordering(
    store: Arc<dyn ObjectStore>,
    cache: Arc<FileMetadataCache>,
    files: &[PartitionedFile],
    read_schema: SchemaRef,
    metadata_size_hint: Option<usize>,
) -> Option<(LexOrdering, Vec<FooterSortStats>, Vec<bool>)> {
    use datafusion::physical_expr::expressions::Column;
    // Fetch footers concurrently (bounded). On a cold metadata cache a scan can span hundreds
    // of files; a serial loop would add that many sequential footer reads to *planning*. The
    // cache is shared with the reader, so these reads also warm execution. The per-file futures
    // own (Arc-clone) everything they touch so the parent scan future stays lifetime-general.
    const FOOTER_FETCH_CONCURRENCY: usize = 16;
    // Detach from `files` (owned ObjectMeta) before building futures so the per-file closure
    // takes an owned value — a closure over a borrowed scan item is not lifetime-general and
    // makes the whole scan future fail HRTB inference.
    let object_metas: Vec<ObjectMeta> = files.iter().map(|f| f.object_meta.clone()).collect();
    let file_count = object_metas.len();
    let fetches = object_metas
        .into_iter()
        .enumerate()
        .map(|(idx, object_meta)| {
            let (store, cache, read_schema) = (store.clone(), cache.clone(), read_schema.clone());
            async move {
                let meta = DFParquetMetadata::new(store.as_ref(), &object_meta)
                    .with_file_metadata_cache(Some(cache))
                    .with_metadata_size_hint(metadata_size_hint)
                    .fetch_metadata()
                    .await
                    .ok();
                let ordering = meta
                    .as_ref()
                    .and_then(|meta| ordering_from_footer_prefix(meta, &read_schema));
                let stats: FooterSortStats =
                    ordering
                        .as_ref()
                        .zip(meta.as_ref())
                        .map(|(ordering, meta)| {
                            ordering
                                .iter()
                                // Missing bounds for one column must not discard usable
                                // leading bounds. The prefix check below remains conservative.
                                .filter_map(|expr| {
                                    let column = expr.expr.downcast_ref::<Column>()?.index();
                                    sort_column_footer_stats(meta, &read_schema, column)
                                        .map(|stats| (column, stats))
                                })
                                .collect()
                        });
                (idx, ordering, stats)
            }
        });
    let results: Vec<(usize, Option<LexOrdering>, FooterSortStats)> =
        futures::stream::iter(fetches)
            .buffer_unordered(FOOTER_FETCH_CONCURRENCY)
            .collect()
            .await;

    // Claim the prefix the most files agree on, rather than bailing at the first
    // disagreement. `conforms[i]` then says whether file i can be scanned under that
    // claim; the caller isolates the rest into their own unordered scan instead of
    // losing the claim for everything (see `split_by_declared_ordering`).
    let mut per_file: Vec<Option<LexOrdering>> = vec![None; file_count];
    let mut footer_stats: Vec<FooterSortStats> = vec![None; file_count];
    for (idx, ordering, stats) in results {
        per_file[idx] = ordering;
        footer_stats[idx] = stats;
    }
    let (common, conforms) = agreed_ordering_prefix(&per_file)?;
    Some((common, footer_stats, conforms))
}

/// Upper bound on file groups produced when repacking for a declared ordering. Heavily
/// overlapping files (deep merge-on-read update chains) would otherwise degenerate into one
/// single-file group per file, and a SortPreservingMergeExec over that many concurrent
/// parquet streams costs more than the ordering claim is worth.
const MAX_ORDERED_FILE_GROUPS: usize = 512;

/// Repack `file_groups` so a declared `ordering` survives DataFusion's per-group validation
/// (`FileScanConfig::validated_output_ordering`): a multi-file group only validates when its
/// files are non-overlapping in the sort key min/max stats AND listed in sort order. The
/// default snapshot-order grouping violates this as soon as files overlap in the lead key,
/// silently dropping the claim — and with it TopK streaming and bounded dedup upstream.
///
/// Delegates to DataFusion's own stats-based first-fit packer with the previous group count
/// as the target: disjoint runs stay packed together (parallelism and the dictionary-key
/// cardinality bound are preserved), while mutually overlapping files spill into their own
/// groups, which validate trivially. Falls back to the original grouping when stats are
/// unusable or the result would be degenerate — the declared ordering then dies in
/// validation exactly as before this repacking existed.
fn regroup_for_declared_ordering(
    file_groups: Vec<FileGroup>,
    ordering: &LexOrdering,
    table_schema: &SchemaRef,
    target_partitions: usize,
) -> Vec<FileGroup> {
    // WIDEN ONLY. This used to pass `file_groups.len()`, pinning the scan's
    // parallelism to whatever grouping the Delta snapshot happened to arrive
    // with — 21 groups on a 30-day prod window, on a 48-core box whose session
    // `target_partitions` is 48. Each group is one sequential reader, so that
    // capped IN-QUERY read concurrency at 21 regardless of available cores.
    //
    // It is why two client sessions beat one query on the same work: prod
    // 2026-09-04, two concurrent 15-day queries ran 11.8/21.3/14.6 s against
    // 37.8/43.0/30.2 s for the single 30-day query — ~3x, purely from having
    // ~44 reads in flight instead of ~21. The scan is IO-bound (container CPU
    // is identical with and without the query), so reads in flight IS the
    // throughput.
    //
    // Never NARROW below the incoming grouping: fewer groups would merge files
    // back together, and a group is only valid while its files stay
    // non-overlapping in the sort key.
    let target_partitions = target_partitions.max(file_groups.len()).max(1);
    match FileScanConfig::split_groups_by_statistics_with_target_partitions(
        table_schema,
        &file_groups,
        ordering,
        target_partitions,
    ) {
        Ok(groups)
            if groups.len() <= MAX_ORDERED_FILE_GROUPS
                && groups
                    .iter()
                    .all(|group| group.len() <= MAX_PARTITION_DICT_CARDINALITY) =>
        {
            groups
        }
        Ok(groups) => {
            debug!(
                groups = groups.len(),
                "keeping snapshot-order file groups; ordered repacking was degenerate"
            );
            file_groups
        }
        Err(err) => {
            debug!(
                error = %err,
                "keeping snapshot-order file groups; ordering claim will not survive validation"
            );
            file_groups
        }
    }
}

/// Merge footer-derived sort-column stats into each file's DataFusion statistics, filling
/// gaps only — Delta add-file stats, when present, stay authoritative. Purely in-memory: the
/// footers were already read by [`derive_common_ordering`], this does no IO.
///
/// DataFusion validates a declared output ordering against per-file min/max statistics, but
/// Delta stats are only materialized for predicate columns, so sort columns (e.g. a tiebreak
/// id) are typically `Absent` and every multi-file group would fail validation. Footer
/// min/max may be truncated bounds (strings), hence `Inexact` — still a valid bound for the
/// non-overlap check.
fn apply_footer_sort_stats(
    files: &mut [PartitionedFile],
    footer_stats: Vec<FooterSortStats>,
    read_schema: &SchemaRef,
) {
    for (file, per_column) in files.iter_mut().zip(footer_stats) {
        let Some(per_column) = per_column else {
            continue;
        };
        let stats = file
            .statistics
            .get_or_insert_with(|| Arc::new(Statistics::new_unknown(read_schema)));
        let stats = Arc::make_mut(stats);
        // Replay omits the per-column vector when no predicate needs it.
        if stats.column_statistics.is_empty() {
            stats.column_statistics = Statistics::unknown_column(read_schema);
        }
        for (column, (min, max, null_count)) in per_column {
            let Some(column_stats) = stats.column_statistics.get_mut(column) else {
                continue;
            };
            if column_stats.min_value.get_value().is_none() {
                column_stats.min_value = Precision::Inexact(min);
            }
            if column_stats.max_value.get_value().is_none() {
                column_stats.max_value = Precision::Inexact(max);
            }
            if !matches!(column_stats.null_count, Precision::Exact(_)) {
                column_stats.null_count = Precision::Exact(null_count);
            }
        }
    }
}

/// Longest prefix of `ordering` for which **every** file carries min/max stats on a plain
/// column — the largest claim DataFusion's stats-based validation can actually confirm.
/// Zero means not even the lead column is stats-backed everywhere.
fn stats_backed_prefix_len(files: &[PartitionedFile], ordering: &LexOrdering) -> usize {
    use datafusion::physical_expr::expressions::Column;
    ordering
        .iter()
        .take_while(|expr| {
            expr.expr.downcast_ref::<Column>().is_some_and(|column| {
                files.iter().all(|file| {
                    file.statistics.as_ref().is_some_and(|stats| {
                        stats
                            .column_statistics
                            .get(column.index())
                            .is_some_and(|cs| {
                                cs.min_value.get_value().is_some()
                                    && cs.max_value.get_value().is_some()
                            })
                    })
                })
            })
        })
        .count()
}

/// (min, max, null_count) of one column across all row groups, from footer statistics.
/// `None` when any row group lacks the stat (a partial bound is not a bound) or the file has
/// no row groups.
fn sort_column_footer_stats(
    meta: &parquet::file::metadata::ParquetMetaData,
    read_schema: &SchemaRef,
    column_index: usize,
) -> Option<(ScalarValue, ScalarValue, usize)> {
    use parquet::arrow::arrow_reader::statistics::StatisticsConverter;
    // The read schema can be projected or reordered; its ordinal is not the
    // physical Parquet ordinal. Match the complete top-level column path first.
    let parquet_schema = meta.file_metadata().schema_descr();
    let field = read_schema.field(column_index);
    let parquet_index = parquet_schema
        .columns()
        .iter()
        .position(|column| column.path().parts() == std::slice::from_ref(field.name()))?;
    let converter =
        StatisticsConverter::from_column_index(parquet_index, field, parquet_schema).ok()?;
    let row_groups = meta.row_groups();
    let mins = converter.row_group_mins(row_groups.iter()).ok()?;
    let maxes = converter.row_group_maxes(row_groups.iter()).ok()?;
    let null_counts = converter.row_group_null_counts(row_groups.iter()).ok()?;
    let min = scalar_extreme(&mins, std::cmp::Ordering::Less)?;
    let max = scalar_extreme(&maxes, std::cmp::Ordering::Greater)?;
    let null_count = null_counts.iter().try_fold(0usize, |acc, count| {
        Some(acc + usize::try_from(count?).ok()?)
    })?;
    Some((min, max, null_count))
}

/// Fold per-row-group stats into a single extreme (`Less` → min, `Greater` → max); `None` on
/// empty input, a missing (null) row-group stat, or incomparable values.
fn scalar_extreme(array: &ArrayRef, keep: std::cmp::Ordering) -> Option<ScalarValue> {
    (0..array.len()).try_fold(None::<ScalarValue>, |best, i| {
        if array.is_null(i) {
            return None;
        }
        let value = ScalarValue::try_from_array(array, i).ok()?;
        Some(Some(match best {
            Some(best) if value.partial_cmp(&best)? != keep => best,
            _ => value,
        }))
    })?
}

/// Attach a [`ParquetAccessPlan`] selecting exactly the requested row ordinals to each
/// matching file. Footer fetch failures and out-of-range ordinals leave the file read in full.
async fn attach_row_ordinal_access_plans(
    session: &dyn Session,
    files: &mut [(ObjectStoreUrl, PartitionedFile)],
    selections: &std::collections::HashMap<String, Vec<u64>>,
) -> Result<()> {
    use datafusion::datasource::physical_plan::parquet::metadata::DFParquetMetadata;
    const FOOTER_FETCH_CONCURRENCY: usize = 16;
    let cache = session
        .runtime_env()
        .cache_manager
        .get_file_metadata_cache();
    let matched = files
        .iter()
        .enumerate()
        .filter_map(|(idx, (url, file))| {
            let location = file.object_meta.location.as_ref();
            selections
                .iter()
                .find(|(key, _)| path_matches_table_relative(location, key))
                .map(|(_, ordinals)| {
                    Ok::<_, DataFusionError>((
                        idx,
                        session.runtime_env().object_store(url)?,
                        file.object_meta.clone(),
                        ordinals.clone(),
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    // Futures must own everything they touch: a closure over borrowed data is not
    // lifetime-general and fails HRTB inference in the enclosing scan future.
    let fetches: Vec<_> = matched
        .into_iter()
        .map(|(idx, store, meta, ordinals)| {
            let cache = cache.clone();
            async move {
                let footer = DFParquetMetadata::new(store.as_ref(), &meta)
                    .with_file_metadata_cache(Some(cache))
                    .fetch_metadata()
                    .await
                    .ok()?;
                let rg_rows: Vec<i64> =
                    footer.row_groups().iter().map(|rg| rg.num_rows()).collect();
                access_plan_for_ordinals(&rg_rows, &ordinals).map(|plan| (idx, plan))
            }
        })
        .collect();
    let plans: Vec<_> = futures::stream::iter(fetches)
        .buffer_unordered(FOOTER_FETCH_CONCURRENCY)
        .collect()
        .await;
    for (idx, plan) in plans.into_iter().flatten() {
        files[idx].1.extensions.insert(plan);
    }
    Ok(())
}

/// Match a store-rooted object path against a table-relative parquet path on a full
/// path-segment boundary.
fn path_matches_table_relative(location: &str, key: &str) -> bool {
    !key.is_empty()
        && location.ends_with(key)
        && (location.len() == key.len()
            || location.as_bytes()[location.len() - key.len() - 1] == b'/')
}

/// A [`ParquetAccessPlan`] selecting exactly the given global row ordinals, given per
/// row-group row counts; row groups with no ordinal are skipped. `None` when any ordinal is
/// out of range, so a selection can only over-select (whole-file fallback), never under-select.
fn access_plan_for_ordinals(
    rg_row_counts: &[i64],
    ordinals: &[u64],
) -> Option<datafusion::datasource::physical_plan::parquet::ParquetAccessPlan> {
    use datafusion::datasource::physical_plan::parquet::{ParquetAccessPlan, RowGroupAccess};
    use parquet::arrow::arrow_reader::RowSelector;

    let total_rows: u64 = rg_row_counts.iter().map(|&n| n.max(0) as u64).sum();
    let mut ordinals = ordinals.to_vec();
    ordinals.sort_unstable();
    ordinals.dedup();
    if ordinals
        .last()
        .is_some_and(|&ordinal| ordinal >= total_rows)
    {
        return None;
    }
    let mut plan = ParquetAccessPlan::new_none(rg_row_counts.len());
    let (mut offset, mut idx) = (0u64, 0usize);
    for (rg_idx, &rg_rows) in rg_row_counts.iter().enumerate() {
        let rg_rows = rg_rows.max(0) as u64;
        let rg_end = offset + rg_rows;
        let start = idx;
        while idx < ordinals.len() && ordinals[idx] < rg_end {
            idx += 1;
        }
        if idx > start {
            let mut selectors: Vec<RowSelector> = Vec::new();
            let mut cursor = 0u64;
            for &ordinal in &ordinals[start..idx] {
                let row = ordinal - offset;
                if row > cursor {
                    selectors.push(RowSelector::skip((row - cursor) as usize));
                }
                match selectors.last_mut() {
                    Some(last) if !last.skip => last.row_count += 1,
                    _ => selectors.push(RowSelector::select(1)),
                }
                cursor = row + 1;
            }
            if cursor < rg_rows {
                selectors.push(RowSelector::skip((rg_rows - cursor) as usize));
            }
            // `scan_selection` is a no-op on `Skip` row groups, so set the access directly.
            plan.set(rg_idx, RowGroupAccess::Selection(selectors.into()));
        }
        offset = rg_end;
    }
    Some(plan)
}

/// Load deletion-vector keep masks for the selected files.
///
/// Drain [`ScanFileStream`] to start the DV loading tasks, then collect their
/// results through [`ReceiverStreamBuilder::build`]. A successful collection
/// waits for all DV tasks to finish.
pub(super) async fn replay_deletion_vectors(
    engine: Arc<dyn Engine>,
    scan_plan: &KernelScanPlan,
    config: &DeltaScanConfig,
    stream: ScanMetadataStream,
    file_selection: Option<&ResolvedFileSelection>,
) -> Result<Vec<DeletionVectorSelection>> {
    let mut stream = ScanFileStream::new(
        engine,
        &scan_plan.scan,
        config.clone(),
        file_selection.map(|selection| &selection.active_file_ids),
        stream,
    );
    while stream.try_next().await?.is_some() {}

    let dv_stream = stream.dv_stream.build();
    // A DV task must return a keep mask.
    let dvs: DashMap<_, _> = dv_stream
        .and_then(|(url, dv, num_records, cardinality)| {
            ready(match dv {
                Some(keep_mask) => validate_dv_mask(&keep_mask, num_records, cardinality, &url)
                    .and_then(|()| normalize_dv_keep_mask_for_api(keep_mask, num_records, &url))
                    .map(|mask| (url.to_string(), mask))
                    .map_err(DeltaTableError::from),
                None => Err(DeltaTableError::generic(
                    "Invariant violation: DV task spawned for file without deletion vector",
                )),
            })
        })
        .try_collect()
        .await?;

    let mut vectors: Vec<_> = dvs
        .into_iter()
        .map(|(filepath, keep_mask)| DeletionVectorSelection {
            filepath,
            keep_mask,
        })
        .collect();
    vectors.sort_unstable_by(|left, right| left.filepath.cmp(&right.filepath));
    Ok(vectors)
}

pub(super) async fn resolve_file_selection(
    selection: &FileSelection,
    table_root: &Url,
    stream: impl FnOnce() -> Result<ScanMetadataStream>,
) -> Result<ResolvedFileSelection> {
    let requested_file_ids = resolve_input_file_ids_on_blocking_pool(selection, table_root).await?;
    // The scan's own replay applies the requested ids and an inactive one matches no file;
    // only `Error` must know which are missing, which costs a second full replay.
    if requested_file_ids.is_empty()
        || selection.missing_file_policy != MissingSelectedFilePolicy::Error
    {
        return Ok(ResolvedFileSelection::new(
            requested_file_ids,
            Vec::new(),
            selection.missing_file_policy,
        ));
    }
    let stream = stream()?;

    let mut missing_file_ids = requested_file_ids;
    let selected_active_file_ids =
        collect_selected_active_file_ids(table_root, stream, &mut missing_file_ids).await?;
    let mut missing_file_ids: Vec<_> = missing_file_ids.into_iter().collect();
    missing_file_ids.sort_unstable();

    let resolved = ResolvedFileSelection::new(
        selected_active_file_ids,
        missing_file_ids,
        selection.missing_file_policy,
    );
    resolved.validate_missing()?;
    Ok(resolved)
}

async fn resolve_input_file_ids_on_blocking_pool(
    selection: &FileSelection,
    table_root: &Url,
) -> Result<HashSet<String>> {
    let selection = selection.clone();
    let table_root = table_root.clone();
    tokio::task::spawn_blocking(move || selection.resolve_input_file_ids(&table_root))
        .await
        .map_err(|err| DataFusionError::External(Box::new(err)))?
        .map_err(DataFusionError::from)
}

// Filter the same snapshot before replay parses file statistics. The replay still
// enforces the selection, including any adds outside the materialized seed.
pub(super) fn selected_seed(
    batches: &[RecordBatch],
    root: &Url,
    files: &HashSet<String>,
) -> Option<Arc<[RecordBatch]>> {
    // A broad selection costs more to resolve twice than it saves in replay.
    if files.len() > batches.iter().map(RecordBatch::num_rows).sum::<usize>() / 2 {
        return None;
    }
    let mut selected = Vec::new();
    for batch in batches {
        let mut mask = vec![true; batch.num_rows()];
        replay::filter_selection(batch, root, files, &mut mask).ok()?;
        if mask.contains(&true) {
            selected.push(arrow::compute::filter_record_batch(batch, &mask.into()).ok()?);
        }
    }
    Some(selected.into())
}

async fn collect_selected_active_file_ids(
    table_root: &Url,
    stream: ScanMetadataStream,
    missing_file_ids: &mut HashSet<String>,
) -> Result<HashSet<String>> {
    let mut selected_active_file_ids = HashSet::new();
    for_each_selected_file(table_root, stream, |file_url| {
        let file_id = file_url.to_string();
        if missing_file_ids.remove(&file_id) {
            selected_active_file_ids.insert(file_id);
        }
        !missing_file_ids.is_empty()
    })
    .await?;
    Ok(selected_active_file_ids)
}

/// Call `f` with the URL of each file that a kernel scan selects, until `f` returns `false`.
async fn for_each_selected_file(
    table_root: &Url,
    mut stream: ScanMetadataStream,
    mut f: impl FnMut(Url) -> bool,
) -> Result<()> {
    while let Some(scan_data) = stream.try_next().await? {
        let (data, mut selection_vector) = scan_data.scan_files.into_parts();
        let batch: RecordBatch = ArrowEngineData::try_from_engine_data(data)
            .map_err(DeltaTableError::from)?
            .into();
        // Delta Kernel may return a short selection vector. Missing entries are selected.
        selection_vector.resize(batch.num_rows(), true);

        for (idx, selected) in selection_vector.into_iter().enumerate() {
            if selected {
                let file_url = replay::parse_path(
                    table_root,
                    LogicalFileView::new(batch.clone(), idx).path_raw(),
                )?;
                if !f(file_url) {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

async fn replay_files(
    engine: Arc<dyn Engine>,
    scan_plan: &KernelScanPlan,
    scan_config: DeltaScanConfig,
    stream: ScanMetadataStream,
    file_selection: Option<&ResolvedFileSelection>,
) -> Result<ReplayedScanFiles> {
    let mut stream = ScanFileStream::new(
        engine,
        &scan_plan.scan,
        scan_config,
        file_selection.map(|selection| &selection.active_file_ids),
        stream,
    );
    let mut files = Vec::new();
    while let Some(file) = stream.try_next().await? {
        files.extend(file);
    }

    let mut public_file_ids = PublicFileIdMap::default();
    if scan_plan.contract.retain_file_id {
        for (file_index, file) in files.iter().enumerate() {
            public_file_ids.insert(
                compact_internal_file_id(file_index),
                file.meta.location.to_string(),
            );
        }
    }

    let transforms: HashMap<_, _> = files
        .iter_mut()
        .enumerate()
        .flat_map(|(file_index, file)| {
            file.transform
                .take()
                .map(|t| (compact_internal_file_id(file_index), t))
        })
        .collect();

    let dv_stream = stream.dv_stream.build();
    let dvs_by_url: HashMap<_, _> = dv_stream
        .try_filter_map(|(url, dv, num_records, cardinality)| {
            ready(match dv {
                Some(mask) => validate_dv_mask(&mask, num_records, cardinality, &url)
                    .map(|()| Some((url.to_string(), mask)))
                    .map_err(DeltaTableError::from),
                None => Err(DeltaTableError::generic(
                    "Invariant violation: DV task returned no selection vector",
                )),
            })
        })
        .try_collect()
        .await?;
    let dvs = remap_deletion_vectors_to_internal_file_ids(&files, dvs_by_url)?;

    let metrics = ExecutionPlanMetricsSet::new();
    // A gauge, because a runtime filter can skip planned files.
    let files_scanned = MetricBuilder::new(&metrics).global_gauge("count_files_scanned");
    files_scanned.add(stream.metrics.num_scanned);

    Ok(ReplayedScanFiles {
        files,
        transforms,
        dvs,
        public_file_ids,
        metrics,
        files_scanned,
    })
}

fn validate_dv_mask(
    mask: &[bool],
    num_records: Option<u64>,
    cardinality: i64,
    file_url: &Url,
) -> Result<()> {
    let deleted = u64::try_from(cardinality).map_err(|_| {
        DataFusionError::Plan(format!(
            "Negative deletion vector cardinality for file: {}",
            super::redact_url_for_error(file_url)
        ))
    })?;
    let actual = mask.iter().filter(|keep| !**keep).count() as u64;
    if deleted != actual
        || num_records.is_some_and(|count| deleted > count || mask.len() as u64 > count)
    {
        return plan_err!(
            "Deletion vector cardinality or mask exceeds physical row count for file: {}",
            super::redact_url_for_error(file_url)
        );
    }
    Ok(())
}

/// Pad a DV keep mask to `numRecords` for `deletion_vectors()`.
///
/// Kernel stops the mask at the highest deleted row. Fill trailing entries with `true`.
/// Return an error when `numRecords` is missing or shorter than the mask.
///
/// Scan execution uses physical positions without padding.
fn normalize_dv_keep_mask_for_api(
    mut mask: Vec<bool>,
    num_records: Option<u64>,
    file_url: &Url,
) -> Result<Vec<bool>> {
    let redacted_url = super::redact_url_for_error(file_url);
    let Some(num_records) = num_records else {
        return plan_err!(
            "Missing numRecords for file with deletion vector: {}",
            redacted_url
        );
    };
    let num_records = usize::try_from(num_records).map_err(|_| {
        DataFusionError::Execution(format!(
            "numRecords does not fit usize for file with deletion vector: {redacted_url}"
        ))
    })?;
    if mask.len() > num_records {
        return plan_err!(
            "Deletion vector mask length {} exceeds numRecords {} for file: {}",
            mask.len(),
            num_records,
            redacted_url
        );
    }
    mask.resize(num_records, true);
    Ok(mask)
}

// A broad pattern disjunction pays for a second full pass. Keep cheap
// equality disjunctions so a masked file never disables its siblings' filters.
fn push_masked_term(term: &Expr) -> bool {
    use datafusion::common::tree_node::TreeNode;
    match term {
        Expr::InList(_) => true,
        Expr::BinaryExpr(b) => {
            !b.op.is_logic_operator()
                || matches!(
                    term.exists(|e| Ok(matches!(e, Expr::Like(_) | Expr::SimilarTo(_)))),
                    Ok(false)
                )
        }
        _ => false,
    }
}

fn parquet_filter(plan: &KernelScanPlan) -> Option<&Expr> {
    let predicate = plan.parquet_predicate.as_ref()?;
    if plan
        .table_configuration()
        .is_feature_enabled(&TableFeature::RowTracking)
        || plan.contract.retained_row_index_field().is_some()
    {
        return None;
    }
    Some(predicate)
}

fn validate_dv_parquet_metadata(
    metadata: &ParquetMetaData,
    log_count: Option<u64>,
    mask_len: usize,
    id: &str,
    file_id_name: &str,
) -> Result<u64> {
    let count = u64::try_from(metadata.file_metadata().num_rows()).map_err(|_| {
        DataFusionError::Plan(format!("negative Parquet row count for file id '{id}'"))
    })?;
    if count > i64::MAX as u64 || log_count.is_some_and(|n| n != count) {
        return plan_err!("Parquet and Delta physical row counts disagree for file id '{id}'");
    }
    let mut total = 0_u64;
    for (group_index, group) in metadata.row_groups().iter().enumerate() {
        let Ok(expected) = i32::try_from(group_index) else {
            return plan_err!(
                "Parquet row-group index {group_index} exceeds i32 for file id '{id}'"
            );
        };
        if group.ordinal() != Some(expected) {
            return plan_err!(
                "Parquet row-group ordinal is missing or inconsistent for file id '{id}'"
            );
        }
        let rows = u64::try_from(group.num_rows()).map_err(|_| {
            DataFusionError::Plan(format!(
                "negative Parquet row-group count for file id '{id}'"
            ))
        })?;
        total = total.checked_add(rows).ok_or_else(|| {
            DataFusionError::Plan(format!(
                "Parquet row-group count overflow for file id '{id}'"
            ))
        })?;
    }
    if total != count {
        return plan_err!("Parquet row groups disagree with footer count for file id '{id}'");
    }
    if metadata
        .file_metadata()
        .schema_descr()
        .root_schema()
        .get_fields()
        .iter()
        .any(|field| field.name() == PHYSICAL_POSITION_COLUMN || field.name() == file_id_name)
    {
        return plan_err!(
            "Parquet field collides with an internal DV scan column for file id '{id}'"
        );
    }
    if mask_len as u64 > count {
        return plan_err!("Deletion vector mask exceeds Parquet row count for file id '{id}'");
    }
    Ok(count)
}

async fn get_data_scan_plan(
    session: &dyn Session,
    scan_plan: KernelScanPlan,
    replayed: ReplayedScanFiles,
    limit: Option<usize>,
    row_ordinal_selections: Option<&std::collections::HashMap<String, Vec<u64>>>,
    file_pruner: Option<Arc<RuntimeScanFilePruner>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let ReplayedScanFiles {
        files,
        transforms,
        dvs,
        public_file_ids,
        metrics,
        ..
    } = replayed;
    // Even the first DV needs whole files. Coalescing byte-range scans
    // into one stream can interleave row groups before we number them.
    let sequential = !dvs.is_empty() || scan_plan.contract.retained_row_index_field().is_some();
    let mut partition_stats = HashMap::new();
    let log_counts: Vec<_> = files.iter().map(|file| file.num_records).collect();

    // Convert files into DataFusion `PartitionedFile`s grouped by object store.
    // Create one `DataSourceExec` plan for each store.
    // Add a compact scan file id as a partition value for file correlation.
    // The exec maps that id back to the public file path only when the file column is projected.
    let to_store_file = |(file_index, f): (usize, ScanFileContext)| {
        if let Some(part_stata) = &f.partitions {
            update_partition_stats(part_stata, &f.stats, &mut partition_stats)?;
        }
        let mut partitioned_file = to_partitioned_file(&f.meta)?;
        let file_value = wrap_file_id_value(compact_internal_file_id(file_index));
        // NOTE: `PartitionedFile::with_statistics` appends exact stats for partition columns based
        // on `partition_values`, so partition values must be set first.
        partitioned_file.partition_values = vec![file_value.clone()];
        if f.stats.column_statistics.is_empty() {
            // No predicate to prune on (#4522): keep only num_rows/total_byte_size, no
            // per-file column vector. Assign directly so `with_statistics` doesn't add a
            // partition-column entry; table-level column stats are rebuilt below.
            partitioned_file.statistics = Some(Arc::new(f.stats));
        } else {
            // Avoid doubling the stats Vec when `with_statistics` appends partition entries.
            let mut stats = f.stats;
            stats
                .column_statistics
                .reserve_exact(partitioned_file.partition_values.len());
            partitioned_file = partitioned_file.with_statistics(Arc::new(stats));
        }
        Ok::<_, DataFusionError>((f.meta.location.as_object_store_url(), partitioned_file))
    };

    // Group the files by their object store url. Since datafusion assumes that all files in a
    // DataSourceExec are stored in the same object store, we need to create one plan per store
    let mut partitioned_files = files
        .into_iter()
        .enumerate()
        .map(to_store_file)
        .try_collect::<_, Vec<_>, _>()?;
    // Deletion-vector keep-masks are consumed POSITIONALLY against the rows the reader
    // emits; a row-skipping access plan would desynchronize them, so never combine the two.
    if let Some(selections) = row_ordinal_selections.filter(|s| !s.is_empty() && !sequential) {
        attach_row_ordinal_access_plans(session, &mut partitioned_files, selections).await?;
    }

    let dv_state = if sequential {
        let file_id_name = scan_plan.contract.file_id_field.name();
        if file_id_name == PHYSICAL_POSITION_COLUMN
            || scan_plan
                .parquet_read_schema
                .field_with_name(PHYSICAL_POSITION_COLUMN)
                .is_ok()
        {
            return plan_err!("physical position column conflicts with the scan schema");
        }
        let mut masks = dvs;
        let mut entries = HashMap::new();
        let mut identities = PhysicalFileIdentityMap::new();
        let mut footer_tasks = Vec::new();
        for (index, (store_url, file)) in partitioned_files.iter().enumerate() {
            let id = compact_internal_file_id(index);
            let mask = masks.remove(&id);
            if let Some(mask) = mask {
                footer_tasks.push((
                    id.clone(),
                    store_url.clone(),
                    file.object_meta.clone(),
                    log_counts[index],
                    mask,
                ));
            } else {
                entries.insert(
                    id.clone(),
                    exec::DeletionVectorEntry {
                        keep_mask: None,
                        row_count: None,
                    },
                );
            }
            identities.insert(
                id,
                PhysicalFileIdentity {
                    object_store_url: store_url.clone(),
                    object_meta: file.object_meta.clone(),
                },
            );
        }
        if !masks.is_empty() {
            return plan_err!("Deletion vector was loaded for an unselected file");
        }
        let loaded = futures::stream::iter(footer_tasks)
            .map(|(id, store_url, object_meta, log_count, mask)| {
                // Ordering inference and the reader use this cached footer too.
                let cache = session
                    .runtime_env()
                    .cache_manager
                    .get_file_metadata_cache();
                async move {
                    let store = session.runtime_env().object_store(&store_url)?;
                    let metadata = DFParquetMetadata::new(store.as_ref(), &object_meta)
                        .with_file_metadata_cache(Some(cache))
                        .fetch_metadata()
                        .await?;
                    let count = validate_dv_parquet_metadata(
                        &metadata,
                        log_count,
                        mask.len(),
                        &id,
                        file_id_name,
                    )?;
                    Ok::<_, DataFusionError>((
                        id,
                        exec::DeletionVectorEntry {
                            keep_mask: Some(mask),
                            row_count: Some(count),
                        },
                    ))
                }
            })
            .buffer_unordered(16)
            .try_collect::<Vec<_>>()
            .await?;
        entries.extend(loaded);
        DvExecutionState::Physical {
            entries: Arc::new(entries),
            physical_file_identities: Arc::new(identities),
        }
    } else {
        DvExecutionState::NotPresent
    };

    let files_by_store = partitioned_files
        .into_iter()
        .into_group_map()
        .into_iter()
        .map(|(store, files)| (store, files, sequential));
    let pq_plan = get_read_plan(
        session,
        files_by_store,
        &scan_plan.parquet_read_schema,
        &scan_plan.parquet_predicate_schema,
        limit,
        &scan_plan.contract.file_id_field,
        parquet_filter(&scan_plan),
        file_pruner.as_ref().map(|pruner| pruner.predicate()),
    )
    .await?;

    let transforms = Arc::new(transforms);
    let public_file_ids = Arc::new(public_file_ids);
    let exec = DeltaScanExec::new(
        Arc::new(scan_plan),
        pq_plan,
        Arc::clone(&transforms),
        dv_state,
        Arc::clone(&public_file_ids),
        partition_stats,
        metrics,
    )
    .with_file_pruner(file_pruner);

    Ok(Arc::new(exec))
}

fn update_partition_stats(
    data: &StructData,
    stats: &Statistics,
    part_stats: &mut HashMap<String, ColumnStatistics>,
) -> Result<()> {
    for (field, stat) in data.fields().zip(data.values().iter()) {
        let (null_count, value) = if stat.is_null() {
            (stats.num_rows, Precision::Absent)
        } else {
            (
                Precision::Exact(0),
                Precision::Exact(to_datafusion_scalar(stat).map_err(|e| {
                    DataFusionError::External(Box::new(e)).context(format!(
                        "failure during planning, when translating the partition value of column '{}'",
                        field.name()
                    ))
                })?),
            )
        };
        if let Some(part_stat) = part_stats.get_mut(field.name()) {
            part_stat.null_count = part_stat.null_count.add(&null_count);
            part_stat.min_value = part_stat.min_value.min(&value);
            part_stat.max_value = part_stat.max_value.max(&value);
        } else {
            part_stats.insert(
                field.name().clone(),
                ColumnStatistics {
                    null_count,
                    min_value: value.clone(),
                    max_value: value,
                    distinct_count: Precision::Absent,
                    sum_value: Precision::Absent,
                    byte_size: Precision::Absent,
                },
            );
        }
    }

    Ok(())
}

type FilesByStore = (ObjectStoreUrl, Vec<PartitionedFile>, bool);

/// The compact scan file id carried as a file's first partition value.
pub(super) fn scalar_file_id(value: &ScalarValue) -> Option<&str> {
    match value {
        ScalarValue::Dictionary(_, value) => scalar_file_id(value),
        ScalarValue::Utf8(Some(value)) | ScalarValue::LargeUtf8(Some(value)) => {
            Some(value.as_str())
        }
        _ => None,
    }
}

fn compact_internal_file_id(file_index: usize) -> String {
    file_index.to_string()
}

/// The file index of an id from [`compact_internal_file_id`].
fn internal_file_index(file_id: &str) -> Option<usize> {
    file_id.parse().ok()
}

fn remap_deletion_vectors_to_internal_file_ids(
    files: &[ScanFileContext],
    mut dvs_by_url: HashMap<String, Vec<bool>>,
) -> Result<HashMap<String, Vec<bool>>> {
    let mut dvs = HashMap::new();
    for (file_index, file) in files.iter().enumerate() {
        if dvs_by_url.is_empty() {
            break;
        }
        if let Some(dv) = dvs_by_url.remove(file.meta.location.as_str()) {
            dvs.insert(compact_internal_file_id(file_index), dv);
        }
    }
    if let Some(file_url) = dvs_by_url.keys().next() {
        let redacted_url = Url::parse(file_url)
            .map(|url| super::redact_url_for_error(&url))
            .unwrap_or_else(|_| file_url.clone());
        return Err(internal_datafusion_err!(
            "missing internal file id mapping for file with deletion vector: {redacted_url}"
        ));
    }
    Ok(dvs)
}

fn public_file_id<'a>(
    public_file_ids: &'a PublicFileIdMap,
    internal_file_id: &str,
) -> Result<&'a str> {
    public_file_ids
        .get(internal_file_id)
        .map(String::as_str)
        .ok_or_else(|| {
            internal_datafusion_err!(
                "missing public file id mapping for internal file id '{internal_file_id}'"
            )
        })
}

fn file_id_array_for_value(
    file_id_field: &FieldRef,
    file_id: &str,
    row_count: usize,
) -> Result<ArrayRef> {
    let keys = UInt16Array::from(vec![0u16; row_count]);
    let values: ArrayRef = match file_id_field.data_type() {
        DataType::Dictionary(_, value_type) if value_type.as_ref() == &DataType::Utf8View => {
            if row_count == 0 {
                Arc::new(StringViewArray::from_iter_values(std::iter::empty::<&str>()))
            } else {
                Arc::new(StringViewArray::from_iter_values([file_id]))
            }
        }
        _ => {
            if row_count == 0 {
                Arc::new(StringArray::from(Vec::<Option<&str>>::new()))
            } else {
                Arc::new(StringArray::from(vec![Some(file_id)]))
            }
        }
    };

    let file_id_array: DictionaryArray<UInt16Type> = DictionaryArray::try_new(keys, values)?;
    Ok(Arc::new(file_id_array))
}

/// Maximum number of distinct values representable by DataFusion's default partition dictionary
/// encoding (`Dictionary<UInt16, _>`).
const MAX_PARTITION_DICT_CARDINALITY: usize = (u16::MAX as usize) + 1;

fn partitioned_files_to_file_groups(
    files: impl IntoIterator<Item = PartitionedFile>,
    target_partitions: usize,
) -> Vec<FileGroup> {
    partitioned_files_to_file_groups_with_limit(
        files,
        target_partitions,
        MAX_PARTITION_DICT_CARDINALITY,
    )
}

fn partitioned_files_to_file_groups_with_limit(
    files: impl IntoIterator<Item = PartitionedFile>,
    target_partitions: usize,
    max_files_per_group: usize,
) -> Vec<FileGroup> {
    // Each `PartitionedFile` is assigned to exactly one file group. DeltaScanStream stores
    // row ordinal counters per execution partition. Whole file ownership is required for
    // scan row ordinals, so files are distributed round robin rather than range split.
    //
    // The group count drives scan parallelism: one group is one execution partition, and
    // files within a group are read sequentially. A single group serializes every file
    // fetch, which is ruinous on remote stores with many small files. DataFusion's own
    // repartitioning does not help here: it declines below repartition_file_min_size and
    // would split files across streams, which row ordinals forbid.
    //
    // Partition values are dictionary encoded using a UInt16 key (DataFusion's default
    // `wrap_partition_type_in_dict`). Keep file groups small enough that the file-id partition
    // dictionary doesn't exceed the key space (one distinct value per file).
    let files = files.into_iter().collect_vec();
    if files.is_empty() {
        return Vec::new();
    }
    let group_count = target_partitions
        .max(1)
        .max(files.len().div_ceil(max_files_per_group))
        .min(files.len());
    let mut file_groups = vec![Vec::new(); group_count];
    for (index, file) in files.into_iter().enumerate() {
        file_groups[index % group_count].push(file);
    }
    let file_groups = file_groups.into_iter().map(FileGroup::new).collect_vec();

    #[cfg(debug_assertions)]
    {
        let mut owner_by_path = HashMap::new();
        for (partition, group) in file_groups.iter().enumerate() {
            for file in group.iter() {
                let path = file.object_meta.location.to_string();
                if let Some(previous_partition) = owner_by_path.insert(path.clone(), partition) {
                    debug_assert_eq!(
                        previous_partition, partition,
                        "file {path} was assigned to multiple scan partitions; row indexes require whole file ownership"
                    );
                }
            }
        }
    }

    file_groups
}

#[allow(clippy::too_many_arguments)]
async fn get_read_plan(
    state: &dyn Session,
    files_by_store: impl IntoIterator<Item = FilesByStore>,
    // Schema of physical file columns to read from Parquet (no Delta partitions, no file-id).
    //
    // This is also the schema used for Parquet pruning/pushdown. It may include view types
    // (e.g. Utf8View/BinaryView) depending on `DeltaScanConfig`.
    parquet_read_schema: &SchemaRef,
    // Predicate binding schema used to bind Parquet predicates, including the synthetic file id
    // column when the provider exposes it.
    parquet_predicate_schema: &SchemaRef,
    limit: Option<usize>,
    file_id_field: &FieldRef,
    predicate: Option<&Expr>,
    // Skips the files that the runtime file filter does not keep, see `RuntimeScanFilePruner`.
    // `predicate` is not set when the table has deletion vectors, because it can remove single
    // rows, and the deletion vector of a file must see all rows of that file. This predicate is
    // always set, because it keeps or removes a file with all its rows.
    file_predicate: Option<Arc<dyn PhysicalExpr>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut plans = Vec::new();

    // Relax nested-field nullability on the schema handed to the parquet source:
    // Delta's `nullable = false` is a write-time invariant, and Spark-written files
    // may mark nested fields optional. The logical schema is restored above the
    // parquet scan by DeltaScanExec's transforms.
    let parquet_read_schema = Arc::new(relax_schema_nested_nullability(parquet_read_schema));
    let parquet_read_schema = &parquet_read_schema;

    let pq_options = crate::datafile::ReaderProperties::default().to_table_parquet_options(state);
    let metadata_size_hint = pq_options.global.metadata_size_hint;

    let mut full_read_schema = SchemaBuilder::from(parquet_read_schema.as_ref().clone());
    full_read_schema.push(file_id_field.as_ref().clone().with_nullable(true));
    let full_read_schema = Arc::new(full_read_schema.finish());
    let parquet_predicate_df_schema = parquet_predicate_schema.clone().to_dfschema()?;
    let adapter_factory = Arc::new(DeltaPhysicalExprAdapterFactory);

    for (store_url, files, sequential) in files_by_store.into_iter() {
        let object_store = state.runtime_env().object_store(&store_url)?;
        crate::delta_datafusion::parquet_metrics::record_scan(
            files.len(),
            files.iter().map(|file| file.object_meta.size).sum(),
        );
        let metadata_cache: Arc<FileMetadataCache> = Arc::new(
            crate::delta_datafusion::parquet_metrics::InstrumentedFileMetadataCache::new(
                state.runtime_env().cache_manager.get_file_metadata_cache(),
            ),
        );
        let reader_factory = Arc::new(
            crate::delta_datafusion::parquet_metrics::InstrumentedParquetFileReaderFactory::new(
                object_store.clone(),
                metadata_cache.clone(),
            ),
        );

        // NOTE: In the "next" provider, DataFusion's Parquet scan partition fields are file-id
        // only. Delta partition columns/values are injected via kernel transforms and handled
        // above Parquet, so they are not part of the Parquet partition schema here.
        let mut table_schema = TableSchema::builder(parquet_read_schema.clone())
            .with_table_partition_cols(vec![file_id_field.clone()]);
        if sequential {
            // The parquet decoder tracks physical positions through row group, page and
            // predicate pruning.
            table_schema = table_schema.with_virtual_columns(vec![Arc::new(
                Field::new(PHYSICAL_POSITION_COLUMN, DataType::Int64, true)
                    .with_extension_type(RowNumber),
            )]);
        }
        let table_schema = table_schema.build();
        let full_table_schema = table_schema.table_schema().clone();
        // Positional deletion-vector masks require physical file order.
        let mut file_source = ParquetSource::new(table_schema)
            .with_repartitioning(!sequential)
            .with_table_parquet_options(pq_options.clone())
            .with_parquet_file_reader_factory(reader_factory);
        if let Some(hint) = metadata_size_hint {
            file_source = file_source.with_metadata_size_hint(hint);
        }

        if let Some(pred) = predicate {
            // One non-convertible conjunct (e.g. a UDF like `text_match`) must not discard the
            // whole parquet predicate: bind each top-level AND term independently and push the
            // survivors. Pushdown is Inexact, so dropping a term only loses an optimization.
            match adapter_factory.create(parquet_predicate_schema.clone(), full_read_schema.clone())
            {
                Ok(adapter) => {
                    let rewritten = datafusion::logical_expr::utils::split_conjunction(pred)
                        .into_iter()
                        .filter(|term| !sequential || push_masked_term(term))
                        .filter_map(|term| {
                            state
                                .create_physical_expr(term.clone(), &parquet_predicate_df_schema)
                                .and_then(|physical| adapter.rewrite(physical))
                                .map_err(|err| debug!(term = ?term, error = %err, "Skipping one parquet predicate conjunct that failed to bind or adapt"))
                                .ok()
                        })
                        .reduce(|l, r| {
                            Arc::new(datafusion::physical_plan::expressions::BinaryExpr::new(
                                l,
                                datafusion::logical_expr::Operator::And,
                                r,
                            )) as _
                        });
                    match rewritten {
                        Some(expr) => {
                            file_source =
                                file_source.with_predicate(expr).with_pushdown_filters(true)
                        }
                        None => {
                            debug!(predicate = ?pred, "Skipping parquet predicate pushdown: no conjunct could be bound")
                        }
                    }
                }
                Err(err) => debug!(
                    predicate = ?pred,
                    schema = ?parquet_predicate_schema,
                    error = %err,
                    "Skipping parquet predicate pushdown because predicate adapter creation failed"
                ),
            }
        }

        if let Some(file_predicate) = &file_predicate {
            let predicate = match file_source.filter() {
                Some(predicate) => conjunction([predicate, Arc::clone(file_predicate)]),
                None => Arc::clone(file_predicate),
            };
            file_source = file_source.with_predicate(predicate);
        }

        // Derive a scan-wide output ordering from the parquet footers (cache-backed: the reader
        // fetches the same footers anyway). Files that do not declare it are isolated into an
        // unordered sibling leg instead of voiding the claim for the whole scan, and only the
        // longest sort prefix every conforming file has stats for is declared, so DataFusion's
        // per-group validation keeps it.
        let started = std::time::Instant::now();
        let derived_ordering = derive_common_ordering(
            object_store.clone(),
            metadata_cache.clone(),
            &files,
            parquet_read_schema.clone(),
            metadata_size_hint,
        )
        .await;
        record_plan_phase(PlanPhase::FooterOrdering, started);
        let footer_ordering = derived_ordering
            .as_ref()
            .map(|(ordering, _, _)| ordering.clone());
        let mut files = files;
        let (mut files, mut unordered_files, output_ordering, regroup) = match derived_ordering {
            Some((ordering, footer_stats, conforms)) => {
                apply_footer_sort_stats(&mut files, footer_stats, parquet_read_schema);
                let (conforming, rest) = split_by_declared_ordering(files, &conforms);
                let (ordering, regroup) = match stats_backed_prefix_len(&conforming, &ordering) {
                    0 => (Some(ordering), false),
                    len => (LexOrdering::new(ordering.iter().take(len).cloned()), true),
                };
                (conforming, rest, ordering, regroup)
            }
            None => (files, Vec::new(), None, false),
        };
        if output_ordering.is_none() && !unordered_files.is_empty() {
            files.append(&mut unordered_files);
        }

        let target_partitions = state.config().target_partitions();
        let file_groups = partitioned_files_to_file_groups(files, target_partitions);
        // Snapshot-order groups rarely validate under merge-on-read, so repack when a
        // stats-backed prefix is declared; otherwise keep the grouping as-is.
        let file_groups = match &output_ordering {
            Some(ordering) if regroup => regroup_for_declared_ordering(
                file_groups,
                ordering,
                &full_table_schema,
                target_partitions,
            ),
            _ => file_groups,
        };
        let data_source = |file_groups: Vec<FileGroup>,
                           ordering: Option<Vec<LexOrdering>>|
         -> Result<Arc<dyn ExecutionPlan>> {
            let (file_groups, mut statistics) =
                compute_all_files_statistics(file_groups, full_table_schema.clone(), true, false)?;
            // Per-file column stats are omitted without a predicate; restore the full width
            // that the file source and `map_statistics` expect.
            if statistics.column_statistics.is_empty() {
                statistics.column_statistics =
                    vec![ColumnStatistics::new_unknown(); full_table_schema.fields().len()];
            }
            let file_group_count = file_groups.len();
            let mut builder =
                FileScanConfigBuilder::new(store_url.clone(), Arc::new(file_source.clone()))
                    .with_file_groups(file_groups)
                    .with_statistics(statistics)
                    .with_limit(if sequential { None } else { limit })
                    .with_expr_adapter(Some(adapter_factory.clone() as _));
            if sequential {
                builder = builder.with_output_partitioning(Some(
                    Partitioning::UnknownPartitioning(file_group_count),
                ));
            }
            if let Some(orderings) = ordering {
                // Auto-enables `preserve_order`: groups merge with a SortPreservingMergeExec.
                builder = builder.with_output_ordering(orderings);
            }
            Ok(DataSourceExec::from_data_source(builder.build()) as Arc<dyn ExecutionPlan>)
        };
        // Keep the complete footer claim as a candidate too: single-file groups validate it
        // without bounds on secondary columns; the stats-backed prefix is the fallback.
        let orderings = output_ordering.map(|ordering| match footer_ordering {
            Some(footer) if footer != ordering => vec![footer, ordering],
            _ => vec![ordering],
        });
        plans.push(data_source(file_groups, orderings)?);
        if !unordered_files.is_empty() {
            plans.push(data_source(
                partitioned_files_to_file_groups(unordered_files, target_partitions),
                None,
            )?);
        }
    }

    Ok(match plans.len() {
        0 => Arc::new(EmptyExec::new(full_read_schema.clone())),
        1 => plans.remove(0),
        _ => UnionExec::try_new(plans)?,
    })
}

// Small helper to reuse some code between exec and exec_meta
// `batch` must hold one file's rows: partition values are read from the first row.
fn finalize_transformed_batch(
    batch: RecordBatch,
    scan_plan: &KernelScanPlan,
    file_id_col: Option<(ArrayRef, FieldRef)>,
    schema_adapter: &mut SchemaAdapter,
) -> Result<RecordBatch> {
    let result = if let Some(projection) = scan_plan.contract.result_projection.as_ref() {
        batch.project(projection)?
    } else {
        batch
    };
    // NOTE: most data is read properly typed already, however columns added via
    // literals in the transformations may need to be cast to the physical expected type.
    let result = if result.schema_ref().eq(&scan_plan.contract.result_schema) {
        result
    } else {
        // One value per file: wrap it once instead of casting every row.
        let partition_columns = scan_plan.snapshot.metadata().partition_columns();
        let mut fields = result.schema_ref().fields().to_vec();
        let mut columns = result.columns().to_vec();
        let mut wrapped = false;
        for (field, column) in fields.iter_mut().zip(columns.iter_mut()) {
            if !column.is_empty()
                && partition_columns.contains(field.name())
                && let Some((_, target)) =
                    scan_plan.contract.result_schema.fields().find(field.name())
                && target.data_type() == &wrap_partition_type_in_dict(column.data_type().clone())
            {
                let value = ScalarValue::try_from_array(column, 0)?;
                *column = wrap_partition_value_in_dict(value).to_array_of_size(column.len())?;
                *field = Arc::clone(target);
                wrapped = true;
            }
        }
        let result = if wrapped {
            RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?
        } else {
            result
        };
        let adapted = schema_adapter.adapt(result)?;
        if adapted.schema_ref().eq(&scan_plan.contract.result_schema) {
            adapted
        } else {
            // The batch adapter targets a nullability-relaxed schema (see
            // `expr_adapter`). Restamp to the strict logical schema; this
            // validates actual data nulls rather than declared nullability.
            crate::kernel::cast_record_batch(
                &adapted,
                scan_plan.contract.result_schema.clone(),
                false,
                false,
            )
            .map_err(|e| DataFusionError::External(Box::new(e)))?
        }
    };
    if let Some((arr, field)) = file_id_col {
        let arr = if arr.data_type() != field.data_type() {
            let options = CastOptions {
                safe: true,
                ..Default::default()
            };
            cast_with_options(arr.as_ref(), field.data_type(), &options)?
        } else {
            arr
        };
        let mut columns = result.columns().to_vec();
        columns.push(arr);
        let mut fields = result.schema().fields().to_vec();
        fields.push(field);
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    } else {
        Ok(result)
    }
}

/// Caches a [`BatchAdapter`] for the most recently seen source schema, avoiding
/// repeated expression-tree construction when consecutive batches share the same
/// physical schema (the common case within a single file).
struct SchemaAdapter {
    factory: BatchAdapterFactory,
    /// Single-entry cache: the source schema for the currently cached adapter.
    cached_source: Option<SchemaRef>,
    cached_adapter: Option<BatchAdapter>,
}

impl SchemaAdapter {
    fn new(target_schema: SchemaRef) -> Self {
        Self {
            factory: BatchAdapterFactory::new(target_schema)
                .with_adapter_factory(Arc::new(DeltaPhysicalExprAdapterFactory)),
            cached_source: None,
            cached_adapter: None,
        }
    }

    /// Adapt the batch to the target schema, using a cached adapter when the
    /// source schema matches the previous call.
    fn adapt(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        let source_schema = batch.schema();
        let can_reuse = matches!(
            (&self.cached_source, &self.cached_adapter),
            (Some(cached_source), Some(_)) if cached_source.eq(&source_schema)
        );
        let needs_rebuild = !can_reuse;
        if needs_rebuild {
            let adapter = self.factory.make_adapter(&source_schema)?;
            self.cached_source = Some(source_schema);
            self.cached_adapter = Some(adapter);
        }
        match self.cached_adapter.as_ref() {
            Some(adapter) => adapter.adapt_batch(&batch),
            None => plan_err!(
                "schema adapter cache entry missing for source schema: {:?}",
                batch.schema()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::AsArray;
    use arrow_array::Array;
    use arrow_array::{
        BinaryArray, BinaryViewArray, Int32Array, Int64Array, RecordBatch, RecordBatchOptions,
        StringArray, StringViewArray, StructArray,
    };
    use arrow_schema::{ArrowError, DataType, Field, Fields, Schema};
    use datafusion::{
        error::DataFusionError,
        physical_plan::collect,
        prelude::{col, lit},
    };
    use delta_kernel::FileMeta;
    use object_store::{ObjectStoreExt as _, memory::InMemory, path::Path};
    use parquet::arrow::ArrowWriter;
    use url::Url;

    use crate::{
        assert_batches_sorted_eq,
        delta_datafusion::{
            DeltaScanConfig, MissingSelectedFilePolicy,
            engine::DataFusionEngine,
            session::create_session,
            table_provider::next::{FILE_ID_COLUMN_DEFAULT, FileSelection},
        },
        kernel::Snapshot,
        test_utils::{TestResult, TestTables},
    };

    use super::{plan::build_parquet_predicate_schema, *};

    #[test]
    fn masked_filter_keeps_disjunctions_of_equalities() {
        let kind = col("kind").eq(lit("server"));
        let name = col("name");
        assert!(push_masked_term(
            &kind.clone().or(name.clone().eq(lit("http")))
        ));
        assert!(!push_masked_term(&kind.or(name.like(lit("%http")))));
    }

    #[test]
    fn test_partitioned_files_to_file_groups_respects_dictionary_cardinality_limit() {
        let files = (0..=MAX_PARTITION_DICT_CARDINALITY)
            .map(|i| PartitionedFile::new(format!("memory:///f{i}.parquet"), 0))
            .collect_vec();

        let groups = partitioned_files_to_file_groups(files, 1);
        assert_eq!(groups.len(), 2);
        assert!(
            groups
                .iter()
                .all(|g| g.len() <= MAX_PARTITION_DICT_CARDINALITY)
        );
        let total: usize = groups.iter().map(|g| g.len()).sum();
        assert_eq!(total, MAX_PARTITION_DICT_CARDINALITY + 1);
    }

    #[test]
    fn test_partitioned_files_to_file_groups_spreads_across_target_partitions() {
        let files = (0..10)
            .map(|i| PartitionedFile::new(format!("memory:///f{i}.parquet"), 0))
            .collect_vec();

        let groups = partitioned_files_to_file_groups(files, 4);
        assert_eq!(groups.len(), 4);
        let sizes = groups.iter().map(|g| g.len()).collect_vec();
        assert_eq!(sizes, vec![3, 3, 2, 2]);

        // never more groups than files
        let groups = partitioned_files_to_file_groups(
            (0..2)
                .map(|i| PartitionedFile::new(format!("memory:///g{i}.parquet"), 0))
                .collect_vec(),
            8,
        );
        assert_eq!(groups.len(), 2);

        assert!(partitioned_files_to_file_groups(Vec::new(), 4).is_empty());
    }

    #[test]
    fn test_dv_accepts_row_group_index_beyond_i16() -> TestResult {
        use parquet::file::metadata::{FileMetaData, RowGroupMetaData};
        use parquet::schema::types::{SchemaDescriptor, Type};

        let schema = Arc::new(SchemaDescriptor::new(Arc::new(
            Type::group_type_builder("schema").build()?,
        )));
        // Parquet row-group ordinals are i32, so indices past i16::MAX are valid.
        let groups = (0..=i32::from(i16::MAX) + 1)
            .map(|ordinal| {
                RowGroupMetaData::builder(Arc::clone(&schema))
                    .set_ordinal(ordinal)
                    .build()
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let metadata =
            ParquetMetaData::new(FileMetaData::new(1, 0, None, None, schema, None), groups);

        validate_dv_parquet_metadata(&metadata, None, 0, "f0", "file_id")?;
        Ok(())
    }

    fn ts_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("ts", DataType::Int64, false)]))
    }

    fn ts_ordering(descending: bool) -> LexOrdering {
        use arrow_schema::SortOptions;
        use datafusion::physical_expr::{PhysicalSortExpr, expressions::Column};
        LexOrdering::new([PhysicalSortExpr::new(
            Arc::new(Column::new("ts", 0)),
            SortOptions {
                descending,
                nulls_first: false,
            },
        )])
        .unwrap()
    }

    fn ordered_file(path: &str, min: i64, max: i64) -> PartitionedFile {
        let mut file = PartitionedFile::new(format!("memory:///{path}.parquet"), 0);
        file.statistics = Some(Arc::new(Statistics {
            num_rows: Precision::Exact(1),
            total_byte_size: Precision::Exact(0),
            column_statistics: vec![ColumnStatistics {
                null_count: Precision::Exact(0),
                min_value: Precision::Exact(ScalarValue::Int64(Some(min))),
                max_value: Precision::Exact(ScalarValue::Int64(Some(max))),
                ..ColumnStatistics::new_unknown()
            }],
        }));
        file
    }

    fn group_ranges(group: &FileGroup) -> Vec<(i64, i64)> {
        group
            .iter()
            .map(|file| {
                let stats = file.statistics.as_ref().expect("file stats");
                let value = |precision: &Precision<ScalarValue>| match precision.get_value() {
                    Some(ScalarValue::Int64(Some(v))) => *v,
                    other => panic!("unexpected stat {other:?}"),
                };
                (
                    value(&stats.column_statistics[0].min_value),
                    value(&stats.column_statistics[0].max_value),
                )
            })
            .collect()
    }

    #[test]
    fn test_regroup_overlapping_files_yields_validating_groups() {
        // Merge-on-read shape: an UPDATE appended old timestamps into a new file, so the
        // lead-key ranges overlap and snapshot-order grouping can never validate.
        let files = vec![
            ordered_file("a", 0, 100),
            ordered_file("b", 50, 150),
            ordered_file("c", 120, 200),
        ];
        let groups = partitioned_files_to_file_groups(files, 1);
        assert_eq!(groups.len(), 1);

        let regrouped = regroup_for_declared_ordering(groups, &ts_ordering(true), &ts_schema(), 0);

        let total: usize = regrouped.iter().map(FileGroup::len).sum();
        assert_eq!(total, 3, "no file may be lost or duplicated");
        assert!(
            regrouped.len() >= 2,
            "overlapping files cannot share one group"
        );
        for group in &regrouped {
            // Every multi-file group must be strictly non-overlapping and listed in the
            // declared (DESC) order — exactly what DataFusion's validator re-checks.
            for window in group_ranges(group).windows(2) {
                let [(prev_min, _), (_, next_max)] = window else {
                    unreachable!()
                };
                assert!(
                    prev_min > next_max,
                    "group files overlap or are misordered: {window:?}"
                );
            }
        }
    }

    #[test]
    fn test_regroup_disjoint_files_stay_packed_in_declared_order() {
        let files = vec![
            ordered_file("mid", 10, 19),
            ordered_file("hi", 20, 29),
            ordered_file("lo", 0, 9),
        ];

        let asc = regroup_for_declared_ordering(
            partitioned_files_to_file_groups(files.clone(), 1),
            &ts_ordering(false),
            &ts_schema(),
            0,
        );
        assert_eq!(asc.len(), 1, "disjoint files must not fan out into singles");
        assert_eq!(group_ranges(&asc[0]), vec![(0, 9), (10, 19), (20, 29)]);

        let desc = regroup_for_declared_ordering(
            partitioned_files_to_file_groups(files, 1),
            &ts_ordering(true),
            &ts_schema(),
            0,
        );
        assert_eq!(desc.len(), 1);
        assert_eq!(group_ranges(&desc[0]), vec![(20, 29), (10, 19), (0, 9)]);
    }

    #[test]
    fn test_regroup_missing_stats_keeps_original_grouping() {
        let mut no_stats = ordered_file("b", 50, 150);
        no_stats.statistics = None;
        let files = vec![
            ordered_file("a", 0, 100),
            no_stats,
            ordered_file("c", 120, 200),
        ];
        let groups = partitioned_files_to_file_groups(files, 1);

        let regrouped =
            regroup_for_declared_ordering(groups.clone(), &ts_ordering(true), &ts_schema(), 0);

        let paths = |groups: &[FileGroup]| {
            groups
                .iter()
                .map(|g| {
                    g.iter()
                        .map(|f| f.object_meta.location.to_string())
                        .collect_vec()
                })
                .collect_vec()
        };
        assert_eq!(paths(&regrouped), paths(&groups));
    }

    /// `[(column, descending)]` -> a `LexOrdering`, so a case table reads as the footer
    /// generations it stands for.
    fn ordering_of(cols: &[(&str, bool)]) -> Option<LexOrdering> {
        use arrow::compute::SortOptions;
        use datafusion::physical_expr::{PhysicalSortExpr, expressions::Column};
        LexOrdering::new(cols.iter().enumerate().map(|(idx, (name, descending))| {
            PhysicalSortExpr::new(
                Arc::new(Column::new(name, idx)),
                SortOptions {
                    descending: *descending,
                    nulls_first: *descending,
                },
            )
        }))
    }

    /// THE 14/30-day cliff, as a table. The prod shape is the third case: two honest footer
    /// generations either side of the leaf-index fix, agreeing only on `timestamp`. Before
    /// this, exact equality isolated a whole generation — 3.1 GB on a dashboard query, past
    /// every read-time sort budget — and `DedupExec` fell to `full-set`.
    #[test]
    fn test_agreed_ordering_prefix_keeps_every_generation_under_the_shared_prefix() {
        let legacy = &[("timestamp", true), ("id", false)][..];
        let modern = &[("timestamp", true), ("service", false), ("id", false)][..];

        for (name, files, want_len, want_conforms) in [
            // Unanimous footers must be untouched: the minimum IS the full length, so a
            // homogeneous table keeps the long claim it has today.
            ("all modern", vec![modern, modern], 3, vec![true, true]),
            ("all legacy", vec![legacy, legacy], 2, vec![true, true]),
            // Mixed: claim `[timestamp]`, and BOTH generations conform (nothing isolated).
            (
                "mixed generations",
                vec![modern, legacy, modern],
                1,
                vec![true, true, true],
            ),
        ] {
            let per_file: Vec<_> = files.iter().map(|cols| ordering_of(cols)).collect();
            let (common, conforms) =
                agreed_ordering_prefix(&per_file).expect("a claim must survive");
            assert_eq!(common.len(), want_len, "{name}: claimed prefix length");
            assert_eq!(conforms, want_conforms, "{name}: conformance");
        }
    }

    /// A file agreeing on NOTHING must be isolated, not allowed to drag the shared prefix
    /// to zero — that would cost every other file its claim, which is the failure the
    /// isolation split exists to prevent.
    #[test]
    fn test_agreed_ordering_prefix_isolates_a_file_sharing_no_lead_column() {
        let per_file = vec![
            ordering_of(&[("timestamp", true), ("id", false)]),
            ordering_of(&[("timestamp", true), ("id", false)]),
            ordering_of(&[("other", false)]),
            None,
        ];

        let (common, conforms) = agreed_ordering_prefix(&per_file).expect("a claim survives");

        assert_eq!(common.len(), 2, "the majority keeps its full claim");
        assert_eq!(
            conforms,
            vec![true, true, false, false],
            "the rogue file and the footer-less file are isolated"
        );
    }

    /// A scan's parallelism must follow the SESSION, not whatever grouping the
    /// snapshot arrived with. Each group is one sequential reader, so pinning the
    /// target to `file_groups.len()` capped in-query read concurrency at 21 on a
    /// 48-core prod box — the measured reason two client sessions beat one query
    /// ~3x on the same 30 days of IO-bound work.
    #[test]
    fn test_regroup_widens_to_target_partitions_but_never_narrows() {
        // Disjoint files pack into ONE group when nothing forces a split...
        let files = vec![
            ordered_file("a", 0, 9),
            ordered_file("b", 10, 19),
            ordered_file("c", 20, 29),
            ordered_file("d", 30, 39),
        ];
        let packed = regroup_for_declared_ordering(
            partitioned_files_to_file_groups(files.clone(), 1),
            &ts_ordering(false),
            &ts_schema(),
            0,
        );
        assert_eq!(packed.len(), 1, "baseline: disjoint files pack together");

        // ...and asking for more partitions must spread them for concurrency,
        // without losing or duplicating a single file.
        let widened = regroup_for_declared_ordering(
            partitioned_files_to_file_groups(files.clone(), 1),
            &ts_ordering(false),
            &ts_schema(),
            4,
        );
        assert!(
            widened.len() > packed.len(),
            "a higher target must fan out, got {} group(s)",
            widened.len()
        );
        assert_eq!(
            widened.iter().map(FileGroup::len).sum::<usize>(),
            files.len(),
            "no file lost or duplicated"
        );

        // Never NARROW: a target below the incoming grouping would merge files
        // back together, and a group is only valid while its files stay
        // non-overlapping in the sort key.
        let overlapping = vec![ordered_file("x", 0, 100), ordered_file("y", 50, 150)];
        let incoming = partitioned_files_to_file_groups(overlapping, 1);
        let forced =
            regroup_for_declared_ordering(incoming.clone(), &ts_ordering(false), &ts_schema(), 1);
        assert!(
            forced.len() >= incoming.len(),
            "overlapping files must not be merged by a low target"
        );
    }

    #[test]
    fn test_stats_backed_prefix_len_stops_at_first_column_without_stats() {
        use arrow_schema::SortOptions;
        use datafusion::physical_expr::{PhysicalSortExpr, expressions::Column};

        // Two sort columns; only the lead one (ts) has min/max stats — the merge-on-read case where
        // the tiebreak id is not a predicate column so Delta never materializes its stats.
        let ordering = LexOrdering::new([
            PhysicalSortExpr::new(
                Arc::new(Column::new("ts", 0)),
                SortOptions {
                    descending: true,
                    nulls_first: false,
                },
            ),
            PhysicalSortExpr::new(Arc::new(Column::new("id", 1)), SortOptions::default()),
        ])
        .unwrap();
        let files = vec![ordered_file("a", 0, 100), ordered_file("b", 50, 150)];
        assert_eq!(stats_backed_prefix_len(&files, &ordering), 1);

        // A single file without stats disables even the lead column.
        let mut no_stats = ordered_file("c", 120, 200);
        no_stats.statistics = None;
        let mut files = files;
        files.push(no_stats);
        assert_eq!(stats_backed_prefix_len(&files, &ordering), 0);
    }

    #[test]
    fn test_declared_ordering_survives_validation_after_regroup() {
        use datafusion::physical_plan::ExecutionPlanProperties;

        let schema = ts_schema();
        let ordering = ts_ordering(true);
        let files = vec![
            ordered_file("a", 0, 100),
            ordered_file("b", 50, 150),
            ordered_file("c", 120, 200),
        ];
        let build_plan = |groups: Vec<FileGroup>| -> Arc<dyn ExecutionPlan> {
            let source = ParquetSource::new(TableSchema::new(schema.clone(), vec![]));
            let config = FileScanConfigBuilder::new(
                ObjectStoreUrl::parse("memory:///").unwrap(),
                Arc::new(source),
            )
            .with_file_groups(groups)
            .with_output_ordering(vec![ordering.clone()])
            .build();
            DataSourceExec::from_data_source(config)
        };

        // Snapshot-order grouping: DataFusion's stats re-validation silently drops the claim.
        let naive = build_plan(partitioned_files_to_file_groups(files.clone(), 1));
        assert!(
            naive.output_ordering().is_none(),
            "overlapping files in one group must invalidate the declared ordering"
        );

        // Repacked grouping: the same declaration survives validation.
        let repacked = build_plan(regroup_for_declared_ordering(
            partitioned_files_to_file_groups(files, 1),
            &ordering,
            &schema,
            0,
        ));
        assert!(
            repacked.output_ordering().is_some(),
            "repacked groups must keep the declared ordering through validation"
        );
    }

    #[test]
    fn test_footer_sort_stats_fill_omitted_column_statistics() {
        let mut files = vec![ordered_file("a", 0, 100), ordered_file("b", 50, 150)];
        for file in &mut files {
            Arc::make_mut(file.statistics.as_mut().unwrap()).column_statistics = Vec::new();
        }
        let bound = |v| ScalarValue::Int64(Some(v));
        let footer = |min, max| Some(vec![(0, (bound(min), bound(max), 0))]);
        apply_footer_sort_stats(
            &mut files,
            vec![footer(0, 100), footer(50, 150)],
            &ts_schema(),
        );
        assert_eq!(stats_backed_prefix_len(&files, &ts_ordering(false)), 1);
    }

    #[test]
    fn test_projected_sort_stats_use_physical_columns() -> TestResult {
        let batch = RecordBatch::try_from_iter([
            (
                "unrelated",
                Arc::new(StringArray::from(vec!["wrong-z", "wrong-a"])) as ArrayRef,
            ),
            (
                "timestamp",
                Arc::new(Int64Array::from(vec![20, 10])) as ArrayRef,
            ),
            (
                "metric_name",
                Arc::new(StringArray::from(vec!["metric-a", "metric-z"])) as ArrayRef,
            ),
            (
                "series_id",
                Arc::new(StringArray::from(vec!["series-a", "series-z"])) as ArrayRef,
            ),
        ])?;
        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, batch.schema(), None)?;
        writer.write(&batch)?;
        writer.close()?;
        let metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .parse_and_finish(&bytes::Bytes::from(buffer))?;
        let projected = Arc::new(Schema::new(vec![
            Field::new("metric_name", DataType::Utf8View, false),
            Field::new("series_id", DataType::Utf8View, false),
        ]));
        for (column, minimum, maximum) in [(0, "metric-a", "metric-z"), (1, "series-a", "series-z")]
        {
            assert_eq!(
                sort_column_footer_stats(&metadata, &projected, column),
                Some((
                    ScalarValue::Utf8View(Some(minimum.into())),
                    ScalarValue::Utf8View(Some(maximum.into())),
                    0,
                )),
                "projected ordinals must not read another column's bounds"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_null_secondary_sort_column_retains_leading_footer_stats() -> TestResult {
        use parquet::file::{metadata::SortingColumn, properties::WriterProperties};

        let schema = Arc::new(Schema::new(vec![
            Field::new("timestamp", DataType::Int64, false),
            Field::new("service", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![20, 10])),
                Arc::new(StringArray::from(vec![None::<&str>, None])),
            ],
        )?;
        let properties = WriterProperties::builder()
            .set_sorting_columns(Some(vec![
                SortingColumn {
                    column_idx: 0,
                    descending: true,
                    nulls_first: false,
                },
                SortingColumn {
                    column_idx: 1,
                    descending: false,
                    nulls_first: false,
                },
            ]))
            .build();
        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, schema.clone(), Some(properties))?;
        writer.write(&batch)?;
        writer.close()?;
        let store = Arc::new(InMemory::new());
        let path = Path::from("null-secondary.parquet");
        store.put(&path, buffer.into()).await?;
        let mut files = vec![PartitionedFile::from(store.head(&path).await?)];
        let session = create_session().into_inner();
        let (ordering, stats, _) = derive_common_ordering(
            store,
            session
                .runtime_env()
                .cache_manager
                .get_file_metadata_cache(),
            &files,
            schema.clone(),
            None,
        )
        .await
        .expect("sorted footer");
        apply_footer_sort_stats(&mut files, stats, &schema);
        assert_eq!(
            stats_backed_prefix_len(&files, &ordering),
            1,
            "missing secondary bounds must not erase valid leading bounds"
        );
        Ok(())
    }

    #[test]
    fn test_access_plan_for_ordinals() {
        use datafusion::datasource::physical_plan::parquet::RowGroupAccess;
        use parquet::arrow::arrow_reader::RowSelector;
        // Row groups of 3 and 4 rows; unsorted ordinals {1, 5, 6}.
        let plan = access_plan_for_ordinals(&[3, 4], &[5, 1, 6]).unwrap();
        assert_eq!(
            plan.inner(),
            &[
                RowGroupAccess::Selection(
                    vec![
                        RowSelector::skip(1),
                        RowSelector::select(1),
                        RowSelector::skip(1)
                    ]
                    .into()
                ),
                RowGroupAccess::Selection(
                    vec![RowSelector::skip(2), RowSelector::select(2)].into()
                ),
            ]
        );
        assert_eq!(
            access_plan_for_ordinals(&[3, 4], &[0]).unwrap().inner()[1],
            RowGroupAccess::Skip
        );
        assert!(
            access_plan_for_ordinals(&[3, 4], &[7]).is_none(),
            "out of range falls back to a full read"
        );
        assert_eq!(
            access_plan_for_ordinals(&[3, 4], &[]).unwrap().inner(),
            &[RowGroupAccess::Skip, RowGroupAccess::Skip]
        );
    }

    #[test]
    fn test_path_matches_table_relative() {
        assert!(path_matches_table_relative(
            "timefusion/default/t/project_id=x/part-0.parquet",
            "project_id=x/part-0.parquet"
        ));
        assert!(path_matches_table_relative(
            "project_id=x/part-0.parquet",
            "project_id=x/part-0.parquet"
        ));
        assert!(!path_matches_table_relative(
            "t/other_project_id=x/part-0.parquet",
            "project_id=x/part-0.parquet"
        ));
        assert!(!path_matches_table_relative("t/part-0.parquet", ""));
    }

    #[tokio::test]
    async fn test_resolve_empty_file_selection_does_not_poll_metadata_stream() -> TestResult {
        let log_store = TestTables::Simple.table_builder()?.build_storage()?;
        let snapshot = Snapshot::try_new(&log_store, None).await?;
        let resolved = resolve_file_selection(
            &FileSelection::from_file_paths(Vec::<String>::new()),
            snapshot.inner.table_root(),
            || panic!("empty selection must not build a scan plan"),
        )
        .await?;

        assert!(resolved.active_file_ids.is_empty());
        assert!(resolved.missing_file_ids.is_empty());

        Ok(())
    }

    #[tokio::test]
    async fn test_resolve_ignore_selection_skips_the_second_replay() -> TestResult {
        let log_store = TestTables::Simple.table_builder()?.build_storage()?;
        let snapshot = Snapshot::try_new(&log_store, None).await?;
        let selection = FileSelection::from_file_paths(["part-00000-a.parquet"])
            .with_missing_file_policy(MissingSelectedFilePolicy::Ignore);

        let resolved = resolve_file_selection(&selection, snapshot.inner.table_root(), || {
            panic!("an Ignore selection must not replay the snapshot to resolve itself")
        })
        .await?;

        assert_eq!(resolved.active_file_ids.len(), 1);
        assert!(resolved.missing_file_ids.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn test_empty_resolved_file_selection_plan_does_not_poll_metadata_stream() -> TestResult {
        let log_store = TestTables::Simple.table_builder()?.build_storage()?;
        let snapshot = Snapshot::try_new(&log_store, None).await?;
        let scan_plan =
            KernelScanPlan::try_new(&snapshot, None, &[], &DeltaScanConfig::default(), None)?;
        let stream: ScanMetadataStream = Box::pin(futures::stream::poll_fn(|_| {
            panic!("unexpected metadata stream poll for empty file selection execution")
        }));
        let session = create_session().into_inner();
        let state = session.state();
        let engine = DataFusionEngine::new_from_session(&state);
        let selection = ResolvedFileSelection::new(
            std::collections::HashSet::new(),
            Vec::new(),
            MissingSelectedFilePolicy::Error,
        );

        let plan = execution_plan(
            &DeltaScanConfig::default(),
            &state,
            scan_plan,
            stream,
            engine,
            None,
            Some(&selection),
            None,
            None,
        )
        .await?;

        assert!(plan.is::<EmptyExec>());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_uses_compact_internal_file_id_partition_values() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = create_session().into_inner();

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");
        let data_source = exec.children()[0]
            .downcast_ref::<DataSourceExec>()
            .expect("expected DataSourceExec child");
        let (file_scan_config, _) = data_source
            .downcast_to_file_source::<ParquetSource>()
            .expect("expected parquet file source");

        let internal_file_ids = file_scan_config
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .map(|file| {
                file.partition_values
                    .first()
                    .and_then(|value| value.try_as_str().flatten())
                    .expect("file-id partition value")
            })
            .collect_vec();

        assert!(
            !internal_file_ids.is_empty(),
            "test fixture should plan at least one file"
        );
        for internal_file_id in internal_file_ids {
            assert!(
                internal_file_id.len() <= 20,
                "internal file id should be compact, got {internal_file_id:?}"
            );
            assert!(
                !internal_file_id.contains('/'),
                "internal file id should not carry a full file path, got {internal_file_id:?}"
            );
        }

        Ok(())
    }

    /// Regression test for <https://github.com/delta-io/delta-rs/issues/4864>:
    /// the DataFusion session's `datafusion.execution.parquet.metadata_size_hint`
    /// must be applied to the scan's `ParquetSource` so the parquet reader prefetches
    /// the footer with a single hint-sized range read instead of first probing the
    /// footer length with a small (8-byte) request.
    #[tokio::test]
    async fn test_scan_applies_parquet_metadata_size_hint() -> TestResult {
        use crate::delta_datafusion::DeltaSessionContext;
        use crate::delta_datafusion::engine::AsObjectStoreUrl as _;
        use crate::test_utils::object_store::{
            RecordedObjectStoreOperation, RecordedPathKind, drain_recorded_object_store_operations,
            recording_log_store,
        };
        use futures::TryStreamExt as _;

        // The hint must be small enough to actually prefetch the footer of the single
        // data file written below, yet large enough that delta-rs's parquet footer cache
        // would already have to read past the tail of the file if it were consulted with
        // the file's object size (`tail_bytes = max(footer+8, 16KB)`), so observing an
        // end-of-file range read of exactly `METADATA_SIZE_HINT` bytes can only come
        // from the parquet metadata prefetch.
        const METADATA_SIZE_HINT: u64 = 4096;
        const NUM_ROWS: i64 = 5000;

        let arrow_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![Arc::new(Int64Array::from_iter_values(0..NUM_ROWS))],
        )?;
        // Disable compression so the data file is guaranteed to be larger than the
        // footer cache's minimum tail read (`max(footer+8, 16KB)`).
        let writer_properties = parquet::file::properties::WriterProperties::builder()
            .set_compression(parquet::basic::Compression::UNCOMPRESSED)
            .build();
        let table = crate::DeltaTable::new_in_memory()
            .write(vec![batch])
            .with_writer_properties(writer_properties)
            .await?;

        let (log_store, mut operations) = recording_log_store(table.log_store());

        let session =
            DeltaSessionContext::new_with_session_overrides(&std::collections::HashMap::from([(
                "datafusion.execution.parquet.metadata_size_hint".to_string(),
                METADATA_SIZE_HINT.to_string(),
            )]))?
            .into_inner();
        // Register the recording store for the table's root URL so data-file reads flow
        // through it (the scan looks up stores in the runtime env by the files' fully
        // qualified store URLs).
        session.state().runtime_env().register_object_store(
            log_store.root_url().as_object_store_url().as_ref(),
            log_store.object_store(),
        );

        let provider = table.table_provider().await?;
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let batches = collect(scan, session.task_ctx()).await?;
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            NUM_ROWS as usize
        );

        // Sanity: every written parquet file must be larger than the hint, so a hinted
        // reader issues a bounded prefetch read of exactly `metadata_size_hint` bytes
        // ending at the end of the file.
        let parquet_sizes: Vec<u64> = log_store
            .object_store()
            .list(None)
            .try_filter_map(|meta| async move {
                Ok(meta
                    .location
                    .as_ref()
                    .ends_with(".parquet")
                    .then_some(meta.size))
            })
            .try_collect()
            .await?;
        assert!(!parquet_sizes.is_empty(), "expected written parquet files");
        assert!(
            parquet_sizes.iter().all(|&size| size > METADATA_SIZE_HINT),
            "test precondition: parquet files must be larger than the metadata size hint, got {parquet_sizes:?}"
        );
        // Sanity: delta-rs's parquet footer cache would need to read the last
        // `max(footer+8, 16KB)` bytes, so the files must be larger than that to keep the
        // prefetch-read assertion below unambiguous.
        const FOOTER_CACHE_MIN_TAIL_BYTES: u64 = 16 * 1024;
        assert!(
            parquet_sizes
                .iter()
                .all(|&size| size > FOOTER_CACHE_MIN_TAIL_BYTES),
            "test precondition: parquet files must be larger than the footer cache's \
             minimum tail read, got {parquet_sizes:?}"
        );

        let operations = drain_recorded_object_store_operations(&mut operations).await;
        let has_prefetch_read = operations.iter().any(|op| {
            let is_prefetch = |range: &std::ops::Range<u64>| {
                range.end - range.start == METADATA_SIZE_HINT && parquet_sizes.contains(&range.end)
            };
            match op {
                RecordedObjectStoreOperation::GetRange(
                    RecordedPathKind::Data | RecordedPathKind::Other,
                    range,
                ) => is_prefetch(range),
                RecordedObjectStoreOperation::GetRanges(
                    RecordedPathKind::Data | RecordedPathKind::Other,
                    ranges,
                ) => ranges.iter().any(is_prefetch),
                _ => false,
            }
        });
        assert!(
            has_prefetch_read,
            "scans must propagate datafusion.execution.parquet.metadata_size_hint to the \
             ParquetSource (https://github.com/delta-io/delta-rs/issues/4864); recorded operations: {operations:?}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_public_file_id_uses_file_path_with_compact_internal_ids() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = create_session().into_inner();

        session.register_table("delta_table", provider)?;

        let file_id_batches = session
            .sql("SELECT CAST(file_id AS STRING) AS file_id FROM delta_table LIMIT 1")
            .await?
            .collect()
            .await?;
        let file_id = file_id_batches[0].column(0).as_string_view().value(0);
        assert!(
            file_id.starts_with("file://") && file_id.ends_with(".parquet"),
            "public file id should remain a file path, got {file_id:?}"
        );

        let escaped_file_id = file_id.replace('\'', "''");
        let df = session
            .sql(&format!(
                "SELECT id FROM delta_table WHERE file_id = '{escaped_file_id}'"
            ))
            .await?;
        let filtered = df.collect().await?;

        assert!(filtered.iter().map(|batch| batch.num_rows()).sum::<usize>() > 0);
        assert!(filtered[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    fn scan_file_context(file_url: &str) -> ScanFileContext {
        ScanFileContext {
            meta: FileMeta {
                location: Url::parse(file_url).expect("valid test URL"),
                last_modified: 0,
                size: 0,
            },
            transform: None,
            stats: Statistics::new_unknown(&Schema::empty()),
            num_records: None,
            partitions: None,
        }
    }

    #[test]
    fn test_remap_deletion_vectors_to_internal_file_ids_uses_compact_keys() -> TestResult {
        let files = vec![
            scan_file_context("s3://bucket/very/long/path/first.parquet"),
            scan_file_context("s3://bucket/very/long/path/second.parquet"),
        ];
        let mut dvs_by_url = HashMap::new();
        dvs_by_url.insert(files[1].meta.location.to_string(), vec![true, false, true]);

        let dvs = remap_deletion_vectors_to_internal_file_ids(&files, dvs_by_url)?;

        assert!(dvs.contains_key("1"));
        assert!(!dvs.contains_key(files[1].meta.location.as_str()));
        assert_eq!(
            dvs.get("1").expect("compact dv key").as_slice(),
            &[true, false, true]
        );
        Ok(())
    }

    #[test]
    fn test_remap_deletion_vectors_to_internal_file_ids_errors_for_unknown_url() {
        let files = vec![scan_file_context(
            "s3://bucket/very/long/path/first.parquet",
        )];
        let mut dvs_by_url = HashMap::new();
        dvs_by_url.insert(
            "s3://bucket/very/long/path/missing.parquet?X-Amz-Signature=secret-token".to_string(),
            vec![true],
        );

        let err = remap_deletion_vectors_to_internal_file_ids(&files, dvs_by_url).unwrap_err();
        let err = err.to_string();
        assert!(
            err.contains("missing internal file id mapping for file with deletion vector"),
            "unexpected error: {err}"
        );
        assert!(
            !err.contains("secret-token"),
            "error should redact URL query secrets: {err}"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "row indexes require whole file ownership")]
    fn test_partitioned_files_to_file_groups_rejects_split_file_across_groups_in_debug() {
        let files = vec![
            PartitionedFile::new("memory:///same.parquet", 0),
            PartitionedFile::new("memory:///other.parquet", 0),
            PartitionedFile::new("memory:///same.parquet", 0),
        ];

        let _ = partitioned_files_to_file_groups_with_limit(files, 1, 1);
    }

    #[test]
    fn test_normalize_dv_keep_mask_for_api_pads_short_mask_with_true() {
        let url = Url::parse("file:///tmp/table/file.parquet").unwrap();
        let actual = normalize_dv_keep_mask_for_api(vec![true, false], Some(4), &url).unwrap();
        assert_eq!(actual, vec![true, false, true, true]);
    }

    #[test]
    fn test_normalize_dv_keep_mask_for_api_keeps_equal_length_mask() {
        let url = Url::parse("file:///tmp/table/file.parquet").unwrap();
        let mask = vec![true, false, true];
        let actual = normalize_dv_keep_mask_for_api(mask.clone(), Some(3), &url).unwrap();
        assert_eq!(actual, mask);
    }

    #[test]
    fn test_normalize_dv_keep_mask_for_api_pads_empty_mask_to_all_true() {
        let url = Url::parse("file:///tmp/table/file.parquet").unwrap();
        let actual = normalize_dv_keep_mask_for_api(Vec::new(), Some(3), &url).unwrap();
        assert_eq!(actual, vec![true, true, true]);
    }

    #[test]
    fn test_normalize_dv_keep_mask_for_api_errors_when_mask_longer_than_num_records() {
        let url =
            Url::parse("s3://user:secret@example.com/table/file.parquet?sig=token#frag").unwrap();
        let expected_url = super::super::redact_url_for_error(&url);
        let err = normalize_dv_keep_mask_for_api(vec![true, false, true], Some(2), &url)
            .expect_err("longer mask should error");
        let message = err.to_string();
        assert!(message.contains("exceeds numRecords"));
        assert!(message.contains(&expected_url));
        assert!(!message.contains("sig=token"));
        assert!(!message.contains("secret"));
    }

    #[test]
    fn test_normalize_dv_keep_mask_for_api_errors_when_num_records_missing() {
        let url =
            Url::parse("s3://user:secret@example.com/table/file.parquet?sig=token#frag").unwrap();
        let expected_url = super::super::redact_url_for_error(&url);
        let err = normalize_dv_keep_mask_for_api(vec![true], None, &url)
            .expect_err("missing numRecords should error");
        let message = err.to_string();
        assert!(message.contains("Missing numRecords"));
        assert!(message.contains(&expected_url));
        assert!(!message.contains("sig=token"));
        assert!(!message.contains("secret"));
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn test_normalize_dv_keep_mask_for_api_errors_when_num_records_overflow_usize() {
        // This branch is only reachable on 32-bit targets where u64 may exceed usize.
        let url = Url::parse("file:///tmp/table/file.parquet").unwrap();
        let overflow_num_records = (usize::MAX as u64) + 1;
        let err = normalize_dv_keep_mask_for_api(vec![true], Some(overflow_num_records), &url)
            .expect_err("numRecords that does not fit usize should error");
        assert!(err.to_string().contains("does not fit usize"));
    }

    #[test]
    fn test_schema_adapter_synthesizes_nullable_columns() {
        let source_schema = Arc::new(Schema::new(Fields::empty()));
        let source = RecordBatch::try_new_with_options(
            source_schema,
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(2)),
        )
        .unwrap();

        let target_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, true)]));
        let mut adapter = SchemaAdapter::new(target_schema.clone());
        let adapted = adapter.adapt(source).unwrap();

        assert_eq!(adapted.schema().as_ref(), target_schema.as_ref());
        assert_eq!(adapted.num_rows(), 2);
        let id = adapted
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(id.null_count(), 2);
    }

    #[test]
    fn test_schema_adapter_missing_non_nullable_column_errors() {
        let source_schema = Arc::new(Schema::new(Fields::empty()));
        let source = RecordBatch::try_new_with_options(
            source_schema,
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(1)),
        )
        .unwrap();

        let target_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let mut adapter = SchemaAdapter::new(target_schema);
        let err = adapter
            .adapt(source)
            .expect_err("missing non-nullable columns should error");
        match err {
            DataFusionError::Execution(msg) => {
                assert!(
                    msg.contains("Non-nullable column 'id'"),
                    "expected non-nullable missing-column error, got: {msg}"
                );
                assert!(
                    msg.contains("missing from the physical schema"),
                    "expected missing physical schema detail, got: {msg}"
                );
            }
            other => {
                panic!("expected execution error for missing non-nullable column, got: {other}")
            }
        }
    }

    #[test]
    fn test_schema_adapter_invalid_scalar_cast_errors() {
        let source_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, true)]));
        let source = RecordBatch::try_new(
            source_schema,
            vec![Arc::new(StringArray::from(vec![Some("not-an-int")]))],
        )
        .unwrap();

        let target_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, true)]));
        let mut adapter = SchemaAdapter::new(target_schema);
        let err = adapter
            .adapt(source)
            .expect_err("invalid value cast should fail under DataFusion default cast semantics");
        match err.find_root() {
            DataFusionError::ArrowError(inner, _) => {
                assert!(
                    matches!(inner.as_ref(), ArrowError::CastError(_)),
                    "expected arrow cast error, got: {inner}"
                );
            }
            other => panic!("expected arrow cast error for invalid scalar cast, got: {other}"),
        }
    }

    #[test]
    fn test_schema_adapter_type_widening() {
        let source_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let source = RecordBatch::try_new(
            source_schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])),
            ],
        )
        .unwrap();

        let target_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let mut adapter = SchemaAdapter::new(target_schema.clone());
        let adapted = adapter.adapt(source).unwrap();

        assert_eq!(adapted.schema().as_ref(), target_schema.as_ref());
        assert_eq!(adapted.num_rows(), 3);
        let id = adapted
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(id.values(), &[1i64, 2, 3]);
    }

    #[test]
    fn test_schema_adapter_overflow_cast_errors() {
        let source_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let source = RecordBatch::try_new(
            source_schema,
            vec![Arc::new(Int64Array::from(vec![i64::from(i32::MAX) + 1]))],
        )
        .unwrap();

        let target_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, true)]));
        let mut adapter = SchemaAdapter::new(target_schema);
        let err = adapter
            .adapt(source)
            .expect_err("overflow cast should fail under DataFusion default cast semantics");
        match err.find_root() {
            DataFusionError::ArrowError(inner, _) => {
                assert!(
                    matches!(inner.as_ref(), ArrowError::CastError(_)),
                    "expected arrow cast error, got: {inner}"
                );
            }
            other => panic!("expected arrow cast error for overflow cast, got: {other}"),
        }
    }

    #[test]
    fn test_schema_adapter_caches_across_calls() {
        let source_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let target_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut adapter = SchemaAdapter::new(target_schema);

        let batch1 = RecordBatch::try_new(
            Arc::clone(&source_schema),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();
        let batch2 = RecordBatch::try_new(
            Arc::clone(&source_schema),
            vec![Arc::new(Int32Array::from(vec![2]))],
        )
        .unwrap();

        let _ = adapter.adapt(batch1).unwrap();
        assert!(adapter.cached_source.is_some());

        // Second call with the same schema should hit the cache (no rebuild).
        let adapted = adapter.adapt(batch2).unwrap();
        assert_eq!(adapted.num_rows(), 1);
        let id = adapted
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(id.values(), &[2i64]);
    }

    #[tokio::test]
    async fn test_parquet_plan() -> TestResult {
        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, true),
        ]));
        let data = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, arrow_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_data.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_data.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            None,
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-------+-----------------------------+",
            "| id | value | __delta_rs_file_id__        |",
            "+----+-------+-----------------------------+",
            "| 1  | a     | memory:///test_data.parquet |",
            "| 2  | b     | memory:///test_data.parquet |",
            "| 3  | c     | memory:///test_data.parquet |",
            "+----+-------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        // respect limits
        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema,
            &parquet_predicate_schema,
            Some(1),
            &file_id_field,
            None,
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-------+-----------------------------+",
            "| id | value | __delta_rs_file_id__        |",
            "+----+-------+-----------------------------+",
            "| 1  | a     | memory:///test_data.parquet |",
            "+----+-------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        // extended schema with missing column
        let arrow_schema_extended = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, true),
            Field::new("value2", DataType::Utf8, true),
        ]));
        let parquet_predicate_schema_extended =
            build_parquet_predicate_schema(&arrow_schema_extended, &file_id_field);
        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema_extended,
            &parquet_predicate_schema_extended,
            Some(1),
            &file_id_field,
            None,
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-------+--------+-----------------------------+",
            "| id | value | value2 | __delta_rs_file_id__        |",
            "+----+-------+--------+-----------------------------+",
            "| 1  | a     |        | memory:///test_data.parquet |",
            "+----+-------+--------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_parquet_plan_nested() -> TestResult {
        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        let nested_fields: Fields = vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Utf8, true),
        ]
        .into();
        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("nested", DataType::Struct(nested_fields.clone()), true),
        ]));
        let data = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StructArray::try_new(
                    nested_fields,
                    vec![
                        Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])),
                        Arc::new(StringArray::from(vec![Some("aa"), Some("bb"), Some("cc")])),
                    ],
                    None,
                )?),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, arrow_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_data.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_data.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            None,
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+---------------+-----------------------------+",
            "| id | nested        | __delta_rs_file_id__        |",
            "+----+---------------+-----------------------------+",
            "| 1  | {a: a, b: aa} | memory:///test_data.parquet |",
            "| 2  | {a: b, b: bb} | memory:///test_data.parquet |",
            "| 3  | {a: c, b: cc} | memory:///test_data.parquet |",
            "+----+---------------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        let nested_fields_extended: Fields = vec![
            Field::new("a", DataType::Utf8, true),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Utf8, true),
        ]
        .into();
        let arrow_schema_extended = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "nested",
                DataType::Struct(nested_fields_extended.clone()),
                true,
            ),
        ]));
        let parquet_predicate_schema_extended =
            build_parquet_predicate_schema(&arrow_schema_extended, &file_id_field);
        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema_extended,
            &parquet_predicate_schema_extended,
            None,
            &file_id_field,
            None,
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+--------------------+-----------------------------+",
            "| id | nested             | __delta_rs_file_id__        |",
            "+----+--------------------+-----------------------------+",
            "| 1  | {a: a, b: aa, c: } | memory:///test_data.parquet |",
            "| 2  | {a: b, b: bb, c: } | memory:///test_data.parquet |",
            "| 3  | {a: c, b: cc, c: } | memory:///test_data.parquet |",
            "+----+--------------------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    /// Reading a file that contains actual null values in a nested field declared
    /// non-nullable in the table schema must fail: the nullability relaxation in
    /// the expression adapter only accommodates Spark-style relaxed on-disk
    /// schemas, while the final `cast_record_batch` in
    /// `finalize_transformed_batch` validates the actual data.
    #[tokio::test]
    async fn test_scan_rejects_actual_nested_nulls() -> TestResult {
        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;

        // Delta log schema: metadata_col.int_id is NOT nullable.
        let meta_type = crate::kernel::StructType::try_new(vec![crate::kernel::StructField::new(
            "int_id",
            crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::String),
            false,
        )])?;
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns(vec![crate::kernel::StructField::new(
                "metadata_col",
                crate::kernel::DataType::Struct(Box::new(meta_type)),
                true,
            )])
            .await?;

        // Parquet file whose data contains an actual null in int_id, registered
        // via a raw Add action to bypass the delta-rs writer.
        let meta_fields = Fields::from(vec![Field::new("int_id", DataType::Utf8, true)]);
        let file_schema = Arc::new(Schema::new(vec![Field::new(
            "metadata_col",
            DataType::Struct(meta_fields.clone()),
            true,
        )]));
        let meta = StructArray::try_new(
            meta_fields,
            vec![Arc::new(StringArray::from(vec![Some("t1"), None])) as ArrayRef],
            None,
        )?;
        let batch = RecordBatch::try_new(file_schema.clone(), vec![Arc::new(meta)])?;

        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, file_schema, None)?;
        writer.write(&batch)?;
        writer.close()?;
        let size = buffer.len() as i64;

        let store = log_store.object_store();
        store
            .put(&Path::from("part-00000.parquet"), buffer.into())
            .await?;

        crate::kernel::transaction::CommitBuilder::default()
            .with_actions(vec![crate::kernel::Action::Add(crate::kernel::Add {
                path: "part-00000.parquet".to_string(),
                size,
                data_change: true,
                ..Default::default()
            })])
            .build(
                Some(table.snapshot()?),
                log_store.clone(),
                crate::protocol::DeltaOperation::Write {
                    mode: crate::protocol::SaveMode::Append,
                    partition_by: None,
                    predicate: None,
                },
            )
            .await?;

        let snapshot = Snapshot::try_new(&log_store, None).await?;
        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::builder()
            .with_snapshot(snapshot)
            .with_log_store(log_store)
            .await?;

        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store);
        session.register_table("delta_table", provider)?;

        let result = session
            .sql("SELECT * FROM delta_table")
            .await?
            .collect()
            .await;
        assert!(
            result.is_err(),
            "expected error when reading actual nulls in a non-nullable nested field, got: {result:?}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_parquet_plan_multiple_stores() -> TestResult {
        let store_1 = Arc::new(InMemory::new());
        let store_url_1 = Url::parse("first:///")?;
        let store_2 = Arc::new(InMemory::new());
        let store_url_2 = Url::parse("second:///")?;

        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url_1, store_1.clone());
        session
            .runtime_env()
            .register_object_store(&store_url_2, store_2.clone());

        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, true),
        ]));

        let data_1 = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec![Some("a")])),
            ],
        )?;
        let data_2 = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![2])),
                Arc::new(StringArray::from(vec![Some("b")])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, arrow_schema.clone(), None)?;
        arrow_writer.write(&data_1)?;
        arrow_writer.close()?;
        let path = Path::from("test_data.parquet");
        store_1.put(&path, buffer.into()).await?;
        let mut file_1: PartitionedFile = store_1.head(&path).await?.into();
        file_1
            .partition_values
            .push(wrap_file_id_value("first:///test_data.parquet"));

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, arrow_schema.clone(), None)?;
        arrow_writer.write(&data_2)?;
        arrow_writer.close()?;
        let path = Path::from("test_data.parquet");
        store_2.put(&path, buffer.into()).await?;
        let mut file_2: PartitionedFile = store_2.head(&path).await?.into();
        file_2
            .partition_values
            .push(wrap_file_id_value("second:///test_data.parquet"));

        let files_by_store = vec![
            (store_url_1.as_object_store_url(), vec![file_1], false),
            (store_url_2.as_object_store_url(), vec![file_2], false),
        ];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            None,
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-------+-----------------------------+",
            "| id | value | __delta_rs_file_id__        |",
            "+----+-------+-----------------------------+",
            "| 1  | a     | first:///test_data.parquet  |",
            "| 2  | b     | second:///test_data.parquet |",
            "+----+-------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_parquet_plan_predicate() -> TestResult {
        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        let arrow_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, true),
        ]));
        let data = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, arrow_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_data.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_data.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let predicate = col("id").eq(lit(2i32));
        let plan = get_read_plan(
            &session.state(),
            files_by_store.clone(),
            &arrow_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            Some(&predicate),
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-------+-----------------------------+",
            "| id | value | __delta_rs_file_id__        |",
            "+----+-------+-----------------------------+",
            "| 2  | b     | memory:///test_data.parquet |",
            "+----+-------+-----------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_predicate_pushdown_skips_pushdown_when_logical_rewrite_fails() -> TestResult {
        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        let parquet_read_schema =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let logical_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("missing", DataType::Int32, false),
        ]));
        let data = RecordBatch::try_new(
            parquet_read_schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer =
            ArrowWriter::try_new(&mut buffer, parquet_read_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_rewrite_failure.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_rewrite_failure.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&logical_schema, &file_id_field);
        let predicate = col("missing").eq(lit(1i32));

        let plan = get_read_plan(
            &session.state(),
            files_by_store,
            &parquet_read_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            Some(&predicate),
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        let expected = vec![
            "+----+----------------------------------------+",
            "| id | __delta_rs_file_id__                   |",
            "+----+----------------------------------------+",
            "| 1  | memory:///test_rewrite_failure.parquet |",
            "| 2  | memory:///test_rewrite_failure.parquet |",
            "| 3  | memory:///test_rewrite_failure.parquet |",
            "+----+----------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_predicate_pushdown_allows_view_literal_against_base_parquet_file() -> TestResult {
        use datafusion::scalar::ScalarValue;

        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        // Write a Parquet file with base types, but read it with a view-typed schema.
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let parquet_read_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let data = RecordBatch::try_new(
            file_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    Some("alice"),
                    Some("bob"),
                    Some("charlie"),
                ])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, file_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_view_literal.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_view_literal.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col("name").eq(lit(ScalarValue::Utf8View(Some("bob".to_string()))));
        let plan = get_read_plan(
            &session.state(),
            files_by_store,
            &parquet_read_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            Some(&predicate),
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;

        let expected = vec![
            "+----+------+-------------------------------------+",
            "| id | name | __delta_rs_file_id__                |",
            "+----+------+-------------------------------------+",
            "| 2  | bob  | memory:///test_view_literal.parquet |",
            "+----+------+-------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_predicate_pushdown_allows_sql_literal_against_view_schema() -> TestResult {
        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        // Write a Parquet file with base types, but read it with a view-typed schema.
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]));
        let parquet_read_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let data = RecordBatch::try_new(
            file_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    Some("alice"),
                    Some("bob"),
                    Some("charlie"),
                ])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, file_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_sql_literal.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_sql_literal.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col("name").eq(lit("bob"));
        let plan = get_read_plan(
            &session.state(),
            files_by_store,
            &parquet_read_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            Some(&predicate),
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;

        let expected = vec![
            "+----+------+------------------------------------+",
            "| id | name | __delta_rs_file_id__               |",
            "+----+------+------------------------------------+",
            "| 2  | bob  | memory:///test_sql_literal.parquet |",
            "+----+------+------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_predicate_pushdown_allows_physical_column_mapping_names() -> TestResult {
        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        let physical_name = "col-3877fd94-0973-4941-ac6b-646849a1ff65";
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(physical_name, DataType::Utf8, true),
        ]));
        let parquet_read_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(physical_name, DataType::Utf8View, true),
        ]));
        let data = RecordBatch::try_new(
            file_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    Some("alice"),
                    Some("bob"),
                    Some("charlie"),
                ])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, file_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_column_mapping_pushdown.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values.push(wrap_file_id_value(
            "memory:///test_column_mapping_pushdown.parquet",
        ));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col(physical_name).eq(lit("bob"));
        let plan = get_read_plan(
            &session.state(),
            files_by_store,
            &parquet_read_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            Some(&predicate),
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
        assert_eq!(batches[0].num_columns(), 3);

        let id_col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(id_col.value(0), 2);

        let name_col = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(name_col.value(0), "bob");

        assert_eq!(batches[0].schema().field(1).name(), physical_name);
        assert_eq!(batches[0].schema().field(2).name(), FILE_ID_COLUMN_DEFAULT);

        Ok(())
    }

    #[tokio::test]
    async fn test_predicate_pushdown_allows_binaryview_literal_against_base_parquet_file()
    -> TestResult {
        use datafusion::scalar::ScalarValue;

        let store = Arc::new(InMemory::new());
        let store_url = Url::parse("memory:///")?;
        let session = Arc::new(create_session().into_inner());
        session
            .runtime_env()
            .register_object_store(&store_url, store.clone());

        let file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("data", DataType::Binary, true),
        ]));
        let parquet_read_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("data", DataType::BinaryView, true),
        ]));
        let data = RecordBatch::try_new(
            file_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(BinaryArray::from_opt_vec(vec![
                    Some(b"aaa".as_slice()),
                    Some(b"bbb".as_slice()),
                    Some(b"ccc".as_slice()),
                ])),
            ],
        )?;

        let mut buffer = Vec::new();
        let mut arrow_writer = ArrowWriter::try_new(&mut buffer, file_schema.clone(), None)?;
        arrow_writer.write(&data)?;
        arrow_writer.close()?;

        let path = Path::from("test_binary_view.parquet");
        store.put(&path, buffer.into()).await?;
        let mut file: PartitionedFile = store.head(&path).await?.into();
        file.partition_values
            .push(wrap_file_id_value("memory:///test_binary_view.parquet"));

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col("data").eq(lit(ScalarValue::BinaryView(Some(b"bbb".to_vec()))));
        let plan = get_read_plan(
            &session.state(),
            files_by_store,
            &parquet_read_schema,
            &parquet_predicate_schema,
            None,
            &file_id_field,
            Some(&predicate),
            None,
        )
        .await?;
        let batches = collect(plan, session.task_ctx()).await?;

        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
        let id_col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(id_col.value(0), 2);

        let data_col = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        assert_eq!(data_col.value(0), b"bbb");

        assert_eq!(batches[0].num_columns(), 3);
        assert_eq!(batches[0].schema().field(2).name(), FILE_ID_COLUMN_DEFAULT);

        Ok(())
    }
}
