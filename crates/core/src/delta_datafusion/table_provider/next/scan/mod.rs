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
use datafusion::{
    catalog::Session,
    common::{
        ColumnStatistics, HashMap, Result, ScalarValue, Statistics, ToDFSchema,
        config::TableParquetOptions, internal_datafusion_err, plan_err, stats::Precision,
    },
    datasource::physical_plan::{
        ParquetFileReaderFactory, ParquetSource, parquet::metadata::DFParquetMetadata,
        wrap_partition_type_in_dict, wrap_partition_value_in_dict,
    },
    error::DataFusionError,
    execution::{
        cache::{cache_manager::FileMetadataCache, default_cache::DefaultCache},
        object_store::ObjectStoreUrl,
    },
    physical_expr::{Partitioning, conjunction, expressions::Column},
    physical_plan::{
        ExecutionPlan, PhysicalExpr,
        empty::EmptyExec,
        metrics::{ExecutionPlanMetricsSet, Gauge, MetricBuilder},
        union::UnionExec,
    },
    prelude::Expr,
};
use datafusion_datasource::{
    PartitionedFile, TableSchema, compute_all_files_statistics, file::FileSource,
    file_groups::FileGroup, file_scan_config::FileScanConfigBuilder, source::DataSourceExec,
};
use datafusion_physical_expr_adapter::{
    BatchAdapter, BatchAdapterFactory, PhysicalExprAdapterFactory,
};
use delta_kernel::engine::arrow_conversion::TryIntoArrow as _;
use delta_kernel::{
    Engine, Expression, engine::arrow_data::ArrowEngineData, expressions::StructData,
    scan::ScanMetadata, table_features::TableFeature,
};
use deltalake_kernel_executor::io::storage::to_partitioned_file;
use deltalake_kernel_executor::query::scan::expr_adapter::{
    DeltaPhysicalExprAdapterFactory, relax_schema_nested_nullability,
};
use futures::{Stream, StreamExt as _, TryStreamExt as _};
use itertools::Itertools as _;
use object_store::ObjectMeta;
use parquet::{
    arrow::RowNumber,
    file::metadata::{PageIndexPolicy, ParquetMetaData},
};
use tracing::debug;
use url::Url;

pub use self::exec::DeltaScanExec;
use self::exec::DvExecutionState;
use self::exec_meta::DeltaScanMetaExec;
pub(crate) use self::plan::{KernelScanPlan, ProjectedScanContract, supports_filters_pushdown};
use self::replay::{ScanFileContext, ScanFileStream};
pub(crate) use self::runtime_filter::RuntimeFileFilter;
use self::runtime_filter::RuntimeScanFilePruner;
use self::tail_reader::TailRetainingReaderFactory;
use super::{FileSelection, ResolvedFileSelection};
use crate::{
    DeltaResult, DeltaTableError,
    datafile::rebase,
    delta_datafusion::{
        DeltaScanConfig,
        engine::{AsObjectStoreUrl as _, to_datafusion_scalar},
        file_id::wrap_file_id_value,
        session::TableObjectStoreRegistry,
        table_provider::next::DeletionVectorSelection,
    },
    kernel::LogicalFileView,
    logstore::LogStore,
};

mod exec;
mod exec_meta;
mod plan;
mod replay;
mod runtime_filter;
mod tail_reader;

type ScanMetadataStream = Pin<Box<dyn Stream<Item = Result<ScanMetadata, DeltaTableError>> + Send>>;
type PublicFileIdMap = HashMap<String, String>;
type PhysicalFileIdentityMap = HashMap<String, PhysicalFileIdentity>;
const PHYSICAL_POSITION_COLUMN: &str = "__delta_rs_physical_position";

#[derive(Clone, Debug, PartialEq, Eq)]
struct PhysicalFileIdentity {
    object_store_url: ObjectStoreUrl,
    object_meta: ObjectMeta,
}

pub(super) struct TableObjectStore {
    table_root: Url,
    physical_store_url: ObjectStoreUrl,
    table_store_url: ObjectStoreUrl,
}

impl TableObjectStore {
    pub(super) fn try_new(
        log_store: &dyn LogStore,
        session: &dyn Session,
    ) -> crate::DeltaResult<Option<Self>> {
        let registry = TableObjectStoreRegistry::try_new(log_store)?;
        if !registry.should_use_table_store(session.runtime_env().as_ref()) {
            return Ok(None);
        }
        let table_root = super::ensure_table_root_url(log_store.root_url());
        Ok(Some(Self {
            table_root,
            physical_store_url: registry.physical_url().clone(),
            table_store_url: registry.table_url().clone(),
        }))
    }

    fn store_url_for_file(
        &self,
        file_url: &Url,
        file_store_url: &ObjectStoreUrl,
    ) -> Option<&ObjectStoreUrl> {
        (file_store_url == &self.physical_store_url
            && file_url.path().starts_with(self.table_root.path()))
        .then_some(&self.table_store_url)
    }

    pub(super) fn table_root_for_store(&self) -> Url {
        let mut table_root = <ObjectStoreUrl as AsRef<Url>>::as_ref(&self.table_store_url).clone();
        table_root.set_path(self.table_root.path());
        table_root
    }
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
    table_object_store: Option<TableObjectStore>,
    scan_plan: KernelScanPlan,
    stream: ScanMetadataStream,
    engine: Arc<dyn Engine>,
    limit: Option<usize>,
    file_selection: Option<&ResolvedFileSelection>,
    runtime_filter: Option<&RuntimeFileFilter>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(selection) = file_selection
        && selection.active_file_ids.is_empty()
    {
        return Ok(Arc::new(EmptyExec::new(
            scan_plan.contract.result_schema.clone(),
        )));
    }

    let replayed = replay_files(
        Arc::clone(&engine),
        &scan_plan,
        config.clone(),
        stream,
        file_selection,
        table_object_store
            .as_ref()
            .map(TableObjectStore::table_root_for_store),
    )
    .await?;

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

    get_data_scan_plan(
        session,
        table_object_store.as_ref(),
        scan_plan,
        replayed,
        limit,
        file_pruner,
        config.enable_spark_legacy_datetime_rebase,
        config.enable_parquet_pushdown,
    )
    .await
}

/// Load deletion-vector keep masks for the selected files.
///
/// Drain [`ScanFileStream`], then load the selected DVs with bounded concurrency.
pub(super) async fn replay_deletion_vectors(
    engine: Arc<dyn Engine>,
    scan_plan: &KernelScanPlan,
    config: &DeltaScanConfig,
    stream: ScanMetadataStream,
    file_selection: Option<&ResolvedFileSelection>,
    dv_table_root: Option<Url>,
) -> Result<Vec<DeletionVectorSelection>> {
    let mut stream = ScanFileStream::new(
        engine,
        &scan_plan.scan,
        config.clone(),
        file_selection.map(|selection| &selection.active_file_ids),
        stream,
        dv_table_root,
    );
    while stream.try_next().await?.is_some() {}

    // A DV load must return a keep mask.
    let dvs: HashMap<_, _> = stream
        .load_deletion_vectors()
        .await?
        .into_iter()
        .map(|(url, dv, num_records, cardinality)| match dv {
            Some(keep_mask) => validate_dv_mask(&keep_mask, num_records, cardinality, &url)
                .and_then(|()| normalize_dv_keep_mask_for_api(keep_mask, num_records, &url))
                .map(|mask| (url.to_string(), mask))
                .map_err(DeltaTableError::from),
            None => Err(DeltaTableError::generic(
                "Invariant violation: DV load returned no selection vector",
            )),
        })
        .collect::<DeltaResult<_>>()?;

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
    scan_plan: &KernelScanPlan,
    stream: ScanMetadataStream,
) -> Result<ResolvedFileSelection> {
    let requested_file_ids =
        resolve_input_file_ids_on_blocking_pool(selection, scan_plan.scan.table_root()).await?;
    if requested_file_ids.is_empty() {
        return Ok(ResolvedFileSelection::new(
            HashSet::new(),
            Vec::new(),
            selection.missing_file_policy,
        ));
    }

    let mut missing_file_ids = requested_file_ids;
    let selected_active_file_ids = collect_selected_active_file_ids(
        scan_plan.scan.table_root(),
        stream,
        &mut missing_file_ids,
    )
    .await?;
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
    dv_table_root: Option<Url>,
) -> Result<ReplayedScanFiles> {
    let mut stream = ScanFileStream::new(
        engine,
        &scan_plan.scan,
        scan_config,
        file_selection.map(|selection| &selection.active_file_ids),
        stream,
        dv_table_root,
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

    let dvs_by_url: HashMap<_, _> = stream
        .load_deletion_vectors()
        .await?
        .into_iter()
        .map(|(url, dv, num_records, cardinality)| match dv {
            Some(mask) => validate_dv_mask(&mask, num_records, cardinality, &url)
                .map(|()| (url.to_string(), mask))
                .map_err(DeltaTableError::from),
            None => Err(DeltaTableError::generic(
                "Invariant violation: DV load returned no selection vector",
            )),
        })
        .collect::<DeltaResult<_>>()?;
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

#[allow(clippy::too_many_arguments)]
async fn get_data_scan_plan(
    session: &dyn Session,
    table_object_store: Option<&TableObjectStore>,
    scan_plan: KernelScanPlan,
    replayed: ReplayedScanFiles,
    limit: Option<usize>,
    file_pruner: Option<Arc<RuntimeScanFilePruner>>,
    enable_datetime_rebase: bool,
    enable_parquet_pushdown: bool,
) -> Result<Arc<dyn ExecutionPlan>> {
    let ReplayedScanFiles {
        files,
        transforms,
        dvs,
        public_file_ids,
        metrics,
        ..
    } = replayed;
    let has_deletion_vectors = !dvs.is_empty();
    let mut partition_stats = HashMap::new();
    let log_counts: Vec<_> = files.iter().map(|file| file.num_records).collect();

    // Convert files into DataFusion `PartitionedFile`s grouped by object store.
    // Create one `DataSourceExec` plan for each store.
    // Add a compact scan file id as a partition value for file correlation.
    // The exec maps that id back to the public file path only when the file column is projected.
    let rebaseable_stat_columns: Vec<bool> = scan_plan
        .scan
        .physical_schema()
        .fields()
        .map(|field| {
            (&field.data_type)
                .try_into_arrow()
                .map(|data_type| rebase::data_type_contains_rebaseable_datetime(&data_type))
                .unwrap_or(true)
        })
        .collect();
    let to_store_file = |(file_index, mut f): (usize, ScanFileContext)| {
        // Untrusted temporal bounds are already unknown; retain their counts and other leaves.
        if has_deletion_vectors
            && enable_datetime_rebase
            && scan_plan
                .scan
                .stats_materialization()
                .temporal_min_max_trusted()
        {
            // A deletion vector scan converts after decoding (see
            // `DeltaScanExec::with_datetime_rebase`), so it must not receive Delta-log
            // constants for these columns.
            for (column, rebaseable) in f
                .stats
                .column_statistics
                .iter_mut()
                .zip(&rebaseable_stat_columns)
            {
                if *rebaseable {
                    *column = ColumnStatistics::new_unknown();
                }
            }
        }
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
        let physical_store_url = f.meta.location.as_object_store_url();
        let store_url = table_object_store
            .and_then(|store| store.store_url_for_file(&f.meta.location, &physical_store_url))
            .cloned()
            .unwrap_or(physical_store_url);
        Ok::<_, DataFusionError>((store_url, partitioned_file))
    };

    let partitioned_files = files
        .into_iter()
        .enumerate()
        .map(to_store_file)
        .try_collect::<_, Vec<_>, _>()?;

    let mut dv_metadata_caches: HashMap<ObjectStoreUrl, Arc<FileMetadataCache>> = HashMap::new();
    let mut uses_dv_cache = vec![false; partitioned_files.len()];

    let dv_state = if has_deletion_vectors {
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
                uses_dv_cache[index] = true;
                dv_metadata_caches
                    .entry(store_url.clone())
                    .or_insert_with(|| Arc::new(DefaultCache::new(usize::MAX)));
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
                let cache = Arc::clone(
                    dv_metadata_caches
                        .get(&store_url)
                        .expect("selected store must have a scan-local metadata cache"),
                );
                async move {
                    let store = session.runtime_env().object_store(&store_url)?;
                    let metadata = DFParquetMetadata::new(store.as_ref(), &object_meta)
                        .with_file_metadata_cache(Some(cache))
                        .with_page_index_policy(Some(PageIndexPolicy::Skip))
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
            .buffer_unordered(8)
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
        .zip(uses_dv_cache)
        .map(|((store, file), uses_dv_cache)| ((store, uses_dv_cache), file))
        .into_group_map()
        .into_iter()
        .map(|((store, uses_dv_cache), files)| {
            let cache = uses_dv_cache.then(|| {
                dv_metadata_caches
                    .get(&store)
                    .expect("DV store must have a scan-local metadata cache")
                    .clone()
            });
            (store, files, has_deletion_vectors, cache)
        });

    // TODO(roeap); not sure exactly how row tracking is implemented in kernel right now
    // so leaving predicate as None for now until we are sure this is safe to do.
    let table_config = scan_plan.table_configuration();
    let predicate = if table_config.is_feature_enabled(&TableFeature::RowTracking) {
        None
    } else {
        scan_plan.parquet_predicate.as_ref()
    };
    let rebase_datetime_columns = enable_datetime_rebase
        && scan_plan
            .parquet_read_schema
            .fields()
            .iter()
            .any(|field| rebase::data_type_contains_rebaseable_datetime(field.data_type()));
    let file_id_field = scan_plan.contract.file_id_field.clone();
    let pq_plan = get_read_plan(
        session,
        files_by_store,
        ReadPlanConfig {
            parquet_read_schema: &scan_plan.parquet_read_schema,
            parquet_predicate_schema: &scan_plan.parquet_predicate_schema,
            limit,
            file_id_field: &file_id_field,
            predicate,
            file_predicate: file_pruner.as_ref().map(|pruner| pruner.predicate()),
            enable_datetime_rebase: rebase_datetime_columns,
            enable_parquet_pushdown,
        },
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
    .with_file_pruner(file_pruner)
    .with_datetime_rebase(rebase_datetime_columns, has_deletion_vectors);

    Ok(Arc::new(exec))
}

fn update_partition_stats(
    data: &StructData,
    stats: &Statistics,
    part_stats: &mut HashMap<String, ColumnStatistics>,
) -> Result<()> {
    for (field, stat) in data.fields().iter().zip(data.values().iter()) {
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

type FilesByStore = (
    ObjectStoreUrl,
    Vec<PartitionedFile>,
    bool,
    Option<Arc<FileMetadataCache>>,
);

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

struct ReadPlanConfig<'a> {
    /// Physical file columns read from Parquet, excluding partitions and the synthetic file ID.
    /// This may contain Arrow view types selected by [`DeltaScanConfig`].
    parquet_read_schema: &'a SchemaRef,
    /// Schema used to bind Parquet predicates, including a synthetic file ID when exposed.
    parquet_predicate_schema: &'a SchemaRef,
    limit: Option<usize>,
    file_id_field: &'a FieldRef,
    predicate: Option<&'a Expr>,
    /// Whole-file runtime predicate from [`RuntimeScanFilePruner`]. Unlike `predicate`, this is
    /// safe with deletion vectors because it keeps or removes every row in a file together.
    file_predicate: Option<Arc<dyn PhysicalExpr>>,
    enable_datetime_rebase: bool,
    /// Whether the scan config permits Parquet row-filter pushdown. The session setting
    /// `datafusion.execution.parquet.pushdown_filters` must also be on for it to take effect.
    enable_parquet_pushdown: bool,
}

fn build_parquet_source(
    table_schema: TableSchema,
    pq_options: TableParquetOptions,
    reader_factory: Arc<dyn ParquetFileReaderFactory>,
    metadata_size_hint: Option<usize>,
) -> ParquetSource {
    let source = ParquetSource::new(table_schema)
        .with_table_parquet_options(pq_options)
        .with_parquet_file_reader_factory(reader_factory);
    match metadata_size_hint {
        Some(hint) => source.with_metadata_size_hint(hint),
        None => source,
    }
}

async fn get_read_plan(
    state: &dyn Session,
    files_by_store: impl IntoIterator<Item = FilesByStore>,
    config: ReadPlanConfig<'_>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let ReadPlanConfig {
        parquet_read_schema,
        parquet_predicate_schema,
        limit,
        file_id_field,
        predicate,
        file_predicate,
        enable_datetime_rebase,
        enable_parquet_pushdown,
    } = config;
    let mut plans = Vec::new();

    // Relax nested-field nullability on the schema handed to the parquet source:
    // Delta's `nullable = false` is a write-time invariant, and Spark-written files
    // may mark nested fields optional. The logical schema is restored above the
    // parquet scan by DeltaScanExec's transforms.
    let parquet_read_schema = Arc::new(relax_schema_nested_nullability(parquet_read_schema));
    let parquet_read_schema = &parquet_read_schema;

    let pq_options = crate::datafile::ReaderProperties::default().to_table_parquet_options(state);
    let metadata_size_hint = pq_options.global.metadata_size_hint;
    let pushdown_filters = pq_options.global.pushdown_filters && enable_parquet_pushdown;

    let mut full_read_schema = SchemaBuilder::from(parquet_read_schema.as_ref().clone());
    full_read_schema.push(file_id_field.as_ref().clone().with_nullable(true));
    let full_read_schema = Arc::new(full_read_schema.finish());
    let parquet_predicate_df_schema = parquet_predicate_schema.clone().to_dfschema()?;
    let rebase_datetime_columns = enable_datetime_rebase
        && parquet_read_schema
            .fields()
            .iter()
            .any(|field| rebase::data_type_contains_rebaseable_datetime(field.data_type()));
    let adapter_factory: Arc<dyn PhysicalExprAdapterFactory> = if rebase_datetime_columns {
        Arc::new(rebase::RebaseAwarePhysicalExprAdapterFactory::new(
            Arc::new(DeltaPhysicalExprAdapterFactory),
        ))
    } else {
        Arc::new(DeltaPhysicalExprAdapterFactory)
    };
    let session_timezone = state
        .config_options()
        .execution
        .time_zone
        .as_ref()
        .map(|timezone| timezone.to_string());
    for (store_url, files, has_deletion_vectors, scan_cache) in files_by_store.into_iter() {
        if files.is_empty() {
            continue;
        }
        let store = state.runtime_env().object_store(&store_url)?;
        let metadata_cache = scan_cache
            .unwrap_or_else(|| state.runtime_env().cache_manager.get_file_metadata_cache());

        // Rebase classification is attached to the reader's normal metadata load. Files skipped
        // by the runtime filter never create a reader and therefore never read a footer for it.
        //
        // The footer-tail cache is part of this innermost reader, which the rebase-aware
        // factory below wraps. Bytes served from the cache are therefore still requested through
        // `RebaseAwareAsyncFileReader`, so its coverage check sees every data read.
        let cached_reader = Arc::new(TailRetainingReaderFactory::new(
            Arc::clone(&store),
            Arc::clone(&metadata_cache),
        ));
        let reader_factory: Arc<dyn ParquetFileReaderFactory> = if rebase_datetime_columns {
            let inner: Arc<dyn ParquetFileReaderFactory> = cached_reader.clone();
            Arc::new(rebase::RebaseAwareParquetFileReaderFactory::new(
                inner,
                Arc::clone(parquet_read_schema),
                session_timezone.clone(),
                rebase::RebaseFileKey::PartitionValue(0),
                if has_deletion_vectors {
                    rebase::RebaseClaim::Decoded
                } else {
                    rebase::RebaseClaim::Adapter
                },
            ))
        } else {
            cached_reader.clone()
        };

        // NOTE: In the "next" provider, DataFusion's Parquet scan partition fields are file-id
        // only. Delta partition columns/values are injected via kernel transforms and handled
        // above Parquet, so they are not part of the Parquet partition schema here.
        let builder = TableSchema::builder(parquet_read_schema.clone())
            .with_table_partition_cols(vec![file_id_field.clone()]);
        let table_schema = if has_deletion_vectors {
            builder
                .with_virtual_columns(vec![Arc::new(
                    Field::new(PHYSICAL_POSITION_COLUMN, DataType::Int64, true)
                        .with_extension_type(RowNumber),
                )])
                .build()
        } else {
            builder.build()
        };
        let full_table_schema = table_schema.table_schema().clone();
        let mut file_source = build_parquet_source(
            table_schema,
            pq_options.clone(),
            Arc::clone(&reader_factory),
            metadata_size_hint,
        );

        // The predicate is safe with deletion vectors because RowNumber carries absolute
        // physical positions through row-group and page pruning. For LEGACY DV scans, the
        // rebase-aware reader removes only unsafe temporal footer metadata per marked file.
        if let Some(pred) = predicate {
            match state.create_physical_expr(pred.clone(), &parquet_predicate_df_schema) {
                Ok(physical) => match adapter_factory
                    .create(parquet_predicate_schema.clone(), full_read_schema.clone())
                {
                    Ok(adapter) => match adapter.rewrite(physical) {
                        Ok(rewritten) => {
                            // DV values are rebased after decoding. A pushed Parquet row filter
                            // would see a marked file's raw temporal values before that conversion,
                            // so leave row filtering to the exact parent FilterExec. Footer pruning
                            // remains enabled and is made safe per file by the reader.
                            let pushdown_filters = pushdown_filters
                                && !(has_deletion_vectors && rebase_datetime_columns);
                            file_source = file_source
                                .with_predicate(rewritten)
                                .with_pushdown_filters(pushdown_filters);
                        }
                        Err(err) => {
                            debug!(
                                predicate = ?pred,
                                schema = ?parquet_predicate_schema,
                                error = %err,
                                "Skipping parquet predicate pushdown because predicate adaptation to the read schema failed"
                            );
                        }
                    },
                    Err(err) => {
                        debug!(
                            predicate = ?pred,
                            schema = ?parquet_predicate_schema,
                            error = %err,
                            "Skipping parquet predicate pushdown because predicate adapter creation failed"
                        );
                    }
                },
                Err(err) => {
                    debug!(
                        predicate = ?pred,
                        schema = ?parquet_predicate_schema,
                        error = %err,
                        "Skipping parquet predicate pushdown because predicate binding failed"
                    );
                }
            }
        }

        if let Some(file_predicate) = &file_predicate {
            let predicate = match file_source.filter() {
                Some(predicate) => conjunction([predicate, Arc::clone(file_predicate)]),
                None => Arc::clone(file_predicate),
            };
            file_source = file_source.with_predicate(predicate);
        }

        let file_groups =
            partitioned_files_to_file_groups(files, state.config().target_partitions());
        let full_table_width = full_table_schema.fields().len();
        let (file_groups, mut statistics) =
            compute_all_files_statistics(file_groups, full_table_schema, true, false)?;

        // Per-file column stats are omitted when there's no predicate (#4522); the merged
        // stat then has an empty column vector. Rebuild it as all-unknown full width so the
        // file source and `map_statistics` see the expected column count.
        if statistics.column_statistics.is_empty() && full_table_width > 0 {
            statistics.column_statistics = vec![ColumnStatistics::new_unknown(); full_table_width];
        }

        let file_group_count = file_groups.len();
        let builder = FileScanConfigBuilder::new(store_url.clone(), Arc::new(file_source))
            .with_file_groups(file_groups)
            .with_statistics(statistics)
            .with_limit(if has_deletion_vectors { None } else { limit })
            .with_expr_adapter(Some(if has_deletion_vectors {
                // Scans with virtual columns lose the file key, see
                // `DeltaScanExec::with_datetime_rebase`.
                Arc::new(DeltaPhysicalExprAdapterFactory) as Arc<dyn PhysicalExprAdapterFactory>
            } else {
                adapter_factory.clone()
            }));
        let builder = if has_deletion_vectors {
            builder
                .with_output_partitioning(Some(Partitioning::UnknownPartitioning(file_group_count)))
        } else {
            builder
        };
        let config = builder.build();

        let scan = DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>;
        plans.push(if rebase_datetime_columns {
            // Directly on the scan: it binds the readers the scan creates to the run, and checks
            // at the end of the run that every LEGACY file was converted.
            Arc::new(rebase::RebaseCoverageExec::new(scan)) as Arc<dyn ExecutionPlan>
        } else {
            scan
        });
    }

    let plan = match plans.len() {
        0 => Arc::new(EmptyExec::new(full_read_schema.clone())) as Arc<dyn ExecutionPlan>,
        1 => plans.remove(0),
        _ => UnionExec::try_new(plans)?,
    };
    Ok(plan)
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
    mod temporal_trust;
    use arrow::array::AsArray;
    use arrow_array::{Array, ArrayRef};
    use arrow_array::{
        BinaryArray, BinaryViewArray, Date32Array, Int32Array, Int64Array, RecordBatch,
        RecordBatchOptions, StringArray, StringViewArray, StructArray, TimestampMicrosecondArray,
        TimestampMillisecondArray,
    };
    use arrow_schema::{ArrowError, DataType, Field, Fields, Schema, TimeUnit};
    use datafusion::{
        common::tree_node::TreeNode,
        datasource::TableProvider,
        error::DataFusionError,
        physical_plan::collect,
        prelude::{SessionContext, col, lit},
    };
    use delta_kernel::{FileMeta, table_features::ColumnMappingMode};
    use object_store::{ObjectStore, ObjectStoreExt as _, memory::InMemory, path::Path};
    use parquet::arrow::ArrowWriter;
    use parquet::data_type::{Int32Type, Int64Type, Int96, Int96Type};
    use parquet::file::{
        metadata::KeyValue,
        properties::{EnabledStatistics, WriterProperties},
        writer::SerializedFileWriter,
    };
    use parquet::schema::parser::parse_message_type;
    use url::Url;

    use crate::{
        assert_batches_sorted_eq,
        delta_datafusion::{
            DeltaScanConfig, MissingSelectedFilePolicy,
            engine::DataFusionEngine,
            session::{DeltaSessionExt as _, create_session},
            table_provider::next::{FILE_ID_COLUMN_DEFAULT, FileSelection},
        },
        kernel::Snapshot,
        logstore::{LogStoreRef, StorageConfig, logstore_with},
        test_utils::{TestResult, TestTables, open_fs_path},
    };

    use super::{plan::build_parquet_predicate_schema, *};

    macro_rules! test_read_plan {
        ($state:expr, $files:expr, $read:expr, $predicate_schema:expr, $limit:expr,
         $file_id:expr, $predicate:expr, $file_predicate:expr $(,)?) => {
            get_read_plan(
                $state,
                $files,
                ReadPlanConfig {
                    parquet_read_schema: $read,
                    parquet_predicate_schema: $predicate_schema,
                    limit: $limit,
                    file_id_field: $file_id,
                    predicate: $predicate,
                    file_predicate: $file_predicate,
                    enable_datetime_rebase: true,
                    enable_parquet_pushdown: true,
                },
            )
        };
    }

    fn create_parquet_pushdown_session() -> Arc<SessionContext> {
        let session = Arc::new(create_session().into_inner());
        session
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .parquet
            .pushdown_filters = true;
        session
    }

    struct SparkLegacyRebaseFixture {
        provider: Arc<dyn TableProvider>,
        store_url: Url,
        store: Arc<dyn ObjectStore>,
        snapshot: Snapshot,
        log_store: Arc<dyn crate::logstore::LogStore>,
    }

    impl SparkLegacyRebaseFixture {
        fn session(
            &self,
            overrides: &std::collections::HashMap<String, String>,
        ) -> TestResult<Arc<SessionContext>> {
            let session = Arc::new(
                crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                    overrides,
                )?
                .into_inner(),
            );
            session
                .runtime_env()
                .register_object_store(&self.store_url, Arc::clone(&self.store));
            session.register_table("legacy_rebase", Arc::clone(&self.provider))?;
            Ok(session)
        }
    }

    async fn upload_commit_provider_fixture(
        table: &crate::DeltaTable,
        log_store: Arc<dyn crate::logstore::LogStore>,
        files: impl IntoIterator<Item = (Vec<u8>, crate::kernel::Add)>,
    ) -> TestResult<SparkLegacyRebaseFixture> {
        let store_url = log_store.root_url().clone();
        let store = log_store.object_store();
        let mut actions = Vec::new();
        for (buffer, mut add) in files {
            add.size = buffer.len() as i64;
            store
                .put(&Path::from(add.path.clone()), buffer.into())
                .await?;
            actions.push(crate::kernel::Action::Add(add));
        }
        crate::kernel::transaction::CommitBuilder::default()
            .with_actions(actions)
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
            .with_snapshot(snapshot.clone())
            .with_log_store(log_store.clone())
            .await?;
        Ok(SparkLegacyRebaseFixture {
            provider,
            store_url,
            store,
            snapshot,
            log_store,
        })
    }

    use crate::test_utils::write_arrow_test_parquet;

    async fn create_provider_fixture_table(
        columns: Vec<crate::kernel::StructField>,
        partition_columns: &[&str],
    ) -> TestResult<(crate::DeltaTable, Arc<dyn crate::logstore::LogStore>)> {
        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;
        let mut builder = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns(columns);
        if !partition_columns.is_empty() {
            builder = builder.with_partition_columns(partition_columns.iter().copied());
        }
        Ok((builder.await?, log_store))
    }

    async fn discriminating_topk_fixture(
        reverse_file_order: bool,
    ) -> TestResult<SparkLegacyRebaseFixture> {
        let (table, log_store) = create_provider_fixture_table(
            vec![
                crate::kernel::StructField::new(
                    "kind",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::String),
                    false,
                ),
                crate::kernel::StructField::new(
                    "d",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                    false,
                ),
            ],
            &["kind"],
        )
        .await?;
        let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, false)]));
        let mut files = Vec::new();
        for (kind, path, raw_day, legacy) in [
            ("corrected-a", "a-corrected.parquet", -719_163, false),
            ("legacy", "m-legacy.parquet", -719_164, true),
            ("corrected-z", "z-corrected.parquet", -719_163, false),
        ] {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Date32Array::from(vec![raw_day]))],
            )?;
            let mut metadata = vec![KeyValue::new(
                "org.apache.spark.version".into(),
                Some("4.2.0".into()),
            )];
            if legacy {
                metadata.extend([
                    KeyValue::new(
                        "org.apache.spark.legacyDateTime".into(),
                        Some(String::new()),
                    ),
                    KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
                ]);
            }
            files.push((
                write_arrow_test_parquet(&batch, metadata)?,
                crate::kernel::Add {
                    path: path.into(),
                    data_change: true,
                    partition_values: std::collections::HashMap::from([(
                        "kind".to_string(),
                        Some(kind.to_string()),
                    )]),
                    ..Default::default()
                },
            ));
        }
        if reverse_file_order {
            files.reverse();
        }
        upload_commit_provider_fixture(&table, log_store, files).await
    }

    async fn spark_legacy_rebase_fixture() -> TestResult<SparkLegacyRebaseFixture> {
        const MICROS_PER_DAY: i64 = 86_400_000_000;
        let (table, log_store) = create_provider_fixture_table(
            vec![
                crate::kernel::StructField::new(
                    "kind",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::String),
                    false,
                ),
                crate::kernel::StructField::new(
                    "d",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                    true,
                ),
                crate::kernel::StructField::new(
                    "ts",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Timestamp),
                    true,
                ),
                crate::kernel::StructField::new(
                    "ts_millis",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Timestamp),
                    true,
                ),
                crate::kernel::StructField::new(
                    "ntz",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::TimestampNtz),
                    true,
                ),
            ],
            &["kind"],
        )
        .await?;

        let raw_days = vec![
            Some(-719_164),
            Some(-354_221),
            Some(-171_655),
            Some(-141_428),
            Some(-141_427),
            Some(0),
            Some(20_790),
            None,
        ];
        let corrected_days = vec![
            Some(-719_162),
            Some(-354_226),
            Some(-171_664),
            Some(-141_438),
            Some(-141_427),
            Some(0),
            Some(20_790),
            None,
        ];
        let raw_micros = vec![
            Some(-719_164 * MICROS_PER_DAY),
            Some(-30_604_690_676_876_544),
            Some(-171_655 * MICROS_PER_DAY),
            Some(-12_219_292_800_000_001),
            Some(-12_219_292_800_000_000),
            Some(0),
            Some(20_790 * MICROS_PER_DAY),
            None,
        ];
        let corrected_micros = vec![
            Some(-719_162 * MICROS_PER_DAY),
            Some(-30_605_122_676_876_544),
            Some(-171_664 * MICROS_PER_DAY),
            Some(-12_220_156_800_000_001),
            Some(-12_219_292_800_000_000),
            Some(0),
            Some(20_790 * MICROS_PER_DAY),
            None,
        ];

        let mut files = Vec::new();
        for (kind, legacy) in [("corrected", false), ("legacy", true)] {
            let days = if legacy {
                raw_days.clone()
            } else {
                corrected_days.clone()
            };
            let micros = if legacy {
                raw_micros.clone()
            } else {
                corrected_micros.clone()
            };
            let millis = micros
                .iter()
                .map(|value| value.map(|value| value.div_euclid(1_000)))
                .collect::<Vec<_>>();
            let schema = Arc::new(Schema::new(vec![
                Field::new("d", DataType::Date32, true),
                Field::new(
                    "ts",
                    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                    true,
                ),
                Field::new(
                    "ts_millis",
                    DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
                    true,
                ),
                Field::new(
                    "ntz",
                    DataType::Timestamp(TimeUnit::Microsecond, None),
                    true,
                ),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Date32Array::from(days)),
                    Arc::new(TimestampMicrosecondArray::from(micros).with_timezone("UTC")),
                    Arc::new(TimestampMillisecondArray::from(millis).with_timezone("UTC")),
                    // Spark's TimestampNTZ reader deliberately does not rebase these values.
                    Arc::new(TimestampMicrosecondArray::from(raw_micros.clone())),
                ],
            )?;
            let mut metadata = vec![KeyValue::new(
                "org.apache.spark.version".into(),
                Some("4.2.0".into()),
            )];
            if legacy {
                metadata.extend([
                    KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
                    KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
                ]);
            }
            let properties = WriterProperties::builder()
                .set_key_value_metadata(Some(metadata))
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_data_page_row_count_limit(1)
                // One value per row group ensures the raw hybrid value cannot accidentally
                // bracket the corrected predicate literal and evade statistics pruning.
                .set_max_row_group_row_count(Some(1))
                .set_bloom_filter_enabled(true)
                .build();
            let mut buffer = Vec::new();
            let mut writer = ArrowWriter::try_new(&mut buffer, schema, Some(properties))?;
            writer.write(&batch)?;
            writer.close()?;
            let path = format!("{kind}.parquet");
            files.push((buffer, crate::kernel::Add {
                path,
                data_change: true,
                partition_values: std::collections::HashMap::from([(
                    "kind".to_string(),
                    Some(kind.to_string()),
                )]),
                // Spark writes logical (already-corrected) formatted values into Delta log stats.
                stats: Some(format!(
                    r#"{{"numRecords":8,"minValues":{{"kind":"{kind}","d":"0001-01-01"}},"maxValues":{{"kind":"{kind}","d":"2026-12-03"}},"nullCount":{{"kind":0,"d":1,"ts":1,"ts_millis":1,"ntz":1}}}}"#
                )),
                ..Default::default()
            }));
        }
        upload_commit_provider_fixture(&table, log_store, files).await
    }

    const REBASE_TEST_RAW_DAYS: [i32; 3] = [-719_164, -171_655, -141_428];
    const REBASE_TEST_CORRECTED_DAYS: [i32; 3] = [-719_162, -171_664, -141_438];
    const REBASE_TEST_MICROS_PER_DAY: i64 = 86_400_000_000;

    #[derive(Clone, Copy)]
    struct PhysicalTemporalFile<'a> {
        version: &'a str,
        timezone: &'a str,
        legacy_datetime: bool,
        legacy_int96: bool,
        created_by: Option<&'a str>,
        date_days: [i32; 3],
        int96_micros: [i64; 3],
        adjusted_micros: Option<[i64; 3]>,
        ntz_micros: [i64; 3],
    }

    fn micros(days: [i32; 3]) -> [i64; 3] {
        days.map(|day| i64::from(day) * REBASE_TEST_MICROS_PER_DAY)
    }

    fn int96_from_micros(micros: i64) -> Int96 {
        let day = micros.div_euclid(REBASE_TEST_MICROS_PER_DAY);
        let nanos = micros.rem_euclid(REBASE_TEST_MICROS_PER_DAY) * 1_000;
        let mut value = Int96::new();
        value.set_data(nanos as u32, (nanos >> 32) as u32, (day + 2_440_588) as u32);
        value
    }

    fn write_physical_temporal_file(config: PhysicalTemporalFile<'_>) -> TestResult<Vec<u8>> {
        let adjusted = if config.adjusted_micros.is_some() {
            "REQUIRED INT64 adjusted_ts (TIMESTAMP(MICROS,true));"
        } else {
            ""
        };
        let schema = Arc::new(parse_message_type(&format!(
            "message spark_temporal {{
                REQUIRED INT32 d (DATE);
                REQUIRED INT96 int96_ts;
                {adjusted}
                REQUIRED INT64 ntz (TIMESTAMP(MICROS,false));
            }}"
        ))?);
        let mut metadata = vec![
            KeyValue::new(
                "org.apache.spark.version".into(),
                Some(config.version.into()),
            ),
            KeyValue::new(
                "org.apache.spark.timeZone".into(),
                Some(config.timezone.into()),
            ),
        ];
        if config.legacy_datetime {
            metadata.push(KeyValue::new(
                "org.apache.spark.legacyDateTime".into(),
                Some("".into()),
            ));
        }
        if config.legacy_int96 {
            metadata.push(KeyValue::new(
                "org.apache.spark.legacyINT96".into(),
                Some("".into()),
            ));
        }
        let mut properties = WriterProperties::builder()
            .set_key_value_metadata(Some(metadata))
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_bloom_filter_enabled(true);
        if let Some(created_by) = config.created_by {
            properties = properties.set_created_by(created_by.into());
        }
        let mut buffer = Vec::new();
        let mut writer =
            SerializedFileWriter::new(&mut buffer, schema, Arc::new(properties.build()))?;
        let mut row_group = writer.next_row_group()?;

        let mut column = row_group.next_column()?.expect("DATE column");
        column
            .typed::<Int32Type>()
            .write_batch(&config.date_days, None, None)?;
        column.close()?;

        let mut column = row_group.next_column()?.expect("INT96 column");
        let int96 = config.int96_micros.map(int96_from_micros);
        column
            .typed::<Int96Type>()
            .write_batch(&int96, None, None)?;
        column.close()?;

        if let Some(adjusted) = config.adjusted_micros {
            let mut column = row_group.next_column()?.expect("adjusted timestamp column");
            column
                .typed::<Int64Type>()
                .write_batch(&adjusted, None, None)?;
            column.close()?;
        }

        let mut column = row_group.next_column()?.expect("NTZ column");
        column
            .typed::<Int64Type>()
            .write_batch(&config.ntz_micros, None, None)?;
        column.close()?;
        assert!(row_group.next_column()?.is_none());
        row_group.close()?;
        writer.close()?;
        Ok(buffer)
    }

    async fn physical_temporal_fixture(
        config: PhysicalTemporalFile<'_>,
    ) -> TestResult<SparkLegacyRebaseFixture> {
        let mut columns = vec![
            crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                false,
            ),
            crate::kernel::StructField::new(
                "int96_ts",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Timestamp),
                false,
            ),
        ];
        if config.adjusted_micros.is_some() {
            columns.push(crate::kernel::StructField::new(
                "adjusted_ts",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Timestamp),
                false,
            ));
        }
        columns.push(crate::kernel::StructField::new(
            "ntz",
            crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::TimestampNtz),
            false,
        ));
        let (table, log_store) = create_provider_fixture_table(columns, &[]).await?;
        let buffer = write_physical_temporal_file(config)?;
        upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                buffer,
                crate::kernel::Add {
                    path: "physical.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await
    }

    async fn physical_temporal_batch(config: PhysicalTemporalFile<'_>) -> TestResult<RecordBatch> {
        let fixture = physical_temporal_fixture(config).await?;
        let session = fixture.session(&Default::default())?;
        let batches = session
            .sql("SELECT * FROM legacy_rebase ORDER BY d")
            .await?
            .collect()
            .await?;
        Ok(arrow::compute::concat_batches(
            &batches[0].schema(),
            &batches,
        )?)
    }

    fn date_values(batch: &RecordBatch) -> Vec<Option<i32>> {
        batch
            .column_by_name("d")
            .unwrap()
            .as_primitive::<arrow::datatypes::Date32Type>()
            .iter()
            .collect()
    }

    fn timestamp_values(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
        batch
            .column_by_name(name)
            .unwrap()
            .as_primitive::<arrow::datatypes::TimestampMicrosecondType>()
            .iter()
            .collect()
    }

    async fn nested_temporal_batch(
        array: ArrayRef,
        kernel_type: crate::kernel::DataType,
    ) -> TestResult<RecordBatch> {
        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns([crate::kernel::StructField::new(
                "nested",
                kernel_type,
                false,
            )])
            .await?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "nested",
            array.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array])?;
        let buffer = write_arrow_test_parquet(
            &batch,
            vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
                KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
            ],
        )?;
        let fixture = upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                buffer,
                crate::kernel::Add {
                    path: "nested.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await?;
        let session = fixture.session(&Default::default())?;
        let batches = session
            .sql("SELECT nested FROM legacy_rebase")
            .await?
            .collect()
            .await?;
        Ok(arrow::compute::concat_batches(
            &batches[0].schema(),
            &batches,
        )?)
    }

    fn nested_date_value(array: &ArrayRef) -> i32 {
        match array.data_type() {
            DataType::Date32 => array
                .as_primitive::<arrow::datatypes::Date32Type>()
                .value(0),
            DataType::Struct(_) => nested_date_value(
                array
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .unwrap()
                    .column(0),
            ),
            DataType::List(_) => nested_date_value(
                array
                    .as_any()
                    .downcast_ref::<arrow_array::ListArray>()
                    .unwrap()
                    .values(),
            ),
            DataType::LargeList(_) => nested_date_value(
                array
                    .as_any()
                    .downcast_ref::<arrow_array::LargeListArray>()
                    .unwrap()
                    .values(),
            ),
            DataType::FixedSizeList(_, _) => nested_date_value(
                array
                    .as_any()
                    .downcast_ref::<arrow_array::FixedSizeListArray>()
                    .unwrap()
                    .values(),
            ),
            DataType::Map(_, _) => nested_date_value(
                array
                    .as_any()
                    .downcast_ref::<arrow_array::MapArray>()
                    .unwrap()
                    .entries()
                    .column(1),
            ),
            other => panic!("unexpected nested type {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_physical_type_routes_datetime_marker_away_from_int96_and_ntz() -> TestResult {
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let config = PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_RAW_DAYS,
            int96_micros: corrected_micros,
            adjusted_micros: None,
            ntz_micros: corrected_micros,
        };
        let batch = physical_temporal_batch(config).await?;
        assert_eq!(date_values(&batch), REBASE_TEST_CORRECTED_DAYS.map(Some));
        assert_eq!(
            timestamp_values(&batch, "int96_ts"),
            corrected_micros.map(Some)
        );
        assert_eq!(timestamp_values(&batch, "ntz"), corrected_micros.map(Some));

        let fixture = physical_temporal_fixture(config).await?;
        let session = fixture.session(&Default::default())?;
        let filtered = session
            .sql("SELECT d FROM legacy_rebase WHERE d = DATE '0001-01-01'")
            .await?
            .collect()
            .await?;
        assert_eq!(
            filtered.iter().map(RecordBatch::num_rows).sum::<usize>(),
            1,
            "raw LEGACY DATE pruning dropped the rebased match"
        );

        // Spark never consults `created_by` for calendar policy. The real Databricks writer string
        // must therefore produce byte-for-byte identical logical results.
        let photon = physical_temporal_batch(PhysicalTemporalFile {
            created_by: Some("parquet-mr compatible Photon version 0.2 (build 19.15)"),
            ..config
        })
        .await?;
        assert_eq!(photon, batch);
        Ok(())
    }

    #[tokio::test]
    async fn test_legacy_int96_marker_rebases_only_int96() -> TestResult {
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let batch = physical_temporal_batch(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: false,
            legacy_int96: true,
            created_by: None,
            date_days: REBASE_TEST_CORRECTED_DAYS,
            int96_micros: micros(REBASE_TEST_RAW_DAYS),
            adjusted_micros: Some(corrected_micros),
            ntz_micros: corrected_micros,
        })
        .await?;
        assert_eq!(date_values(&batch), REBASE_TEST_CORRECTED_DAYS.map(Some));
        assert_eq!(
            timestamp_values(&batch, "int96_ts"),
            corrected_micros.map(Some)
        );
        assert_eq!(
            timestamp_values(&batch, "adjusted_ts"),
            corrected_micros.map(Some)
        );
        assert_eq!(timestamp_values(&batch, "ntz"), corrected_micros.map(Some));
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_3_0_routes_int96_to_legacy_but_datetime_to_corrected() -> TestResult {
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let batch = physical_temporal_batch(PhysicalTemporalFile {
            version: "3.0.3",
            timezone: "Etc/UTC",
            legacy_datetime: false,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_CORRECTED_DAYS,
            int96_micros: micros(REBASE_TEST_RAW_DAYS),
            adjusted_micros: Some(corrected_micros),
            ntz_micros: corrected_micros,
        })
        .await?;
        assert_eq!(date_values(&batch), REBASE_TEST_CORRECTED_DAYS.map(Some));
        assert_eq!(
            timestamp_values(&batch, "int96_ts"),
            corrected_micros.map(Some)
        );
        assert_eq!(
            timestamp_values(&batch, "adjusted_ts"),
            corrected_micros.map(Some)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_year_one_int96_stays_at_microsecond_precision() -> TestResult {
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let batch = physical_temporal_batch(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: false,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_CORRECTED_DAYS,
            int96_micros: corrected_micros,
            adjusted_micros: None,
            ntz_micros: corrected_micros,
        })
        .await?;
        assert_eq!(
            batch.schema().field_with_name("int96_ts")?.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        );
        assert_eq!(
            timestamp_values(&batch, "int96_ts")[0],
            Some(-62_135_596_800_000_000)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_datetime_marker_rebases_adjusted_int64_micros() -> TestResult {
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let batch = physical_temporal_batch(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_RAW_DAYS,
            int96_micros: corrected_micros,
            adjusted_micros: Some(micros(REBASE_TEST_RAW_DAYS)),
            ntz_micros: corrected_micros,
        })
        .await?;
        assert_eq!(
            timestamp_values(&batch, "adjusted_ts"),
            corrected_micros.map(Some)
        );
        assert_eq!(
            timestamp_values(&batch, "int96_ts"),
            corrected_micros.map(Some)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_non_utc_timestamp_uses_spark_zone_table_and_1900_threshold() -> TestResult {
        let adjusted = [-8_520_336_000_000_000, -2_208_988_800_000_000, 0];
        let batch = physical_temporal_batch(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "America/Los_Angeles",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_CORRECTED_DAYS,
            int96_micros: micros(REBASE_TEST_CORRECTED_DAYS),
            adjusted_micros: Some(adjusted),
            ntz_micros: adjusted,
        })
        .await?;
        assert_eq!(
            timestamp_values(&batch, "adjusted_ts"),
            vec![
                Some(-8_520_336_422_000_000),
                Some(-2_208_988_800_000_000),
                Some(0),
            ]
        );
        assert_eq!(timestamp_values(&batch, "ntz"), adjusted.map(Some));

        // Unknown zones are undecidable only when an actual pre-1900 value needs rebasing.
        let no_rebase_needed = [-2_208_988_800_000_000, 0, 1_000_000];
        let batch = physical_temporal_batch(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Unknown/Not-In-Spark-Table",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_CORRECTED_DAYS,
            int96_micros: micros(REBASE_TEST_CORRECTED_DAYS),
            adjusted_micros: Some(no_rebase_needed),
            ntz_micros: no_rebase_needed,
        })
        .await?;
        assert_eq!(
            timestamp_values(&batch, "adjusted_ts"),
            no_rebase_needed.map(Some)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_provider_rebases_nested_struct_list_map_large_and_fixed_lists() -> TestResult {
        use crate::kernel::{ArrayType, MapType, StructType};
        use arrow_array::builder::{
            Date32Builder, FixedSizeListBuilder, LargeListBuilder, ListBuilder, MapBuilder,
            StringBuilder,
        };

        let date_type = crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date);
        let date_field = crate::kernel::StructField::new("d", date_type.clone(), false);
        let struct_type =
            crate::kernel::DataType::Struct(Box::new(StructType::try_new([date_field])?));
        let struct_array: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("d", DataType::Date32, false)),
            Arc::new(Date32Array::from(vec![-719_164])) as ArrayRef,
        )]));

        let array_type =
            crate::kernel::DataType::Array(Box::new(ArrayType::new(date_type.clone(), false)));
        let mut list = ListBuilder::new(Date32Builder::new());
        list.values().append_value(-719_164);
        list.append(true);
        let list: ArrayRef = Arc::new(list.finish());
        let mut large = LargeListBuilder::new(Date32Builder::new());
        large.values().append_value(-719_164);
        large.append(true);
        let large: ArrayRef = Arc::new(large.finish());
        let mut fixed = FixedSizeListBuilder::new(Date32Builder::new(), 1);
        fixed.values().append_value(-719_164);
        fixed.append(true);
        let fixed: ArrayRef = Arc::new(fixed.finish());

        let map_type = crate::kernel::DataType::Map(Box::new(MapType::new(
            crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::String),
            date_type,
            false,
        )));
        let mut map = MapBuilder::new(None, StringBuilder::new(), Date32Builder::new());
        map.keys().append_value("d");
        map.values().append_value(-719_164);
        map.append(true)?;
        let map: ArrayRef = Arc::new(map.finish());

        for (array, kernel_type) in [
            (struct_array, struct_type),
            (list, array_type.clone()),
            (map, map_type),
            (large, array_type.clone()),
            (fixed, array_type),
        ] {
            let batch = nested_temporal_batch(array, kernel_type).await?;
            assert_eq!(nested_date_value(batch.column(0)), -719_162);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_provider_rebases_date_widened_to_timestamp_ntz() -> TestResult {
        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns([crate::kernel::StructField::new(
                "widened",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::TimestampNtz),
                false,
            )])
            .await?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "widened",
            DataType::Date32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Date32Array::from(vec![-719_164]))],
        )?;
        let buffer = write_arrow_test_parquet(
            &batch,
            vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
            ],
        )?;
        let fixture = upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                buffer,
                crate::kernel::Add {
                    path: "widened.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await?;
        let session = fixture.session(&Default::default())?;
        let batches = session
            .sql("SELECT widened FROM legacy_rebase")
            .await?
            .collect()
            .await?;
        assert_eq!(
            timestamp_values(&batches[0], "widened"),
            vec![Some(-62_135_596_800_000_000)]
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_rebase_opt_out_preserves_raw_values() -> TestResult {
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let config = PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_RAW_DAYS,
            int96_micros: corrected_micros,
            adjusted_micros: Some(micros(REBASE_TEST_RAW_DAYS)),
            ntz_micros: corrected_micros,
        };
        let fixture = physical_temporal_fixture(config).await?;
        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::new(
            fixture.snapshot.clone(),
            DeltaScanConfig::new().with_spark_legacy_datetime_rebase(false),
        )?
        .with_log_store(fixture.log_store.clone());
        let session = Arc::new(
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &Default::default(),
            )?
            .into_inner(),
        );
        session
            .runtime_env()
            .register_object_store(&fixture.store_url, Arc::clone(&fixture.store));
        session.register_table("legacy_rebase", Arc::new(provider))?;
        let batches = session
            .sql("SELECT d, adjusted_ts FROM legacy_rebase ORDER BY d")
            .await?
            .collect()
            .await?;
        let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
        assert_eq!(
            date_values(&batch),
            REBASE_TEST_RAW_DAYS.map(Some),
            "opt-out must expose raw hybrid DATE values"
        );
        assert_eq!(
            timestamp_values(&batch, "adjusted_ts"),
            micros(REBASE_TEST_RAW_DAYS).map(Some),
            "opt-out must expose raw hybrid timestamp values"
        );
        Ok(())
    }

    fn parquet_source_predicates(
        plan: &Arc<dyn ExecutionPlan>,
        found: &mut Vec<(Vec<String>, bool)>,
    ) {
        if let Some(source) = plan.downcast_ref::<DataSourceExec>()
            && let Some((config, parquet)) = source.downcast_to_file_source::<ParquetSource>()
        {
            let paths = config
                .file_groups
                .iter()
                .flat_map(|group| group.iter())
                .map(|file| file.object_meta.location.to_string())
                .collect();
            found.push((paths, parquet.filter().is_some()));
        }
        for child in plan.children() {
            parquet_source_predicates(child, found);
        }
    }

    #[tokio::test]
    async fn test_rebase_footer_reads_remain_lazy_after_runtime_file_filter() -> TestResult {
        use crate::test_utils::object_store::{
            RecordedObjectStoreOperation, RecordedPathKind, drain_recorded_object_store_operations,
            recording_log_store,
        };

        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let fixture = physical_temporal_fixture(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_RAW_DAYS,
            int96_micros: corrected_micros,
            adjusted_micros: None,
            ntz_micros: corrected_micros,
        })
        .await?;
        let (recording_log_store, mut operations) =
            recording_log_store(Arc::clone(&fixture.log_store));
        let predicates = Arc::new(std::sync::OnceLock::new());
        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::builder()
            .with_snapshot(fixture.snapshot.clone())
            .with_log_store(Arc::clone(&recording_log_store))
            .with_runtime_file_filter(Arc::clone(&predicates))
            .await?;
        let session =
            Arc::new(crate::delta_datafusion::session::DeltaSessionContext::new().into_inner());
        session
            .runtime_env()
            .register_object_store(&fixture.store_url, recording_log_store.object_store());

        // A temporal projection without a Parquet predicate must not classify files eagerly.
        let plan = provider.scan(&session.state(), None, &[], None).await?;
        let planning_operations = drain_recorded_object_store_operations(&mut operations).await;
        assert!(
            !planning_operations.iter().any(|operation| matches!(
                operation,
                RecordedObjectStoreOperation::Get(RecordedPathKind::Data | RecordedPathKind::Other)
                    | RecordedObjectStoreOperation::GetOpts(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    )
                    | RecordedObjectStoreOperation::GetRange(
                        RecordedPathKind::Data | RecordedPathKind::Other,
                        _
                    )
                    | RecordedObjectStoreOperation::GetRanges(
                        RecordedPathKind::Data | RecordedPathKind::Other,
                        _
                    )
                    | RecordedObjectStoreOperation::Head(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    )
            )),
            "planning without a temporal predicate read a data footer: {planning_operations:?}"
        );

        // Predicate adaptation happens only after DataFusion opens each file and loads its
        // physical schema. Planning a temporal predicate must therefore remain data-I/O free.
        let temporal_provider = crate::delta_datafusion::table_provider::next::DeltaScan::builder()
            .with_snapshot(fixture.snapshot.clone())
            .with_log_store(Arc::clone(&recording_log_store))
            .await?;
        let temporal_filter = col("d").eq(lit(ScalarValue::Date32(Some(-719_162))));
        let _temporal_plan = temporal_provider
            .scan(&session.state(), None, &[temporal_filter], None)
            .await?;
        let temporal_planning_operations =
            drain_recorded_object_store_operations(&mut operations).await;
        assert!(
            !temporal_planning_operations
                .iter()
                .any(|operation| matches!(
                    operation,
                    RecordedObjectStoreOperation::Get(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    ) | RecordedObjectStoreOperation::GetOpts(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    ) | RecordedObjectStoreOperation::GetRange(
                        RecordedPathKind::Data | RecordedPathKind::Other,
                        _
                    ) | RecordedObjectStoreOperation::GetRanges(
                        RecordedPathKind::Data | RecordedPathKind::Other,
                        _
                    ) | RecordedObjectStoreOperation::Head(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    )
                )),
            "planning with a temporal predicate read a data footer: {temporal_planning_operations:?}"
        );

        // The runtime filter runs before the Parquet readers are opened, so skipped files do not
        // pay even the lazy footer-classification read.
        predicates
            .set(vec![datafusion::prelude::lit(false)])
            .unwrap();
        let batches = collect(plan, session.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        let execution_operations = drain_recorded_object_store_operations(&mut operations).await;
        assert!(
            !execution_operations.iter().any(|operation| matches!(
                operation,
                RecordedObjectStoreOperation::Get(RecordedPathKind::Data | RecordedPathKind::Other)
                    | RecordedObjectStoreOperation::GetOpts(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    )
                    | RecordedObjectStoreOperation::GetRange(
                        RecordedPathKind::Data | RecordedPathKind::Other,
                        _
                    )
                    | RecordedObjectStoreOperation::GetRanges(
                        RecordedPathKind::Data | RecordedPathKind::Other,
                        _
                    )
                    | RecordedObjectStoreOperation::Head(
                        RecordedPathKind::Data | RecordedPathKind::Other
                    )
            )),
            "runtime-skipped files were opened for rebasing: {execution_operations:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_rebase_node_keeps_topk_dynamic_filter_and_limit_at_parquet_source() -> TestResult
    {
        let mut table = open_fs_path("../test/tests/data/all_primitive_types");
        table.load().await?;
        let session = Arc::new(create_session().into_inner());
        session.register_table("typed", table.table_provider().await?)?;

        let topk = session
            .sql("SELECT * FROM typed ORDER BY int64 LIMIT 2")
            .await?
            .create_physical_plan()
            .await?;
        assert!(
            rebase_adapter_installed(&topk),
            "TopK plan must exercise the rebase adapter"
        );
        let mut predicates = Vec::new();
        parquet_source_predicates(&topk, &mut predicates);
        assert_eq!(predicates.len(), 1);
        assert!(
            predicates[0].1,
            "TopK dynamic filter did not reach the Parquet source: {}",
            datafusion::physical_plan::displayable(topk.as_ref()).indent(true)
        );

        let limited = session
            .sql("SELECT * FROM typed LIMIT 2")
            .await?
            .create_physical_plan()
            .await?;
        assert!(
            rebase_adapter_installed(&limited),
            "LIMIT plan must exercise the rebase adapter"
        );
        let mut source_limits = Vec::new();
        limited.apply(|node| {
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some((config, _)) = source.downcast_to_file_source::<ParquetSource>()
            {
                source_limits.push(config.limit);
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        assert_eq!(source_limits, vec![Some(2)]);
        Ok(())
    }

    fn memory_log_store(store: Arc<dyn ObjectStore>, path: &str) -> LogStoreRef {
        let location =
            Url::parse(&format!("memory://same-bucket/{path}")).expect("valid in-memory table URL");
        logstore_with(store, &location, StorageConfig::default()).expect("valid log store")
    }

    #[test]
    fn table_object_store_routes_only_files_beneath_the_exact_table_root() {
        let table_store_url = ObjectStoreUrl::parse("delta-rs-table://table-a").unwrap();
        let physical_store_url = ObjectStoreUrl::parse("s3://bucket").unwrap();
        let table_store = TableObjectStore {
            table_root: Url::parse("s3://bucket/a/").unwrap(),
            physical_store_url: physical_store_url.clone(),
            table_store_url: table_store_url.clone(),
        };

        let beneath_root = Url::parse("s3://bucket/a/part.parquet").unwrap();
        assert_eq!(
            table_store.store_url_for_file(&beneath_root, &physical_store_url),
            Some(&table_store_url)
        );

        let adjacent_prefix = Url::parse("s3://bucket/ab/part.parquet").unwrap();
        assert_eq!(
            table_store.store_url_for_file(&adjacent_prefix, &physical_store_url),
            None
        );

        let outside_root = Url::parse("s3://bucket/external/part.parquet").unwrap();
        assert_eq!(
            table_store.store_url_for_file(&outside_root, &physical_store_url),
            None
        );
        let outside_store_url = table_store
            .store_url_for_file(&outside_root, &physical_store_url)
            .cloned()
            .unwrap_or_else(|| physical_store_url.clone());
        assert_eq!(outside_store_url, physical_store_url);

        let other_authority = Url::parse("s3://other-bucket/a/part.parquet").unwrap();
        let other_store_url = other_authority.as_object_store_url();
        assert_eq!(
            table_store.store_url_for_file(&other_authority, &other_store_url),
            None
        );
    }

    #[test]
    fn table_object_store_requires_its_own_registered_key() -> TestResult {
        let first = memory_log_store(Arc::new(InMemory::new()), "a");
        let second = memory_log_store(Arc::new(InMemory::new()), "b");
        let unregistered = memory_log_store(Arc::new(InMemory::new()), "c");
        let session = create_session().state();

        session.ensure_object_store_registered(first.as_ref())?;
        session.ensure_object_store_registered(second.as_ref())?;

        assert!(TableObjectStore::try_new(first.as_ref(), &session)?.is_some());
        assert!(TableObjectStore::try_new(unregistered.as_ref(), &session)?.is_none());
        Ok(())
    }

    /// Whether any Parquet scan in `plan` converts Spark LEGACY values through the rebase-aware
    /// expression adapter.
    fn rebase_adapter_installed(plan: &Arc<dyn ExecutionPlan>) -> bool {
        let mut installed = false;
        let _ = plan.apply(|node| {
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some((config, _)) = source.downcast_to_file_source::<ParquetSource>()
            {
                installed |= format!("{:?}", config.expr_adapter_factory)
                    .contains("RebaseAwarePhysicalExprAdapterFactory");
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        });
        installed
    }

    async fn same_bucket_table_fixture(
        log_store: &LogStoreRef,
        column: crate::kernel::StructField,
        file: (Vec<u8>, crate::kernel::Add),
    ) -> TestResult {
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns(vec![column])
            .await?;
        upload_commit_provider_fixture(&table, log_store.clone(), [file]).await?;
        Ok(())
    }

    /// Returns the object store URL and Parquet predicate presence of every Parquet scan in `plan`.
    fn parquet_scans(plan: &Arc<dyn ExecutionPlan>) -> TestResult<Vec<(ObjectStoreUrl, bool)>> {
        let mut scans = Vec::new();
        plan.apply(|node| {
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some((config, parquet)) = source.downcast_to_file_source::<ParquetSource>()
            {
                scans.push((config.object_store_url.clone(), parquet.filter().is_some()));
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        Ok(scans)
    }

    /// With `log_stats`, the Delta log holds the logical `min == max` statistics of the file, so
    /// the Parquet scan substitutes a constant for `d` and never decodes it. Without them the
    /// scan decodes the raw Julian value, which needs both predicate neutralisation and rebasing.
    async fn assert_spark_legacy_rebase_through_table_object_stores(log_stats: bool) -> TestResult {
        let legacy_log = memory_log_store(Arc::new(InMemory::new()), "legacy");
        let other_log = memory_log_store(Arc::new(InMemory::new()), "other");

        // Spark LEGACY file: the raw hybrid day count -354_221 reads as 1000-03-06 when it is
        // not rebased, while Spark (and the log stats) hold the corrected 1000-03-01.
        let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Date32Array::from(vec![-354_221]))],
        )?;
        let properties = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
                KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
            ]))
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_max_row_group_row_count(Some(1))
            .build();
        let mut legacy_bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut legacy_bytes, schema, Some(properties))?;
        writer.write(&batch)?;
        writer.close()?;
        same_bucket_table_fixture(
            &legacy_log,
            crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            ),
            (
                legacy_bytes,
                crate::kernel::Add {
                    path: "legacy.parquet".into(),
                    data_change: true,
                    stats: log_stats.then(|| {
                        r#"{"numRecords":1,"minValues":{"d":"1000-03-01"},"maxValues":{"d":"1000-03-01"},"nullCount":{"d":0}}"#
                            .into()
                    }),
                    ..Default::default()
                },
            ),
        )
        .await?;

        let other_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let other_batch =
            RecordBatch::try_new(other_schema, vec![Arc::new(Int64Array::from(vec![1, 2]))])?;
        same_bucket_table_fixture(
            &other_log,
            crate::kernel::StructField::new(
                "id",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Long),
                true,
            ),
            (
                write_arrow_test_parquet(&other_batch, vec![])?,
                crate::kernel::Add {
                    path: "other.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            ),
        )
        .await?;
        // Like a real table handle, a loaded `DeltaTable` hands its provider the replayed snapshot,
        // so scan planning does not re-read either log through the one physical URL that both
        // tables share. Only the Parquet reads then depend on per-table routing.
        let mut legacy_table = crate::DeltaTable::new(legacy_log.clone());
        legacy_table.load().await?;
        let legacy_provider = legacy_table.table_provider().await?;
        let mut other_table = crate::DeltaTable::new(other_log.clone());
        other_table.load().await?;
        let other_provider = other_table.table_provider().await?;

        for legacy_first in [true, false] {
            let ctx = create_session().into_inner();
            let state = ctx.state();
            let order = if legacy_first {
                [&legacy_log, &other_log]
            } else {
                [&other_log, &legacy_log]
            };
            for log_store in order {
                state.ensure_object_store_registered(log_store.as_ref())?;
            }
            ctx.register_table("legacy", Arc::clone(&legacy_provider))?;
            ctx.register_table("other", Arc::clone(&other_provider))?;
            assert!(TableObjectStore::try_new(legacy_log.as_ref(), &state)?.is_some());

            // No filter, so nothing else can hide a value that was not rebased.
            let all = ctx.sql("SELECT d FROM legacy").await?.collect().await?;
            assert_batches_sorted_eq!(
                [
                    "+------------+",
                    "| d          |",
                    "+------------+",
                    "| 1000-03-01 |",
                    "+------------+"
                ],
                &all
            );

            let corrected = "SELECT d FROM legacy WHERE d = DATE '1000-03-01'";
            let batches = ctx.sql(corrected).await?.collect().await?;
            assert_batches_sorted_eq!(
                [
                    "+------------+",
                    "| d          |",
                    "+------------+",
                    "| 1000-03-01 |",
                    "+------------+"
                ],
                &batches
            );
            let raw = ctx
                .sql("SELECT d FROM legacy WHERE d = DATE '1000-03-06'")
                .await?
                .collect()
                .await?;
            assert_eq!(raw.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
            let joined = ctx
                .sql(
                    "SELECT l.d, o.id FROM legacy l CROSS JOIN other o \
                     WHERE l.d = DATE '1000-03-01'",
                )
                .await?
                .collect()
                .await?;
            assert_batches_sorted_eq!(
                [
                    "+------------+----+",
                    "| d          | id |",
                    "+------------+----+",
                    "| 1000-03-01 | 1  |",
                    "| 1000-03-01 | 2  |",
                    "+------------+----+",
                ],
                &joined
            );

            let plan = ctx.sql(corrected).await?.create_physical_plan().await?;
            let scans = parquet_scans(&plan)?;
            let table_store_url = TableObjectStoreRegistry::try_new(legacy_log.as_ref())?
                .table_url()
                .clone();
            assert_eq!(
                scans,
                vec![(table_store_url, true)],
                "the rebased scan must read through the table-scoped store with a Parquet predicate"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_rebase_through_table_object_stores() -> TestResult {
        assert_spark_legacy_rebase_through_table_object_stores(true).await?;
        assert_spark_legacy_rebase_through_table_object_stores(false).await
    }

    #[derive(Clone, Copy)]
    enum DvTemporalFooter {
        Legacy,
        Corrected,
    }

    #[derive(Clone, Copy)]
    enum DvPruningLayout {
        None,
        RowGroups,
        Pages,
        BloomFilters,
    }

    /// A table with one temporal data file that has a deletion vector deleting `deleted_row`.
    /// `stats` is the JSON of the file's Delta-log statistics. The pruning layout can create one
    /// row group per row or several pages in one row group.
    async fn temporal_deletion_vector_table(
        days: Vec<i32>,
        ordinary_values: Option<Vec<i32>>,
        deleted_row: u64,
        stats: &str,
        footer: DvTemporalFooter,
        pruning_layout: DvPruningLayout,
    ) -> TestResult<(tempfile::TempDir, crate::DeltaTable)> {
        use delta_kernel::actions::deletion_vector_writer::{
            KernelDeletionVector, StreamingDeletionVectorWriter,
        };
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("_delta_log"))?;
        let has_ordinary_values = ordinary_values.is_some();
        let mut fields = vec![Field::new("d", DataType::Date32, false)];
        let mut columns: Vec<ArrayRef> = vec![Arc::new(Date32Array::from(days))];
        if let Some(ordinary_values) = ordinary_values {
            fields.push(Field::new("id", DataType::Int32, false));
            columns.push(Arc::new(Int32Array::from(ordinary_values)));
        }
        let schema = Arc::new(Schema::new(fields));
        let filename = match footer {
            DvTemporalFooter::Legacy => "legacy.parquet",
            DvTemporalFooter::Corrected => "corrected.parquet",
        };
        let data_path = dir.path().join(filename);
        let row_count = columns[0].len();
        assert!(columns.iter().all(|column| column.len() == row_count));
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns)?;
        let mut metadata = vec![KeyValue::new(
            "org.apache.spark.version".into(),
            Some("4.2.0".into()),
        )];
        if matches!(footer, DvTemporalFooter::Legacy) {
            metadata.push(KeyValue::new(
                "org.apache.spark.legacyDateTime".into(),
                Some("".into()),
            ));
        }
        let mut properties = WriterProperties::builder().set_key_value_metadata(Some(metadata));
        properties = match pruning_layout {
            DvPruningLayout::None => properties,
            DvPruningLayout::RowGroups => properties
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_bloom_filter_enabled(true)
                .set_max_row_group_row_count(Some(1)),
            DvPruningLayout::Pages => properties
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_write_batch_size(2)
                .set_data_page_row_count_limit(2)
                .set_max_row_group_row_count(Some(row_count.max(1))),
            DvPruningLayout::BloomFilters => properties
                .set_statistics_enabled(EnabledStatistics::None)
                .set_bloom_filter_enabled(true)
                .set_max_row_group_row_count(Some(1)),
        };
        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, schema, Some(properties.build()))?;
        writer.write(&batch)?;
        writer.close()?;
        std::fs::write(&data_path, buffer)?;

        let dv_path = dir.path().join("dv.bin");
        let mut dv_file = std::fs::File::create(&dv_path)?;
        let mut dv_writer = StreamingDeletionVectorWriter::new(&mut dv_file);
        let mut dv = KernelDeletionVector::new();
        dv.add_deleted_row_indexes([deleted_row]);
        let written = dv_writer.write_deletion_vector(dv)?;
        dv_writer.finalize()?;

        let mut delta_fields = vec![json!({
            "name":"d","type":"date","nullable":false,"metadata":{}
        })];
        if has_ordinary_values {
            delta_fields.push(json!({
                "name":"id","type":"integer","nullable":false,"metadata":{}
            }));
        }
        let delta_schema = json!({"type":"struct","fields":delta_fields});
        let actions = [
            json!({"protocol":{"minReaderVersion":3,"minWriterVersion":7,
                "readerFeatures":["deletionVectors"],
                "writerFeatures":["deletionVectors"]}}),
            json!({"metaData":{
                "id":"51790000-0000-0000-0000-000000000002",
                "format":{"provider":"parquet","options":{}},
                "schemaString":delta_schema.to_string(),"partitionColumns":[],
                "configuration":{"delta.enableDeletionVectors":"true"}
            }}),
            json!({"add":{
                "path":filename,"partitionValues":{},
                "size":std::fs::metadata(&data_path)?.len(),
                "modificationTime":0,"dataChange":true,
                "stats":stats,
                "deletionVector":{
                    "storageType":"p",
                    "pathOrInlineDv":Url::from_file_path(&dv_path).unwrap().as_str(),
                    "offset":written.offset,"sizeInBytes":written.size_in_bytes,
                    "cardinality":1
                }
            }}),
        ];
        std::fs::write(
            dir.path().join("_delta_log/00000000000000000000.json"),
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        let table =
            crate::DeltaTable::try_from_url(Url::from_directory_path(dir.path()).unwrap()).await?;
        Ok((dir, table))
    }

    /// A table with one Spark LEGACY data file that has a deletion vector deleting `deleted_row`.
    /// With `pruning_friendly` the file has page statistics, bloom filters and one row group per
    /// row.
    async fn legacy_deletion_vector_table(
        days: Vec<i32>,
        deleted_row: u64,
        stats: &str,
        pruning_friendly: bool,
    ) -> TestResult<(tempfile::TempDir, crate::DeltaTable)> {
        temporal_deletion_vector_table(
            days,
            None,
            deleted_row,
            stats,
            DvTemporalFooter::Legacy,
            if pruning_friendly {
                DvPruningLayout::RowGroups
            } else {
                DvPruningLayout::None
            },
        )
        .await
    }

    #[tokio::test]
    async fn test_spark_legacy_rebase_with_deletion_vector() -> TestResult {
        let (_dir, table) =
            legacy_deletion_vector_table(vec![-719_164, 0], 1, r#"{"numRecords":2}"#, false)
                .await?;
        let session = SessionContext::new();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let batches = session
            .sql("SELECT CAST(d AS STRING) AS d FROM legacy_dv")
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            &[
                "+------------+",
                "| d          |",
                "+------------+",
                "| 0001-01-01 |",
                "+------------+"
            ],
            &batches
        );
        Ok(())
    }

    /// A deletion vector scan with exact, constant Delta-log statistics for a LEGACY date column.
    /// DataFusion would substitute the logical constant for `d`, and the scan stream, which converts
    /// the decoded values of deletion vector scans, would convert it a second time. The planner
    /// gives such a scan no statistics for the column. Every Parquet pruning feature is on.
    #[tokio::test]
    async fn test_spark_legacy_deletion_vector_scan_with_constant_stats() -> TestResult {
        let stats = dates_stats(2, ("1000-03-01", "1000-03-01"), None, true);
        let stats = stats.replace(r#","ts":0"#, "");
        let (_dir, table) =
            legacy_deletion_vector_table(vec![RAW_DAY, RAW_DAY], 1, &stats, true).await?;
        let overrides = std::collections::HashMap::from(
            [
                "datafusion.execution.parquet.pruning",
                "datafusion.execution.parquet.enable_page_index",
                "datafusion.execution.parquet.pushdown_filters",
                "datafusion.execution.parquet.reorder_filters",
                "datafusion.execution.parquet.bloom_filter_on_read",
            ]
            .map(|key| (key.to_string(), "true".to_string())),
        );
        let session =
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        assert_eq!(
            sql_rows(
                &session,
                "SELECT CAST(d AS STRING) FROM legacy_dv WHERE d = DATE '1000-03-01'"
            )
            .await?,
            vec![vec!["1000-03-01".to_string()]]
        );
        assert!(
            sql_rows(
                &session,
                "SELECT d FROM legacy_dv WHERE d = DATE '1000-03-06'"
            )
            .await?
            .is_empty()
        );
        Ok(())
    }

    /// Delta-log statistics contain Spark's logical proleptic values, while Parquet footer
    /// statistics contain the raw hybrid-calendar days. The DV path must not use the raw footer
    /// statistics to prune the logical match, for any requested partition count or row-filter
    /// pushdown setting.
    #[tokio::test]
    async fn test_spark_legacy_date_dv_never_prunes_with_raw_parquet_footer_stats() -> TestResult {
        use datafusion::common::tree_node::TreeNodeRecursion;
        use datafusion::physical_plan::filter::FilterExec;

        let (_dir, table) = legacy_deletion_vector_table(
            vec![RAW_DAY, RAW_DAY + 2],
            1,
            r#"{"numRecords":2,"minValues":{"d":"1000-03-01"},"maxValues":{"d":"1000-03-02"},"nullCount":{"d":0}}"#,
            true,
        )
        .await?;

        for target_partitions in [1, 2, 4] {
            for pushdown_filters in [false, true] {
                let overrides = std::collections::HashMap::from([
                    (
                        "datafusion.execution.target_partitions".to_string(),
                        target_partitions.to_string(),
                    ),
                    (
                        "datafusion.execution.parquet.pruning".to_string(),
                        "true".to_string(),
                    ),
                    (
                        "datafusion.execution.parquet.enable_page_index".to_string(),
                        "true".to_string(),
                    ),
                    (
                        "datafusion.execution.parquet.pushdown_filters".to_string(),
                        pushdown_filters.to_string(),
                    ),
                    (
                        "datafusion.execution.parquet.bloom_filter_on_read".to_string(),
                        "true".to_string(),
                    ),
                ]);
                let session = crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                    &overrides,
                )?
                .into_inner();
                session.register_table("legacy_dv", table.table_provider().await?)?;
                let sql = "SELECT CAST(d AS STRING) AS d FROM legacy_dv \
                           WHERE d = DATE '1000-03-01'";
                let plan = session.sql(sql).await?.create_physical_plan().await?;
                let mut filters = 0;
                let mut predicates = 0;
                plan.apply(|node| {
                    filters += usize::from(node.downcast_ref::<FilterExec>().is_some());
                    if let Some(source) = node.downcast_ref::<DataSourceExec>()
                        && let Some((_, parquet)) =
                            source.downcast_to_file_source::<ParquetSource>()
                    {
                        predicates += usize::from(parquet.filter().is_some());
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
                assert_eq!(
                    predicates, 1,
                    "the DV scan must retain its Parquet predicate"
                );
                assert!(
                    filters >= 1,
                    "the exact parent filter must remain above the DV scan"
                );
                let batches = collect(plan, session.task_ctx()).await?;
                assert_batches_sorted_eq!(
                    [
                        "+------------+",
                        "| d          |",
                        "+------------+",
                        "| 1000-03-01 |",
                        "+------------+",
                    ],
                    &batches
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_date_dv_never_uses_raw_page_stats() -> TestResult {
        use parquet::file::{
            reader::{FileReader, SerializedFileReader},
            serialized_reader::ReadOptionsBuilder,
        };

        let (dir, table) = temporal_deletion_vector_table(
            vec![RAW_DAY, RAW_DAY, 0, 1, 2, 3],
            None,
            1,
            r#"{"numRecords":6}"#,
            DvTemporalFooter::Legacy,
            DvPruningLayout::Pages,
        )
        .await?;
        let reader = SerializedFileReader::new_with_options(
            bytes::Bytes::from(std::fs::read(dir.path().join("legacy.parquet"))?),
            ReadOptionsBuilder::new().with_page_index().build(),
        )?;
        assert_eq!(reader.metadata().num_row_groups(), 1);
        assert_eq!(
            reader
                .metadata()
                .page_index()
                .and_then(|index| index.offset_index(0, 0))
                .expect("the multi-page fixture must have an offset index")
                .page_locations()
                .len(),
            3,
            "the fixture must contain three two-row pages"
        );
        let overrides = std::collections::HashMap::from([
            (
                "datafusion.execution.parquet.pruning".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.execution.parquet.enable_page_index".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.execution.parquet.pushdown_filters".to_string(),
                "false".to_string(),
            ),
        ]);
        let session =
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql(
                "SELECT CAST(d AS STRING) AS d FROM legacy_dv \
                 WHERE d = DATE '1000-03-01'",
            )
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+------------+",
                "| d          |",
                "+------------+",
                "| 1000-03-01 |",
                "+------------+",
            ],
            &batches
        );
        assert_eq!(
            parquet_metric_by_file(&plan, "page_index_rows_pruned", "legacy.parquet"),
            0,
            "raw LEGACY page statistics must not prune decoded DV rows"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_date_dv_never_uses_raw_bloom_filter() -> TestResult {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let (dir, table) = temporal_deletion_vector_table(
            vec![RAW_DAY, 0],
            Some(vec![1, 2]),
            1,
            r#"{"numRecords":2}"#,
            DvTemporalFooter::Legacy,
            DvPruningLayout::BloomFilters,
        )
        .await?;
        let parquet = std::fs::read(dir.path().join("legacy.parquet"))?;
        let metadata = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(parquet))?;
        assert!(
            metadata
                .metadata()
                .row_groups()
                .iter()
                .all(|row_group| row_group.column(0).bloom_filter_offset().is_some()),
            "the fixture must contain a DATE bloom filter in every row group"
        );
        let overrides = std::collections::HashMap::from([
            (
                "datafusion.execution.parquet.pruning".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.execution.parquet.enable_page_index".to_string(),
                "false".to_string(),
            ),
            (
                "datafusion.execution.parquet.pushdown_filters".to_string(),
                "false".to_string(),
            ),
            (
                "datafusion.execution.parquet.bloom_filter_on_read".to_string(),
                "true".to_string(),
            ),
        ]);
        let session =
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql(
                "SELECT CAST(d AS STRING) AS d FROM legacy_dv \
                 WHERE d = DATE '1000-03-01'",
            )
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+------------+",
                "| d          |",
                "+------------+",
                "| 1000-03-01 |",
                "+------------+",
            ],
            &batches
        );
        assert_eq!(
            parquet_metric_by_file(&plan, "row_groups_pruned_bloom_filter", "legacy.parquet"),
            0,
            "the raw LEGACY DATE bloom filter must not prune the logical match"
        );
        // DF56 currently treats DATE bloom lookups as unknown. An ordinary-column control,
        // without row-group statistics, proves that this scan really uses bloom pruning.
        let control = session
            .sql("SELECT CAST(d AS STRING) AS d, id FROM legacy_dv WHERE id = 999")
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&control), session.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert_eq!(
            parquet_metric_by_file(&control, "row_groups_pruned_bloom_filter", "legacy.parquet"),
            2,
            "the ordinary-column bloom control must prune both row groups"
        );
        let sanitized = rebase::without_legacy_temporal_pruning_for_test(metadata.metadata())?
            .expect("a LEGACY DATE footer must be sanitized");
        assert!(
            sanitized
                .row_groups()
                .iter()
                .all(|row_group| row_group.column(0).bloom_filter_offset().is_none()),
            "the DV reader must hide every raw LEGACY DATE bloom filter"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_corrected_date_dv_keeps_row_group_pruning() -> TestResult {
        let (_dir, table) = temporal_deletion_vector_table(
            vec![CORRECTED_DAY, 0],
            None,
            1,
            r#"{"numRecords":2}"#,
            DvTemporalFooter::Corrected,
            DvPruningLayout::RowGroups,
        )
        .await?;
        let overrides = std::collections::HashMap::from([
            (
                "datafusion.execution.parquet.pruning".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.execution.parquet.enable_page_index".to_string(),
                "false".to_string(),
            ),
            (
                "datafusion.execution.parquet.pushdown_filters".to_string(),
                "false".to_string(),
            ),
        ]);
        let session =
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner();
        session.register_table("corrected_dv", table.table_provider().await?)?;
        let plan = session
            .sql(
                "SELECT CAST(d AS STRING) AS d FROM corrected_dv \
                 WHERE d = DATE '1000-03-01'",
            )
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+------------+",
                "| d          |",
                "+------------+",
                "| 1000-03-01 |",
                "+------------+",
            ],
            &batches
        );
        assert_eq!(
            parquet_metric_by_file(&plan, "row_groups_pruned_statistics", "corrected.parquet"),
            1,
            "CORRECTED footer statistics must retain temporal row-group pruning"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_legacy_date_dv_keeps_ordinary_column_pruning() -> TestResult {
        let (_dir, table) = temporal_deletion_vector_table(
            vec![RAW_DAY; 4],
            Some(vec![1, 2, 100, 101]),
            3,
            r#"{"numRecords":4}"#,
            DvTemporalFooter::Legacy,
            DvPruningLayout::RowGroups,
        )
        .await?;
        let overrides = std::collections::HashMap::from([
            (
                "datafusion.execution.parquet.pruning".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.execution.parquet.enable_page_index".to_string(),
                "false".to_string(),
            ),
            (
                "datafusion.execution.parquet.pushdown_filters".to_string(),
                "false".to_string(),
            ),
        ]);
        let session =
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql(
                "SELECT CAST(d AS STRING) AS d, id FROM legacy_dv \
                 WHERE id >= 100",
            )
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+------------+-----+",
                "| d          | id  |",
                "+------------+-----+",
                "| 1000-03-01 | 100 |",
                "+------------+-----+",
            ],
            &batches
        );
        assert_eq!(
            parquet_metric_by_file(&plan, "row_groups_pruned_statistics", "legacy.parquet"),
            2,
            "ordinary-column statistics must prune the two low-id row groups"
        );
        Ok(())
    }

    async fn multi_file_legacy_dv_table(
        file_count: usize,
    ) -> TestResult<(tempfile::TempDir, crate::DeltaTable)> {
        let (dir, _table) =
            legacy_deletion_vector_table(vec![RAW_DAY, 0], 1, r#"{"numRecords":2}"#, false).await?;
        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let mut rewritten = actions
            .iter()
            .filter(|action| action.get("protocol").is_some() || action.get("metaData").is_some())
            .cloned()
            .collect::<Vec<_>>();
        let template = actions
            .iter()
            .find(|action| action["add"]["path"] == "legacy.parquet")
            .expect("fixture must contain its LEGACY DV file");
        for index in 0..file_count {
            let path = format!("legacy-{index}.parquet");
            std::fs::copy(dir.path().join("legacy.parquet"), dir.path().join(&path))?;
            let mut add = template.clone();
            add["add"]["path"] = serde_json::Value::String(path);
            rewritten.push(add);
        }
        std::fs::write(
            &log,
            rewritten
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        let table = crate::open_table(Url::from_directory_path(dir.path()).unwrap()).await?;
        Ok((dir, table))
    }

    fn multi_partition_dv_overrides() -> std::collections::HashMap<String, String> {
        let mut overrides = partitions_overrides(4);
        overrides.extend([
            (
                "datafusion.optimizer.repartition_file_scans".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.optimizer.repartition_file_min_size".to_string(),
                "0".to_string(),
            ),
        ]);
        overrides
    }

    async fn execute_all_partitions_concurrently(
        plan: Arc<dyn ExecutionPlan>,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> Result<Vec<RecordBatch>> {
        let runs = (0..plan.properties().partitioning.partition_count()).map(|partition| {
            let plan = Arc::clone(&plan);
            let context = Arc::clone(&context);
            async move {
                plan.execute(partition, context)?
                    .try_collect::<Vec<_>>()
                    .await
            }
        });
        Ok(futures::future::try_join_all(runs)
            .await?
            .into_iter()
            .flatten()
            .collect())
    }

    fn find_delta_scan(plan: &Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        let mut found = None;
        plan.apply(|node| {
            if node.downcast_ref::<exec::DeltaScanExec>().is_some() {
                found = Some(Arc::clone(node));
                Ok(datafusion::common::tree_node::TreeNodeRecursion::Stop)
            } else {
                Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
            }
        })?;
        found.ok_or_else(|| DataFusionError::Plan("optimized plan has no DeltaScanExec".into()))
    }

    #[tokio::test]
    async fn test_multi_partition_legacy_dv_scan_guards_each_scan_directly() -> TestResult {
        use datafusion::common::tree_node::TreeNodeRecursion;

        let (_dir, table) = multi_file_legacy_dv_table(2).await?;
        let overrides = multi_partition_dv_overrides();
        let session =
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql("SELECT CAST(d AS STRING) AS d FROM legacy_dv")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(
            plan.properties().partitioning.partition_count(),
            4,
            "the optimizer may repartition the logical scan output"
        );
        let delta_scan = find_delta_scan(&plan)?;
        assert_eq!(
            delta_scan.properties().partitioning.partition_count(),
            2,
            "the DV child must retain two whole-file execution partitions"
        );

        let mut direct_guards = 0;
        let mut file_groups = 0;
        let mut repartitions = 0;
        delta_scan.apply(|node| {
            repartitions += usize::from(
                node.downcast_ref::<datafusion::physical_plan::repartition::RepartitionExec>()
                    .is_some(),
            );
            if let Some(guard) = node.downcast_ref::<rebase::RebaseCoverageExec>() {
                assert!(
                    guard.input().downcast_ref::<DataSourceExec>().is_some(),
                    "the coverage guard must sit directly on the Parquet scan"
                );
                direct_guards += 1;
            }
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some((config, _)) = source.downcast_to_file_source::<ParquetSource>()
            {
                file_groups = file_groups.max(config.file_groups.len());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        assert_eq!(direct_guards, 1);
        assert_eq!(file_groups, 2);
        assert_eq!(
            repartitions, 0,
            "the final optimized DV child must not contain RepartitionExec"
        );
        let batches = collect(plan, session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+------------+",
                "| d          |",
                "+------------+",
                "| 1000-03-01 |",
                "| 1000-03-01 |",
                "+------------+",
            ],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_multi_partition_legacy_dv_scan_is_concurrently_repeatable() -> TestResult {
        let (_dir, table) = multi_file_legacy_dv_table(2).await?;
        let overrides = multi_partition_dv_overrides();
        let session = Arc::new(
            crate::delta_datafusion::session::DeltaSessionContext::new_with_session_overrides(
                &overrides,
            )?
            .into_inner(),
        );
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql("SELECT CAST(d AS STRING) AS d FROM legacy_dv")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(plan.properties().partitioning.partition_count(), 4);
        let delta_scan = find_delta_scan(&plan)?;
        assert_eq!(delta_scan.properties().partitioning.partition_count(), 2);

        for run in 1..=2 {
            let batches =
                execute_all_partitions_concurrently(Arc::clone(&delta_scan), session.task_ctx())
                    .await?;
            assert_batches_sorted_eq!(
                [
                    "+------------+",
                    "| d          |",
                    "+------------+",
                    "| 1000-03-01 |",
                    "| 1000-03-01 |",
                    "+------------+",
                ],
                &batches
            );
            assert_eq!(
                batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                2,
                "run {run}"
            );
        }
        Ok(())
    }

    /// Fault injection: a LEGACY file must fail loudly whenever the hand-over from the reader to
    /// whoever converts it breaks, instead of returning the raw hybrid-calendar values.
    #[tokio::test]
    async fn test_spark_legacy_file_is_never_returned_unconverted() -> TestResult {
        use crate::datafile::rebase::{AdapterFault, inject_adapter_fault};

        let fixture = legacy_dates_fixture(vec![DatesFile {
            path: "legacy.parquet",
            days: vec![RAW_DAY],
            micros: vec![i64::from(RAW_DAY) * MICROS_PER_DAY + time_of_day(0)],
            legacy: true,
            stats: None,
        }])
        .await?;
        let session = fixture.session(&Default::default())?;
        // Without a filter the raw values would be read; with one, the raw statistics prune the
        // file and the query would silently return no rows although the file has a match.
        for (sql, rows) in [
            ("SELECT d, ts FROM legacy_rebase", 1),
            ("SELECT d FROM legacy_rebase WHERE d = DATE '1000-03-01'", 1),
        ] {
            let plan = session.sql(sql).await?.create_physical_plan().await?;
            let converted = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(
                converted.iter().map(RecordBatch::num_rows).sum::<usize>(),
                rows,
                "{sql}"
            );

            for (fault, message) in [
                (AdapterFault::DropKey, "lost the internal rebase file key"),
                (AdapterFault::UnknownKey, "has no classified file"),
                (AdapterFault::Bypass, "without calendar rebasing"),
            ] {
                let faulty = inject_adapter_fault(Arc::clone(&plan), fault)?;
                let err = collect(faulty, session.task_ctx())
                    .await
                    .expect_err(&format!("{fault:?} must not return raw values: {sql}"))
                    .to_string();
                assert!(err.contains(message), "{fault:?}: {sql}: {err}");
            }
        }
        Ok(())
    }

    /// Fault injection for deletion vector scans: the scan stream converts nothing.
    #[tokio::test]
    async fn test_spark_legacy_deletion_vector_scan_fails_when_conversion_is_skipped() -> TestResult
    {
        let (_dir, table) =
            legacy_deletion_vector_table(vec![RAW_DAY, RAW_DAY], 1, r#"{"numRecords":2}"#, false)
                .await?;
        let session = SessionContext::new();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql("SELECT CAST(d AS STRING) FROM legacy_dv")
            .await?
            .create_physical_plan()
            .await?;
        let control = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_eq!(control.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

        let faulty = plan
            .transform_up(|node| {
                Ok(match node.downcast_ref::<exec::DeltaScanExec>() {
                    Some(scan) => datafusion::common::tree_node::Transformed::yes(Arc::new(
                        scan.clone().with_skipped_decoded_rebase(),
                    )
                        as Arc<dyn ExecutionPlan>),
                    None => datafusion::common::tree_node::Transformed::no(node),
                })
            })?
            .data;
        let err = collect(faulty, session.task_ctx())
            .await
            .expect_err("a skipped conversion must not return raw values")
            .to_string();
        assert!(err.contains("without calendar rebasing"), "{err}");
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_datetime_rebase_through_table_provider() -> TestResult {
        let fixture = spark_legacy_rebase_fixture().await?;
        let session = fixture.session(&Default::default())?;
        let batches = session
            .sql("SELECT * FROM legacy_rebase ORDER BY kind, d NULLS LAST")
            .await?
            .collect()
            .await?;
        let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;

        let expected_days = [
            Some(-719_162),
            Some(-354_226),
            Some(-171_664),
            Some(-141_438),
            Some(-141_427),
            Some(0),
            Some(20_790),
            None,
        ];
        let expected_days = expected_days
            .into_iter()
            .chain(expected_days)
            .collect::<Vec<_>>();
        assert_eq!(
            batch
                .column_by_name("d")
                .unwrap()
                .as_primitive::<arrow::datatypes::Date32Type>()
                .iter()
                .collect::<Vec<_>>(),
            expected_days
        );

        let expected_micros = [
            Some(-62_135_596_800_000_000),
            Some(-30_605_122_676_876_544),
            Some(-14_831_769_600_000_000),
            Some(-12_220_156_800_000_001),
            Some(-12_219_292_800_000_000),
            Some(0),
            Some(1_796_256_000_000_000),
            None,
        ];
        let expected_micros = expected_micros
            .into_iter()
            .chain(expected_micros)
            .collect::<Vec<_>>();
        assert_eq!(
            batch
                .column_by_name("ts")
                .unwrap()
                .as_primitive::<arrow::datatypes::TimestampMicrosecondType>()
                .iter()
                .collect::<Vec<_>>(),
            expected_micros
        );

        let expected_millis_as_micros = expected_micros
            .iter()
            .map(|value| value.map(|value| value.div_euclid(1_000) * 1_000))
            .collect::<Vec<_>>();
        assert_eq!(
            batch
                .column_by_name("ts_millis")
                .unwrap()
                .as_primitive::<arrow::datatypes::TimestampMicrosecondType>()
                .iter()
                .collect::<Vec<_>>(),
            expected_millis_as_micros
        );

        let raw_ntz = [
            Some(-62_135_769_600_000_000),
            Some(-30_604_690_676_876_544),
            Some(-14_830_992_000_000_000),
            Some(-12_219_292_800_000_001),
            Some(-12_219_292_800_000_000),
            Some(0),
            Some(1_796_256_000_000_000),
            None,
        ];
        let expected_ntz = raw_ntz.into_iter().chain(raw_ntz).collect::<Vec<_>>();
        assert_eq!(
            batch
                .column_by_name("ntz")
                .unwrap()
                .as_primitive::<arrow::datatypes::TimestampMicrosecondType>()
                .iter()
                .collect::<Vec<_>>(),
            expected_ntz
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_date_with_name_column_mapping() -> TestResult {
        use datafusion::physical_expr::expressions::{BinaryExpr, DynamicFilterPhysicalExpr, lit};
        use datafusion::physical_optimizer::{
            PhysicalOptimizerRule, filter_pushdown::FilterPushdown,
        };
        use datafusion::physical_plan::filter::FilterExec;

        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns([crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                false,
            )])
            .with_configuration([("delta.columnMapping.mode", Some("name"))])
            .await?;
        let physical_name = table
            .snapshot()?
            .schema()
            .field("d")
            .expect("logical date field")
            .physical_name(ColumnMappingMode::Name)
            .to_string();
        assert_ne!(physical_name, "d");

        let schema = Arc::new(Schema::new(vec![Field::new(
            &physical_name,
            DataType::Date32,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Date32Array::from(vec![-719_164]))])?;
        let buffer = write_arrow_test_parquet(
            &batch,
            vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
                KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
            ],
        )?;
        let fixture = upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                buffer,
                crate::kernel::Add {
                    path: "column-mapped.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await?;
        let session = fixture.session(&Default::default())?;
        let batches = session
            .sql(
                "SELECT CAST(d AS STRING) AS d FROM legacy_rebase \
                 WHERE d = DATE '0001-01-01'",
            )
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            [
                "+------------+",
                "| d          |",
                "+------------+",
                "| 0001-01-01 |",
                "+------------+",
            ],
            &batches
        );
        for pushdown in [false, true] {
            session
                .state_ref()
                .write()
                .config_mut()
                .options_mut()
                .execution
                .parquet
                .pushdown_filters = pushdown;
            for query in [
                "SELECT CAST(d AS STRING) AS d FROM legacy_rebase ORDER BY d LIMIT 1",
                "SELECT CAST(d AS STRING) AS d FROM (VALUES (DATE '0001-01-01'), (DATE '1000-01-01')) build(k) INNER JOIN legacy_rebase ON build.k = d",
            ] {
                let plan = session.sql(query).await?.create_physical_plan().await?;
                let (dynamic, _) = dynamic_filter_plan_state(&plan)?;
                assert_eq!(dynamic, 1, "{plan:?}");
                let batches = collect(plan, session.task_ctx()).await?;
                assert_batches_sorted_eq!(
                    [
                        "+------------+",
                        "| d          |",
                        "+------------+",
                        "| 0001-01-01 |",
                        "+------------+",
                    ],
                    &batches
                );
            }
            let input = session
                .sql("SELECT d FROM legacy_rebase")
                .await?
                .create_physical_plan()
                .await?;
            let column: Arc<dyn PhysicalExpr> =
                Arc::new(Column::new("d", input.schema().index_of("d")?));
            let producer = Arc::new(DynamicFilterPhysicalExpr::new(
                vec![Arc::clone(&column)],
                lit(true),
            ));
            let filtered: Arc<dyn ExecutionPlan> =
                Arc::new(FilterExec::try_new(producer.clone(), input)?);
            let plan =
                FilterPushdown::new().optimize(filtered, session.state().config().options())?;
            assert_eq!(dynamic_filter_plan_state(&plan)?, (1, true));
            producer.update(Arc::new(BinaryExpr::new(
                column,
                datafusion::logical_expr::Operator::Eq,
                lit(ScalarValue::Date32(Some(-719_162))),
            )))?;
            let batches = collect(plan, session.task_ctx()).await?;
            assert_batches_sorted_eq!(
                [
                    "+------------+",
                    "| d          |",
                    "+------------+",
                    "| 0001-01-01 |",
                    "+------------+",
                ],
                &batches
            );
        }
        Ok(())
    }

    fn dynamic_filter_plan_state(plan: &Arc<dyn ExecutionPlan>) -> TestResult<(usize, bool)> {
        use datafusion::physical_expr::{DynamicFilterTracking, utils::split_conjunction};
        let mut dynamic = 0;
        let mut retained = false;
        plan.apply(|node| {
            retained |= node
                .downcast_ref::<datafusion::physical_plan::filter::FilterExec>()
                .is_some();
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some((_, source)) = source.downcast_to_file_source::<ParquetSource>()
                && let Some(predicate) = source.filter()
            {
                dynamic += split_conjunction(&predicate)
                    .iter()
                    .filter(|expr| DynamicFilterTracking::classify(expr).contains_dynamic_filter())
                    .count();
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        Ok((dynamic, retained))
    }

    #[tokio::test]
    async fn test_dynamic_filter_guard_column_mapping_prunes_row_groups() -> TestResult {
        use serde_json::json;

        let table = crate::DeltaTable::new_in_memory();
        let log_store = table.log_store();
        let store = log_store.object_store();
        let arrow_field = |name: &str, data_type: DataType, id: i32| {
            Field::new(name, data_type, true).with_metadata(std::collections::HashMap::from([(
                parquet::arrow::PARQUET_FIELD_ID_META_KEY.into(),
                id.to_string(),
            )]))
        };
        let inner = Arc::new(arrow_field("storage_inner", DataType::Int64, 4));
        let schema = Arc::new(Schema::new(vec![
            arrow_field("storage_b", DataType::Int64, 2),
            arrow_field("b", DataType::Int64, 1),
            arrow_field(
                "storage_payload",
                DataType::Struct(vec![Arc::clone(&inner)].into()),
                3,
            ),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..4000).map(|value| -value))),
                Arc::new(Int64Array::from_iter_values(0..4000)),
                Arc::new(StructArray::from(vec![(
                    inner,
                    Arc::new(Int64Array::from_iter_values(100..4100)) as ArrayRef,
                )])),
            ],
        )?;
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), schema, Some(properties))?;
        writer.write(&batch)?;
        let bytes = writer.into_inner()?;
        let field = |name: &str, data_type: serde_json::Value, id: i32, physical: &str| {
            json!({
                "name": name, "type": data_type, "nullable": true,
                "metadata": {"delta.columnMapping.id": id, "delta.columnMapping.physicalName": physical}
            })
        };
        let logical = json!({"type":"struct", "fields":[
            field("a", json!("long"), 1, "b"),
            field("b", json!("long"), 2, "storage_b"),
            field("payload", json!({"type":"struct","fields":[field("inner", json!("long"), 4, "storage_inner")]}), 3, "storage_payload"),
            field("p", json!("long"), 5, "storage_p"),
        ]});
        let actions = [
            json!({"protocol":{"minReaderVersion":2,"minWriterVersion":5}}),
            json!({"metaData":{
                "id":"7dfc0000-0000-0000-0000-000000000001", "format":{"provider":"parquet","options":{}},
                "schemaString":logical.to_string(), "partitionColumns":["p"],
                "configuration":{"delta.columnMapping.mode":"name","delta.columnMapping.maxColumnId":"5"}
            }}),
            json!({"add":{"path":"ranges.parquet","partitionValues":{"storage_p":"7"},"size":bytes.len(),"modificationTime":0,"dataChange":true}}),
        ];
        store
            .put(&Path::from("ranges.parquet"), bytes.into())
            .await?;
        let log = actions
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        store
            .put(
                &Path::from("_delta_log/00000000000000000000.json"),
                log.into_bytes().into(),
            )
            .await?;
        let snapshot = Snapshot::try_new(&log_store, None).await?;
        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::builder()
            .with_snapshot(snapshot.clone())
            .with_log_store(Arc::clone(&log_store))
            .await?;
        let fixture = SparkLegacyRebaseFixture {
            provider,
            store_url: log_store.root_url().clone(),
            store,
            snapshot,
            log_store,
        };
        for pushdown in [false, true] {
            let session = fixture.session(&std::collections::HashMap::from([
                (
                    "datafusion.execution.parquet.pushdown_filters".into(),
                    pushdown.to_string(),
                ),
                ("datafusion.execution.target_partitions".into(), "1".into()),
                ("datafusion.execution.batch_size".into(), "64".into()),
                (
                    "datafusion.optimizer.repartition_joins".into(),
                    "false".into(),
                ),
            ]))?;
            let nested = session.sql(r#"SELECT payload.inner AS "inner" FROM legacy_rebase ORDER BY payload.inner DESC LIMIT 2"#).await?.create_physical_plan().await?;
            assert_eq!(dynamic_filter_plan_state(&nested)?.0, 1);
            let batches = collect(nested, session.task_ctx()).await?;
            assert_batches_sorted_eq!(
                [
                    "+-------+",
                    "| inner |",
                    "+-------+",
                    "| 4098  |",
                    "| 4099  |",
                    "+-------+"
                ],
                &batches
            );
            let collision = session.sql("SELECT a, b, payload.inner AS nested, CAST(p AS BIGINT) AS part FROM legacy_rebase WHERE a >= 3998 ORDER BY a").await?.collect().await?;
            assert_batches_sorted_eq!(
                [
                    "+------+-------+--------+------+",
                    "| a    | b     | nested | part |",
                    "+------+-------+--------+------+",
                    "| 3998 | -3998 | 4098   | 7    |",
                    "| 3999 | -3999 | 4099   | 7    |",
                    "+------+-------+--------+------+",
                ],
                &collision
            );
            let topk = session
                .sql("SELECT a FROM legacy_rebase ORDER BY a LIMIT 2")
                .await?
                .create_physical_plan()
                .await?;
            assert_eq!(dynamic_filter_plan_state(&topk)?.0, 1);
            let batches = collect(Arc::clone(&topk), session.task_ctx()).await?;
            assert_batches_sorted_eq!(
                ["+---+", "| a |", "+---+", "| 0 |", "| 1 |", "+---+"],
                &batches
            );
            let plan = session.sql("SELECT a FROM (VALUES (CAST(3998 AS BIGINT)), (CAST(3999 AS BIGINT))) build(k) INNER JOIN legacy_rebase ON build.k = a")
                .await?.create_physical_plan().await?;
            assert_eq!(dynamic_filter_plan_state(&plan)?.0, 1);
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_batches_sorted_eq!(
                [
                    "+------+", "| a    |", "+------+", "| 3998 |", "| 3999 |", "+------+"
                ],
                &batches
            );
            let mut groups = 0;
            let mut rows = 0;
            for predicate_plan in [&topk, &plan] {
                predicate_plan.apply(|node| {
                    if let Some(metrics) = node.metrics() {
                        groups += metrics
                            .sum_by_name("row_groups_pruned_dynamic_filter")
                            .map(|value| value.as_usize())
                            .unwrap_or_default();
                        rows += metrics
                            .sum_by_name("pushdown_rows_pruned")
                            .map(|value| value.as_usize())
                            .unwrap_or_default();
                    }
                    Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
                })?;
            }
            assert!(groups > 0, "dynamic row-group pruning did not run");
            if pushdown {
                assert!(rows > 0);
            } else {
                assert_eq!(rows, 0);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_date_across_schema_evolution() -> TestResult {
        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns([crate::kernel::StructField::new(
                "id",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Long),
                false,
            )])
            .await?;
        let old_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let old_batch =
            RecordBatch::try_new(old_schema, vec![Arc::new(Int64Array::from(vec![1_i64]))])?;
        let old_buffer = write_arrow_test_parquet(
            &old_batch,
            vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
                KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
            ],
        )?;
        upload_commit_provider_fixture(
            &table,
            log_store.clone(),
            [(
                old_buffer,
                crate::kernel::Add {
                    path: "before-evolution.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await?;

        let evolved = crate::operations::add_column::AddColumnBuilder::new(log_store.clone(), None)
            .with_fields([crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            )])
            .await?;
        let new_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d", DataType::Date32, true),
        ]));
        let new_batch = RecordBatch::try_new(
            new_schema,
            vec![
                Arc::new(Int64Array::from(vec![2_i64])),
                Arc::new(Date32Array::from(vec![Some(-719_164)])),
            ],
        )?;
        let new_buffer = write_arrow_test_parquet(
            &new_batch,
            vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new("org.apache.spark.legacyDateTime".into(), Some("".into())),
                KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
            ],
        )?;
        let fixture = upload_commit_provider_fixture(
            &evolved,
            log_store,
            [(
                new_buffer,
                crate::kernel::Add {
                    path: "after-evolution.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await?;
        let session = fixture.session(&Default::default())?;

        let all = session
            .sql("SELECT id, CAST(d AS STRING) AS d FROM legacy_rebase ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            [
                "+----+------------+",
                "| id | d          |",
                "+----+------------+",
                "| 1  |            |",
                "| 2  | 0001-01-01 |",
                "+----+------------+",
            ],
            &all
        );

        let missing = session
            .sql("SELECT id FROM legacy_rebase WHERE d IS NULL")
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(["+----+", "| id |", "+----+", "| 1  |", "+----+"], &missing);
        let present = session
            .sql("SELECT id FROM legacy_rebase WHERE d = DATE '0001-01-01'")
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(["+----+", "| id |", "+----+", "| 2  |", "+----+"], &present);
        Ok(())
    }

    /// A Spark LEGACY file whose `d` and `ts` columns hold `rows` copies of one raw value, with
    /// Delta-log statistics that have `min == max` (the logical, proleptic value). DataFusion
    /// substitutes such a column with a constant taken from those statistics whenever a filter
    /// makes the scan carry per-file column statistics. The constant is already logical, so it
    /// must not be rebased again.
    ///
    /// The raw date `-354_221` is Julian 1000-03-06 and reads as 1000-03-01 once rebased. The
    /// raw timestamp is the same instant of day, 01:02:03.123, on that Julian date.
    async fn constant_legacy_fixture(
        rows: usize,
        date_partition: bool,
    ) -> TestResult<SparkLegacyRebaseFixture> {
        const MICROS_PER_DAY: i64 = 86_400_000_000;
        let raw_micros = -354_221 * MICROS_PER_DAY + 3_723_123_000;
        let mut columns = vec![
            crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            ),
            crate::kernel::StructField::new(
                "ts",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Timestamp),
                true,
            ),
        ];
        let mut partition_columns = Vec::new();
        if date_partition {
            columns.push(crate::kernel::StructField::new(
                "p",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            ));
            partition_columns.push("p");
        }
        let (table, log_store) = create_provider_fixture_table(columns, &partition_columns).await?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Date32, true),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Date32Array::from(vec![-354_221; rows])),
                Arc::new(
                    TimestampMicrosecondArray::from(vec![raw_micros; rows]).with_timezone("UTC"),
                ),
            ],
        )?;
        let metadata = vec![
            KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
            KeyValue::new(
                "org.apache.spark.legacyDateTime".into(),
                Some(String::new()),
            ),
            KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
        ];
        let stat = r#"{"d":"1000-03-01","ts":"1000-03-01T01:02:03.123Z"}"#;
        upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                write_arrow_test_parquet(&batch, metadata)?,
                crate::kernel::Add {
                    path: "constant-legacy.parquet".into(),
                    data_change: true,
                    partition_values: if date_partition {
                        std::collections::HashMap::from([(
                            "p".to_string(),
                            Some("1000-03-01".to_string()),
                        )])
                    } else {
                        Default::default()
                    },
                    stats: Some(format!(
                        r#"{{"numRecords":{rows},"minValues":{stat},"maxValues":{stat},"nullCount":{{"d":0,"ts":0}}}}"#
                    )),
                    ..Default::default()
                },
            )],
        )
        .await
    }

    async fn sql_rows(session: &SessionContext, sql: &str) -> TestResult<Vec<Vec<String>>> {
        let mut rows = Vec::new();
        for batch in session.sql(sql).await?.collect().await? {
            for row in 0..batch.num_rows() {
                rows.push(
                    batch
                        .columns()
                        .iter()
                        .map(|column| arrow::util::display::array_value_to_string(column, row))
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
        }
        Ok(rows)
    }

    const CONSTANT_LEGACY_TS: &str = "1000-03-01T01:02:03.123Z";
    // The corrected instant, and the raw (unrebased) one five days later.
    const CONSTANT_LEGACY_TS_MICROS: i64 = -354_226 * 86_400_000_000 + 3_723_123_000;
    const CONSTANT_LEGACY_RAW_TS_MICROS: i64 = -354_221 * 86_400_000_000 + 3_723_123_000;

    async fn assert_constant_legacy_values_are_rebased_once(rows: usize) -> TestResult {
        let fixture = constant_legacy_fixture(rows, false).await?;
        let session = fixture.session(&Default::default())?;
        let expected = vec![vec!["1000-03-01".to_string(), CONSTANT_LEGACY_TS.to_string()]; rows];
        let ts_eq = format!("ts = to_timestamp_micros({CONSTANT_LEGACY_TS_MICROS})");
        let raw_ts_eq = format!("ts = to_timestamp_micros({CONSTANT_LEGACY_RAW_TS_MICROS})");
        for filter in [
            "d = DATE '1000-03-01'",
            "d < DATE '2000-01-01'",
            "d IS NOT NULL",
            ts_eq.as_str(),
            "ts < to_timestamp_micros(0)",
            "ts IS NOT NULL",
            "d = DATE '1000-03-01' AND ts IS NOT NULL",
        ] {
            assert_eq!(
                sql_rows(
                    &session,
                    &format!("SELECT d, ts FROM legacy_rebase WHERE {filter}")
                )
                .await?,
                expected,
                "filter: {filter}"
            );
        }
        // The raw Julian value is not a logical value of this table.
        for filter in ["d = DATE '1000-03-06'", raw_ts_eq.as_str()] {
            assert!(
                sql_rows(
                    &session,
                    &format!("SELECT d, ts FROM legacy_rebase WHERE {filter}")
                )
                .await?
                .is_empty(),
                "filter: {filter}"
            );
        }
        // Without a filter the scan has no per-file column statistics at all.
        assert_eq!(
            sql_rows(&session, "SELECT d, ts FROM legacy_rebase").await?,
            expected
        );
        Ok(())
    }

    /// Unmarked (CORRECTED) files must keep DataFusion's constant folding: a column whose Delta-log
    /// statistics have `min == max` is not read from the file at all.
    #[tokio::test]
    async fn test_unmarked_file_keeps_stats_constant_folding() -> TestResult {
        let (table, log_store) = create_provider_fixture_table(
            vec![crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            )],
            &[],
        )
        .await?;
        let rows = 20_000;
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, true)])),
            vec![Arc::new(Date32Array::from(vec![18_262; rows]))],
        )?;
        let fixture = upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                write_arrow_test_parquet(&batch, vec![])?,
                crate::kernel::Add {
                    path: "corrected.parquet".into(),
                    data_change: true,
                    stats: Some(format!(
                        r#"{{"numRecords":{rows},"minValues":{{"d":"2020-01-01"}},"maxValues":{{"d":"2020-01-01"}},"nullCount":{{"d":0}}}}"#
                    )),
                    ..Default::default()
                },
            )],
        )
        .await?;
        let session = fixture.session(&Default::default())?;
        let plan = session
            .sql("SELECT d FROM legacy_rebase WHERE d = DATE '2020-01-01'")
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            rows
        );

        let mut bytes_scanned = None;
        plan.apply(|node| {
            if node.downcast_ref::<DataSourceExec>().is_some() {
                bytes_scanned = node
                    .metrics()
                    .and_then(|metrics| metrics.sum_by_name("bytes_scanned"))
                    .map(|metric| metric.as_usize());
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        assert_eq!(
            bytes_scanned,
            Some(0),
            "the constant column must be folded, not read from the file"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_single_row_file_is_rebased_once_under_filters() -> TestResult {
        assert_constant_legacy_values_are_rebased_once(1).await
    }

    #[tokio::test]
    async fn test_spark_legacy_all_equal_rows_are_rebased_once_under_filters() -> TestResult {
        assert_constant_legacy_values_are_rebased_once(5).await
    }

    #[tokio::test]
    async fn test_spark_legacy_date_partition_value_is_not_rebased() -> TestResult {
        let fixture = constant_legacy_fixture(2, true).await?;
        let session = fixture.session(&Default::default())?;
        let expected = vec![
            vec![
                "1000-03-01".to_string(),
                "1000-03-01".to_string(),
                CONSTANT_LEGACY_TS.to_string()
            ];
            2
        ];
        for filter in [
            "true",
            "p = DATE '1000-03-01'",
            "p < DATE '2000-01-01'",
            "p IS NOT NULL",
            "p = DATE '1000-03-01' AND d = DATE '1000-03-01'",
            "d = DATE '1000-03-01'",
        ] {
            assert_eq!(
                sql_rows(
                    &session,
                    &format!("SELECT p, d, ts FROM legacy_rebase WHERE {filter}")
                )
                .await?,
                expected,
                "filter: {filter}"
            );
        }
        assert!(
            sql_rows(
                &session,
                "SELECT p, d, ts FROM legacy_rebase WHERE p = DATE '1000-03-06'"
            )
            .await?
            .is_empty()
        );
        Ok(())
    }

    /// A data file of the two-column table `d: DATE, ts: TIMESTAMP` that
    /// [`legacy_dates_fixture`] builds. A LEGACY file is marked as Spark wrote it in LEGACY mode
    /// and holds raw hybrid-calendar values; an unmarked one holds corrected values.
    struct DatesFile {
        path: &'static str,
        days: Vec<i32>,
        micros: Vec<i64>,
        legacy: bool,
        stats: Option<String>,
    }

    const MICROS_PER_DAY: i64 = 86_400_000_000;
    /// Raw Julian 1000-03-06, which Spark LEGACY rebases to proleptic 1000-03-01.
    const RAW_DAY: i32 = -354_221;
    const CORRECTED_DAY: i32 = -354_226;
    /// 01:02:03.123 UTC, plus `ms` milliseconds.
    fn time_of_day(ms: i64) -> i64 {
        3_723_123_000 + ms * 1_000
    }

    fn dates_stats(
        rows: usize,
        d: (&str, &str),
        ts: Option<(&str, &str)>,
        null_counts: bool,
    ) -> String {
        let mut min = format!(r#""d":"{}""#, d.0);
        let mut max = format!(r#""d":"{}""#, d.1);
        let mut nulls = r#""d":0"#.to_string();
        if let Some((lo, hi)) = ts {
            min.push_str(&format!(r#","ts":"{lo}""#));
            max.push_str(&format!(r#","ts":"{hi}""#));
            nulls.push_str(r#","ts":0"#);
        }
        let nulls = if null_counts {
            format!(r#","nullCount":{{{nulls}}}"#)
        } else {
            String::new()
        };
        format!(r#"{{"numRecords":{rows},"minValues":{{{min}}},"maxValues":{{{max}}}{nulls}}}"#)
    }

    async fn legacy_dates_fixture(files: Vec<DatesFile>) -> TestResult<SparkLegacyRebaseFixture> {
        let (table, log_store) = create_provider_fixture_table(
            vec![
                crate::kernel::StructField::new(
                    "d",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                    true,
                ),
                crate::kernel::StructField::new(
                    "ts",
                    crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Timestamp),
                    true,
                ),
            ],
            &[],
        )
        .await?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Date32, true),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]));
        let mut adds = Vec::new();
        for file in files {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Date32Array::from(file.days)),
                    Arc::new(TimestampMicrosecondArray::from(file.micros).with_timezone("UTC")),
                ],
            )?;
            let metadata = if file.legacy {
                vec![
                    KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                    KeyValue::new(
                        "org.apache.spark.legacyDateTime".into(),
                        Some(String::new()),
                    ),
                    KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
                ]
            } else {
                Vec::new()
            };
            adds.push((
                write_arrow_test_parquet(&batch, metadata)?,
                crate::kernel::Add {
                    path: file.path.into(),
                    data_change: true,
                    stats: file.stats,
                    ..Default::default()
                },
            ));
        }
        upload_commit_provider_fixture(&table, log_store, adds).await
    }

    /// (v) One table with a LEGACY file and a CORRECTED unmarked file that both carry constant
    /// log statistics. DataFusion substitutes the logical constant in each; only the decoded
    /// values of the LEGACY file may be converted.
    #[tokio::test]
    async fn test_spark_legacy_and_corrected_files_with_constant_stats() -> TestResult {
        let stats = dates_stats(1, ("1000-03-01", "1000-03-01"), None, true);
        let fixture = legacy_dates_fixture(vec![
            DatesFile {
                path: "a-legacy.parquet",
                days: vec![RAW_DAY],
                micros: vec![i64::from(RAW_DAY) * MICROS_PER_DAY + time_of_day(0)],
                legacy: true,
                stats: Some(stats.clone()),
            },
            DatesFile {
                path: "b-corrected.parquet",
                days: vec![CORRECTED_DAY],
                micros: vec![i64::from(CORRECTED_DAY) * MICROS_PER_DAY + time_of_day(0)],
                legacy: false,
                stats: Some(stats),
            },
        ])
        .await?;
        let session = fixture.session(&Default::default())?;
        let expected = vec![vec!["1000-03-01".to_string(), CONSTANT_LEGACY_TS.to_string()]; 2];
        for filter in [
            "d = DATE '1000-03-01'",
            "d < DATE '2000-01-01'",
            "d IS NOT NULL",
            "d >= DATE '1000-03-01' AND d <= DATE '1000-03-01'",
            "true",
        ] {
            assert_eq!(
                sql_rows(
                    &session,
                    &format!("SELECT d, ts FROM legacy_rebase WHERE {filter}")
                )
                .await?,
                expected,
                "filter: {filter}"
            );
        }
        assert!(
            sql_rows(
                &session,
                "SELECT d FROM legacy_rebase WHERE d = DATE '1000-03-06'"
            )
            .await?
            .is_empty()
        );
        Ok(())
    }

    /// (vi) One LEGACY file whose date column is constant (so DataFusion substitutes it) and whose
    /// timestamp column varies (so it is decoded): each is converted exactly once.
    #[tokio::test]
    async fn test_spark_legacy_file_with_constant_date_and_varying_timestamp() -> TestResult {
        let raw_ts = |ms| i64::from(RAW_DAY) * MICROS_PER_DAY + time_of_day(ms);
        let corrected_ts = |ms| i64::from(CORRECTED_DAY) * MICROS_PER_DAY + time_of_day(ms);
        let fixture = legacy_dates_fixture(vec![DatesFile {
            path: "legacy.parquet",
            days: vec![RAW_DAY; 3],
            micros: vec![raw_ts(0), raw_ts(1), raw_ts(2)],
            legacy: true,
            stats: Some(dates_stats(
                3,
                ("1000-03-01", "1000-03-01"),
                Some(("1000-03-01T01:02:03.123Z", "1000-03-01T01:02:03.125Z")),
                true,
            )),
        }])
        .await?;
        let session = fixture.session(&Default::default())?;
        let row = |ms: i64| {
            vec![
                "1000-03-01".to_string(),
                format!("1000-03-01T01:02:03.{}Z", 123 + ms),
            ]
        };
        let upper = corrected_ts(1);
        for (filter, expected) in [
            (
                "d = DATE '1000-03-01'".to_string(),
                vec![row(0), row(1), row(2)],
            ),
            (
                format!("d = DATE '1000-03-01' AND ts <= to_timestamp_micros({upper})"),
                vec![row(0), row(1)],
            ),
            (format!("ts = to_timestamp_micros({upper})"), vec![row(1)]),
            (
                "d IS NOT NULL AND ts < to_timestamp_micros(0)".to_string(),
                vec![row(0), row(1), row(2)],
            ),
        ] {
            assert_eq!(
                sql_rows(
                    &session,
                    &format!("SELECT d, ts FROM legacy_rebase WHERE {filter} ORDER BY ts")
                )
                .await?,
                expected,
                "filter: {filter}"
            );
        }
        Ok(())
    }

    /// (vii) A column-mapped table (name mode) whose log statistics, keyed by the physical column
    /// name, make the date a constant.
    #[tokio::test]
    async fn test_spark_legacy_date_with_name_column_mapping_and_constant_stats() -> TestResult {
        let store_url = Url::parse("memory:///")?;
        let log_store =
            crate::logstore::logstore_for(&store_url, crate::logstore::StorageConfig::default())?;
        let table = crate::operations::create::CreateBuilder::new()
            .with_log_store(log_store.clone())
            .with_columns([crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            )])
            .with_configuration([("delta.columnMapping.mode", Some("name"))])
            .await?;
        let physical_name = table
            .snapshot()?
            .schema()
            .field("d")
            .expect("logical date field")
            .physical_name(ColumnMappingMode::Name)
            .to_string();
        assert_ne!(physical_name, "d");
        let schema = Arc::new(Schema::new(vec![Field::new(
            &physical_name,
            DataType::Date32,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Date32Array::from(vec![RAW_DAY, RAW_DAY]))],
        )?;
        let fixture = upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                write_arrow_test_parquet(
                    &batch,
                    vec![
                        KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                        KeyValue::new(
                            "org.apache.spark.legacyDateTime".into(),
                            Some(String::new()),
                        ),
                        KeyValue::new("org.apache.spark.timeZone".into(), Some("UTC".into())),
                    ],
                )?,
                crate::kernel::Add {
                    path: "column-mapped.parquet".into(),
                    data_change: true,
                    stats: Some(format!(
                        r#"{{"numRecords":2,"minValues":{{"{physical_name}":"1000-03-01"}},"maxValues":{{"{physical_name}":"1000-03-01"}},"nullCount":{{"{physical_name}":0}}}}"#
                    )),
                    ..Default::default()
                },
            )],
        )
        .await?;
        let session = fixture.session(&Default::default())?;
        for filter in [
            "d = DATE '1000-03-01'",
            "d < DATE '2000-01-01'",
            "d IS NOT NULL",
        ] {
            assert_eq!(
                sql_rows(
                    &session,
                    &format!("SELECT d FROM legacy_rebase WHERE {filter}")
                )
                .await?,
                vec![vec!["1000-03-01".to_string()]; 2],
                "filter: {filter}"
            );
        }
        assert!(
            sql_rows(
                &session,
                "SELECT d FROM legacy_rebase WHERE d = DATE '1000-03-06'"
            )
            .await?
            .is_empty()
        );
        Ok(())
    }

    /// (viii) The same LEGACY data, with log statistics that make DataFusion substitute a
    /// constant for `d` and with statistics that do not. The values are right either way, so the
    /// conversion does not depend on DataFusion's substitution rule. `bytes_scanned` shows which
    /// case each is: a substituted column is not read from the file.
    #[tokio::test]
    async fn test_spark_legacy_values_do_not_depend_on_constant_substitution() -> TestResult {
        let exact = dates_stats(3, ("1000-03-01", "1000-03-01"), None, true);
        let cases = [
            ("exact min == max, exact null count 0", exact.clone(), true),
            (
                "absent null count",
                dates_stats(3, ("1000-03-01", "1000-03-01"), None, false),
                false,
            ),
            (
                "min != max",
                dates_stats(3, ("1000-02-01", "1000-04-01"), None, true),
                false,
            ),
            ("no statistics", String::new(), false),
        ];
        for (name, stats, substituted) in cases {
            let fixture = legacy_dates_fixture(vec![DatesFile {
                path: "legacy.parquet",
                days: vec![RAW_DAY; 3],
                micros: vec![i64::from(RAW_DAY) * MICROS_PER_DAY + time_of_day(0); 3],
                legacy: true,
                stats: (!stats.is_empty()).then_some(stats),
            }])
            .await?;
            let session = fixture.session(&Default::default())?;
            let plan = session
                .sql("SELECT d FROM legacy_rebase WHERE d = DATE '1000-03-01'")
                .await?
                .create_physical_plan()
                .await?;
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(rows, 3, "{name}");
            for batch in &batches {
                assert!(
                    batch
                        .column(0)
                        .as_primitive::<arrow::datatypes::Date32Type>()
                        .iter()
                        .all(|day| day == Some(CORRECTED_DAY)),
                    "{name}"
                );
            }
            let mut bytes_scanned = None;
            plan.apply(|node| {
                if node.downcast_ref::<DataSourceExec>().is_some() {
                    bytes_scanned = node
                        .metrics()
                        .and_then(|metrics| metrics.sum_by_name("bytes_scanned"))
                        .map(|metric| metric.as_usize());
                }
                Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
            })?;
            assert_eq!(
                bytes_scanned == Some(0),
                substituted,
                "{name}: bytes_scanned = {bytes_scanned:?}"
            );
        }
        Ok(())
    }

    /// (ix) Temporal TopK over LEGACY and CORRECTED files, in both file orders, both sort
    /// directions and with row filters pushed down. The raw and the rebased order differ.
    #[tokio::test]
    async fn test_temporal_topk_asc_and_desc_over_mixed_files() -> TestResult {
        for reverse_file_order in [false, true] {
            let fixture = discriminating_topk_fixture(reverse_file_order).await?;
            let overrides = std::collections::HashMap::from([
                ("datafusion.execution.target_partitions".into(), "1".into()),
                ("datafusion.execution.parquet.pruning".into(), "true".into()),
                (
                    "datafusion.execution.parquet.pushdown_filters".into(),
                    "true".into(),
                ),
                (
                    "datafusion.execution.parquet.enable_page_index".into(),
                    "true".into(),
                ),
            ]);
            let session = fixture.session(&overrides)?;
            let row = |kind: &str, date: &str| vec![kind.to_string(), date.to_string()];
            let corrected_a = row("corrected-a", "0000-12-31");
            let corrected_z = row("corrected-z", "0000-12-31");
            let legacy = row("legacy", "0001-01-01");
            for (order, limit, expected) in [
                ("d ASC, kind ASC", 1, vec![corrected_a.clone()]),
                (
                    "d ASC, kind ASC",
                    3,
                    vec![corrected_a.clone(), corrected_z.clone(), legacy.clone()],
                ),
                ("d DESC, kind ASC", 1, vec![legacy.clone()]),
                (
                    "d DESC, kind ASC",
                    3,
                    vec![legacy.clone(), corrected_a.clone(), corrected_z.clone()],
                ),
            ] {
                let sql = format!(
                    "SELECT kind, CAST(d AS STRING) AS date_string FROM legacy_rebase \
                     ORDER BY {order} LIMIT {limit}"
                );
                assert_eq!(
                    sql_rows(&session, &sql).await?,
                    expected,
                    "reverse_file_order={reverse_file_order}: {sql}"
                );
            }
        }
        Ok(())
    }

    /// Every Parquet pruning feature on at once, over LEGACY files whose raw footer statistics,
    /// page index and bloom filters disagree with the logical values. No matching row may be
    /// pruned or filtered out, and no raw value may match.
    #[tokio::test]
    async fn test_spark_legacy_rows_survive_all_parquet_pruning_at_once() -> TestResult {
        let (table, log_store) = create_provider_fixture_table(
            vec![crate::kernel::StructField::new(
                "d",
                crate::kernel::DataType::Primitive(crate::kernel::PrimitiveType::Date),
                true,
            )],
            &[],
        )
        .await?;
        let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, true)]));
        // Raw -719_164 is 0001-01-01 rebased; raw -354_221 is 1000-03-01.
        let raw_days = vec![Some(-719_164), Some(-354_221), Some(0), Some(20_790), None];
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Date32Array::from(raw_days))],
        )?;
        let properties = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![
                KeyValue::new("org.apache.spark.version".into(), Some("4.2.0".into())),
                KeyValue::new(
                    "org.apache.spark.legacyDateTime".into(),
                    Some(String::new()),
                ),
            ]))
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_bloom_filter_enabled(true)
            .set_max_row_group_row_count(Some(1))
            .set_data_page_row_count_limit(1)
            .build();
        let mut bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(properties))?;
        writer.write(&batch)?;
        writer.close()?;
        let fixture = upload_commit_provider_fixture(
            &table,
            log_store,
            [(
                bytes,
                crate::kernel::Add {
                    path: "legacy.parquet".into(),
                    data_change: true,
                    ..Default::default()
                },
            )],
        )
        .await?;
        let overrides = std::collections::HashMap::from(
            [
                "datafusion.execution.parquet.pruning",
                "datafusion.execution.parquet.enable_page_index",
                "datafusion.execution.parquet.pushdown_filters",
                "datafusion.execution.parquet.reorder_filters",
                "datafusion.execution.parquet.bloom_filter_on_read",
            ]
            .map(|key| (key.to_string(), "true".to_string())),
        );
        let session = fixture.session(&overrides)?;
        let one = |date: &str| vec![vec![date.to_string()]];
        for (filter, expected) in [
            ("d = DATE '0001-01-01'", one("0001-01-01")),
            ("d = DATE '1000-03-01'", one("1000-03-01")),
            (
                "d IN (DATE '0001-01-01', DATE '1000-03-01')",
                vec![
                    vec!["0001-01-01".to_string()],
                    vec!["1000-03-01".to_string()],
                ],
            ),
            (
                "d < DATE '1000-03-02'",
                vec![
                    vec!["0001-01-01".to_string()],
                    vec!["1000-03-01".to_string()],
                ],
            ),
            (
                "d BETWEEN DATE '1000-03-01' AND DATE '1970-01-01'",
                vec![
                    vec!["1000-03-01".to_string()],
                    vec!["1970-01-01".to_string()],
                ],
            ),
            (
                "d = DATE '0001-01-01' OR d = DATE '1970-01-01'",
                vec![
                    vec!["0001-01-01".to_string()],
                    vec!["1970-01-01".to_string()],
                ],
            ),
            (
                "NOT (d = DATE '0001-01-01') AND d < DATE '1970-01-02'",
                vec![
                    vec!["1000-03-01".to_string()],
                    vec!["1970-01-01".to_string()],
                ],
            ),
            ("d IS NULL", vec![vec!["NULL".to_string()]]),
        ] {
            let sql = format!(
                "SELECT COALESCE(CAST(d AS STRING), 'NULL') FROM legacy_rebase WHERE {filter} ORDER BY 1"
            );
            let mut expected = expected;
            expected.sort();
            assert_eq!(
                sql_rows(&session, &sql).await?,
                expected,
                "filter: {filter}"
            );
        }
        // The raw hybrid-calendar values must not match.
        for raw in ["0000-12-30", "1000-03-06"] {
            assert!(
                sql_rows(
                    &session,
                    &format!("SELECT d FROM legacy_rebase WHERE d = DATE '{raw}'")
                )
                .await?
                .is_empty(),
                "raw {raw} matched"
            );
        }
        Ok(())
    }

    /// `files` LEGACY files of three rows each. Even ones hold one raw date and have exact constant
    /// log statistics for it; odd ones hold three different raw dates and none. Returns the
    /// expected logical `d` values, sorted.
    async fn many_legacy_files(
        files: usize,
    ) -> TestResult<(SparkLegacyRebaseFixture, Vec<Vec<String>>)> {
        let mut datas = Vec::new();
        let mut expected = Vec::new();
        for index in 0..files {
            let constant = index % 2 == 0;
            // Raw -719_164 reads as 0001-01-01 and raw -354_221 as 1000-03-01.
            let days = if constant {
                vec![RAW_DAY; 3]
            } else {
                vec![-719_164, RAW_DAY, 0]
            };
            expected.extend(days.iter().map(|day| {
                vec![
                    match *day {
                        -719_164 => "0001-01-01",
                        RAW_DAY => "1000-03-01",
                        _ => "1970-01-01",
                    }
                    .to_string(),
                ]
            }));
            datas.push(DatesFile {
                path: Box::leak(format!("legacy-{index:03}.parquet").into_boxed_str()),
                micros: days
                    .iter()
                    .map(|day| i64::from(*day) * MICROS_PER_DAY)
                    .collect(),
                days,
                legacy: true,
                stats: constant.then(|| {
                    dates_stats(3, ("1000-03-01", "1000-03-01"), None, true)
                        .replace(r#","ts":0"#, "")
                }),
            });
        }
        expected.sort();
        Ok((legacy_dates_fixture(datas).await?, expected))
    }

    /// A fresh execution of `plan`, as DataFusion re-runs a plan (a recursive query does): every
    /// node is reset, so the scans get new queues of files. The reader factories, expression
    /// adapters and everything else in the plan are the same ones, so two such copies running at
    /// once share all that the guard might wrongly share.
    fn rerun(plan: &Arc<dyn ExecutionPlan>) -> TestResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::clone(plan)
            .transform_up(|node| {
                Ok(datafusion::common::tree_node::Transformed::yes(
                    node.reset_state()?,
                ))
            })?
            .data)
    }

    fn partitions_overrides(partitions: usize) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::from([(
            "datafusion.execution.target_partitions".to_string(),
            partitions.to_string(),
        )])
    }

    /// Concurrent runs of a multi-partition scan never fail each other's coverage check. Many
    /// LEGACY files, four partitions, a repartition above the scan, and 60 runs, eight at a time,
    /// of the same plan and of fresh plans.
    #[tokio::test]
    async fn test_spark_legacy_coverage_guard_survives_concurrent_partitions() -> TestResult {
        let (fixture, expected) = many_legacy_files(16).await?;
        let session = fixture.session(&partitions_overrides(4))?;
        let sql = "SELECT CAST(d AS STRING) FROM legacy_rebase ORDER BY 1";
        let plan = session.sql(sql).await?.create_physical_plan().await?;

        // The scan really is split over partitions, and every file open is tracked.
        let mut file_groups = 0;
        let mut guards = 0;
        plan.apply(|node| {
            guards += usize::from(node.name() == "RebaseCoverageExec");
            if let Some(source) = node.downcast_ref::<DataSourceExec>()
                && let Some((config, _)) = source.downcast_to_file_source::<ParquetSource>()
            {
                file_groups = file_groups.max(config.file_groups.len());
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        assert!(file_groups >= 4, "{file_groups} file groups");
        assert_eq!(guards, 1, "one coverage guard on the scan");
        let tracked_before = rebase::TRACKED_OPENS.load(std::sync::atomic::Ordering::Relaxed);

        // A plan with a repartition runs once, so every run plans anew.
        for _ in 0..8 {
            let runs = (0..8).map(|_| {
                let session = &session;
                async move {
                    let plan = session.sql(sql).await?.create_physical_plan().await?;
                    TestResult::Ok(collect(plan, session.task_ctx()).await?)
                }
            });
            for batches in futures::future::try_join_all(runs).await? {
                assert_eq!(batches_as_rows(&batches)?, expected);
            }
        }
        let tracked =
            rebase::TRACKED_OPENS.load(std::sync::atomic::Ordering::Relaxed) - tracked_before;
        assert!(tracked >= 64 * 16, "{tracked} tracked opens");

        // One planned query, run many times at once through reset copies of the plan.
        let shared = session.sql(sql).await?.create_physical_plan().await?;
        for _ in 0..4 {
            let runs = (0..8).map(|_| {
                let plan = rerun(&shared);
                let session = &session;
                async move { TestResult::Ok(collect(plan?, session.task_ctx()).await?) }
            });
            for batches in futures::future::try_join_all(runs).await? {
                assert_eq!(batches_as_rows(&batches)?, expected);
            }
        }
        Ok(())
    }

    fn batches_as_rows(batches: &[RecordBatch]) -> TestResult<Vec<Vec<String>>> {
        let mut rows = Vec::new();
        for batch in batches {
            for row in 0..batch.num_rows() {
                rows.push(vec![arrow::util::display::array_value_to_string(
                    batch.column(0),
                    row,
                )?]);
            }
        }
        Ok(rows)
    }

    /// Legitimate early exits are not violations: a LIMIT that stops the scan (pushed into the
    /// source or not), TopK, a stream that is dropped part way, a task that is cancelled, and an
    /// earlier run that was abandoned. Opens that were planned and never finished leave tokens
    /// behind in their own run only.
    #[tokio::test]
    async fn test_spark_legacy_early_exit_and_cancellation_are_not_violations() -> TestResult {
        let (fixture, expected) = many_legacy_files(24).await?;
        let session = fixture.session(&partitions_overrides(4))?;
        let mut pushed_limit = false;
        for sql in [
            "SELECT d FROM legacy_rebase LIMIT 1",
            "SELECT d FROM legacy_rebase LIMIT 5",
            "SELECT d FROM legacy_rebase ORDER BY d LIMIT 1",
            "SELECT d FROM legacy_rebase ORDER BY d DESC LIMIT 2",
            "SELECT d FROM legacy_rebase WHERE d > DATE '1000-01-01' LIMIT 3",
        ] {
            for _ in 0..12 {
                let plan = session.sql(sql).await?.create_physical_plan().await?;
                plan.apply(|node| {
                    if let Some(source) = node.downcast_ref::<DataSourceExec>()
                        && let Some((config, _)) = source.downcast_to_file_source::<ParquetSource>()
                    {
                        pushed_limit |= config.limit.is_some();
                    }
                    Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
                })?;
                let rows: usize = collect(plan, session.task_ctx())
                    .await
                    .map_err(|err| format!("{sql}: {err}"))?
                    .iter()
                    .map(RecordBatch::num_rows)
                    .sum();
                assert!(rows >= 1, "{sql}");
            }
        }
        assert!(pushed_limit, "a LIMIT should reach the Parquet source");

        // A stream that is dropped after its first batch, and a task that is cancelled.
        let sql = "SELECT d FROM legacy_rebase";
        let plan = session.sql(sql).await?.create_physical_plan().await?;
        let mut stream = datafusion::physical_plan::execute_stream(plan, session.task_ctx())?;
        assert!(futures::StreamExt::next(&mut stream).await.is_some());
        drop(stream);
        for _ in 0..10 {
            let plan = session.sql(sql).await?.create_physical_plan().await?;
            let ctx = session.task_ctx();
            let task = tokio::spawn(async move { collect(plan, ctx).await });
            tokio::task::yield_now().await;
            task.abort();
            let _ = task.await;
        }

        // The abandoned runs do not poison a later one.
        let rows = sql_rows(
            &session,
            "SELECT CAST(d AS STRING) FROM legacy_rebase ORDER BY 1",
        )
        .await?;
        assert_eq!(rows, expected);
        Ok(())
    }

    /// Running the same physical plan again after a run that failed with an injected fault: the
    /// failed run leaves nothing behind that fails the next one. The fault hits the first LEGACY
    /// file of the first run only.
    #[tokio::test]
    async fn test_spark_legacy_plan_runs_again_after_an_injected_failure() -> TestResult {
        use crate::datafile::rebase::{AdapterFault, inject_adapter_fault_once};

        let fixture = legacy_dates_fixture(vec![DatesFile {
            path: "legacy.parquet",
            days: vec![RAW_DAY],
            micros: vec![i64::from(RAW_DAY) * MICROS_PER_DAY + time_of_day(0)],
            legacy: true,
            stats: None,
        }])
        .await?;
        // One partition, so the plan has no repartition and can run again.
        let session = fixture.session(&partitions_overrides(1))?;
        for sql in [
            "SELECT CAST(d AS STRING) FROM legacy_rebase",
            // Raw statistics would prune the file for this one: an unconverted run is silent.
            "SELECT CAST(d AS STRING) FROM legacy_rebase WHERE d = DATE '1000-03-01'",
        ] {
            for fault in [
                AdapterFault::DropKey,
                AdapterFault::UnknownKey,
                AdapterFault::Bypass,
            ] {
                let plan = session.sql(sql).await?.create_physical_plan().await?;
                let faulty = inject_adapter_fault_once(plan, fault)?;
                collect(Arc::clone(&faulty), session.task_ctx())
                    .await
                    .expect_err(&format!("{fault:?} must fail the first run: {sql}"));
                for run in 1..=3 {
                    let rows: usize = collect(rerun(&faulty)?, session.task_ctx())
                        .await
                        .map_err(|err| {
                            format!("{fault:?} run {run} after the failure: {sql}: {err}")
                        })?
                        .iter()
                        .map(RecordBatch::num_rows)
                        .sum();
                    assert_eq!(rows, 1, "{fault:?} run {run}: {sql}");
                }
            }
        }
        Ok(())
    }

    /// A fixture with one LEGACY and one CORRECTED file, read through a session whose object
    /// store counts every GET. The files are far below the default metadata size hint, so the
    /// footer tail covers each file completely: every data byte is served by the footer-tail
    /// cache of the reader, not by the store.
    async fn tail_cached_legacy_session() -> TestResult<(
        SparkLegacyRebaseFixture,
        Arc<SessionContext>,
        Arc<crate::test_utils::object_store::RequestCounters>,
    )> {
        tail_cached_legacy_session_with(&partitions_overrides(1)).await
    }

    async fn tail_cached_legacy_session_with(
        overrides: &std::collections::HashMap<String, String>,
    ) -> TestResult<(
        SparkLegacyRebaseFixture,
        Arc<SessionContext>,
        Arc<crate::test_utils::object_store::RequestCounters>,
    )> {
        let fixture = legacy_dates_fixture(vec![
            DatesFile {
                path: "legacy.parquet",
                days: vec![RAW_DAY, 0],
                micros: vec![
                    i64::from(RAW_DAY) * MICROS_PER_DAY + time_of_day(0),
                    time_of_day(1),
                ],
                legacy: true,
                stats: None,
            },
            DatesFile {
                path: "corrected.parquet",
                days: vec![CORRECTED_DAY],
                micros: vec![i64::from(CORRECTED_DAY) * MICROS_PER_DAY + time_of_day(2)],
                legacy: false,
                stats: None,
            },
        ])
        .await?;
        let counting = crate::test_utils::object_store::CountingObjectStore::new(
            Arc::clone(&fixture.store),
            std::time::Duration::ZERO,
        );
        let counters = counting.counters();
        let session = fixture.session(overrides)?;
        session
            .runtime_env()
            .register_object_store(&fixture.store_url, Arc::new(counting));
        Ok((fixture, session, counters))
    }

    fn gets_of(counters: &crate::test_utils::object_store::RequestCounters, file: &str) -> usize {
        counters
            .parquet_requests()
            .iter()
            .filter(|(path, _)| path.ends_with(file))
            .count()
    }

    /// LEGACY values are converted exactly once when the bytes of the file come from the
    /// footer-tail cache. Each file is fetched with a single GET, and the values, including the
    /// ones a filter selects, are the corrected ones.
    #[tokio::test]
    async fn test_spark_legacy_dates_are_rebased_through_the_tail_reader() -> TestResult {
        let (_fixture, session, counters) = tail_cached_legacy_session().await?;

        counters.reset();
        let rows = sql_rows(
            &session,
            "SELECT CAST(d AS STRING), CAST(ts AS STRING) FROM legacy_rebase ORDER BY 1, 2",
        )
        .await?;
        assert_eq!(
            rows,
            vec![
                vec!["1000-03-01".to_string(), "1000-03-01T01:02:03.123Z".into()],
                vec!["1000-03-01".to_string(), "1000-03-01T01:02:03.125Z".into()],
                vec!["1970-01-01".to_string(), "1970-01-01T01:02:03.124Z".into()],
            ],
            "the LEGACY file must be converted once and the CORRECTED file left alone"
        );
        for file in ["legacy.parquet", "corrected.parquet"] {
            assert_eq!(
                gets_of(&counters, file),
                1,
                "{file} must be fetched by one GET: {:?}",
                counters.parquet_requests()
            );
        }

        // Raw statistics would prune or keep the wrong rows; the converted ones do not.
        for (sql, expected) in [
            (
                "SELECT count(*) FROM legacy_rebase WHERE d = DATE '1000-03-01'",
                "2",
            ),
            (
                "SELECT count(*) FROM legacy_rebase WHERE d = DATE '1000-03-06'",
                "0",
            ),
            (
                "SELECT count(*) FROM legacy_rebase WHERE d < DATE '1000-03-02'",
                "2",
            ),
        ] {
            counters.reset();
            let rows = sql_rows(&session, sql).await?;
            assert_eq!(rows, vec![vec![expected.to_string()]], "{sql}");
            assert_eq!(gets_of(&counters, "legacy.parquet"), 1, "{sql}");
        }
        Ok(())
    }

    /// The fault-injection tests keep failing loudly when the bytes would be served from the
    /// footer-tail cache. The cache sits below the rebase-aware reader, so a LEGACY file whose
    /// conversion was never claimed is refused its data bytes before the cache is consulted, and
    /// a scan without its guard cannot open the file at all.
    ///
    /// The reader's own probe counts every byte it hands out for an unclaimed LEGACY file
    /// (`PENDING_BYTES_SERVED`), whatever layer below it produced them. It stays zero in every
    /// case, and the `Bypass` case shows the refusals (`PENDING_READS_REFUSED`) that keep it so.
    /// Each case runs twice: with the defaults, and with the page index enabled and a predicate
    /// that makes the scan read it.
    #[tokio::test]
    async fn test_spark_legacy_faults_still_fail_loudly_with_the_tail_reader() -> TestResult {
        use crate::datafile::rebase::{
            AdapterFault, PENDING_BYTES_SERVED, PENDING_READS_REFUSED, inject_adapter_fault,
        };
        use std::sync::atomic::Ordering::SeqCst;

        let mut page_index = partitions_overrides(1);
        page_index.extend([
            (
                "datafusion.execution.parquet.enable_page_index".to_string(),
                "true".to_string(),
            ),
            (
                "datafusion.execution.parquet.pruning".to_string(),
                "true".to_string(),
            ),
        ]);
        let mut refused_by_bypass = 0;
        for (overrides, sql) in [
            (
                partitions_overrides(1),
                "SELECT CAST(d AS STRING) FROM legacy_rebase",
            ),
            (
                page_index,
                "SELECT CAST(d AS STRING) FROM legacy_rebase WHERE d > DATE '0001-01-01'",
            ),
        ] {
            let (_fixture, session, counters) = tail_cached_legacy_session_with(&overrides).await?;
            let plan = session.sql(sql).await?.create_physical_plan().await?;
            let healthy = collect(rerun(&plan)?, session.task_ctx()).await?;
            assert_eq!(healthy.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
            assert_eq!(PENDING_BYTES_SERVED.load(SeqCst), 0, "healthy run: {sql}");

            for (fault, message) in [
                (AdapterFault::DropKey, "lost the internal rebase file key"),
                (AdapterFault::UnknownKey, "has no classified file"),
                (AdapterFault::Bypass, "without calendar rebasing"),
            ] {
                counters.reset();
                let refused_before = PENDING_READS_REFUSED.load(SeqCst);
                let faulty = inject_adapter_fault(rerun(&plan)?, fault)?;
                let err = collect(faulty, session.task_ctx())
                    .await
                    .expect_err(&format!("{fault:?} must not return raw values"))
                    .to_string();
                assert!(err.contains(message), "{fault:?}: {sql}: {err}");
                assert_eq!(
                    PENDING_BYTES_SERVED.load(SeqCst),
                    0,
                    "{fault:?}: {sql}: bytes of an unclaimed LEGACY file were handed out"
                );
                if matches!(fault, AdapterFault::Bypass) {
                    refused_by_bypass += PENDING_READS_REFUSED.load(SeqCst) - refused_before;
                }
                // At most the footer tail was fetched, never a second read of the file.
                assert!(
                    gets_of(&counters, "legacy.parquet") <= 1,
                    "{fault:?}: {sql}: {:?}",
                    counters.parquet_requests()
                );
            }

            // The stripped guard.
            counters.reset();
            let stripped = rerun(&plan)?
                .transform_up(|node| {
                    Ok(match node.downcast_ref::<rebase::RebaseCoverageExec>() {
                        Some(guard) => datafusion::common::tree_node::Transformed::yes(Arc::clone(
                            guard.input(),
                        )),
                        None => datafusion::common::tree_node::Transformed::no(node),
                    })
                })?
                .data;
            let err = collect(rerun(&stripped)?, session.task_ctx())
                .await
                .expect_err("a LEGACY file must not be read without coverage")
                .to_string();
            assert!(err.contains("outside of a coverage scope"), "{sql}: {err}");
            assert_eq!(
                PENDING_BYTES_SERVED.load(SeqCst),
                0,
                "stripped guard: {sql}"
            );
        }
        assert!(
            refused_by_bypass > 0,
            "the reader must have refused data reads of the unclaimed file"
        );
        Ok(())
    }

    /// Missing coverage is an error, never a no-op: a scan whose coverage guard was removed does
    /// not silently read its files. A LEGACY file cannot be opened outside of a coverage scope, and
    /// a scan whose consumer converts needs a record of every file it opened.
    #[tokio::test]
    async fn test_spark_legacy_scan_without_its_coverage_guard_fails_loudly() -> TestResult {
        fn without_guards(plan: Arc<dyn ExecutionPlan>) -> TestResult<Arc<dyn ExecutionPlan>> {
            Ok(plan
                .transform_up(|node| {
                    Ok(match node.downcast_ref::<rebase::RebaseCoverageExec>() {
                        Some(guard) => datafusion::common::tree_node::Transformed::yes(Arc::clone(
                            guard.input(),
                        )),
                        None => datafusion::common::tree_node::Transformed::no(node),
                    })
                })?
                .data)
        }

        // A LEGACY file read through its expression adapter.
        let fixture = legacy_dates_fixture(vec![DatesFile {
            path: "legacy.parquet",
            days: vec![RAW_DAY],
            micros: vec![i64::from(RAW_DAY) * MICROS_PER_DAY],
            legacy: true,
            stats: None,
        }])
        .await?;
        let session = fixture.session(&partitions_overrides(1))?;
        let plan = session
            .sql("SELECT d FROM legacy_rebase")
            .await?
            .create_physical_plan()
            .await?;
        let healthy = collect(rerun(&plan)?, session.task_ctx()).await?;
        assert_eq!(healthy.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let err = collect(
            rerun(&without_guards(Arc::clone(&plan))?)?,
            session.task_ctx(),
        )
        .await
        .expect_err("a LEGACY file must not be read without coverage")
        .to_string();
        assert!(err.contains("outside of a coverage scope"), "{err}");

        // A deletion vector scan, which needs a record of every file it opened.
        let (_dir, table) =
            legacy_deletion_vector_table(vec![RAW_DAY, RAW_DAY], 1, r#"{"numRecords":2}"#, false)
                .await?;
        let session = SessionContext::new();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let plan = session
            .sql("SELECT d FROM legacy_dv")
            .await?
            .create_physical_plan()
            .await?;
        let healthy = collect(rerun(&plan)?, session.task_ctx()).await?;
        assert_eq!(healthy.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let err = collect(
            rerun(&without_guards(Arc::clone(&plan))?)?,
            session.task_ctx(),
        )
        .await
        .expect_err("a deletion vector scan must not read files without coverage")
        .to_string();
        assert!(err.contains("outside of a coverage scope"), "{err}");
        Ok(())
    }

    /// Two runs of the same deletion vector plan over the same file at the same time, one of them
    /// with its conversion skipped. The skipped run must fail and must not return raw values, and
    /// the healthy run must not be affected: each stream is bound to the open of its own run.
    #[tokio::test]
    async fn test_spark_legacy_concurrent_deletion_vector_runs_are_independent() -> TestResult {
        let (_dir, table) =
            legacy_deletion_vector_table(vec![RAW_DAY, RAW_DAY], 1, r#"{"numRecords":2}"#, false)
                .await?;
        let session = SessionContext::new();
        session.register_table("legacy_dv", table.table_provider().await?)?;
        let healthy = session
            .sql("SELECT CAST(d AS STRING) FROM legacy_dv")
            .await?
            .create_physical_plan()
            .await?;
        let skipping = healthy
            .clone()
            .transform_up(|node| {
                Ok(match node.downcast_ref::<exec::DeltaScanExec>() {
                    Some(scan) => datafusion::common::tree_node::Transformed::yes(Arc::new(
                        scan.clone().with_skipped_decoded_rebase(),
                    )
                        as Arc<dyn ExecutionPlan>),
                    None => datafusion::common::tree_node::Transformed::no(node),
                })
            })?
            .data;
        for round in 0..30 {
            // Alternate which run starts first.
            let (ok, skipped) = if round % 2 == 0 {
                futures::future::join(
                    collect(rerun(&healthy)?, session.task_ctx()),
                    collect(rerun(&skipping)?, session.task_ctx()),
                )
                .await
            } else {
                let (skipped, ok) = futures::future::join(
                    collect(rerun(&skipping)?, session.task_ctx()),
                    collect(rerun(&healthy)?, session.task_ctx()),
                )
                .await;
                (ok, skipped)
            };
            let ok = ok?;
            assert_eq!(ok.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
            assert_eq!(
                arrow::util::display::array_value_to_string(ok[0].column(0), 0)?,
                "1000-03-01"
            );
            let err = skipped.expect_err("the run that skipped its conversion must fail");
            assert!(
                err.to_string().contains("without calendar rebasing"),
                "{err}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_spark_legacy_filters_survive_all_parquet_pruning_paths() -> TestResult {
        let fixture = spark_legacy_rebase_fixture().await?;
        let configurations = [
            (
                "row-group statistics",
                "datafusion.execution.parquet.pruning",
            ),
            (
                "page index",
                "datafusion.execution.parquet.enable_page_index",
            ),
            (
                "pushed row filter",
                "datafusion.execution.parquet.pushdown_filters",
            ),
            (
                "bloom filter",
                "datafusion.execution.parquet.bloom_filter_on_read",
            ),
        ];
        for (_name, enabled_feature) in configurations {
            let overrides = only_parquet_feature_enabled(enabled_feature);
            let session = fixture.session(&overrides)?;
            let batches = session
                .sql(
                    "SELECT kind, CAST(d AS STRING) AS d FROM legacy_rebase \
                     WHERE d = DATE '0001-01-01' ORDER BY kind",
                )
                .await?
                .collect()
                .await?;
            let expected = vec![
                "+-----------+------------+",
                "| kind      | d          |",
                "+-----------+------------+",
                "| corrected | 0001-01-01 |",
                "| legacy    | 0001-01-01 |",
                "+-----------+------------+",
            ];
            assert_batches_sorted_eq!(&expected, &batches);

            let count = session
                .sql("SELECT count(*) AS n FROM legacy_rebase WHERE d < DATE '1000-01-01'")
                .await?
                .collect()
                .await?;
            assert_batches_sorted_eq!(&["+---+", "| n |", "+---+", "| 2 |", "+---+"], &count);

            let timestamps = session
                .sql(
                    "SELECT kind FROM legacy_rebase \
                     WHERE ts = to_timestamp_micros(-62135596800000000) ORDER BY kind",
                )
                .await?
                .collect()
                .await?;
            assert_batches_sorted_eq!(
                &[
                    "+-----------+",
                    "| kind      |",
                    "+-----------+",
                    "| corrected |",
                    "| legacy    |",
                    "+-----------+",
                ],
                &timestamps
            );
        }
        Ok(())
    }

    fn only_parquet_feature_enabled(
        enabled_feature: &str,
    ) -> std::collections::HashMap<String, String> {
        [
            "datafusion.execution.parquet.pruning",
            "datafusion.execution.parquet.enable_page_index",
            "datafusion.execution.parquet.pushdown_filters",
            "datafusion.execution.parquet.bloom_filter_on_read",
        ]
        .into_iter()
        .map(|feature| {
            (
                feature.to_string(),
                (feature == enabled_feature).to_string(),
            )
        })
        .collect()
    }

    fn parquet_source_filter_strings(plan: &Arc<dyn ExecutionPlan>, found: &mut Vec<String>) {
        if let Some(source) = plan.downcast_ref::<DataSourceExec>()
            && let Some((_, parquet)) = source.downcast_to_file_source::<ParquetSource>()
            && let Some(filter) = parquet.filter()
        {
            found.push(filter.to_string());
        }
        for child in plan.children() {
            parquet_source_filter_strings(child, found);
        }
    }

    fn parquet_metric_by_file(
        plan: &Arc<dyn ExecutionPlan>,
        metric_name: &str,
        filename: &str,
    ) -> usize {
        use datafusion::physical_plan::metrics::MetricValue;

        let own = plan
            .metrics()
            .into_iter()
            .flat_map(|metrics| metrics.iter().cloned().collect::<Vec<_>>())
            .filter(|metric| {
                metric.value().name() == metric_name
                    && metric.labels().iter().any(|label| {
                        label.name() == "filename" && label.value().ends_with(filename)
                    })
            })
            .map(|metric| match metric.value() {
                MetricValue::PruningMetrics {
                    pruning_metrics, ..
                } => pruning_metrics.pruned(),
                MetricValue::Count { count, .. } => count.value(),
                _ => 0,
            })
            .sum::<usize>();
        own + plan
            .children()
            .into_iter()
            .map(|child| parquet_metric_by_file(child, metric_name, filename))
            .sum::<usize>()
    }

    #[tokio::test]
    async fn test_pruning_isolated_per_file_and_physical_leaf() -> TestResult {
        let fixture = spark_legacy_rebase_fixture().await?;
        let session = fixture.session(&Default::default())?;
        let plan = session
            .sql("SELECT d FROM legacy_rebase WHERE d = DATE '0001-01-01'")
            .await?
            .create_physical_plan()
            .await?;
        let mut predicates = Vec::new();
        parquet_source_predicates(&plan, &mut predicates);
        assert_eq!(predicates.len(), 1, "one source per store: {predicates:?}");
        assert!(predicates[0].1, "the source must retain the predicate");
        assert!(
            ["corrected.parquet", "legacy.parquet"]
                .iter()
                .all(|name| { predicates[0].0.iter().any(|path| path.ends_with(name)) }),
            "both files must share the source: {predicates:?}"
        );

        for (metric, overrides) in [
            (
                "row_groups_pruned_statistics",
                std::collections::HashMap::from([
                    ("datafusion.execution.parquet.pruning".into(), "true".into()),
                    (
                        "datafusion.execution.parquet.enable_page_index".into(),
                        "false".into(),
                    ),
                ]),
            ),
            (
                "page_index_rows_pruned",
                std::collections::HashMap::from([
                    (
                        "datafusion.execution.parquet.pruning".into(),
                        "false".into(),
                    ),
                    (
                        "datafusion.execution.parquet.enable_page_index".into(),
                        "true".into(),
                    ),
                ]),
            ),
        ] {
            let session = fixture.session(&overrides)?;
            let plan = session
                .sql("SELECT d FROM legacy_rebase WHERE d = DATE '0500-01-01'")
                .await?
                .create_physical_plan()
                .await?;
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
            assert_eq!(
                parquet_metric_by_file(&plan, metric, "legacy.parquet"),
                0,
                "LEGACY file used unsafe {metric} pruning"
            );
            assert!(
                parquet_metric_by_file(&plan, metric, "corrected.parquet") > 0,
                "CORRECTED file did not retain {metric} pruning"
            );
        }

        // This file has LEGACY DATE but CORRECTED INT96. A predicate on INT96 remains fully
        // available to Parquet despite the unrelated DATE marker in the same footer.
        let corrected_micros = micros(REBASE_TEST_CORRECTED_DAYS);
        let fixture = physical_temporal_fixture(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "Etc/UTC",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_RAW_DAYS,
            int96_micros: corrected_micros,
            adjusted_micros: None,
            ntz_micros: corrected_micros,
        })
        .await?;
        let session = fixture.session(&Default::default())?;
        let dataframe = session
            .sql(
                "SELECT int96_ts FROM legacy_rebase \
                 WHERE int96_ts = TIMESTAMP '1970-01-01T00:00:00Z'",
            )
            .await?;
        let plan = dataframe.create_physical_plan().await?;
        let mut predicates = Vec::new();
        parquet_source_predicates(&plan, &mut predicates);
        assert_eq!(predicates.len(), 1);
        assert!(predicates[0].1, "CORRECTED INT96 predicate must push down");
        let batches = dataframe.collect().await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        Ok(())
    }

    fn int96_coercion_overrides() -> std::collections::HashMap<String, String> {
        std::collections::HashMap::from([
            (
                "datafusion.execution.parquet.coerce_int96".into(),
                "us".into(),
            ),
            (
                "datafusion.execution.parquet.coerce_int96_tz".into(),
                "UTC".into(),
            ),
            ("datafusion.execution.parquet.pruning".into(), "true".into()),
            (
                "datafusion.execution.parquet.enable_page_index".into(),
                "true".into(),
            ),
            (
                "datafusion.execution.parquet.bloom_filter_on_read".into(),
                "true".into(),
            ),
            (
                "datafusion.execution.parquet.pushdown_filters".into(),
                "true".into(),
            ),
        ])
    }

    #[tokio::test]
    async fn test_legacy_int96_pruning_survives_timezone_coercion() -> TestResult {
        // Spark 3.0.x uses the corrected datetime policy and the LEGACY INT96 policy. Pick a
        // literal between the hybrid and rebased values: raw INT96 statistics would reject every
        // row even though every rebased timestamp satisfies the predicate.
        let raw = i64::from(REBASE_TEST_RAW_DAYS[1]) * REBASE_TEST_MICROS_PER_DAY;
        let corrected = i64::from(REBASE_TEST_CORRECTED_DAYS[1]) * REBASE_TEST_MICROS_PER_DAY;
        let fixture = physical_temporal_fixture(PhysicalTemporalFile {
            version: "3.0.3",
            timezone: "UTC",
            legacy_datetime: false,
            legacy_int96: false,
            created_by: None,
            date_days: [0; 3],
            int96_micros: [raw; 3],
            adjusted_micros: None,
            ntz_micros: [corrected; 3],
        })
        .await?;
        let session = fixture.session(&int96_coercion_overrides())?;
        let batches = session
            .sql(&format!(
                "SELECT int96_ts FROM legacy_rebase \
                 WHERE int96_ts < to_timestamp_micros({})",
                corrected + 1
            ))
            .await?
            .collect()
            .await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            3,
            "raw hybrid INT96 pruning dropped logically matching rows"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_corrected_int96_keeps_pruning_with_timezone_coercion() -> TestResult {
        // This mirrors the real file shape: legacyDateTime applies to DATE, while INT96 remains
        // CORRECTED. Coercing INT96 to a tz-aware Arrow timestamp must not make it suspect.
        let corrected = micros(REBASE_TEST_CORRECTED_DAYS);
        let fixture = physical_temporal_fixture(PhysicalTemporalFile {
            version: "4.2.0",
            timezone: "UTC",
            legacy_datetime: true,
            legacy_int96: false,
            created_by: None,
            date_days: REBASE_TEST_RAW_DAYS,
            int96_micros: corrected,
            adjusted_micros: None,
            ntz_micros: corrected,
        })
        .await?;
        let session = fixture.session(&int96_coercion_overrides())?;
        let plan = session
            .sql(&format!(
                "SELECT int96_ts FROM legacy_rebase \
                 WHERE int96_ts < to_timestamp_micros({})",
                corrected[0] - 1
            ))
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert!(
            parquet_metric_by_file(&plan, "pushdown_rows_pruned", "physical.parquet") > 0,
            "CORRECTED INT96 lost row-filter pruning after timezone coercion"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_temporal_topk_filter_reaches_parquet_but_remains_above_rebase() -> TestResult {
        let fixture = spark_legacy_rebase_fixture().await?;
        let session = fixture.session(&Default::default())?;
        let plan = session
            .sql(
                "SELECT kind, CAST(d AS STRING) AS date_string FROM legacy_rebase \
                 WHERE d >= DATE '0001-01-01' \
                 ORDER BY legacy_rebase.d ASC NULLS LAST LIMIT 2",
            )
            .await?
            .create_physical_plan()
            .await?;

        let mut predicates = Vec::new();
        parquet_source_predicates(&plan, &mut predicates);
        assert_eq!(predicates.len(), 1);
        assert!(
            predicates[0].1,
            "temporal TopK dynamic filter did not reach Parquet: {}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        let mut source_filters = Vec::new();
        parquet_source_filter_strings(&plan, &mut source_filters);
        assert!(
            source_filters
                .iter()
                .any(|filter| filter.contains("DynamicFilter")),
            "Parquet predicate lacks the temporal TopK dynamic filter: {source_filters:?}"
        );

        let mut has_parent_filter = false;
        plan.apply(|node| {
            has_parent_filter |= node
                .downcast_ref::<datafusion::physical_plan::filter::FilterExec>()
                .is_some();
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        })?;
        assert!(
            rebase_adapter_installed(&plan),
            "plan must convert through the rebase adapter"
        );
        assert!(
            has_parent_filter,
            "exact temporal filter must remain above the scan: {}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );

        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+-----------+-------------+",
                "| kind      | date_string |",
                "+-----------+-------------+",
                "| corrected | 0001-01-01  |",
                "| legacy    | 0001-01-01  |",
                "+-----------+-------------+",
            ],
            &batches
        );
        Ok(())
    }

    /// Honouring `datafusion.execution.parquet.pushdown_filters` must not make a filter on a LEGACY
    /// temporal column exact. The provider keeps it inexact, so the `FilterExec` above the scan
    /// stays and decides the rows after conversion, whether or not Parquet filtered rows itself.
    #[tokio::test]
    async fn test_spark_legacy_dates_keep_filter_exec_when_parquet_pushdown_is_honoured()
    -> TestResult {
        use datafusion::common::tree_node::TreeNodeRecursion;
        use datafusion::logical_expr::TableProviderFilterPushDown;
        use datafusion::physical_plan::filter::FilterExec;
        use datafusion::scalar::ScalarValue;

        let days_to_micros = |day: i32| i64::from(day) * MICROS_PER_DAY + time_of_day(0);
        // The raw values of the LEGACY file (Julian 1000-02-29 and 1000-03-02, which Spark rebases
        // to 1000-03-01 and 1000-03-02) sort above every corrected value of the other file, but
        // their logical values do not: only converted data filters and orders correctly.
        let fixture = legacy_dates_fixture(vec![
            DatesFile {
                path: "a-legacy.parquet",
                days: vec![RAW_DAY, RAW_DAY + 2],
                micros: vec![days_to_micros(RAW_DAY), days_to_micros(RAW_DAY + 2)],
                legacy: true,
                stats: Some(dates_stats(2, ("1000-03-01", "1000-03-02"), None, true)),
            },
            DatesFile {
                path: "b-corrected.parquet",
                days: vec![CORRECTED_DAY, CORRECTED_DAY + 3],
                micros: vec![
                    days_to_micros(CORRECTED_DAY),
                    days_to_micros(CORRECTED_DAY + 3),
                ],
                legacy: false,
                stats: Some(dates_stats(2, ("1000-03-01", "1000-03-04"), None, true)),
            },
        ])
        .await?;

        let filter = col("d").eq(lit(ScalarValue::Date32(Some(CORRECTED_DAY))));
        assert_eq!(
            fixture.provider.supports_filters_pushdown(&[&filter])?,
            vec![TableProviderFilterPushDown::Inexact],
            "a filter on a LEGACY temporal column must stay inexact"
        );

        let overrides = std::collections::HashMap::from([
            ("datafusion.execution.parquet.pruning".into(), "true".into()),
            (
                "datafusion.execution.parquet.pushdown_filters".into(),
                "true".into(),
            ),
            (
                "datafusion.execution.parquet.enable_page_index".into(),
                "true".into(),
            ),
        ]);
        let session = fixture.session(&overrides)?;

        for (sql, expected) in [
            (
                "SELECT CAST(d AS STRING) AS d FROM legacy_rebase WHERE d = DATE '1000-03-01'",
                vec!["1000-03-01", "1000-03-01"],
            ),
            (
                "SELECT CAST(d AS STRING) AS d FROM legacy_rebase \
                 WHERE d >= DATE '1000-03-01' ORDER BY d DESC LIMIT 2",
                vec!["1000-03-04", "1000-03-02"],
            ),
        ] {
            let plan = session.sql(sql).await?.create_physical_plan().await?;
            let mut parquet_pushdown = Vec::new();
            let mut filter_predicates = Vec::new();
            plan.apply(|node| {
                if let Some(filter) = node.downcast_ref::<FilterExec>() {
                    filter_predicates.push(filter.predicate().to_string());
                }
                if let Some(source) = node.downcast_ref::<DataSourceExec>()
                    && let Some((_, parquet)) = source.downcast_to_file_source::<ParquetSource>()
                {
                    parquet_pushdown.push(parquet.table_parquet_options().global.pushdown_filters);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            let displayed = datafusion::physical_plan::displayable(plan.as_ref()).indent(true);
            assert!(
                rebase_adapter_installed(&plan),
                "plan must convert through the rebase adapter: {displayed}"
            );
            assert_eq!(
                parquet_pushdown,
                vec![true],
                "the session setting must reach the Parquet source: {displayed}"
            );
            assert!(
                filter_predicates
                    .iter()
                    .any(|predicate| predicate.starts_with("d@")),
                "the temporal predicate must stay in a FilterExec above the scan: {displayed}"
            );
            let rows: Vec<String> = sql_rows(&session, sql)
                .await?
                .into_iter()
                .map(|mut row| row.remove(0))
                .collect();
            assert_eq!(rows, expected, "{sql}");
        }

        // The raw (unconverted) value of the first LEGACY row must not match; file statistics
        // already prune every file here, so there is no scan left to inspect.
        assert!(
            sql_rows(
                &session,
                "SELECT d FROM legacy_rebase WHERE d = DATE '1000-03-06'"
            )
            .await?
            .is_empty()
        );

        // A TopK without a static temporal predicate orders by converted values, too.
        assert_eq!(
            sql_rows(
                &session,
                "SELECT CAST(d AS STRING) AS d FROM legacy_rebase ORDER BY d DESC LIMIT 2"
            )
            .await?,
            vec![
                vec!["1000-03-04".to_string()],
                vec!["1000-03-02".to_string()]
            ],
        );
        Ok(())
    }

    async fn assert_desc_topk_uses_rebased_order(reverse_file_order: bool) -> TestResult {
        let fixture = discriminating_topk_fixture(reverse_file_order).await?;
        let overrides = std::collections::HashMap::from([
            ("datafusion.execution.target_partitions".into(), "1".into()),
            ("datafusion.execution.parquet.pruning".into(), "true".into()),
            (
                "datafusion.execution.parquet.pushdown_filters".into(),
                "true".into(),
            ),
            (
                "datafusion.execution.parquet.enable_page_index".into(),
                "true".into(),
            ),
        ]);
        let session = fixture.session(&overrides)?;
        let plan = session
            .sql(
                "SELECT kind, CAST(d AS STRING) AS date_string FROM legacy_rebase \
                 ORDER BY legacy_rebase.d DESC LIMIT 1",
            )
            .await?
            .create_physical_plan()
            .await?;
        let mut source_filters = Vec::new();
        parquet_source_filter_strings(&plan, &mut source_filters);
        assert!(
            source_filters
                .iter()
                .any(|filter| filter.contains("DynamicFilter")),
            "DESC TopK did not reach Parquet: {source_filters:?}"
        );
        let batches = collect(plan, session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+--------+-------------+",
                "| kind   | date_string |",
                "+--------+-------------+",
                "| legacy | 0001-01-01  |",
                "+--------+-------------+",
            ],
            &batches
        );
        // Raw ASC picks LEGACY while logical ASC picks corrected, so ASC discriminates rebasing
        // but not the unsafe DESC TopK pruning path exercised here.
        Ok(())
    }

    #[tokio::test]
    async fn test_desc_topk_uses_rebased_order_across_corrected_and_legacy_files() -> TestResult {
        assert_desc_topk_uses_rebased_order(false).await
    }

    #[tokio::test]
    async fn test_desc_topk_uses_rebased_order_with_reversed_file_order() -> TestResult {
        assert_desc_topk_uses_rebased_order(true).await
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

    #[tokio::test]
    async fn test_resolve_empty_file_selection_does_not_poll_metadata_stream() -> TestResult {
        let log_store = TestTables::Simple.table_builder()?.build_storage()?;
        let snapshot = Snapshot::try_new(&log_store, None).await?;
        let scan_plan =
            KernelScanPlan::try_new(&snapshot, None, &[], &DeltaScanConfig::default(), None)?;
        let stream: ScanMetadataStream = Box::pin(futures::stream::poll_fn(|_| {
            panic!("unexpected metadata stream poll for empty file selection")
        }));

        let resolved = resolve_file_selection(
            &FileSelection::from_file_paths(Vec::<String>::new()),
            &scan_plan,
            stream,
        )
        .await?;

        assert!(resolved.active_file_ids.is_empty());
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
            None,
            scan_plan,
            stream,
            engine,
            None,
            Some(&selection),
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let plan = test_read_plan!(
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
        let plan = test_read_plan!(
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
        let plan = test_read_plan!(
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let plan = test_read_plan!(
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
        let plan = test_read_plan!(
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
            (store_url_1.as_object_store_url(), vec![file_1], false, None),
            (store_url_2.as_object_store_url(), vec![file_2], false, None),
        ];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let plan = test_read_plan!(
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
        let session = create_parquet_pushdown_session();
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&arrow_schema, &file_id_field);

        let predicate = col("id").eq(lit(2i32));
        let plan = test_read_plan!(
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&logical_schema, &file_id_field);
        let predicate = col("missing").eq(lit(1i32));

        let plan = test_read_plan!(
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
        let session = create_parquet_pushdown_session();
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col("name").eq(lit(ScalarValue::Utf8View(Some("bob".to_string()))));
        let plan = test_read_plan!(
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
        let session = create_parquet_pushdown_session();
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col("name").eq(lit("bob"));
        let plan = test_read_plan!(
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
        let session = create_parquet_pushdown_session();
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col(physical_name).eq(lit("bob"));
        let plan = test_read_plan!(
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
        let session = create_parquet_pushdown_session();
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

        let files_by_store = vec![(store_url.as_object_store_url(), vec![file], false, None)];

        let file_id_field =
            crate::delta_datafusion::file_id::file_id_field(Some(FILE_ID_COLUMN_DEFAULT));
        let parquet_predicate_schema =
            build_parquet_predicate_schema(&parquet_read_schema, &file_id_field);

        let predicate = col("data").eq(lit(ScalarValue::BinaryView(Some(b"bbb".to_vec()))));
        let plan = test_read_plan!(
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
