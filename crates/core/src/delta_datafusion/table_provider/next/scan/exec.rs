//! Physical execution for Delta table scans.
//!
//! This module implements [`DeltaScanExec`], the core execution plan that reads Parquet files
//! and applies Delta Lake protocol transformations to produce logical table data.

use std::collections::{HashSet, VecDeque};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use arrow::array::{RecordBatch, StringArray};
use arrow::compute::filter_record_batch;
use arrow::datatypes::{DataType, FieldRef, Fields, Schema, SchemaRef, UInt16Type};
use arrow_array::StringViewArray;
use arrow_array::{Array, ArrayRef, BooleanArray, UInt64Array};
use datafusion::common::config::ConfigOptions;
use datafusion::common::error::{DataFusionError, Result};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{
    ColumnStatistics, HashMap, exec_err, internal_datafusion_err, internal_err, plan_err,
};
use datafusion::datasource::physical_plan::ParquetSource;
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::{collect_columns, split_conjunction};
use datafusion::physical_expr::{Distribution, DynamicFilterTracking, EquivalenceProperties};
use datafusion::physical_plan::execution_plan::{CardinalityEffect, PlanProperties};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterDescription, FilterPushdownPhase, FilterPushdownPropagation,
    PushedDown,
};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::statistics::{ChildStats, StatisticsArgs};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan,
    InputDistributionRequirements, PhysicalExpr, ReplaceChildrenOptions, Statistics,
    coalesce_partitions::CoalescePartitionsExec, repartition::RepartitionExec,
    stream::RecordBatchStreamAdapter, union::UnionExec,
};
use datafusion::scalar::ScalarValue;
use datafusion_datasource::{
    file::FileSource as _, file_scan_config::FileScanConfig, source::DataSourceExec,
};
use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
use delta_kernel::schema::DataType as KernelDataType;
use delta_kernel::table_features::TableFeature;
use delta_kernel::{EvaluationHandler, ExpressionRef};
use deltalake_kernel_executor::query::scan::expr_adapter::DeltaPhysicalExprAdapterFactory;
use futures::TryStreamExt as _;
use futures::stream::{Stream, StreamExt};

use super::plan::KernelScanPlan;
use super::runtime_filter::RuntimeScanFilePruner;
use crate::datafile::rebase;
use crate::delta_datafusion::file_id::file_id_field;
use crate::kernel::ARROW_HANDLER;
use crate::kernel::arrow::engine_ext::ExpressionEvaluatorExt;

const DELTA_MATERIALIZED_PUSHDOWN_SENTINEL: &str =
    "__delta_rs_unpushable_delta_materialized_filter";

/// Deletion-vector inputs for [`DeltaScanExec`].
#[derive(Clone, Debug)]
pub(super) enum DvExecutionState {
    NotPresent,
    Physical {
        /// DV masks and Parquet row counts by scan file ID.
        entries: Arc<HashMap<String, DeletionVectorEntry>>,
        /// Object store and metadata for each child file ID.
        physical_file_identities: Arc<super::PhysicalFileIdentityMap>,
    },
}

impl DvExecutionState {
    fn is_present(&self) -> bool {
        matches!(self, Self::Physical { .. })
    }

    fn entries(&self) -> Option<&Arc<HashMap<String, DeletionVectorEntry>>> {
        match self {
            Self::NotPresent => None,
            Self::Physical { entries, .. } => Some(entries),
        }
    }

    fn physical_file_identities(&self) -> Option<&super::PhysicalFileIdentityMap> {
        match self {
            Self::NotPresent => None,
            Self::Physical {
                physical_file_identities,
                ..
            } => Some(physical_file_identities),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct DeletionVectorEntry {
    pub keep_mask: Option<Vec<bool>>,
    /// None for files without a DV.
    pub row_count: Option<u64>,
}

/// Physical execution plan for scanning Delta tables.
///
/// Wraps a Parquet reader execution plan and applies Delta Lake protocol transformations
/// to produce the logical table data. This includes:
///
/// - **Column mapping**: Translates physical column names to logical names
/// - **Partition values**: Materializes partition column values from file paths
/// - **Deletion vectors**: Filters deleted rows by physical position
/// - **Schema evolution**: Handles missing columns and type coercion
///
/// # Data Flow
///
/// 1. Inner [`input`](Self::input) plan reads Parquet data. It converts Spark LEGACY
///    DATE/TIMESTAMP values per file while it decodes them, see [`crate::datafile::rebase`]
/// 2. Deletion vectors filter rows by physical position
/// 3. Deletion vector scans, which cannot convert inside the Parquet source, convert the decoded
///    LEGACY values here, per file
/// 4. Per-file [`transforms`](Self::transforms) convert physical to logical schema
/// 5. Result is cast to the projected scan contract's result schema
#[derive(Clone, Debug)]
pub struct DeltaScanExec {
    scan_plan: Arc<KernelScanPlan>,
    /// Execution plan yielding the raw data read from data files.
    input: Arc<dyn ExecutionPlan>,
    /// Transforms to be applied to data eminating from individual files
    transforms: Arc<HashMap<String, ExpressionRef>>,
    /// The planner records deletion vector masks and physical file ownership here.
    dv_state: DvExecutionState,
    /// Public file paths keyed by compact scan file id.
    public_file_ids: Arc<super::PublicFileIdMap>,
    /// Execution metrics
    metrics: ExecutionPlanMetricsSet,
    /// File id column name carried by the input batches for per file correlation.
    input_file_id_column: String,
    /// User-visible file-id column name when projected in the output.
    file_id_column: Option<String>,
    /// plan properties
    properties: Arc<PlanProperties>,
    /// Aggregated partition column statistics
    partition_stats: HashMap<String, ColumnStatistics>,
    /// Selects the files to read when the scan starts, see [`super::RuntimeFileFilter`].
    file_pruner: Option<Arc<RuntimeScanFilePruner>>,
    /// Set when Spark LEGACY values are converted while they are read, per file, see
    /// [`Self::with_datetime_rebase`].
    rebases_datetimes: bool,
    /// The scan stream converts the decoded batches itself, see [`Self::with_datetime_rebase`].
    rebase_after_decode: bool,
    /// Final DV-child validation, shared by every partition execution of this plan instance.
    dv_child_topology_validation: OnceLock<std::result::Result<(), String>>,
    /// Fault injection for tests: the scan streams convert nothing.
    #[cfg(test)]
    skip_decoded_rebase: bool,
}

impl DisplayAs for DeltaScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        // TODO: actually implement formatting according to the type
        match t {
            DisplayFormatType::Default
            | DisplayFormatType::Verbose
            | DisplayFormatType::TreeRender => {
                write!(f, "DeltaScanExec")?;
                if let Some(file_id_column) = &self.file_id_column {
                    write!(f, ": file_id_column={file_id_column}")?;
                }
                if let Some(row_index_field) = self.scan_plan.contract.retained_row_index_field() {
                    write!(f, ": row_index_column={}", row_index_field.name())?;
                }
                Ok(())
            }
        }
    }
}

fn plan_properties(
    scan_plan: &KernelScanPlan,
    input: &Arc<dyn ExecutionPlan>,
) -> Arc<PlanProperties> {
    Arc::new(PlanProperties::new(
        EquivalenceProperties::new(Arc::clone(&scan_plan.contract.output_schema)),
        input.properties().partitioning.clone(),
        input.properties().emission_type,
        input.properties().boundedness,
    ))
}

impl DeltaScanExec {
    pub(super) fn new(
        scan_plan: Arc<KernelScanPlan>,
        input: Arc<dyn ExecutionPlan>,
        transforms: Arc<HashMap<String, ExpressionRef>>,
        dv_state: DvExecutionState,
        public_file_ids: Arc<super::PublicFileIdMap>,
        partition_stats: HashMap<String, ColumnStatistics>,
        metrics: ExecutionPlanMetricsSet,
    ) -> Self {
        let input_file_id_column = scan_plan.contract.file_id_field.name().to_owned();
        let file_id_column = scan_plan
            .contract
            .retain_file_id
            .then(|| scan_plan.contract.file_id_field.name().to_owned());
        let properties = plan_properties(&scan_plan, &input);
        Self {
            scan_plan,
            input,
            transforms,
            dv_state,
            public_file_ids,
            partition_stats,
            metrics,
            input_file_id_column,
            file_id_column,
            properties,
            file_pruner: None,
            rebases_datetimes: false,
            rebase_after_decode: false,
            dv_child_topology_validation: OnceLock::new(),
            #[cfg(test)]
            skip_decoded_rebase: false,
        }
    }

    /// Read only the files that `pruner` keeps. The scan then executes its input when it is
    /// first polled, so that predicates set until then can skip files.
    pub(super) fn with_file_pruner(mut self, pruner: Option<Arc<RuntimeScanFilePruner>>) -> Self {
        self.file_pruner = pruner;
        self
    }

    /// Mark that Spark LEGACY values are converted while the scan reads them (see
    /// [`crate::datafile::rebase`]), and share the coverage tokens of its files.
    ///
    /// The values are logical from there on, but Parquet pruning and row filters run per file
    /// against what the file holds, so filters on those columns are never reported as fully
    /// handled below: the parent filter stays above this scan.
    ///
    /// Normally the Parquet input converts, through each file's expression adapter, and the
    /// coverage guard above each scan checks that no LEGACY file went unconverted. With
    /// `after_decode` this scan converts the decoded batches of each file itself. DataFusion's
    /// opener builds the schema it hands the per-file expression adapter with `Schema::new` when
    /// a scan has virtual columns (`append_fields` in `datafusion-datasource-parquet` 56.0.0
    /// `opener/mod.rs`), which drops the schema metadata that carries the file key. Deletion
    /// vector scans read the physical row position as a virtual column. The planner gives such a
    /// scan no column statistics for these columns, so the Parquet source has no constant to
    /// substitute and every value converted here was decoded from a file.
    pub(super) fn with_datetime_rebase(mut self, rebases: bool, after_decode: bool) -> Self {
        self.rebases_datetimes = rebases;
        self.rebase_after_decode = rebases && after_decode;
        self
    }

    /// Fault injection for tests: the scan streams convert nothing, so the coverage guard has to
    /// fire.
    #[cfg(test)]
    pub(super) fn with_skipped_decoded_rebase(mut self) -> Self {
        self.skip_decoded_rebase = true;
        self
    }

    // Keep the metrics: they hold the file counts recorded during planning.
    fn with_new_input_same_properties(&self, input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            dv_child_topology_validation: OnceLock::new(),
            ..Self::clone(self)
        }
    }

    fn with_new_input(&self, input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            properties: plan_properties(&self.scan_plan, &input),
            input,
            dv_child_topology_validation: OnceLock::new(),
            ..Self::clone(self)
        }
    }

    fn has_deletion_vectors(&self) -> bool {
        self.dv_state.is_present()
    }

    fn parquet_source_predicates(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        fn collect(plan: &Arc<dyn ExecutionPlan>, predicates: &mut Vec<Arc<dyn PhysicalExpr>>) {
            if let Some(exec) = plan.downcast_ref::<DataSourceExec>()
                && let Some(config) = exec.data_source().downcast_ref::<FileScanConfig>()
                && let Some(source) = config.file_source.downcast_ref::<ParquetSource>()
                && let Some(predicate) = source.filter()
            {
                predicates.push(predicate.clone());
            }
            for child in plan.children() {
                collect(child, predicates);
            }
        }

        let mut predicates = Vec::new();
        collect(&self.input, &mut predicates);
        predicates
    }

    fn predicate_is_already_attached(
        predicate: &Arc<dyn PhysicalExpr>,
        parquet_source_predicates: &[Arc<dyn PhysicalExpr>],
    ) -> bool {
        let conjuncts = split_conjunction(predicate);
        !parquet_source_predicates.is_empty()
            && parquet_source_predicates.iter().all(|attached| {
                let attached_conjuncts = split_conjunction(attached);
                conjuncts.iter().all(|conjunct| {
                    attached_conjuncts
                        .iter()
                        .any(|attached| attached.as_ref() == conjunct.as_ref())
                })
            })
    }

    fn validate_dv_child_topology(&self, input: &Arc<dyn ExecutionPlan>) -> Result<()> {
        if input.schema() != self.input.schema() {
            return plan_err!("DV child schema differs from the planned schema");
        }

        fn collect_sources(plan: &Arc<dyn ExecutionPlan>, sources: &mut HashSet<usize>) {
            if let Some(exec) = plan.downcast_ref::<DataSourceExec>()
                && let Some(config) = exec.data_source().downcast_ref::<FileScanConfig>()
            {
                sources.insert(Arc::as_ptr(&config.file_source) as *const () as usize);
            }
            for child in plan.children() {
                collect_sources(child, sources);
            }
        }

        fn scalar_file_id(value: &ScalarValue) -> Option<&str> {
            match value {
                ScalarValue::Dictionary(_, value) => scalar_file_id(value),
                ScalarValue::Utf8(Some(value)) | ScalarValue::LargeUtf8(Some(value)) => {
                    Some(value.as_str())
                }
                _ => None,
            }
        }

        fn visit(
            plan: &Arc<dyn ExecutionPlan>,
            expected: &super::PhysicalFileIdentityMap,
            sources: &HashSet<usize>,
            observed: &mut HashSet<String>,
        ) -> Result<()> {
            if let Some(fetch) = plan.fetch() {
                return plan_err!("DV child has fetch limit {fetch}");
            }
            if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
                return visit(coalesce.input(), expected, sources, observed);
            }
            if plan.downcast_ref::<RepartitionExec>().is_some() {
                return plan_err!("DV child contains RepartitionExec");
            }
            if let Some(guard) = plan.downcast_ref::<rebase::RebaseCoverageExec>() {
                if guard.input().downcast_ref::<RepartitionExec>().is_some() {
                    return plan_err!("DV child contains RepartitionExec");
                }
                if guard.input().downcast_ref::<DataSourceExec>().is_none() {
                    return plan_err!("DV coverage guard must sit directly on its scan");
                }
                return visit(guard.input(), expected, sources, observed);
            }
            if let Some(union) = plan.downcast_ref::<UnionExec>() {
                for input in union.inputs() {
                    visit(input, expected, sources, observed)?;
                }
                return Ok(());
            }
            let Some(source_exec) = plan.downcast_ref::<DataSourceExec>() else {
                return plan_err!("DV child contains unsupported node {}", plan.name());
            };
            let Some(config) = source_exec.data_source().downcast_ref::<FileScanConfig>() else {
                return plan_err!("DV child must use FileScanConfig");
            };
            if !sources.contains(&(Arc::as_ptr(&config.file_source) as *const () as usize)) {
                return plan_err!("DV child changed Parquet source");
            }
            if !matches!(
                config.output_partitioning,
                Some(datafusion::physical_expr::Partitioning::UnknownPartitioning(partitions))
                    if partitions == config.file_groups.len()
            ) {
                return plan_err!("DV child has invalid file group partitioning");
            }
            for group in &config.file_groups {
                for file in group.iter() {
                    let Some(file_id) = file.partition_values.first().and_then(scalar_file_id)
                    else {
                        return plan_err!("DV child file has no scan file ID");
                    };
                    if file.range.is_some() {
                        return plan_err!("DV child file '{file_id}' uses a byte range");
                    }
                    let Some(expected_file) = expected.get(file_id) else {
                        return plan_err!("DV child has unknown file ID '{file_id}'");
                    };
                    if expected_file.object_store_url != config.object_store_url
                        || expected_file.object_meta != file.object_meta
                    {
                        return plan_err!(
                            "DV child file '{file_id}' changed store or object metadata"
                        );
                    }
                    if !observed.insert(file_id.to_owned()) {
                        return plan_err!("DV child repeats file ID '{file_id}'");
                    }
                }
            }
            Ok(())
        }

        let expected = self.dv_state.physical_file_identities().ok_or_else(|| {
            internal_datafusion_err!("DV child validation requires physical state")
        })?;
        let mut observed = HashSet::new();
        let mut sources = HashSet::new();
        collect_sources(&self.input, &mut sources);
        visit(input, expected, &sources, &mut observed)?;
        if observed.len() != expected.len() {
            return plan_err!("DV child omits selected files");
        }
        Ok(())
    }

    fn validate_dv_child_topology_once(&self) -> Result<()> {
        match self.dv_child_topology_validation.get_or_init(|| {
            self.validate_dv_child_topology(&self.input)
                .map_err(|error| error.to_string())
        }) {
            Ok(()) => Ok(()),
            Err(message) => plan_err!("{message}"),
        }
    }

    /// Transform the statistics from the inner physical parquet read plan to the logical
    /// schema we expose via the table provider. We do not attempt to provide meaningful
    /// statistics for metadata columns as we do not expect these to be useful in planning.
    /// - predicates on metadata columns (like file id) are not really useful (random etc.)
    fn map_statistics(&self, mut stats: Statistics) -> Result<Statistics> {
        // Column statistics include stats for the added file id column, so we expect the
        // number of physical schema fields + 1 to match the number of column statistics.
        // We validate this to en sure we can safely remap the statistics below.
        if self.scan_plan.scan.physical_schema().fields().len() > stats.column_statistics.len() {
            return internal_err!(
                "mismatched number of column statistics: expected {}, got {}",
                self.scan_plan.scan.physical_schema().fields().len(),
                stats.column_statistics.len()
            );
        }

        let config = self.scan_plan.table_configuration();
        let mut new_stats = Vec::with_capacity(self.schema().fields().len());

        if config.is_feature_enabled(&TableFeature::ColumnMapping) {
            let get_index = |name| {
                if let Some(logical) = self.scan_plan.scan.logical_schema().field(name) {
                    let physical = logical.make_physical(config.column_mapping_mode()).ok()?;
                    self.input.schema().index_of(physical.name()).ok()
                } else {
                    None
                }
            };

            for field in self.schema().fields() {
                if let Some(index) = get_index(field.name()) {
                    new_stats.push(stats.column_statistics[index].clone());
                } else if let Some(part_stat) = self.partition_stats.get(field.name()) {
                    new_stats.push(part_stat.clone());
                } else {
                    new_stats.push(Default::default());
                }
            }
        } else {
            for field in self.schema().fields() {
                if let Some((index, _)) = self
                    .scan_plan
                    .scan
                    .physical_schema()
                    .field_with_index(field.name())
                {
                    new_stats.push(stats.column_statistics[index].clone());
                } else if let Some(part_stat) = self.partition_stats.get(field.name()) {
                    new_stats.push(part_stat.clone());
                } else {
                    new_stats.push(Default::default());
                }
            }
        }

        stats.column_statistics = new_stats;
        if self.has_deletion_vectors() {
            // Child statistics describe physical Parquet rows. This node reports conservative
            // bounds unless the DV index contains numRecords.
            stats = stats.to_inexact();
        }
        Ok(stats)
    }

    /// The default physical expr adapter rewrites missing nullable columns to null literals.
    /// That rewrite supports schema evolution. Delta materialized columns live above the
    /// Parquet child, including partition values, file id, and row index. Dynamic filters
    /// on those columns must stay bound to this exec's output schema; rewriting them
    /// against the Parquet child can turn them into null literals and drop rows.
    fn references_delta_materialized_column(&self, filter: &Arc<dyn PhysicalExpr>) -> bool {
        let mapped = self
            .scan_plan
            .table_configuration()
            .is_feature_enabled(&TableFeature::ColumnMapping);
        let input_schema = self.input.schema();
        collect_columns(filter).iter().any(|column| {
            if self.file_id_column.as_deref() == Some(column.name()) {
                return true;
            }
            if self
                .scan_plan
                .contract
                .retained_row_index_field()
                .as_ref()
                .is_some_and(|field| field.name() == column.name())
            {
                return true;
            }
            self.scan_plan
                .table_configuration()
                .metadata()
                .partition_columns()
                .iter()
                .any(|name| name == column.name())
                || (!mapped
                    && self
                        .scan_plan
                        .contract
                        .result_schema
                        .field_with_name(column.name())
                        .is_ok()
                    && input_schema.field_with_name(column.name()).is_err())
        })
    }

    fn dynamic_filter_mapping_is_safe(
        &self,
        filter: &Arc<dyn PhysicalExpr>,
        adapted: &Arc<dyn PhysicalExpr>,
    ) -> bool {
        let logical = &self.scan_plan.contract.result_schema;
        let physical = self.input.schema();
        let mapped = self
            .scan_plan
            .table_configuration()
            .is_feature_enabled(&TableFeature::ColumnMapping);
        let mut targets = datafusion::common::HashSet::new();
        for column in collect_columns(filter) {
            let Some(field) = logical
                .fields()
                .get(column.index())
                .filter(|field| field.name() == column.name())
            else {
                return false;
            };
            let Some((index, target)) =
                Self::pushdown_field(field, logical.fields(), physical.fields(), mapped)
            else {
                return false;
            };
            if !Self::pushdown_types_match(field.data_type(), target.data_type(), mapped)
                || !targets.insert(Column::new(target.name(), index))
            {
                return false;
            }
        }
        targets == collect_columns(adapted)
            && filter.data_type(logical).is_ok_and(|data_type| {
                adapted
                    .data_type(&physical)
                    .is_ok_and(|adapted_type| data_type == adapted_type)
            })
    }

    fn pushdown_field<'a>(
        field: &FieldRef,
        logical: &Fields,
        physical: &'a Fields,
        mapped: bool,
    ) -> Option<(usize, &'a FieldRef)> {
        let field_id = Self::pushdown_field_id;
        let id = mapped.then(|| field_id(field)).flatten();
        if mapped
            && (id.is_none() || logical.iter().filter(|field| field_id(field) == id).count() != 1)
        {
            return None;
        }
        if logical
            .iter()
            .filter(|other| other.name() == field.name())
            .count()
            != 1
        {
            return None;
        }
        let mut matches = physical.iter().enumerate().filter(|(_, candidate)| {
            if mapped {
                field_id(candidate) == id
            } else {
                candidate.name() == field.name()
            }
        });
        let target = matches.next()?;
        if matches.next().is_some()
            || physical
                .iter()
                .filter(|other| other.name() == target.1.name())
                .count()
                != 1
        {
            return None;
        }
        Some(target)
    }

    fn pushdown_field_id(field: &FieldRef) -> Option<i32> {
        let metadata = field.metadata();
        let parquet_id = metadata.get(parquet::arrow::PARQUET_FIELD_ID_META_KEY);
        let delta_id = metadata.get("delta.columnMapping.id");
        let parse = |id: &String| id.parse::<i32>().ok().filter(|id| *id > 0);
        match (parquet_id, delta_id) {
            (Some(parquet), Some(delta)) if parse(parquet) != parse(delta) => None,
            _ => parse(parquet_id.or(delta_id)?),
        }
    }

    fn with_pushdown_field_ids(field: &FieldRef) -> FieldRef {
        let data_type = match field.data_type() {
            DataType::Struct(fields) => {
                DataType::Struct(fields.iter().map(Self::with_pushdown_field_ids).collect())
            }
            DataType::List(child) => DataType::List(Self::with_pushdown_field_ids(child)),
            DataType::LargeList(child) => DataType::LargeList(Self::with_pushdown_field_ids(child)),
            DataType::ListView(child) => DataType::ListView(Self::with_pushdown_field_ids(child)),
            DataType::LargeListView(child) => {
                DataType::LargeListView(Self::with_pushdown_field_ids(child))
            }
            DataType::FixedSizeList(child, size) => {
                DataType::FixedSizeList(Self::with_pushdown_field_ids(child), *size)
            }
            DataType::Map(child, sorted) => {
                DataType::Map(Self::with_pushdown_field_ids(child), *sorted)
            }
            other => other.clone(),
        };
        let mut field_copy = field.as_ref().clone().with_data_type(data_type);
        if let Some(id) = Self::pushdown_field_id(field) {
            field_copy
                .metadata_mut()
                .insert(parquet::arrow::PARQUET_FIELD_ID_META_KEY, id.to_string());
        }
        Arc::new(field_copy)
    }

    fn pushdown_types_match(logical: &DataType, physical: &DataType, mapped: bool) -> bool {
        match (logical, physical) {
            (DataType::Struct(logical), DataType::Struct(physical)) => {
                let mut targets = HashSet::new();
                logical.iter().all(|field| {
                    Self::pushdown_field(field, logical, physical, mapped).is_some_and(
                        |(index, target)| {
                            targets.insert(index)
                                && Self::pushdown_types_match(
                                    field.data_type(),
                                    target.data_type(),
                                    mapped,
                                )
                        },
                    )
                })
            }
            (DataType::List(logical), DataType::List(physical))
            | (DataType::LargeList(logical), DataType::LargeList(physical))
            | (DataType::ListView(logical), DataType::ListView(physical))
            | (DataType::LargeListView(logical), DataType::LargeListView(physical)) => {
                Self::pushdown_types_match(logical.data_type(), physical.data_type(), mapped)
            }
            (
                DataType::FixedSizeList(logical, logical_size),
                DataType::FixedSizeList(physical, physical_size),
            ) => {
                logical_size == physical_size
                    && Self::pushdown_types_match(logical.data_type(), physical.data_type(), mapped)
            }
            (DataType::Map(logical, logical_sorted), DataType::Map(physical, physical_sorted)) => {
                match (logical.data_type(), physical.data_type()) {
                    (DataType::Struct(logical), DataType::Struct(physical)) => {
                        logical_sorted == physical_sorted
                            && logical.len() == 2
                            && physical.len() == 2
                            && logical.iter().zip(physical).all(|(logical, physical)| {
                                Self::pushdown_types_match(
                                    logical.data_type(),
                                    physical.data_type(),
                                    mapped,
                                )
                            })
                    }
                    _ => false,
                }
            }
            _ => logical == physical,
        }
    }

    fn unsupported_child_filter() -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(
            DELTA_MATERIALIZED_PUSHDOWN_SENTINEL,
            usize::MAX,
        ))
    }
}

impl ExecutionPlan for DeltaScanExec {
    fn name(&self) -> &'static str {
        "DeltaScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        self.input_distribution_requirements().into_per_child()
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![
            !self.has_deletion_vectors()
                && self.scan_plan.contract.retained_row_index_field().is_none(),
        ]
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        if self.scan_plan.contract.retained_row_index_field().is_some() {
            // DeltaScanExec requires one stream to preserve physical row order for retained row
            // indexes.
            InputDistributionRequirements::new(vec![Distribution::SinglePartition])
        } else {
            InputDistributionRequirements::new(vec![Distribution::UnspecifiedDistribution])
        }
    }

    // TODO: setting this will fail certain tests, but why
    // fn maintains_input_order(&self) -> Vec<bool> {
    //     vec![true]
    // }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return plan_err!("DeltaScan: wrong number of children {}", children.len());
        }
        let input = children.remove(0);
        if self.has_deletion_vectors() {
            self.validate_dv_child_topology(&input)?;
        }
        let replacement = match options.children_properties {
            ChildrenPropertiesMode::Keep => self.with_new_input_same_properties(input),
            ChildrenPropertiesMode::Recompute => self.with_new_input(input),
        };
        if replacement.has_deletion_vectors() {
            replacement
                .dv_child_topology_validation
                .get_or_init(|| Ok(()));
        }
        Ok(Arc::new(replacement))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if self.scan_plan.contract.retained_row_index_field().is_some() {
            // Retained row indexes use per-partition ordinal state and keep their planned file
            // ownership rather than asking this node to repartition again.
            return Ok(None);
        }
        if self.has_deletion_vectors() {
            // DV file groups are already balanced during planning. Declining another repartition
            // also keeps every RebaseCoverageExec directly on its Parquet scan.
            return Ok(None);
        }

        if let Some(input) = self.input.repartitioned(target_partitions, config)? {
            Ok(Some(Arc::new(self.with_new_input(input))))
        } else {
            Ok(None)
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // Optimizer rules can replace children after initial construction. Revalidate the exact
        // final child immediately before it receives this partition's execution-local rebase
        // tracker. In particular, no RepartitionExec may initialize several guarded inputs with
        // the first output partition's TaskContext.
        if self.has_deletion_vectors() {
            self.validate_dv_child_topology_once()?;
        }

        // Normal planning enforces this through EnforceDistribution. Keep this check for
        // callers that build DeltaScanExec directly or replace its child plan.
        let retains_row_index = self.scan_plan.contract.retained_row_index_field().is_some();
        if retains_row_index {
            let input_partition_count = self.input.properties().partitioning.partition_count();
            if input_partition_count > 1 {
                return plan_err!(
                    "DeltaScanExec retained row indexes require a single input partition, got {input_partition_count}"
                );
            }
        }

        // A scan that converts the decoded batches itself has a tracker for this run, which the
        // coverage guards above its Parquet scans share through the context of the run. The
        // tracker is made, with its generation, before the input is executed.
        let (tracker, context) = if self.rebase_after_decode {
            let tracker = rebase::CoverageTracker::new();
            let session_config = context
                .session_config()
                .clone()
                .with_extension(Arc::clone(&tracker));
            let context = Arc::new(TaskContext::new(
                context.task_id(),
                context.session_id(),
                session_config,
                context.scalar_functions().clone(),
                context.higher_order_functions().clone(),
                context.aggregate_functions().clone(),
                context.window_functions().clone(),
                context.runtime_env(),
            ));
            (Some(tracker), context)
        } else {
            (None, context)
        };

        // Some inputs open all files as soon as they are executed. With a file pruner, execute
        // the input at the first poll, after the pruner has set the kept files in the input's
        // predicate.
        let input = match &self.file_pruner {
            Some(pruner) => {
                let pruner = Arc::clone(pruner);
                let input = Arc::clone(&self.input);
                let stream = futures::stream::once(async move {
                    pruner.start().await?;
                    input.execute(partition, context)
                })
                .try_flatten();
                Box::pin(RecordBatchStreamAdapter::new(self.input.schema(), stream))
            }
            None => self.input.execute(partition, context)?,
        };
        Ok(Box::pin(DeltaScanStream {
            scan_plan: Arc::clone(&self.scan_plan),
            kernel_type: Arc::clone(self.scan_plan.scan.logical_schema()).into(),
            input,
            baseline_metrics: BaselineMetrics::new(&self.metrics, partition),
            transforms: Arc::clone(&self.transforms),
            entries: self.dv_state.entries().cloned(),
            rebase_after_decode: tracker,
            #[cfg(test)]
            skip_decoded_rebase: self.skip_decoded_rebase,
            public_file_ids: Arc::clone(&self.public_file_ids),
            input_file_id_column: self.input_file_id_column.clone(),
            file_id_column: self.file_id_column.clone(),
            row_index_field: self.scan_plan.contract.retained_row_index_field(),
            row_index_by_file: HashMap::new(),
            pending: VecDeque::new(),
            schema_adapter: super::SchemaAdapter::new(Arc::clone(
                &self.scan_plan.contract.result_schema,
            )),
        }))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn supports_limit_pushdown(&self) -> bool {
        !self.has_deletion_vectors() && self.input.supports_limit_pushdown()
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        if self.has_deletion_vectors() {
            CardinalityEffect::LowerEqual
        } else {
            CardinalityEffect::Equal
        }
    }

    fn fetch(&self) -> Option<usize> {
        if self.has_deletion_vectors() {
            None
        } else {
            self.input.fetch()
        }
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        if self.has_deletion_vectors() {
            return None;
        }
        let new_input = self.input.with_fetch(limit)?;
        Some(Arc::new(self.with_new_input_same_properties(new_input)))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        // We remap the child's column statistics onto the logical output schema in
        // `map_statistics`, so we need the child's statistics resolved.
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let stats = input_stats.first().ok_or_else(|| {
            internal_datafusion_err!("DeltaScanExec expects statistics for exactly one child")
        })?;
        self.map_statistics(Statistics::clone(stats)).map(Arc::new)
    }

    fn gather_filters_for_pushdown(
        &self,
        _phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        _config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        if self.has_deletion_vectors() {
            return Ok(FilterDescription::all_unsupported(
                &parent_filters,
                &self.children(),
            ));
        }

        let column_mapping = self
            .scan_plan
            .table_configuration()
            .is_feature_enabled(&TableFeature::ColumnMapping);
        let parquet_source_predicates = self.parquet_source_predicates();

        let adapter_factory = DeltaPhysicalExprAdapterFactory;
        let logical_schema = if column_mapping {
            Arc::new(Schema::new_with_metadata(
                self.scan_plan
                    .contract
                    .result_schema
                    .fields()
                    .iter()
                    .map(Self::with_pushdown_field_ids)
                    .collect::<Fields>(),
                self.scan_plan.contract.result_schema.metadata().clone(),
            ))
        } else {
            Arc::clone(&self.scan_plan.contract.result_schema)
        };
        let adapted_filters = adapter_factory
            .create(logical_schema, self.input.schema())
            .map(|adapter| {
                parent_filters
                    .iter()
                    .map(|filter| {
                        let dynamic =
                            DynamicFilterTracking::classify(filter).contains_dynamic_filter();
                        if self.references_delta_materialized_column(filter)
                            || (column_mapping && !dynamic)
                        {
                            return Self::unsupported_child_filter();
                        }
                        let Ok(adapted) = adapter.rewrite(Arc::clone(filter)) else {
                            return Self::unsupported_child_filter();
                        };
                        let supported = if dynamic {
                            self.dynamic_filter_mapping_is_safe(filter, &adapted)
                        } else {
                            !Self::predicate_is_already_attached(
                                &adapted,
                                &parquet_source_predicates,
                            )
                        };
                        if supported {
                            adapted
                        } else {
                            Self::unsupported_child_filter()
                        }
                    })
                    .collect::<Vec<_>>()
            });

        match adapted_filters {
            Ok(filters) => FilterDescription::from_children(filters, &self.children()),
            Err(_) => Ok(FilterDescription::all_unsupported(
                &parent_filters,
                &self.children(),
            )),
        }
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let logical_schema = &self.scan_plan.contract.result_schema;
        let filters = child_pushdown_result
            .parent_filters
            .iter()
            .map(|result| {
                let references_rebased_column = self.rebases_datetimes
                    && collect_columns(&result.filter).iter().any(|column| {
                        logical_schema
                            .fields()
                            .get(column.index())
                            .filter(|field| field.name() == column.name())
                            .is_some_and(|field| {
                                rebase::data_type_contains_rebaseable_datetime(field.data_type())
                            })
                    });
                if references_rebased_column {
                    // The child may keep this predicate for pruning, but whether the parent filter
                    // is dropped must not depend on how a Parquet reader applies it per file.
                    PushedDown::No
                } else {
                    result.all()
                }
            })
            .collect();
        Ok(FilterPushdownPropagation::with_parent_pushdown_result(
            filters,
        ))
    }

    fn apply_expressions(
        &self,
        _expr_rewriter: &mut dyn FnMut(
            &Arc<dyn PhysicalExpr>,
        ) -> Result<TreeNodeRecursion, DataFusionError>,
    ) -> Result<TreeNodeRecursion, DataFusionError> {
        Ok(TreeNodeRecursion::Continue)
    }
}

/// Stream that produces logical RecordBatches from a Delta table scan.
///
/// Consumes raw Parquet data from the input stream and applies Delta Lake transformations
/// per-file to yield logical table data. Handles:
///
/// - Deletion vectors: Filters rows marked as deleted
/// - Column transforms: Applies partition value injection and column mapping
/// - Schema projection: Projects to requested columns only
/// - Type casting: Ensures output matches expected logical schema
///
/// Input batches may contain rows from multiple file IDs (e.g., due to upstream coalescing).
/// The stream splits such batches by contiguous file-id runs and applies per-file transforms.
struct DeltaScanStream {
    scan_plan: Arc<KernelScanPlan>,
    /// Kernel data type for the data after transformations
    kernel_type: KernelDataType,
    /// Input stream yielding raw data read from data files.
    input: SendableRecordBatchStream,
    /// Execution metrics
    baseline_metrics: BaselineMetrics,
    /// Transforms to be applied to data read from individual files
    transforms: Arc<HashMap<String, ExpressionRef>>,
    /// DV masks and Parquet row counts by scan file ID.
    entries: Option<Arc<HashMap<String, DeletionVectorEntry>>>,
    /// Public file paths keyed by compact scan file id.
    public_file_ids: Arc<super::PublicFileIdMap>,
    /// File id column name carried by the input batches for per file correlation.
    input_file_id_column: String,
    /// User-visible file-id column name when projected in the output.
    file_id_column: Option<String>,
    /// Row index field included in projected output.
    row_index_field: Option<FieldRef>,
    /// Per-file coverage tokens of a scan that converts here, see
    /// [`DeltaScanExec::with_datetime_rebase`].
    rebase_after_decode: Option<Arc<rebase::CoverageTracker>>,
    /// Fault injection for tests: convert nothing.
    #[cfg(test)]
    skip_decoded_rebase: bool,
    /// Per file ordinal state for this execution partition.
    ///
    /// `DataSourceExec` assigns whole `PartitionedFile`s to file groups. Each physical file has
    /// one scan stream partition owner.
    row_index_by_file: HashMap<String, u64>,
    pending: VecDeque<RecordBatch>,
    /// Cached schema adapter for efficient batch adaptation across batches
    schema_adapter: super::SchemaAdapter,
}

impl DeltaScanStream {
    fn batch_project(&mut self, batch: RecordBatch) -> Result<Vec<RecordBatch>> {
        // Clone the metric so the timer guard does not immutably borrow `self`,
        // which would conflict with the `&mut self` calls below.
        let elapsed = self.baseline_metrics.elapsed_compute().clone();
        let _timer = elapsed.timer();

        if batch.num_rows() == 0 {
            return Ok(vec![RecordBatch::new_empty(self.schema())]);
        }

        let file_id_idx = file_id_column_idx(&batch, &self.input_file_id_column)?;
        let file_runs = split_by_file_id_runs(&batch, file_id_idx)?;

        let mut results = Vec::with_capacity(file_runs.len());
        for (file_id, slice) in file_runs {
            results.push(self.batch_project_single_file(slice, file_id, file_id_idx)?);
        }
        Ok(results)
    }

    fn batch_project_single_file(
        &mut self,
        batch: RecordBatch,
        file_id: String,
        mut file_id_idx: usize,
    ) -> Result<RecordBatch> {
        let mut batch = if let Some(entries) = &self.entries {
            let entry = entries.get(&file_id).ok_or_else(|| {
                DataFusionError::Execution(format!("unknown compact file id '{file_id}'"))
            })?;
            let position_idx = batch.schema().index_of(super::PHYSICAL_POSITION_COLUMN)?;
            let mut filtered = if let Some(mask) = &entry.keep_mask {
                let positions = batch
                    .column(position_idx)
                    .as_any()
                    .downcast_ref::<arrow_array::Int64Array>()
                    .ok_or_else(|| {
                        DataFusionError::Execution("physical row position is not Int64".into())
                    })?;
                let selection = positions
                    .iter()
                    .map(|position| {
                        let position = position.ok_or_else(|| {
                            DataFusionError::Execution("null physical row position".into())
                        })?;
                        let position = u64::try_from(position).map_err(|_| {
                            DataFusionError::Execution("negative physical row position".into())
                        })?;
                        if entry.row_count.is_some_and(|count| position >= count) {
                            return exec_err!(
                                "physical row position {position} exceeds file bounds"
                            );
                        }
                        let index = usize::try_from(position).map_err(|_| {
                            DataFusionError::Execution(
                                "physical row position overflows usize".into(),
                            )
                        })?;
                        // Kernel omits trailing live rows from DV masks.
                        Ok(mask.get(index).copied().unwrap_or(true))
                    })
                    .collect::<Result<BooleanArray>>()?;
                filter_record_batch(&batch, &selection)?
            } else {
                batch
            };
            if position_idx < file_id_idx {
                file_id_idx -= 1;
            }
            filtered.remove_column(position_idx);
            filtered
        } else {
            batch
        };
        batch.remove_column(file_id_idx);

        if let Some(tracker) = &self.rebase_after_decode {
            // The rows of this file came from one open of it in this run. Having no record of
            // that open is an error, not a file with nothing to convert.
            let coverage = tracker.decoded_open(&file_id)?;
            if let Some(spec) = coverage.spec() {
                #[cfg(test)]
                let skip = self.skip_decoded_rebase;
                #[cfg(not(test))]
                let skip = false;
                if !skip {
                    // Claim the file immediately before converting it.
                    coverage.claim_for_decoded_batches();
                    batch =
                        rebase::rebase_record_batch(batch, spec).map_err(DataFusionError::from)?;
                }
                // A LEGACY file that nobody converted must not be returned.
                coverage.ensure_claimed()?;
            }
        }

        let result = if let Some(transform) = self.transforms.get(&file_id) {
            let evaluator = ARROW_HANDLER
                .new_expression_evaluator(
                    self.scan_plan.scan.physical_schema().clone(),
                    transform.clone(),
                    self.kernel_type.clone(),
                )
                .map_err(|e| DataFusionError::External(Box::new(e)))?;

            evaluator
                .evaluate_arrow(batch)
                .map_err(|e| DataFusionError::External(Box::new(e)))?
        } else {
            batch
        };

        let result = if let Some(file_id_column) = &self.file_id_column {
            let public_file_id = super::public_file_id(&self.public_file_ids, &file_id)?;
            let file_id_field = file_id_field(Some(file_id_column));
            let file_id_col =
                super::file_id_array_for_value(&file_id_field, public_file_id, result.num_rows())?;
            super::finalize_transformed_batch(
                result,
                &self.scan_plan,
                Some((file_id_col, file_id_field)),
                &mut self.schema_adapter,
            )
        } else {
            super::finalize_transformed_batch(
                result,
                &self.scan_plan,
                None,
                &mut self.schema_adapter,
            )
        }?;

        self.append_row_index(result, &file_id)
    }

    fn append_row_index(&mut self, batch: RecordBatch, file_id: &str) -> Result<RecordBatch> {
        let Some(row_index_field) = self.row_index_field.clone() else {
            return Ok(batch);
        };

        let row_count = u64::try_from(batch.num_rows()).map_err(|_| {
            internal_datafusion_err!("batch row count does not fit u64 while assigning row indexes")
        })?;
        let next_row_index = self
            .row_index_by_file
            .entry(file_id.to_string())
            .or_default();
        let end = next_row_index.checked_add(row_count).ok_or_else(|| {
            internal_datafusion_err!(
                "row index overflow while assigning row indexes for file '{file_id}'"
            )
        })?;

        // MERGE keys surviving rows by one-based ordinal. These retained indexes intentionally
        // count rows emitted after Parquet predicate and DV filtering, while physical DV positions
        // are zero-based absolute file positions carried in a separate virtual column.
        let values = if row_count == 0 {
            Vec::new()
        } else {
            ((*next_row_index + 1)..=end).collect()
        };
        *next_row_index = end;

        let row_index: ArrayRef = Arc::new(UInt64Array::from(values));
        let mut columns = batch.columns().to_vec();
        columns.push(row_index);
        let mut fields = batch.schema().fields().to_vec();
        fields.push(row_index_field);

        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }
}

impl Stream for DeltaScanStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(batch) = self.pending.pop_front() {
            return self
                .baseline_metrics
                .record_poll(Poll::Ready(Some(Ok(batch))));
        }

        let poll = self.input.poll_next_unpin(cx).map(|x| match x {
            Some(Ok(batch)) => {
                let projected = match self.batch_project(batch) {
                    Ok(outputs) => {
                        let mut outputs = outputs.into_iter();
                        match outputs.next() {
                            Some(first) => {
                                self.pending.extend(outputs);
                                Ok(first)
                            }
                            None => {
                                Err(internal_datafusion_err!("batch_project returned no output"))
                            }
                        }
                    }
                    Err(err) => Err(err),
                };
                Some(projected)
            }
            other => other,
        });

        self.baseline_metrics.record_poll(poll)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let (low, _high) = self.input.size_hint();
        (self.pending.len() + low, None)
    }
}

impl RecordBatchStream for DeltaScanStream {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.scan_plan.contract.output_schema)
    }
}

#[inline]
fn file_id_column_idx(batch: &RecordBatch, file_id_column: &str) -> Result<usize> {
    batch
        .schema_ref()
        .fields()
        .iter()
        .position(|f| f.name() == file_id_column)
        .ok_or_else(|| {
            internal_datafusion_err!(
                "Expected column '{}' to be present in the input",
                file_id_column
            )
        })
}

/// Split batch into contiguous runs by file ID. Compares dictionary keys for efficiency.
/// Returns zero-copy slices. Errors on null file IDs or unexpected column type.
fn split_by_file_id_runs(
    batch: &RecordBatch,
    file_id_idx: usize,
) -> Result<Vec<(String, RecordBatch)>> {
    if batch.num_rows() == 0 {
        return Ok(Vec::new());
    }

    let dict = batch
        .column(file_id_idx)
        .as_any()
        .downcast_ref::<arrow_array::DictionaryArray<UInt16Type>>()
        .ok_or_else(|| {
            internal_datafusion_err!(
                "Expected file id column '{}' to be Dictionary<UInt16, Utf8|Utf8View>, got {:?}",
                batch.schema_ref().field(file_id_idx).name(),
                batch.column(file_id_idx).data_type()
            )
        })?;

    // Parquet reads may yield Utf8 or Utf8View depending on DataFusion settings.
    // Accept either for the synthetic file id column.
    let keys = dict.keys();

    enum FileIdValues<'a> {
        Utf8(&'a StringArray),
        Utf8View(&'a StringViewArray),
    }

    let values = if let Some(values) = dict
        .values()
        .as_ref()
        .as_any()
        .downcast_ref::<StringArray>()
    {
        FileIdValues::Utf8(values)
    } else if let Some(values) = dict
        .values()
        .as_ref()
        .as_any()
        .downcast_ref::<StringViewArray>()
    {
        FileIdValues::Utf8View(values)
    } else {
        return Err(internal_datafusion_err!(
            "Expected file id column '{}' to be Dictionary<UInt16, Utf8|Utf8View>, got {:?}",
            batch.schema_ref().field(file_id_idx).name(),
            batch.column(file_id_idx).data_type()
        ));
    };

    let file_id_for_row = |row: usize| -> String {
        let key = keys.value(row) as usize;
        match values {
            FileIdValues::Utf8(arr) => arr.value(key).to_string(),
            FileIdValues::Utf8View(arr) => arr.value(key).to_string(),
        }
    };

    if dict.is_null(0) {
        return Err(internal_datafusion_err!("file id value must not be null"));
    }

    let mut prev_key = keys.value(0);
    let mut start = 0usize;
    let mut runs = Vec::new();

    for i in 1..batch.num_rows() {
        if dict.is_null(i) {
            return Err(internal_datafusion_err!("file id value must not be null"));
        }
        let key = keys.value(i);
        if key != prev_key {
            let file_id = file_id_for_row(start);
            runs.push((file_id, batch.slice(start, i - start)));
            start = i;
            prev_key = key;
        }
    }

    let file_id = file_id_for_row(start);
    runs.push((file_id, batch.slice(start, batch.num_rows() - start)));

    Ok(runs)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::AsArray;
    use arrow::datatypes::{DataType, Field, Fields, Schema, UInt64Type};
    use arrow_array::Array;
    use arrow_array::ArrayAccessor;
    use datafusion::{
        catalog::MemTable,
        common::{ToDFSchema, stats::Precision},
        datasource::{TableProvider, physical_plan::ParquetSource},
        logical_expr::Operator,
        physical_expr::expressions::{
            BinaryExpr, Column, DynamicFilterPhysicalExpr, lit as physical_lit,
        },
        physical_expr::{Distribution, Partitioning},
        physical_plan::{
            PhysicalExpr,
            coalesce_partitions::CoalescePartitionsExec,
            collect, collect_partitioned,
            filter_pushdown::{FilterPushdownPhase, PushedDown},
            metrics::MetricValue,
            repartition::RepartitionExec,
            statistics::StatisticsContext,
        },
        physical_planner::DefaultPhysicalPlanner,
        prelude::{SessionConfig, col, lit},
        scalar::ScalarValue,
    };
    use datafusion_datasource::{
        FileRange,
        file::FileSource as _,
        file_groups::FileGroup,
        file_scan_config::{FileScanConfig, FileScanConfigBuilder},
        source::DataSourceExec,
    };

    use super::*;
    use crate::{
        assert_batches_sorted_eq,
        delta_datafusion::{
            DeltaScanConfig, session::create_session, table_provider::next::FILE_ID_COLUMN_DEFAULT,
        },
        test_utils::{TestResult, TestTables, open_fs_path},
    };

    fn data_source_exec(plan: &Arc<dyn ExecutionPlan>) -> &DataSourceExec {
        if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
            source
        } else if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
            data_source_exec(coalesce.input())
        } else if let Some(guard) = plan.downcast_ref::<rebase::RebaseCoverageExec>() {
            data_source_exec(guard.input())
        } else {
            panic!(
                "fixture must contain one DataSourceExec, found {}",
                plan.name()
            )
        }
    }

    fn metric_sum(plan: &Arc<dyn ExecutionPlan>, name: &str) -> usize {
        let own = plan
            .metrics()
            .map(|metrics| {
                metrics
                    .iter()
                    .filter(|metric| metric.value().name() == name)
                    .map(|metric| match metric.value() {
                        MetricValue::PruningMetrics {
                            pruning_metrics, ..
                        } => pruning_metrics.pruned(),
                        value => value.as_usize(),
                    })
                    .sum::<usize>()
            })
            .unwrap_or_default();
        own + plan
            .children()
            .into_iter()
            .map(|child| metric_sum(child, name))
            .sum::<usize>()
    }

    fn parquet_predicate_count(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let own = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
            .and_then(|config| config.file_source.downcast_ref::<ParquetSource>())
            .and_then(ParquetSource::filter)
            .is_some() as usize;
        own + plan
            .children()
            .into_iter()
            .map(parquet_predicate_count)
            .sum::<usize>()
    }

    #[tokio::test]
    async fn test_scan_nested() -> TestResult {
        let table = open_fs_path("../test/tests/data/nested_types");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;

        let batches = collect(scan, session.task_ctx()).await?;
        let expected = vec![
            "+----+-----------------------------+-----------------+--------------------------+",
            "| pk | struct                      | array           | map                      |",
            "+----+-----------------------------+-----------------+--------------------------+",
            "| 0  | {float64: 0.0, bool: true}  | [0]             | {}                       |",
            "| 1  | {float64: 1.0, bool: false} | [0, 1]          | {0: 0}                   |",
            "| 2  | {float64: 2.0, bool: true}  | [0, 1, 2]       | {0: 0, 1: 1}             |",
            "| 3  | {float64: 3.0, bool: false} | [0, 1, 2, 3]    | {0: 0, 1: 1, 2: 2}       |",
            "| 4  | {float64: 4.0, bool: true}  | [0, 1, 2, 3, 4] | {0: 0, 1: 1, 2: 2, 3: 3} |",
            "+----+-----------------------------+-----------------+--------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider
            .scan(&session.state(), None, &[col("letter").eq(lit("b"))], None)
            .await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some());
        assert_eq!(downcast.unwrap().file_id_column.as_deref(), Some("file_id"));

        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        // Verify that file_id column is present in the result
        assert!(data[0].schema().column_with_name("file_id").is_some());
        assert_eq!(data[0].num_rows(), 1);

        // Verify file_id column has the correct type
        let schema = data[0].schema();
        let file_id_field = schema.column_with_name("file_id").unwrap().1;
        match file_id_field.data_type() {
            DataType::Dictionary(_, value_type)
                if value_type.as_ref() == &DataType::Utf8
                    || value_type.as_ref() == &DataType::Utf8View =>
            {
                // ok
            }
            other => panic!("unexpected file_id dtype: {other:?}"),
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_projection() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        // Select only data and file_id columns (both can be satisfied from metadata)
        let data_idx = provider.schema().index_of("data").unwrap();
        let file_id_idx = provider.schema().index_of("file_id").unwrap();

        let scan = provider
            .scan(
                &session.state(),
                Some(&[data_idx, file_id_idx]),
                &[col("letter").eq(lit("b"))],
                None,
            )
            .await?;

        // Scan could be either DeltaScanExec or DeltaScanMetaExec depending on whether
        // data column requires physical file access
        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        // Should have 2 columns: data and file_id
        assert_eq!(data[0].num_columns(), 2);
        assert!(data[0].schema().column_with_name("data").is_some());
        assert!(data[0].schema().column_with_name("file_id").is_some());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_provider_does_not_force_output_when_unprojected() -> TestResult
    {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());
        let id_idx = provider.schema().index_of("id").unwrap();

        let scan = provider
            .scan(&session.state(), Some(&[id_idx]), &[], None)
            .await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some());
        assert!(downcast.unwrap().file_id_column.is_none());

        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        assert!(!data.is_empty());
        assert_eq!(data[0].num_columns(), 1);
        assert!(data[0].schema().column_with_name("id").is_some());
        assert!(data[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_adapts_override_schema_predicates() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/multi_partitioned");
        table.load().await?;

        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::new(
            table.snapshot()?.snapshot().clone(),
            DeltaScanConfig::default().with_schema(
                crate::delta_datafusion::table_provider::next::test_multi_partitioned_override_schema(),
            ),
        )?
        .with_log_store(table.log_store());

        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let filter = session.state().create_physical_expr(
            col("number").lt(lit(ScalarValue::TimestampMillisecond(Some(7), None))),
            &exec.schema().clone().to_dfschema()?,
        )?;

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Pre,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::Yes));

        let input_batches = collect(Arc::clone(&exec.input), session.task_ctx()).await?;
        assert!(!input_batches.is_empty());
        child_filters[0][0].predicate.evaluate(&input_batches[0])?;

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_rejects_delta_materialized_dynamic_filters()
    -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let letter_idx = exec.schema().index_of("letter")?;
        assert!(exec.schema().field_with_name("letter").is_ok());
        assert!(exec.input.schema().field_with_name("letter").is_err());

        let letter: Arc<dyn PhysicalExpr> = Arc::new(Column::new("letter", letter_idx));
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&letter),
            Operator::Eq,
            physical_lit("a"),
        ));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(vec![letter], predicate));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_rejects_mixed_delta_materialized_dynamic_filters()
    -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let letter_idx = exec.schema().index_of("letter")?;
        let number_idx = exec.schema().index_of("number")?;
        assert!(exec.schema().field_with_name("letter").is_ok());
        assert!(exec.schema().field_with_name("number").is_ok());
        assert!(exec.input.schema().field_with_name("letter").is_err());
        assert!(exec.input.schema().field_with_name("number").is_ok());

        let letter: Arc<dyn PhysicalExpr> = Arc::new(Column::new("letter", letter_idx));
        let number: Arc<dyn PhysicalExpr> = Arc::new(Column::new("number", number_idx));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![letter, number],
            physical_lit(true),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_rejects_file_id_filters() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());
        let id_idx = provider.schema().index_of("id")?;

        let scan = provider
            .scan(
                &session.state(),
                Some(&[id_idx]),
                &[col("file_id").eq(lit("file:///tmp/part-00000.parquet"))],
                None,
            )
            .await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let file_id_idx = exec.schema().index_of("file_id")?;
        let file_id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("file_id", file_id_idx));
        let filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&file_id),
            Operator::Eq,
            physical_lit("file:///tmp/part-00000.parquet"),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_keeps_data_filter_when_file_id_filter_is_present()
    -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let file_id_idx = exec.schema().index_of("file_id")?;
        let id_idx = exec.schema().index_of("id")?;
        assert!(exec.input.schema().field_with_name("id").is_ok());
        let file_id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("file_id", file_id_idx));
        let id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", id_idx));
        let file_id_filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            file_id,
            Operator::Eq,
            physical_lit("file:///tmp/part-00000.parquet"),
        ));
        let id_filter: Arc<dyn PhysicalExpr> =
            Arc::new(DynamicFilterPhysicalExpr::new(vec![id], physical_lit(true)));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![
                file_id_filter,
                id_filter,
                placeholder(vec![Arc::new(Column::new("unknown", 100))]),
            ],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 3);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));
        assert!(matches!(child_filters[0][1].discriminant, PushedDown::Yes));
        assert!(matches!(child_filters[0][2].discriminant, PushedDown::No));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_keeps_parquet_dynamic_filters() -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let id_idx = exec.schema().index_of("id")?;
        assert!(exec.schema().field_with_name("id").is_ok());
        assert!(exec.input.schema().field_with_name("id").is_ok());

        let data: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", id_idx));
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![data],
            physical_lit(true),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 1);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::Yes));

        Ok(())
    }

    #[tokio::test]
    async fn test_gather_filters_for_pushdown_splits_column_mapping_parent_filters() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/table_with_column_mapping");
        table.load().await?;

        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let static_filter = session.state().create_physical_expr(
            col(r#""Super Name""#).eq(lit(ScalarValue::Utf8View(Some("Timothy Lamb".to_string())))),
            &exec.schema().clone().to_dfschema()?,
        )?;
        let column_idx = exec.schema().index_of("Super Name")?;
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("Super Name", column_idx));
        let dynamic_filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![column],
            physical_lit(true),
        ));

        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Pre,
            vec![static_filter, dynamic_filter],
            session.state().config().options(),
        )?;

        let child_filters = description.parent_filters();
        assert_eq!(child_filters.len(), 1);
        assert_eq!(child_filters[0].len(), 2);
        assert!(matches!(child_filters[0][0].discriminant, PushedDown::No));
        assert!(matches!(child_filters[0][1].discriminant, PushedDown::Yes));

        let batches = collect(Arc::clone(&exec.input), session.task_ctx()).await?;
        child_filters[0][1].predicate.evaluate(&batches[0])?;

        Ok(())
    }

    fn mapped_field(name: &str, data_type: DataType, id: i32) -> Field {
        Field::new(name, data_type, true).with_metadata(std::collections::HashMap::from([(
            parquet::arrow::PARQUET_FIELD_ID_META_KEY.to_string(),
            id.to_string(),
        )]))
    }

    fn logical_mapped_field(field: &FieldRef) -> FieldRef {
        let data_type = match field.data_type() {
            DataType::Struct(fields) => {
                DataType::Struct(fields.iter().map(logical_mapped_field).collect())
            }
            other => other.clone(),
        };
        let mut field = field.as_ref().clone().with_data_type(data_type);
        if let Some(id) = field
            .metadata_mut()
            .remove(parquet::arrow::PARQUET_FIELD_ID_META_KEY)
        {
            field.metadata_mut().insert("delta.columnMapping.id", id);
        }
        Arc::new(field)
    }

    async fn dynamic_filter_test_exec(
        logical: Schema,
        physical: Schema,
    ) -> TestResult<DeltaScanExec> {
        let mut table = open_fs_path("../test/tests/data/table_with_column_mapping");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let mut exec = scan.downcast_ref::<DeltaScanExec>().unwrap().clone();
        let contract = &mut Arc::make_mut(&mut exec.scan_plan).contract;
        contract.result_schema = Arc::new(Schema::new(
            logical
                .fields()
                .iter()
                .map(logical_mapped_field)
                .collect::<Fields>(),
        ));
        contract.output_schema = Arc::clone(&contract.result_schema);
        exec.input = Arc::new(datafusion::physical_plan::empty::EmptyExec::new(Arc::new(
            physical,
        )));
        exec.properties = plan_properties(&exec.scan_plan, &exec.input);
        Ok(exec)
    }

    fn placeholder(children: Vec<Arc<dyn PhysicalExpr>>) -> Arc<dyn PhysicalExpr> {
        Arc::new(DynamicFilterPhysicalExpr::new(children, physical_lit(true)))
    }

    #[tokio::test]
    async fn test_dynamic_filter_guard_maps_colliding_names_and_producer_updates() -> TestResult {
        let exec = dynamic_filter_test_exec(
            Schema::new(vec![
                mapped_field("a", DataType::Int64, 1),
                mapped_field("b", DataType::Int64, 2),
            ]),
            Schema::new(vec![
                mapped_field("storage_b", DataType::Int64, 2),
                mapped_field("b", DataType::Int64, 1),
            ]),
        )
        .await?;
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let producer = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&column)],
            physical_lit(true),
        ));
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![producer.clone()],
            &ConfigOptions::default(),
        )?;
        let filters = description.parent_filters();
        assert!(matches!(filters[0][0].discriminant, PushedDown::Yes));
        assert_eq!(
            collect_columns(&filters[0][0].predicate),
            datafusion::common::HashSet::from([Column::new("b", 1)])
        );
        let batch = RecordBatch::try_new(
            exec.input.schema(),
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![99, 0])),
                Arc::new(arrow_array::Int64Array::from(vec![10, 20])),
            ],
        )?;
        for (threshold, expected) in [(15_i64, vec![false, true]), (25, vec![false, false])] {
            producer.update(Arc::new(BinaryExpr::new(
                Arc::clone(&column),
                Operator::Gt,
                physical_lit(threshold),
            )))?;
            let actual = filters[0][0].predicate.evaluate(&batch)?.into_array(2)?;
            assert_eq!(actual.as_boolean(), &BooleanArray::from(expected));
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dynamic_filter_guard_rejects_bad_mappings_per_filter() -> TestResult {
        let logical = Schema::new(vec![
            mapped_field("a", DataType::Int64, 1),
            mapped_field("good", DataType::Int64, 3),
        ]);
        let cases = [
            vec![],
            vec![Field::new("a", DataType::Int64, true)],
            vec![mapped_field("a", DataType::Int64, 0)],
            vec![mapped_field("a", DataType::Int64, -1)],
            vec![mapped_field("a", DataType::Int64, 2)],
            vec![
                mapped_field("a", DataType::Int64, 1),
                mapped_field("other", DataType::Int64, 1),
            ],
            vec![mapped_field("a", DataType::Utf8, 1)],
            vec![Field::new("a", DataType::Int64, true).with_metadata(
                std::collections::HashMap::from([
                    (parquet::arrow::PARQUET_FIELD_ID_META_KEY.into(), "1".into()),
                    ("delta.columnMapping.id".into(), "2".into()),
                ]),
            )],
            vec![Field::new("a", DataType::Int64, true).with_metadata(
                std::collections::HashMap::from([(
                    parquet::arrow::PARQUET_FIELD_ID_META_KEY.into(),
                    "not-an-id".into(),
                )]),
            )],
            vec![
                mapped_field("a", DataType::Int64, 1),
                mapped_field("a", DataType::Int64, 2),
            ],
        ];
        for mut physical in cases {
            physical.push(mapped_field("storage_good", DataType::Int64, 3));
            let exec = dynamic_filter_test_exec(logical.clone(), Schema::new(physical)).await?;
            let description = exec.gather_filters_for_pushdown(
                FilterPushdownPhase::Post,
                vec![
                    placeholder(vec![Arc::new(Column::new("a", 0))]),
                    placeholder(vec![Arc::new(Column::new("good", 1))]),
                    placeholder(vec![Arc::new(Column::new("missing", 10))]),
                    placeholder(vec![Arc::new(Column::new("a", 1))]),
                ],
                &ConfigOptions::default(),
            )?;
            let filters = description.parent_filters();
            assert!(
                matches!(filters[0][0].discriminant, PushedDown::No),
                "{:?}",
                exec.input.schema()
            );
            assert!(
                matches!(filters[0][1].discriminant, PushedDown::Yes),
                "{:?}",
                exec.input.schema()
            );
            assert!(matches!(filters[0][2].discriminant, PushedDown::No));
            assert!(matches!(filters[0][3].discriminant, PushedDown::No));
        }
        let exec = dynamic_filter_test_exec(
            Schema::new(vec![
                mapped_field("a", DataType::Int64, 1),
                mapped_field("b", DataType::Int64, 1),
            ]),
            Schema::new(vec![mapped_field("a", DataType::Int64, 1)]),
        )
        .await?;
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![placeholder(vec![
                Arc::new(Column::new("a", 0)),
                Arc::new(Column::new("b", 1)),
            ])],
            &ConfigOptions::default(),
        )?;
        assert!(matches!(
            description.parent_filters()[0][0].discriminant,
            PushedDown::No
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_dynamic_filter_guard_nested_mapping_and_retained_row_index() -> TestResult {
        let logical_child = mapped_field("inner", DataType::Int64, 2);
        let physical_child = mapped_field("storage_inner", DataType::Int64, 2);
        let mut exec = dynamic_filter_test_exec(
            Schema::new(vec![mapped_field(
                "payload",
                DataType::Struct(vec![logical_child].into()),
                1,
            )]),
            Schema::new(vec![mapped_field(
                "storage",
                DataType::Struct(vec![physical_child.clone()].into()),
                1,
            )]),
        )
        .await?;
        let session = create_session().into_inner();
        let child = session.state().create_physical_expr(
            datafusion::functions::core::expr_fn::get_field(col("payload"), "inner"),
            &exec.schema().to_dfschema()?,
        )?;
        let producer = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&child)],
            physical_lit(true),
        ));
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![producer.clone()],
            &ConfigOptions::default(),
        )?;
        let filters = description.parent_filters();
        assert!(matches!(filters[0][0].discriminant, PushedDown::Yes));
        producer.update(Arc::new(BinaryExpr::new(
            child,
            Operator::Gt,
            physical_lit(15_i64),
        )))?;
        let batch = RecordBatch::try_new(
            exec.input.schema(),
            vec![Arc::new(arrow_array::StructArray::from(vec![(
                Arc::new(physical_child),
                Arc::new(arrow_array::Int64Array::from(vec![10, 20])) as ArrayRef,
            )]))],
        )?;
        assert_eq!(
            filters[0][0]
                .predicate
                .evaluate(&batch)?
                .into_array(2)?
                .as_boolean(),
            &BooleanArray::from(vec![false, true])
        );
        for nested in [
            Field::new("storage_inner", DataType::Int64, true),
            mapped_field("storage_inner", DataType::Int64, 9),
        ] {
            let mut invalid = exec.clone();
            invalid.input = Arc::new(datafusion::physical_plan::empty::EmptyExec::new(Arc::new(
                Schema::new(vec![mapped_field(
                    "storage",
                    DataType::Struct(vec![nested].into()),
                    1,
                )]),
            )));
            let rejected = invalid.gather_filters_for_pushdown(
                FilterPushdownPhase::Post,
                vec![placeholder(vec![Arc::new(Column::new("payload", 0))])],
                &ConfigOptions::default(),
            )?;
            assert!(matches!(
                rejected.parent_filters()[0][0].discriminant,
                PushedDown::No
            ));
        }
        let contract = &mut Arc::make_mut(&mut exec.scan_plan).contract;
        contract.row_index_field =
            Some(Arc::clone(contract.result_schema.fields().first().unwrap()));
        contract.retain_row_index = true;
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![placeholder(vec![Arc::new(Column::new("payload", 0))])],
            &ConfigOptions::default(),
        )?;
        assert!(matches!(
            description.parent_filters()[0][0].discriminant,
            PushedDown::No
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_dynamic_filter_guard_retains_renamed_legacy_date_parent() -> TestResult {
        use datafusion::physical_plan::filter_pushdown::ChildFilterPushdownResult;

        let mut exec = dynamic_filter_test_exec(
            Schema::new(vec![mapped_field("logical_date", DataType::Date32, 1)]),
            Schema::new(vec![mapped_field("storage_date", DataType::Date32, 1)]),
        )
        .await?;
        exec.rebases_datetimes = true;
        let filter = placeholder(vec![Arc::new(Column::new("logical_date", 0))]);
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![Arc::clone(&filter)],
            &ConfigOptions::default(),
        )?;
        assert!(matches!(
            description.parent_filters()[0][0].discriminant,
            PushedDown::Yes
        ));
        let result = exec.handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            ChildPushdownResult {
                parent_filters: vec![ChildFilterPushdownResult {
                    filter,
                    child_results: vec![PushedDown::Yes],
                }],
                self_filters: vec![vec![]],
            },
            &ConfigOptions::default(),
        )?;
        assert!(matches!(result.filters[0], PushedDown::No));
        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_groupby() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Query that groups by file_id to verify each file's contribution
        let df = session
            .sql("SELECT file_id, COUNT(*) as count FROM delta_table GROUP BY file_id ORDER BY file_id")
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Should have 2 or more groups (one for each file)
        assert!(batches[0].num_rows() >= 2);
        assert_eq!(batches[0].num_columns(), 2);

        // Verify file_id column is present
        assert!(batches[0].schema().column_with_name("file_id").is_some());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_without_file_id() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();

        let scan = provider
            .scan(&session.state(), None, &[col("letter").eq(lit("b"))], None)
            .await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some());
        assert!(downcast.unwrap().file_id_column.is_none());

        let data = collect_partitioned(scan, session.task_ctx())
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        // Verify that file_id column is NOT present when not requested
        assert!(data[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_all_data() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = create_session().into_inner();

        session.register_table("delta_table", provider).unwrap();

        // Query to verify file_id is present for all rows
        let df = session
            .sql("SELECT data, letter, file_id FROM delta_table WHERE letter = 'b'")
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Verify the result has the expected structure
        assert_eq!(batches[0].num_rows(), 1);
        assert_eq!(batches[0].num_columns(), 3);

        // Verify all expected columns are present
        assert!(batches[0].schema().column_with_name("data").is_some());
        assert!(batches[0].schema().column_with_name("letter").is_some());
        assert!(batches[0].schema().column_with_name("file_id").is_some());

        // Verify file_id column has a value (full file path)
        let file_id_col = batches[0].column_by_name("file_id").unwrap();
        assert_eq!(file_id_col.len(), 1);

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_filter_omits_unprojected_file_id_from_final_output()
    -> TestResult {
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session
            .register_table("delta_table", provider.clone())
            .unwrap();

        let file_id_batches = session
            .sql("SELECT CAST(file_id AS STRING) AS file_id FROM delta_table LIMIT 1")
            .await
            .unwrap()
            .collect()
            .await?;
        let file_id = file_id_batches[0].column(0).as_string_view().value(0);
        let file_id = file_id.replace('\'', "''");

        let df = session
            .sql(&format!(
                "SELECT id FROM delta_table WHERE file_id = '{file_id}'"
            ))
            .await
            .unwrap();
        let batches = df.collect().await?;

        assert_eq!(batches[0].num_columns(), 1);
        assert!(batches[0].schema().column_with_name("id").is_some());
        assert!(batches[0].schema().column_with_name("file_id").is_none());

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_extract_filename() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Extract just the filename from the full path using SQL
        // Use REVERSE and STRPOS to find the last '/' and extract everything after it
        let df = session
            .sql(
                "SELECT
                    data,
                    letter,
                    REVERSE(SUBSTRING(REVERSE(file_id), 1, STRPOS(REVERSE(file_id), '/') - 1)) as filename
                 FROM delta_table
                 WHERE letter = 'b'"
            )
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Verify the filename contains expected patterns (UUID and .parquet extension)
        let expected = vec![
            "+----------+--------+---------------------------------------------------------------------+",
            "| data     | letter | filename                                                            |",
            "+----------+--------+---------------------------------------------------------------------+",
            "| f09f9888 | b      | part-00000-b300ccc0-7096-4f4f-acf9-3811211dca3e.c000.snappy.parquet |",
            "+----------+--------+---------------------------------------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_multiple_files() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Query all data and extract filenames
        let df = session
            .sql(
                "SELECT
                    letter,
                    COUNT(*) as count,
                    REVERSE(SUBSTRING(REVERSE(file_id), 1, STRPOS(REVERSE(file_id), '/') - 1)) as filename
                 FROM delta_table
                 GROUP BY letter, file_id
                 ORDER BY letter, filename"
            )
            .await
            .unwrap();
        let batches = df.collect().await?;

        // Should have multiple groups (one for each unique file)
        assert!(batches[0].num_rows() >= 2);

        // Verify columns are present
        assert!(batches[0].schema().column_with_name("letter").is_some());
        assert!(batches[0].schema().column_with_name("count").is_some());
        assert!(batches[0].schema().column_with_name("filename").is_some());

        // Verify each group has a valid parquet filename
        //
        // DataFusion 55 changed `reverse()`'s signature from
        // `Signature::uniform(1, vec![Utf8View, Utf8, LargeUtf8])` to
        // `Signature::coercible(Native(logical_string()))` (apache/datafusion#23930).
        // The old uniform signature widened our dictionary-encoded `file_id` column to
        // `Utf8View` (first entry in the list); the new coercible signature preserves the
        // origin string type instead, so this expression now yields `Utf8` rather than
        // `Utf8View`. Normalize before asserting so the test is encoding-agnostic.
        let filename_raw = batches[0].column_by_name("filename").unwrap();
        let filename_flat = arrow::compute::cast(filename_raw, &DataType::Utf8View)?;
        let filename_col = filename_flat.as_string_view();

        for i in 0..filename_col.len() {
            let filename = filename_col.value(i);
            assert!(
                filename.ends_with(".parquet"),
                "Filename should end with .parquet: {}",
                filename
            );
            assert!(
                filename.contains("part-"),
                "Filename should contain 'part-': {}",
                filename
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_file_id_data_validation() -> TestResult {
        let table = open_fs_path("../test/tests/data/multi_partitioned");
        let provider = table.table_provider().with_file_column("file_id").await?;
        let session = Arc::new(create_session().into_inner());

        session.register_table("delta_table", provider).unwrap();

        // Query to validate that file_id is present for each partition
        let df = session
            .sql(
                "SELECT
                    letter,
                    data,
                    REVERSE(SUBSTRING(REVERSE(file_id), 1, STRPOS(REVERSE(file_id), '/') - 1)) as filename
                 FROM delta_table
                 WHERE letter = 'b'
                 ORDER BY letter"
            )
            .await
            .unwrap();
        let batches = df.collect().await?;

        let expected = vec![
            "+--------+----------+---------------------------------------------------------------------+",
            "| letter | data     | filename                                                            |",
            "+--------+----------+---------------------------------------------------------------------+",
            "| b      | f09f9888 | part-00000-b300ccc0-7096-4f4f-acf9-3811211dca3e.c000.snappy.parquet |",
            "+--------+----------+---------------------------------------------------------------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_statistics() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/all_primitive_types");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        // for scans without prodicates, we gather only top level statistic
        // and omit collecting column level statistics
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(statistics.num_rows, Precision::Exact(5));
        assert_eq!(statistics.total_byte_size, Precision::Inexact(3240));
        for col_stat in statistics.column_statistics.iter() {
            assert_eq!(col_stat.null_count, Precision::Absent);
            assert_eq!(col_stat.min_value, Precision::Absent);
            assert_eq!(col_stat.max_value, Precision::Absent);
        }

        // for scans with predicates, we gather full statistics
        let predicates = table
            .snapshot()?
            .schema()
            .field_names()
            .map(|c| col(c).is_not_null())
            .collect::<Vec<_>>();
        let scan = provider
            .scan(&session.state(), None, &predicates, None)
            .await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        for (col_stat, field) in statistics
            .column_statistics
            .iter()
            .zip(provider.schema().fields())
        {
            // skip boolean and binary columns as they do not have min/max stats
            if matches!(
                field.data_type(),
                &DataType::Boolean | &DataType::Binary | &DataType::BinaryView
            ) {
                assert!(matches!(col_stat.null_count, Precision::Inexact(_)));
                continue;
            }
            assert!(matches!(col_stat.null_count, Precision::Inexact(_)));
            assert!(matches!(col_stat.min_value, Precision::Inexact(_)));
            assert!(matches!(col_stat.max_value, Precision::Inexact(_)));
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_statistics_column_mapping() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/column_mapping");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        // for scans with predicates, we gather full statistics
        let predicates = table
            .snapshot()?
            .schema()
            .field_names()
            .map(|c| col(c).is_not_null())
            .collect::<Vec<_>>();
        let scan = provider
            .scan(&session.state(), None, &predicates, None)
            .await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(
            statistics.column_statistics.len(),
            provider.schema().fields().len()
        );
        for col_stat in statistics.column_statistics.iter() {
            assert!(matches!(col_stat.null_count, Precision::Inexact(_)));
            assert!(matches!(col_stat.min_value, Precision::Inexact(_)));
            assert!(matches!(col_stat.max_value, Precision::Inexact(_)));
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_statistics_partitioned() -> TestResult {
        let mut table = open_fs_path("../test/tests/data/multi_partitioned");
        table.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        // for scans with predicates, we gather full statistics
        let predicates = table
            .snapshot()?
            .schema()
            .field_names()
            .map(|c| col(c).is_not_null())
            .collect::<Vec<_>>();
        let scan = provider
            .scan(&session.state(), None, &predicates, None)
            .await?;
        let statistics = StatisticsContext::new().compute(scan.as_ref(), &StatisticsArgs::new())?;
        for (col_stat, _field) in statistics
            .column_statistics
            .iter()
            .zip(provider.schema().fields())
        {
            assert!(matches!(
                col_stat.null_count,
                Precision::Exact(_) | Precision::Inexact(_)
            ));
            assert!(matches!(
                col_stat.min_value,
                Precision::Exact(_) | Precision::Inexact(_)
            ));
            assert!(matches!(
                col_stat.max_value,
                Precision::Exact(_) | Precision::Inexact(_)
            ));
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_scan_with_deletion_vectors() -> TestResult {
        let table = open_fs_path("../test/tests/data/deletion_vectors");
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;

        let downcast = scan.downcast_ref::<DeltaScanExec>();
        assert!(downcast.is_some(), "Expected DeltaScanExec for DV test");

        let batches = collect(scan, session.task_ctx()).await?;

        let expected = vec![
            "+--------+-----+------------+",
            "| letter | int | date       |",
            "+--------+-----+------------+",
            "| b      | 228 | 1978-12-01 |",
            "+--------+-----+------------+",
        ];
        assert_batches_sorted_eq!(&expected, &batches);

        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_unsafe_pushdowns() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], Some(1)).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        assert!(matches!(
            exec.limit_behavior(),
            datafusion::physical_plan::execution_plan::LimitBehavior::Stops
        ));
        assert!(matches!(
            exec.cardinality_effect(),
            CardinalityEffect::LowerEqual
        ));
        assert_eq!(exec.fetch(), None);
        assert!(exec.with_fetch(Some(1)).is_none());

        let int_idx = exec.schema().index_of("int")?;
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("int", int_idx))],
            physical_lit(true),
        ));
        let description = exec.gather_filters_for_pushdown(
            FilterPushdownPhase::Post,
            vec![filter],
            session.state().config().options(),
        )?;
        assert!(matches!(
            description.parent_filters()[0][0].discriminant,
            PushedDown::No
        ));

        let batches = collect(scan, session.task_ctx()).await?;
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            1,
            "the limit must run after DV filtering removes four rows"
        );

        Ok(())
    }

    #[tokio::test]
    #[expect(deprecated)]
    async fn test_dv_scan_rejects_row_dropping_child_rewrites() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");
        let source_exec = data_source_exec(&exec.input);
        let config = source_exec
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("DataSourceExec must hold a parquet FileScanConfig");

        let mut fragment = config.file_groups[0][0].clone();
        fragment.range = Some(FileRange {
            start: 0,
            end: i64::try_from(fragment.object_meta.size / 2)?,
        });
        let fragmented_config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(vec![FileGroup::new(vec![fragment])])
            .with_output_partitioning(Some(Partitioning::UnknownPartitioning(1)))
            .build();
        let fragmented = DataSourceExec::from_data_source(fragmented_config);
        let coalesced: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(fragmented));

        let result = Arc::new(exec.clone()).replace_children(
            vec![coalesced],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
        assert!(
            result.is_err(),
            "coalescing to one output must not hide ranged DV file fragments"
        );

        let limited_config = FileScanConfigBuilder::from(config.clone())
            .with_limit(Some(1))
            .build();
        let limited: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(limited_config);
        let limited_result = Arc::new(exec.clone()).replace_children(
            vec![limited],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );

        let rebuilt: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config.clone());
        // The datetime conversion lives in the file source's expression adapter, which a rebuilt
        // scan over the same config keeps.
        assert!(
            Arc::new(exec.clone())
                .with_new_children(vec![rebuilt])
                .is_ok()
        );

        let parquet_source = config
            .file_source
            .downcast_ref::<ParquetSource>()
            .expect("FileScanConfig must hold ParquetSource");
        let rebound_config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(parquet_source.clone()))
            .build();
        let rebound: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(rebound_config);
        assert!(
            Arc::new(exec.clone())
                .with_new_children(vec![rebound])
                .is_err(),
            "legacy child replacement must retain the planned Parquet reader"
        );
        let mut changed_groups = config.file_groups.clone();
        changed_groups[0][0].object_meta.size += 1;
        let changed_config = FileScanConfigBuilder::from(config.clone())
            .with_file_groups(changed_groups)
            .with_output_partitioning(config.output_partitioning.clone())
            .build();
        let changed: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(changed_config);
        assert!(
            Arc::new(exec.clone())
                .with_new_children(vec![changed])
                .is_err(),
            "DV child replacement must retain validated object metadata"
        );
        let filtered_config = FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(parquet_source.with_predicate(physical_lit(false))))
            .build();
        let filtered: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(filtered_config);
        let filtered_result = Arc::new(exec.clone()).replace_children(
            vec![filtered],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        );
        assert!(
            limited_result.is_err() && filtered_result.is_err(),
            "DeltaScanExec must reject child rewrites that remove rows: limit={}, predicate={}",
            limited_result.is_err(),
            filtered_result.is_err()
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_downgrades_all_exact_physical_statistics() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let mut physical = Statistics::new_unknown(exec.input.schema().as_ref());
        physical.num_rows = Precision::Exact(5);
        physical.total_byte_size = Precision::Exact(1_006);
        let first_column = physical
            .column_statistics
            .first_mut()
            .expect("DV fixture must read at least one physical column");
        first_column.byte_size = Precision::Exact(128);
        first_column.sum_value = Precision::Exact(ScalarValue::Int64(Some(42)));

        let logical = exec.map_statistics(physical)?;
        assert_eq!(logical.num_rows, Precision::Inexact(5));
        assert_eq!(logical.total_byte_size, Precision::Inexact(1_006));
        assert_eq!(
            logical.column_statistics[0].byte_size,
            Precision::Inexact(128)
        );
        assert_eq!(
            logical.column_statistics[0].sum_value,
            Precision::Inexact(ScalarValue::Int64(Some(42)))
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_optimized_multi_group_dv_scan_is_concurrently_repeatable() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let config = SessionConfig::new().with_target_partitions(2);
        let session = Arc::new(datafusion::prelude::SessionContext::new_with_config(config));
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");
        let source_exec = data_source_exec(&exec.input);
        let source_config = source_exec
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("DataSourceExec must hold a parquet FileScanConfig");
        let original_file = source_config.file_groups[0][0].clone();
        let original_file_id = exec
            .dv_state
            .entries()
            .and_then(|entries| {
                entries
                    .iter()
                    .find(|(_, entry)| entry.keep_mask.is_some())
                    .map(|(id, _)| id.clone())
            })
            .expect("fixture must have one deletion vector mask");

        let duplicate_file_id = "duplicate".to_string();
        let source_url = url::Url::parse(&format!(
            "{}{}",
            source_config.object_store_url.as_str(),
            original_file.object_meta.location.as_ref()
        ))?;
        let source_path = source_url.to_file_path().map_err(|_| {
            std::io::Error::other(format!("fixture requires a file URL: {source_url}"))
        })?;
        let temp_dir = tempfile::tempdir()?;
        let duplicate_path = temp_dir.path().join("duplicate.parquet");
        std::fs::copy(&source_path, &duplicate_path)?;
        let duplicate_location = object_store::path::Path::from_filesystem_path(&duplicate_path)?;

        let mut duplicate_file = original_file.clone();
        duplicate_file.object_meta.location = duplicate_location.clone();
        let duplicate_object_meta = duplicate_file.object_meta.clone();
        duplicate_file.partition_values =
            vec![crate::delta_datafusion::file_id::wrap_file_id_value(
                duplicate_file_id.clone(),
            )];
        let grouped_config = FileScanConfigBuilder::from(source_config.clone())
            .with_file_groups(vec![
                FileGroup::new(vec![original_file]),
                FileGroup::new(vec![duplicate_file]),
            ])
            .with_output_partitioning(Some(Partitioning::UnknownPartitioning(2)))
            .build();
        // The rewritten scan keeps its coverage guard, as the planner put it above the scan.
        let grouped_input = Arc::new(rebase::RebaseCoverageExec::new(
            DataSourceExec::from_data_source(grouped_config),
        )) as Arc<dyn ExecutionPlan>;

        let mut entries = exec.dv_state.entries().unwrap().as_ref().clone();
        let duplicate_entry = entries
            .get(&original_file_id)
            .expect("fixture must provide the original mask")
            .clone();
        entries.insert(duplicate_file_id.clone(), duplicate_entry);
        let mut identities = exec
            .dv_state
            .physical_file_identities()
            .expect("fixture must provide physical DV identities")
            .clone();
        identities.insert(
            duplicate_file_id.clone(),
            super::super::PhysicalFileIdentity {
                object_store_url: source_config.object_store_url.clone(),
                object_meta: duplicate_object_meta,
            },
        );
        let dv_state = DvExecutionState::Physical {
            entries: Arc::new(entries),
            physical_file_identities: Arc::new(identities),
        };

        let grouped_scan: Arc<dyn ExecutionPlan> = Arc::new(DeltaScanExec::new(
            Arc::clone(&exec.scan_plan),
            grouped_input,
            Arc::clone(&exec.transforms),
            dv_state,
            Arc::clone(&exec.public_file_ids),
            exec.partition_stats.clone(),
            ExecutionPlanMetricsSet::new(),
        ));

        let optimized = DefaultPhysicalPlanner::default().optimize_physical_plan(
            grouped_scan,
            &session.state(),
            |_, _| {},
        )?;
        let optimized_scan = optimized
            .downcast_ref::<DeltaScanExec>()
            .expect("optimizer must retain DeltaScanExec");
        assert_eq!(
            optimized_scan
                .input
                .properties()
                .output_partitioning()
                .partition_count(),
            2,
            "fixture must retain both DV file groups as output partitions"
        );

        let (first, second) = tokio::join!(
            collect(Arc::clone(&optimized), session.task_ctx()),
            collect(optimized, session.task_ctx())
        );
        let expected = vec![
            "+--------+-----+------------+",
            "| letter | int | date       |",
            "+--------+-----+------------+",
            "| b      | 228 | 1978-12-01 |",
            "| b      | 228 | 1978-12-01 |",
            "+--------+-----+------------+",
        ];
        assert_batches_sorted_eq!(&expected, &first?);
        assert_batches_sorted_eq!(&expected, &second?);

        Ok(())
    }

    // DV test helpers
    const DV_TABLE_PATH: &str = "../test/tests/data/deletion_vectors";

    fn physical_dv_fixture() -> TestResult<tempfile::TempDir> {
        use delta_kernel::actions::deletion_vector_writer::{
            KernelDeletionVector, StreamingDeletionVectorWriter,
        };
        use parquet::arrow::ArrowWriter;
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("_delta_log"))?;
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut adds = Vec::new();
        for (file_index, ids) in [vec![0, 1, 2, 3, 4, 5], vec![6, 7]].into_iter().enumerate() {
            let path = format!("part-{file_index}.parquet");
            let file = std::fs::File::create(dir.path().join(&path))?;
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), None)?;
            for group in ids.chunks(3) {
                writer.write(&RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(arrow_array::Int64Array::from(group.to_vec()))],
                )?)?;
                writer.flush()?;
            }
            writer.close()?;
            let mut add = json!({
                "path": path,
                "partitionValues": {},
                "size": std::fs::metadata(dir.path().join(&path))?.len(),
                "modificationTime": 0,
                "dataChange": true,
                "stats": json!({
                    "numRecords": ids.len(),
                    "minValues": {"id": ids.first()},
                    "maxValues": {"id": ids.last()},
                    "nullCount": {"id": 0},
                }).to_string(),
            });
            if file_index == 0 {
                let dv_path = dir.path().join("dv-0.bin");
                let mut output = std::fs::File::create(&dv_path)?;
                let mut writer = StreamingDeletionVectorWriter::new(&mut output);
                let mut dv = KernelDeletionVector::new();
                dv.add_deleted_row_indexes([0, 2, 4]);
                let written = writer.write_deletion_vector(dv)?;
                writer.finalize()?;
                add["deletionVector"] = json!({
                    "storageType": "p",
                    "pathOrInlineDv": url::Url::from_file_path(dv_path).unwrap().as_str(),
                    "offset": written.offset,
                    "sizeInBytes": written.size_in_bytes,
                    "cardinality": 3,
                });
            }
            adds.push(json!({"add": add}));
        }
        let table_schema = json!({"type":"struct","fields":[{
            "name":"id","type":"long","nullable":false,"metadata":{}
        }]});
        let mut actions = vec![
            json!({"protocol":{"minReaderVersion":3,"minWriterVersion":7,
                "readerFeatures":["deletionVectors"],"writerFeatures":["deletionVectors"]}}),
            json!({"metaData":{"id":"c75e5410-d53e-4fb3-b848-2e595cda0001",
                "format":{"provider":"parquet","options":{}},
                "schemaString":table_schema.to_string(),"partitionColumns":[],"configuration":{}}}),
        ];
        actions.extend(adds);
        std::fs::write(
            dir.path().join("_delta_log/00000000000000000000.json"),
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn persisted_dv_descriptor(
        dir: &tempfile::TempDir,
        name: &str,
        deleted_rows: impl IntoIterator<Item = u64>,
    ) -> TestResult<serde_json::Value> {
        use delta_kernel::actions::deletion_vector_writer::{
            KernelDeletionVector, StreamingDeletionVectorWriter,
        };

        let dv_path = dir.path().join(name);
        let mut output = std::fs::File::create(&dv_path)?;
        let mut writer = StreamingDeletionVectorWriter::new(&mut output);
        let mut dv = KernelDeletionVector::new();
        dv.add_deleted_row_indexes(deleted_rows);
        let written = writer.write_deletion_vector(dv)?;
        writer.finalize()?;
        Ok(serde_json::json!({
            "storageType": "p",
            "pathOrInlineDv": url::Url::from_file_path(dv_path).unwrap().as_str(),
            "offset": written.offset,
            "sizeInBytes": written.size_in_bytes,
            "cardinality": written.cardinality,
        }))
    }

    fn replace_fixture_dv(
        dir: &tempfile::TempDir,
        deleted_rows: impl IntoIterator<Item = u64>,
    ) -> TestResult {
        let descriptor = persisted_dv_descriptor(dir, "dv-0.bin", deleted_rows)?;
        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["deletionVector"] = descriptor;
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(())
    }

    fn physical_dv_fixture_with_prunable_non_dv_file() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;

        let dir = physical_dv_fixture_with_three_row_groups()?;
        let path = dir.path().join("part-1.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut writer = ArrowWriter::try_new(std::fs::File::create(&path)?, schema.clone(), None)?;
        for ids in [vec![7, 7, 7], vec![9, 10, 11]] {
            writer.write(&RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int64Array::from(ids))],
            )?)?;
            writer.flush()?;
        }
        writer.close()?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-1.parquet")
            .expect("fixture must contain the non-DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        add["add"]["stats"] = serde_json::json!(
            serde_json::json!({
                "numRecords": 6,
                "minValues": {"id": 7},
                "maxValues": {"id": 11},
                "nullCount": {"id": 0},
            })
            .to_string()
        );
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_with_three_row_groups() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut writer = ArrowWriter::try_new(std::fs::File::create(&path)?, schema.clone(), None)?;
        for ids in [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]] {
            writer.write(&RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int64Array::from(ids))],
            )?)?;
            writer.flush()?;
        }
        writer.close()?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        add["add"]["stats"] = serde_json::json!(
            serde_json::json!({
                "numRecords": 9,
                "minValues": {"id": 0},
                "maxValues": {"id": 8},
                "nullCount": {"id": 0},
            })
            .to_string()
        );
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_with_three_row_groups_without_stats() -> TestResult<tempfile::TempDir> {
        let dir = physical_dv_fixture_with_three_row_groups()?;
        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["stats"] = serde_json::Value::Null;
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_with_large_middle_row_group() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;
        use parquet::basic::Compression;
        use parquet::file::properties::WriterProperties;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let properties = WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(&path)?,
            schema.clone(),
            Some(properties),
        )?;
        for ids in [
            vec![0, 1, 2],
            (3..10_003).collect::<Vec<_>>(),
            vec![20_000, 20_001, 20_002],
        ] {
            writer.write(&RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int64Array::from(ids))],
            )?)?;
            writer.flush()?;
        }
        writer.close()?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        add["add"]["stats"] = serde_json::json!(
            serde_json::json!({
                "numRecords": 10_006,
                "minValues": {"id": 0},
                "maxValues": {"id": 20_002},
                "nullCount": {"id": 0},
            })
            .to_string()
        );
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_with_page_indexes() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::WriterProperties;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let properties = WriterProperties::builder()
            .set_data_page_row_count_limit(3)
            .set_max_row_group_row_count(Some(12))
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(&path)?,
            schema.clone(),
            Some(properties),
        )?;
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(arrow_array::Int64Array::from_iter_values(0..12))],
        )?;
        for offset in (0..12).step_by(3) {
            writer.write(&batch.slice(offset, 3))?;
        }
        writer.close()?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        add["add"]["stats"] = serde_json::json!(
            serde_json::json!({
                "numRecords": 12,
                "minValues": {"id": 0},
                "maxValues": {"id": 11},
                "nullCount": {"id": 0},
            })
            .to_string()
        );
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_with_page_index_gap() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::WriterProperties;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let properties = WriterProperties::builder()
            .set_data_page_row_count_limit(3)
            .set_max_row_group_row_count(Some(6))
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(&path)?,
            schema.clone(),
            Some(properties),
        )?;
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(arrow_array::Int64Array::from(vec![
                0, 1, 2, 100, 101, 102,
            ]))],
        )?;
        for offset in [0, 3] {
            writer.write(&batch.slice(offset, 3))?;
        }
        writer.close()?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        add["add"]["stats"] = serde_json::json!(
            serde_json::json!({
                "numRecords": 6,
                "minValues": {"id": 0},
                "maxValues": {"id": 102},
                "nullCount": {"id": 0},
            })
            .to_string()
        );
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_inline_dv_fixture() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let mut writer = ArrowWriter::try_new(std::fs::File::create(&path)?, schema.clone(), None)?;
        for offset in (0..30).step_by(10) {
            writer.write(&RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int64Array::from_iter_values(
                    offset..offset + 10,
                ))],
            )?)?;
            writer.flush()?;
        }
        writer.close()?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        add["add"]["stats"] = serde_json::json!(
            serde_json::json!({
                "numRecords": 30,
                "minValues": {"id": 0},
                "maxValues": {"id": 29},
                "nullCount": {"id": 0},
            })
            .to_string()
        );
        // This portable inline bitmap deletes rows 3, 4, 7, 11, 18, and 29.
        add["add"]["deletionVector"] = serde_json::json!({
            "storageType": "i",
            "pathOrInlineDv": "^Bg9^0rr910000000000iXQKl0rr91000f55c8Xg0@@D72lkbi5=-{L",
            "sizeInBytes": 44,
            "cardinality": 6,
        });
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        std::fs::remove_file(dir.path().join("dv-0.bin"))?;
        Ok(dir)
    }

    fn physical_column_mapped_dv_fixture() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::ArrowWriter;
        use serde_json::json;

        const PHYSICAL_ID: &str = "col-physical-id";
        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("_delta_log"))?;
        let path = dir.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new(
            PHYSICAL_ID,
            DataType::Int64,
            false,
        )]));
        let mut writer = ArrowWriter::try_new(std::fs::File::create(&path)?, schema.clone(), None)?;
        for ids in [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]] {
            writer.write(&RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::Int64Array::from(ids))],
            )?)?;
            writer.flush()?;
        }
        writer.close()?;
        let deletion_vector = persisted_dv_descriptor(&dir, "dv-0.bin", [1, 4])?;
        let table_schema = json!({"type":"struct","fields":[{
            "name":"id","type":"long","nullable":false,"metadata":{
                "delta.columnMapping.id": 1,
                "delta.columnMapping.physicalName": PHYSICAL_ID,
            }
        }]});
        let actions = [
            json!({"protocol":{"minReaderVersion":3,"minWriterVersion":7,
                "readerFeatures":["columnMapping","deletionVectors"],
                "writerFeatures":["columnMapping","deletionVectors"]}}),
            json!({"metaData":{"id":"c75e5410-d53e-4fb3-b848-2e595cda0002",
                "format":{"provider":"parquet","options":{}},
                "schemaString":table_schema.to_string(),"partitionColumns":[],
                "configuration":{"delta.columnMapping.mode":"name",
                    "delta.columnMapping.maxColumnId":"1"}}}),
            json!({"add":{
                "path":"part-0.parquet","partitionValues":{},
                "size":std::fs::metadata(&path)?.len(),"modificationTime":0,"dataChange":true,
                "stats":json!({"numRecords":9,"minValues":{PHYSICAL_ID:0},
                    "maxValues":{PHYSICAL_ID:8},"nullCount":{PHYSICAL_ID:0}}).to_string(),
                "deletionVector":deletion_vector,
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
        Ok(dir)
    }

    fn physical_dv_fixture_many(file_count: usize) -> TestResult<tempfile::TempDir> {
        let dir = physical_dv_fixture()?;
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
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file")
            .clone();
        let template_path = dir.path().join("part-0.parquet");
        for index in 0..file_count {
            let path = format!("part-{index}.parquet");
            if index != 0 {
                std::fs::copy(&template_path, dir.path().join(&path))?;
            }
            let mut add = template.clone();
            add["add"]["path"] = serde_json::Value::String(path);
            add["add"]["deletionVector"] = persisted_dv_descriptor(
                &dir,
                &format!("dv-{index}.bin"),
                [u64::try_from(index % 6)?],
            )?;
            rewritten.push(add);
        }
        std::fs::write(
            log,
            rewritten
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    fn physical_dv_fixture_without_ordinals() -> TestResult<tempfile::TempDir> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData};
        use parquet::file::writer::TrackedWrite;
        use std::io::Write;

        let dir = physical_dv_fixture()?;
        let path = dir.path().join("part-0.parquet");
        let bytes = std::fs::read(&path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes.clone()))?;
        let original = reader.metadata();
        let groups = original
            .row_groups()
            .iter()
            .map(|group| {
                let mut builder = RowGroupMetaData::builder(group.schema_descr_ptr())
                    .set_column_metadata(group.columns().to_vec())
                    .set_num_rows(group.num_rows())
                    .set_total_byte_size(group.total_byte_size())
                    .set_sorting_columns(group.sorting_columns().cloned());
                if let Some(offset) = group.file_offset() {
                    builder = builder.set_file_offset(offset);
                }
                builder.build()
            })
            .collect::<parquet::errors::Result<Vec<_>>>()?;
        assert!(groups.iter().all(|group| group.ordinal().is_none()));
        let metadata = ParquetMetaData::new(original.file_metadata().clone(), groups);
        let footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into()?) as usize;
        let mut rewritten = Vec::new();
        let mut output = TrackedWrite::new(&mut rewritten);
        output.write_all(&bytes[..bytes.len() - 8 - footer_len])?;
        ParquetMetaDataWriter::new_with_tracked(output, &metadata).finish()?;
        std::fs::write(path, &rewritten)?;

        let log = dir.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(rewritten.len());
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        Ok(dir)
    }

    #[derive(Debug)]
    struct FooterCountingStore {
        inner: Arc<dyn object_store::ObjectStore>,
        dv_size: u64,
        dv_reads: std::sync::atomic::AtomicUsize,
        dv_footer_reads: std::sync::atomic::AtomicUsize,
        non_dv_reads: std::sync::atomic::AtomicUsize,
    }

    impl std::fmt::Display for FooterCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FooterCountingStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for FooterCountingStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use object_store::GetRange;
            use std::sync::atomic::Ordering;

            if location.as_ref().ends_with("part-0.parquet") {
                self.dv_reads.fetch_add(1, Ordering::Relaxed);
                if matches!(
                    opts.range,
                    Some(GetRange::Bounded(ref range)) if range.end == self.dv_size
                ) {
                    self.dv_footer_reads.fetch_add(1, Ordering::Relaxed);
                }
            } else if location.as_ref().ends_with("part-1.parquet") {
                self.non_dv_reads.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.get_opts(location, opts).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            opts: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    #[derive(Debug)]
    struct DvScanRequest {
        kind: &'static str,
        path: String,
        range: Option<std::ops::Range<u64>>,
    }

    #[derive(Debug)]
    struct DvScanCountingStore {
        inner: Arc<dyn object_store::ObjectStore>,
        dv_delay: std::time::Duration,
        dv_barrier: Option<Arc<tokio::sync::Barrier>>,
        fail_first_dv: std::sync::atomic::AtomicBool,
        first_dv_failure_started: Option<tokio::sync::watch::Sender<bool>>,
        dv_in_flight: std::sync::atomic::AtomicUsize,
        dv_max_in_flight: std::sync::atomic::AtomicUsize,
        requested_bytes: std::sync::atomic::AtomicUsize,
        requests: std::sync::Mutex<Vec<DvScanRequest>>,
    }

    impl DvScanCountingStore {
        fn new(inner: Arc<dyn object_store::ObjectStore>, dv_delay: std::time::Duration) -> Self {
            Self {
                inner,
                dv_delay,
                dv_barrier: None,
                fail_first_dv: Default::default(),
                first_dv_failure_started: None,
                dv_in_flight: Default::default(),
                dv_max_in_flight: Default::default(),
                requested_bytes: Default::default(),
                requests: Default::default(),
            }
        }

        fn with_dv_barrier(inner: Arc<dyn object_store::ObjectStore>, participants: usize) -> Self {
            let mut store = Self::new(inner, std::time::Duration::ZERO);
            store.dv_barrier = Some(Arc::new(tokio::sync::Barrier::new(participants)));
            store
        }

        fn failing_first_dv(inner: Arc<dyn object_store::ObjectStore>) -> Self {
            let mut store = Self::new(inner, std::time::Duration::ZERO);
            store.fail_first_dv = std::sync::atomic::AtomicBool::new(true);
            store.first_dv_failure_started = Some(tokio::sync::watch::channel(false).0);
            store
        }

        fn dv_max_in_flight(&self) -> usize {
            self.dv_max_in_flight
                .load(std::sync::atomic::Ordering::Acquire)
        }

        fn clear_requests(&self) {
            self.requests.lock().unwrap().clear();
            self.requested_bytes
                .store(0, std::sync::atomic::Ordering::Release);
        }

        fn requested_ranges(&self, suffix: &str) -> Vec<std::ops::Range<u64>> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|request| request.kind == "GET" && request.path.ends_with(suffix))
                .filter_map(|request| request.range.clone())
                .collect()
        }

        fn requested_bytes(&self) -> usize {
            self.requested_bytes
                .load(std::sync::atomic::Ordering::Acquire)
        }

        fn request_count(&self, kind: &str, suffix: &str) -> usize {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|request| request.kind == kind && request.path.ends_with(suffix))
                .count()
        }

        fn dv_get_count(&self) -> usize {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|request| request.kind == "GET" && request.path.ends_with(".bin"))
                .count()
        }

        fn record(
            &self,
            kind: &'static str,
            location: &object_store::path::Path,
            range: Option<std::ops::Range<u64>>,
        ) {
            if kind == "GET"
                && let Some(range) = &range
            {
                self.requested_bytes.fetch_add(
                    usize::try_from(range.end - range.start).unwrap(),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            self.requests.lock().unwrap().push(DvScanRequest {
                kind,
                path: location.to_string(),
                range,
            });
        }

        async fn delay_dv_read(
            &self,
            location: &object_store::path::Path,
        ) -> object_store::Result<()> {
            use std::sync::atomic::Ordering;
            if !location.as_ref().ends_with(".bin") {
                return Ok(());
            }
            let in_flight = self.dv_in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            self.dv_max_in_flight.fetch_max(in_flight, Ordering::AcqRel);
            if let Some(barrier) = &self.dv_barrier
                && tokio::time::timeout(std::time::Duration::from_secs(10), barrier.wait())
                    .await
                    .is_err()
            {
                self.dv_in_flight.fetch_sub(1, Ordering::AcqRel);
                return Err(object_store::Error::Generic {
                    store: "DvScanCountingStore",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "timed out waiting for concurrent DV reads",
                    )),
                });
            }
            tokio::time::sleep(self.dv_delay).await;
            self.dv_in_flight.fetch_sub(1, Ordering::AcqRel);
            Ok(())
        }
    }

    impl std::fmt::Display for DvScanCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "DvScanCountingStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for DvScanCountingStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use object_store::GetRange;
            let range = match &opts.range {
                Some(GetRange::Bounded(range)) => Some(range.clone()),
                _ => None,
            };
            self.record(if opts.head { "HEAD" } else { "GET" }, location, range);
            if location.as_ref().ends_with(".bin") {
                if self
                    .fail_first_dv
                    .swap(false, std::sync::atomic::Ordering::AcqRel)
                {
                    if let Some(started) = &self.first_dv_failure_started {
                        started.send_replace(true);
                    }
                    return Err(object_store::Error::Generic {
                        store: "DvScanCountingStore",
                        source: Box::new(std::io::Error::other("injected DV read failure")),
                    });
                }
                if let Some(started) = &self.first_dv_failure_started {
                    let mut started = started.subscribe();
                    let already_started = *started.borrow_and_update();
                    if !already_started {
                        started
                            .changed()
                            .await
                            .map_err(|error| object_store::Error::Generic {
                                store: "DvScanCountingStore",
                                source: Box::new(error),
                            })?;
                    }
                }
            }
            self.delay_dv_read(location).await?;
            self.inner.get_opts(location, opts).await
        }

        async fn get_ranges(
            &self,
            location: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            use object_store::ObjectStoreExt as _;

            let mut result = Vec::with_capacity(ranges.len());
            for range in ranges {
                self.record("GET", location, Some(range.clone()));
                result.push(self.inner.get_range(location, range.clone()).await?);
            }
            Ok(result)
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            let path = prefix.cloned().unwrap_or_default();
            self.record("LIST", &path, None);
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            let path = prefix.cloned().unwrap_or_default();
            self.record("LIST", &path, None);
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            opts: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    fn dv_test_session(target_partitions: usize) -> Arc<datafusion::prelude::SessionContext> {
        let session = Arc::new(create_session().into_inner());
        {
            let state = session.state_ref();
            let mut state = state.write();
            let options = state.config_mut().options_mut();
            options.execution.target_partitions = target_partitions;
            options.execution.parquet.pushdown_filters = true;
            options.execution.parquet.pruning = true;
            options.execution.parquet.enable_page_index = true;
        }
        session
    }

    async fn query_ids(
        table: &crate::DeltaTable,
        target_partitions: usize,
        sql: &str,
        parquet_pruning: bool,
    ) -> TestResult<Vec<i64>> {
        let session = dv_test_session(target_partitions);
        if !parquet_pruning {
            let state = session.state_ref();
            let mut state = state.write();
            let options = state.config_mut().options_mut();
            options.execution.parquet.pushdown_filters = false;
            options.execution.parquet.pruning = false;
            options.execution.parquet.enable_page_index = false;
        }
        session.register_table("dv", table.table_provider().await?)?;
        let batches = session.sql(sql).await?.collect().await?;
        let mut ids = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        ids.sort_unstable();
        Ok(ids)
    }

    #[tokio::test]
    async fn test_dv_scan_parallel_partitions_and_loads() -> TestResult {
        let fixture = physical_dv_fixture_many(8)?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = dv_test_session(4);
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(DvScanCountingStore::with_dv_barrier(inner, 8));
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());

        let plan = provider.scan(&session.state(), None, &[], None).await?;
        assert_eq!(
            store.dv_max_in_flight(),
            8,
            "DV loads must overlap at the bounded loader concurrency"
        );
        assert_eq!(
            plan.properties().partitioning.partition_count(),
            4,
            "eight DV files should be distributed across target_partitions"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_single_large_dv_file_declines_file_scan_repartitioning() -> TestResult {
        fn ranged_file_count(plan: &Arc<dyn ExecutionPlan>) -> usize {
            let own = plan
                .downcast_ref::<DataSourceExec>()
                .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
                .map(|config| {
                    config
                        .file_groups
                        .iter()
                        .flat_map(|group| group.iter())
                        .filter(|file| file.range.is_some())
                        .count()
                })
                .unwrap_or_default();
            own + plan
                .children()
                .into_iter()
                .map(ranged_file_count)
                .sum::<usize>()
        }

        let fixture = physical_dv_fixture_with_large_middle_row_group()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(4);
        {
            let state = session.state_ref();
            let mut state = state.write();
            let options = state.config_mut().options_mut();
            options.optimizer.repartition_file_scans = true;
            options.optimizer.repartition_file_min_size = 0;
        }
        session.register_table("dv", provider)?;

        let plan = session
            .sql("SELECT id FROM dv WHERE id < 3 OR id >= 20000 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(
            ranged_file_count(&plan),
            0,
            "a DV file must retain whole-file ownership under file-scan repartitioning"
        );
        let batches = collect(plan, session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+-------+",
                "| id    |",
                "+-------+",
                "| 1     |",
                "| 20000 |",
                "| 20001 |",
                "| 20002 |",
                "+-------+",
            ],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_prunes_middle_row_group_without_fetching_bytes() -> TestResult {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let fixture = physical_dv_fixture_with_large_middle_row_group()?;
        let parquet_path = fixture.path().join("part-0.parquet");
        let parquet = std::fs::read(&parquet_path)?;
        let metadata = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(parquet))?;
        let (middle_start, middle_len) = metadata.metadata().row_group(1).column(0).byte_range();
        let middle_range = middle_start..middle_start + middle_len;

        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(2);
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(DvScanCountingStore::new(inner, std::time::Duration::ZERO));
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());
        session.register_table("dv", provider)?;

        let plan = session
            .sql("SELECT id FROM dv WHERE id < 3 OR id >= 20000 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 1);
        store.clear_requests();
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+-------+",
                "| id    |",
                "+-------+",
                "| 1     |",
                "| 20000 |",
                "| 20001 |",
                "| 20002 |",
                "+-------+",
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 1);
        let ranges = store.requested_ranges("part-0.parquet");
        assert!(
            ranges
                .iter()
                .all(|range| range.end <= middle_range.start || range.start >= middle_range.end),
            "pruned row-group bytes {middle_range:?} were requested in {ranges:?}"
        );

        let optimized_bytes = store.requested_bytes();
        let optimized_gets = store.request_count("GET", "part-0.parquet");
        let baseline_session = dv_test_session(1);
        {
            let state = baseline_session.state_ref();
            let mut state = state.write();
            let options = state.config_mut().options_mut();
            options.execution.parquet.pushdown_filters = false;
            options.execution.parquet.pruning = false;
            options.execution.parquet.enable_page_index = false;
        }
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let baseline_inner = baseline_session.runtime_env().object_store(&store_url)?;
        let baseline_store = Arc::new(DvScanCountingStore::new(
            baseline_inner,
            std::time::Duration::ZERO,
        ));
        baseline_session
            .runtime_env()
            .register_object_store(store_url.as_ref(), baseline_store.clone());
        let baseline_provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        baseline_session.register_table("dv", baseline_provider)?;
        let baseline_plan = baseline_session
            .sql("SELECT id FROM dv WHERE id < 3 OR id >= 20000 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        baseline_store.clear_requests();
        let baseline_batches = collect(baseline_plan, baseline_session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+-------+",
                "| id    |",
                "+-------+",
                "| 1     |",
                "| 20000 |",
                "| 20001 |",
                "| 20002 |",
                "+-------+",
            ],
            &baseline_batches
        );
        let baseline_ranges = baseline_store.requested_ranges("part-0.parquet");
        assert!(
            baseline_ranges
                .iter()
                .any(|range| range.start < middle_range.end && range.end > middle_range.start),
            "withheld pruning must fetch middle row-group bytes"
        );
        assert!(
            optimized_bytes < baseline_store.requested_bytes(),
            "pruning should fetch fewer bytes: optimized={optimized_bytes}, baseline={}",
            baseline_store.requested_bytes()
        );
        assert!(
            optimized_gets <= baseline_store.request_count("GET", "part-0.parquet") + 2,
            "page-index metadata must not cause unbounded GET amplification"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_page_pruning_preserves_absolute_positions() -> TestResult {
        let fixture = physical_dv_fixture_with_page_indexes()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;

        let plan = session
            .sql("SELECT id FROM dv WHERE id >= 6 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 1);
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 6  |", "| 7  |", "| 8  |", "| 9  |", "| 10 |",
                "| 11 |", "+----+",
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 0);
        assert!(
            metric_sum(&plan, "page_index_rows_pruned") >= 6,
            "page indexes should prune the first two pages"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_page_indexes_can_prune_an_empty_selection() -> TestResult {
        let fixture = physical_dv_fixture_with_page_index_gap()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;

        let plan = session
            .sql("SELECT id FROM dv WHERE id BETWEEN 50 AND 60")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 1);
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 0);
        assert_eq!(
            metric_sum(&plan, "page_index_rows_pruned"),
            6,
            "page indexes must prune both pages while row-group statistics keep the group"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_loading_stops_after_first_error() -> TestResult {
        let fixture = physical_dv_fixture_many(64)?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = dv_test_session(4);
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(DvScanCountingStore::failing_first_dv(inner));
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());

        assert!(
            provider
                .scan(&session.state(), None, &[], None)
                .await
                .is_err()
        );
        let attempted = store.dv_get_count();
        assert!(attempted > 0);
        assert!(
            attempted <= 16,
            "queued loads must stop after the first error, attempted {attempted} of 64"
        );
        Ok(())
    }

    #[test]
    fn test_dv_loading_channel_pressure_completes() -> TestResult {
        let fixture = physical_dv_fixture_many(256)?;
        let table_path = fixture.path().to_path_buf();
        let completed = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .max_blocking_threads(4)
                .enable_all()
                .build()
                .expect("pressure test runtime must build");
            let result = runtime.block_on(async move {
                tokio::time::timeout(std::time::Duration::from_secs(10), async move {
                    let table =
                        crate::open_table(url::Url::from_directory_path(&table_path).unwrap())
                            .await?;
                    let provider = table.table_provider().build().await?;
                    let session = dv_test_session(4);
                    let store_url =
                        datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
                    let inner = session.runtime_env().object_store(&store_url)?;
                    let store = Arc::new(DvScanCountingStore::new(
                        inner,
                        std::time::Duration::from_millis(10),
                    ));
                    session
                        .runtime_env()
                        .register_object_store(store_url.as_ref(), store.clone());
                    let vectors = provider.deletion_vectors(&session.state()).await?;
                    assert_eq!(vectors.len(), 256);
                    for index in 0..256 {
                        let suffix = format!("/part-{index}.parquet");
                        let vector = vectors
                            .iter()
                            .find(|vector| vector.filepath.ends_with(&suffix))
                            .unwrap_or_else(|| panic!("missing DV for {suffix}"));
                        assert_eq!(vector.keep_mask.len(), 6);
                        for position in 0..6 {
                            assert_eq!(
                                vector.keep_mask[position],
                                position != index % 6,
                                "wrong mask for {suffix} at row {position}"
                            );
                        }
                    }
                    Ok::<_, Box<dyn std::error::Error + Send + Sync>>(store.dv_max_in_flight())
                })
                .await
            });
            runtime.shutdown_timeout(std::time::Duration::from_secs(1));
            matches!(result, Ok(Ok(max_in_flight)) if max_in_flight > 2)
        })
        .join()
        .expect("pressure test thread must not panic");
        assert!(
            completed,
            "DV planning stalled under bounded channel pressure"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_parallel_scan_matches_single_partition_baseline() -> TestResult {
        let fixture = physical_dv_fixture_with_prunable_non_dv_file()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let baseline = query_ids(&table, 1, "SELECT id FROM dv ORDER BY id", false).await?;
        assert_eq!(baseline, vec![1, 3, 5, 6, 7, 7, 7, 7, 8, 9, 10, 11]);

        let cases = [
            (
                "SELECT id FROM dv WHERE id >= 3 ORDER BY id",
                baseline
                    .iter()
                    .copied()
                    .filter(|id| *id >= 3)
                    .collect::<Vec<_>>(),
            ),
            (
                "SELECT id FROM dv WHERE id < 3 OR id >= 6 ORDER BY id",
                baseline
                    .iter()
                    .copied()
                    .filter(|id| *id < 3 || *id >= 6)
                    .collect::<Vec<_>>(),
            ),
            ("SELECT id FROM dv WHERE id > 100 ORDER BY id", Vec::new()),
            (
                "SELECT id FROM dv ORDER BY id LIMIT 4",
                baseline.iter().copied().take(4).collect::<Vec<_>>(),
            ),
        ];
        for (sql, expected) in &cases {
            assert_eq!(
                query_ids(&table, 1, sql, false).await?,
                *expected,
                "withheld-predicate baseline mismatch: {sql}"
            );
            for target_partitions in [1, 2, 4] {
                assert_eq!(
                    query_ids(&table, target_partitions, sql, true).await?,
                    *expected,
                    "query mismatch at target_partitions={target_partitions}: {sql}"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_plain_limit_never_emits_deleted_rows() -> TestResult {
        let fixture = physical_dv_fixture_with_prunable_non_dv_file()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        for target_partitions in [1, 2, 4] {
            let ids =
                query_ids(&table, target_partitions, "SELECT id FROM dv LIMIT 4", true).await?;
            assert_eq!(ids.len(), 4);
            assert!(
                ids.iter().all(|id| ![0, 2, 4].contains(id)),
                "deleted row escaped at target_partitions={target_partitions}: {ids:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_absolute_positions_survive_first_and_middle_group_pruning() -> TestResult {
        let fixture = physical_dv_fixture_with_three_row_groups()?;
        replace_fixture_dv(&fixture, [7])?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;

        for (sql, expected) in [
            (
                "SELECT id FROM dv WHERE id >= 3 ORDER BY id",
                &[3, 4, 5, 6, 8][..],
            ),
            (
                "SELECT id FROM dv WHERE id < 3 OR id >= 6 ORDER BY id",
                &[0, 1, 2, 6, 8][..],
            ),
        ] {
            let plan = session.sql(sql).await?.create_physical_plan().await?;
            assert_eq!(parquet_predicate_count(&plan), 1);
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            let ids = batches
                .iter()
                .flat_map(|batch| {
                    batch
                        .column(0)
                        .as_primitive::<arrow::datatypes::Int64Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            assert_eq!(ids, expected, "absolute-position mismatch for {sql}");
            assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_can_delete_every_row_of_a_row_group() -> TestResult {
        let fixture = physical_dv_fixture_with_three_row_groups()?;
        replace_fixture_dv(&fixture, [3, 4, 5])?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;
        let plan = session
            .sql("SELECT id FROM dv WHERE id >= 3 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 6  |", "| 7  |", "| 8  |", "+----+"
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_inline_dv_scan() -> TestResult {
        let fixture = physical_inline_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;
        let plan = session
            .sql("SELECT COUNT(*) AS count FROM dv WHERE id >= 20")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 1);
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+-------+",
                "| count |",
                "+-------+",
                "| 9     |",
                "+-------+"
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 2);
        Ok(())
    }

    #[tokio::test]
    async fn test_column_mapped_dv_scan_prunes_by_logical_name() -> TestResult {
        let fixture = physical_column_mapped_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;
        let plan = session
            .sql("SELECT id FROM dv WHERE id >= 3 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 1);
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 3  |", "| 5  |", "| 6  |", "| 7  |", "| 8  |",
                "+----+",
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_retained_row_indexes_count_rows_emitted_after_pruning() -> TestResult {
        let fixture = physical_dv_fixture_with_three_row_groups()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .with_row_index_column("row_ordinal")
            .await?;
        let session = dv_test_session(2);
        session.register_table("dv", provider)?;
        let batches = session
            .sql("SELECT id, row_ordinal FROM dv WHERE id >= 3 ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            [
                "+----+-------------+",
                "| id | row_ordinal |",
                "+----+-------------+",
                "| 3  | 1           |",
                "| 5  | 2           |",
                "| 6  | 3           |",
                "| 7  | 4           |",
                "| 8  | 5           |",
                "+----+-------------+",
            ],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_prunes_all_row_groups_across_target_partitions() -> TestResult {
        let fixture = physical_dv_fixture_with_three_row_groups_without_stats()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;

        for target_partitions in [1, 2, 4] {
            let session = dv_test_session(target_partitions);
            session.register_table("dv", Arc::clone(&provider))?;
            let plan = session
                .sql("SELECT id FROM dv WHERE id > 100 ORDER BY id")
                .await?
                .create_physical_plan()
                .await?;
            assert_eq!(parquet_predicate_count(&plan), 1);
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
            assert_eq!(
                metric_sum(&plan, "row_groups_pruned_statistics"),
                3,
                "all DV row groups must be pruned at target_partitions={target_partitions}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_reserved_file_column_name() -> TestResult {
        let fixture = physical_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_file_column(super::super::PHYSICAL_POSITION_COLUMN)
            .await?;
        let session = create_session().into_inner();
        let error = provider
            .scan(&session.state(), None, &[], None)
            .await
            .expect_err("reserved file column name must be rejected");
        assert!(error.to_string().contains("physical position"));
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_feature_without_selected_vectors_keeps_parquet_pruning() -> TestResult {
        let fixture = physical_dv_fixture_with_prunable_non_dv_file()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let session = Arc::new(create_session().into_inner());
        session
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .parquet
            .pushdown_filters = true;

        let without_dv = table
            .table_provider()
            .with_file_paths(["part-1.parquet"])
            .await?;
        session.register_table("without_dv", without_dv)?;
        let without_dv_plan = session
            .sql("SELECT id FROM without_dv WHERE id >= 9 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        let without_dv_batches = collect(Arc::clone(&without_dv_plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 9  |", "| 10 |", "| 11 |", "+----+",
            ],
            &without_dv_batches
        );
        assert_eq!(
            metric_sum(&without_dv_plan, "row_groups_pruned_statistics"),
            1,
            "the predicate should prune exactly one row group",
        );
        assert_eq!(metric_sum(&without_dv_plan, "pushdown_rows_pruned"), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_selected_deletion_vector_keeps_filtered_results_correct() -> TestResult {
        let fixture = physical_dv_fixture_with_prunable_non_dv_file()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let session = Arc::new(create_session().into_inner());
        session
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .parquet
            .pushdown_filters = true;
        let with_dv = table
            .table_provider()
            .with_file_paths(["part-0.parquet"])
            .await?;
        session.register_table("with_dv", with_dv)?;
        let with_dv_batches = session
            .sql("SELECT id FROM with_dv WHERE id >= 1 ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 1  |", "| 3  |", "| 5  |", "| 6  |", "| 7  |",
                "| 8  |", "+----+",
            ],
            &with_dv_batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_mixed_dv_and_non_dv_files_keep_parquet_predicates() -> TestResult {
        let fixture = physical_dv_fixture_with_prunable_non_dv_file()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let session = Arc::new(create_session().into_inner());
        session
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .parquet
            .pushdown_filters = true;
        session.register_table("mixed", table.table_provider().await?)?;

        let plan = session
            .sql("SELECT id FROM mixed WHERE id != 7 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 2);
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 1  |", "| 3  |", "| 5  |", "| 6  |", "| 8  |",
                "| 9  |", "| 10 |", "| 11 |", "+----+",
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 1);
        assert_eq!(metric_sum(&plan, "pushdown_rows_pruned"), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_file_pruning_can_remove_dv_before_parquet_planning() -> TestResult {
        let fixture = physical_dv_fixture_with_prunable_non_dv_file()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let session = Arc::new(create_session().into_inner());
        session
            .state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .parquet
            .pushdown_filters = true;
        session.register_table("pruned_dv", table.table_provider().await?)?;

        let plan = session
            .sql("SELECT id FROM pruned_dv WHERE id >= 9 ORDER BY id")
            .await?
            .create_physical_plan()
            .await?;
        assert_eq!(parquet_predicate_count(&plan), 1);
        let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 9  |", "| 10 |", "| 11 |", "+----+",
            ],
            &batches
        );
        assert_eq!(metric_sum(&plan, "row_groups_pruned_statistics"), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_reserved_parquet_column_name() -> TestResult {
        use parquet::arrow::ArrowWriter;

        let fixture = physical_dv_fixture()?;
        let path = fixture.path().join("part-0.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new(
                super::super::PHYSICAL_POSITION_COLUMN,
                DataType::Int64,
                false,
            ),
        ]));
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&path)?, Arc::clone(&schema), None)?;
        writer.write(&RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![0, 1, 2, 3, 4, 5])),
                Arc::new(arrow_array::Int64Array::from(vec![0, 1, 2, 3, 4, 5])),
            ],
        )?)?;
        writer.close()?;

        let log = fixture.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["size"] = serde_json::json!(std::fs::metadata(&path)?.len());
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;

        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        let error = provider
            .scan(&session.state(), None, &[], None)
            .await
            .expect_err("reserved on-disk column name must be rejected");
        assert!(
            error.to_string().contains("Parquet field collides"),
            "{error}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_footer_is_loaded_once_and_non_dv_footer_is_not_planned() -> TestResult {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use std::sync::atomic::Ordering;

        let fixture = physical_dv_fixture()?;
        let dv_bytes = std::fs::read(fixture.path().join("part-0.parquet"))?;
        let metadata = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(dv_bytes))?;
        assert!(metadata.metadata().row_groups().iter().all(|group| {
            group.columns().iter().all(|column| {
                column.column_index_offset().is_some() && column.offset_index_offset().is_some()
            })
        }));
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(FooterCountingStore {
            inner,
            dv_size: std::fs::metadata(fixture.path().join("part-0.parquet"))?.len(),
            dv_reads: Default::default(),
            dv_footer_reads: Default::default(),
            non_dv_reads: Default::default(),
        });
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());
        let plan = provider.scan(&session.state(), None, &[], None).await?;
        let planned_reads = store.dv_footer_reads.load(Ordering::Relaxed);
        assert_eq!(planned_reads, 1, "DV footer must be validated once");
        assert_eq!(
            store.dv_reads.load(Ordering::Relaxed),
            2,
            "planning must read only the DV footer, not page indexes"
        );
        assert_eq!(
            store.non_dv_reads.load(Ordering::Relaxed),
            0,
            "planning must not read unrelated Parquet files"
        );
        for _ in 0..2 {
            collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(
                store.dv_footer_reads.load(Ordering::Relaxed),
                planned_reads,
                "execution must reuse the validated DV footer"
            );
        }
        let runtime_cache = session
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let dv_path =
            object_store::path::Path::from_filesystem_path(fixture.path().join("part-0.parquet"))?;
        let non_dv_path =
            object_store::path::Path::from_filesystem_path(fixture.path().join("part-1.parquet"))?;
        assert!(runtime_cache.get(&dv_path).is_none());
        assert!(runtime_cache.get(&non_dv_path).is_some());
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_footer_cache_ignores_runtime_limit() -> TestResult {
        use std::sync::atomic::Ordering;

        let fixture = physical_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_metadata_cache_limit(0)
            .build_arc()?;
        let session =
            datafusion::prelude::SessionContext::new_with_config_rt(SessionConfig::new(), runtime);
        let store_url = datafusion::execution::object_store::ObjectStoreUrl::local_filesystem();
        let inner = session.runtime_env().object_store(&store_url)?;
        let store = Arc::new(FooterCountingStore {
            inner,
            dv_size: std::fs::metadata(fixture.path().join("part-0.parquet"))?.len(),
            dv_reads: Default::default(),
            dv_footer_reads: Default::default(),
            non_dv_reads: Default::default(),
        });
        session
            .runtime_env()
            .register_object_store(store_url.as_ref(), store.clone());

        let plan = provider.scan(&session.state(), None, &[], None).await?;
        assert_eq!(store.dv_footer_reads.load(Ordering::Relaxed), 1);
        for _ in 0..2 {
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
            assert_eq!(store.dv_footer_reads.load(Ordering::Relaxed), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_physical_dv_scan_preserves_live_rows_and_merge_ordinals() -> TestResult {
        use futures::StreamExt;

        let fixture = physical_dv_fixture()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table
            .table_provider()
            .with_row_index_column("row_ordinal")
            .await?;
        let session = datafusion::prelude::SessionContext::new_with_config(
            SessionConfig::new().with_batch_size(2),
        );
        session.register_table("t", provider)?;
        let plan = session
            .sql("select id, row_ordinal from t")
            .await?
            .create_physical_plan()
            .await?;
        let mut first = plan.execute(0, session.task_ctx())?;
        assert!(first.next().await.transpose()?.is_some());
        drop(first);

        for _ in 0..2 {
            let batches = collect(Arc::clone(&plan), session.task_ctx()).await?;
            assert!(
                batches
                    .iter()
                    .all(|batch| batch.schema().fields().len() == 2)
            );
            assert_batches_sorted_eq!(
                [
                    "+----+-------------+",
                    "| id | row_ordinal |",
                    "+----+-------------+",
                    "| 1  | 1           |",
                    "| 3  | 2           |",
                    "| 5  | 3           |",
                    "| 6  | 1           |",
                    "| 7  | 2           |",
                    "+----+-------------+",
                ],
                &batches
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_with_omitted_on_disk_row_group_ordinals() -> TestResult {
        let fixture = physical_dv_fixture_without_ordinals()?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().await?;
        let session = create_session().into_inner();
        let plan = provider.scan(&session.state(), None, &[], None).await?;
        let batches = collect(plan, session.task_ctx()).await?;
        assert_batches_sorted_eq!(
            [
                "+----+", "| id |", "+----+", "| 1  |", "| 3  |", "| 5  |", "| 6  |", "| 7  |",
                "+----+",
            ],
            &batches
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_missing_deletion_vector_reaches_both_public_callers() -> TestResult {
        let fixture = physical_dv_fixture()?;
        std::fs::remove_file(fixture.path().join("dv-0.bin"))?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        assert!(
            provider
                .scan(&session.state(), None, &[], None)
                .await
                .is_err()
        );
        assert!(provider.deletion_vectors(&session.state()).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_deletion_vector_cardinality_mismatch_reaches_both_public_callers() -> TestResult {
        let fixture = physical_dv_fixture()?;
        let log = fixture.path().join("_delta_log/00000000000000000000.json");
        let actions = std::fs::read_to_string(&log)?;
        let changed = actions.replace("\"cardinality\":3", "\"cardinality\":2");
        assert_ne!(changed, actions);
        std::fs::write(log, changed)?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        assert!(
            provider
                .scan(&session.state(), None, &[], None)
                .await
                .is_err()
        );
        assert!(provider.deletion_vectors(&session.state()).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_log_and_parquet_row_count_mismatch() -> TestResult {
        let fixture = physical_dv_fixture()?;
        let log = fixture.path().join("_delta_log/00000000000000000000.json");
        let mut actions: Vec<serde_json::Value> = std::fs::read_to_string(&log)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        let add = actions
            .iter_mut()
            .find(|action| action["add"]["path"] == "part-0.parquet")
            .expect("fixture must contain the DV file");
        add["add"]["stats"] = serde_json::Value::String(r#"{"numRecords":7}"#.into());
        std::fs::write(
            log,
            actions
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        let table =
            crate::open_table(url::Url::from_directory_path(fixture.path()).unwrap()).await?;
        let provider = table.table_provider().build().await?;
        let session = create_session().into_inner();
        let error = provider
            .scan(&session.state(), None, &[], None)
            .await
            .expect_err("mismatched physical count must reject the scan");
        assert!(error.to_string().contains("physical row counts disagree"));
        Ok(())
    }

    async fn dv_kernel_type_and_int32_scan_plan()
    -> TestResult<(KernelDataType, Arc<KernelScanPlan>)> {
        use arrow::datatypes::{Field, Schema};

        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("Expected DeltaScanExec");

        let kernel_type = Arc::clone(exec.scan_plan.scan.logical_schema()).into();

        let mut scan_plan = exec.scan_plan.as_ref().clone();
        scan_plan.contract.result_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        scan_plan.contract.output_schema = Arc::clone(&scan_plan.contract.result_schema);
        scan_plan.contract.result_projection = None;
        scan_plan.parquet_read_schema = Arc::clone(&scan_plan.contract.result_schema);

        Ok((kernel_type, Arc::new(scan_plan)))
    }

    async fn int32_scan_plan() -> TestResult<(KernelDataType, Arc<KernelScanPlan>)> {
        use arrow::datatypes::{Field, Schema};

        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());

        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("Expected DeltaScanExec");

        let kernel_type = Arc::clone(exec.scan_plan.scan.logical_schema()).into();

        let mut scan_plan = exec.scan_plan.as_ref().clone();
        scan_plan.contract.result_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        scan_plan.contract.output_schema = Arc::clone(&scan_plan.contract.result_schema);
        scan_plan.contract.result_projection = None;
        scan_plan.parquet_read_schema = Arc::clone(&scan_plan.contract.result_schema);

        Ok((kernel_type, Arc::new(scan_plan)))
    }

    fn selection_vectors_f1_f2() -> HashMap<String, Vec<bool>> {
        HashMap::from([
            ("f1".to_string(), vec![true, false]),
            ("f2".to_string(), vec![false, true]),
        ])
    }

    fn value_and_file_id_batch(
        values: &[i32],
        file_ids: &[Option<&str>],
        file_id_nullable: bool,
    ) -> TestResult<RecordBatch> {
        use arrow::datatypes::{Field, Schema};
        use arrow_array::{DictionaryArray, Int32Array};

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(
                FILE_ID_COLUMN_DEFAULT,
                DataType::Dictionary(DataType::UInt16.into(), DataType::Utf8.into()),
                file_id_nullable,
            ),
        ]));

        let mut file_id_builder =
            arrow_array::builder::StringDictionaryBuilder::<UInt16Type>::new();
        for file_id in file_ids {
            match file_id {
                Some(file_id) => file_id_builder.append_value(file_id),
                None => file_id_builder.append_null(),
            }
        }
        let file_id: DictionaryArray<UInt16Type> = file_id_builder.finish();

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(values.to_vec())),
                Arc::new(file_id),
            ],
        )?;

        Ok(batch)
    }

    fn with_positions(
        batch: RecordBatch,
        positions: impl Into<arrow_array::Int64Array>,
    ) -> TestResult<RecordBatch> {
        let mut fields = batch.schema().fields().to_vec();
        fields.push(Arc::new(Field::new(
            super::super::PHYSICAL_POSITION_COLUMN,
            DataType::Int64,
            true,
        )));
        let mut columns = batch.columns().to_vec();
        columns.push(Arc::new(positions.into()));
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }

    fn test_scan_stream(
        scan_plan: Arc<KernelScanPlan>,
        kernel_type: KernelDataType,
        selection_vectors: HashMap<String, Vec<bool>>,
        input_batches: Vec<RecordBatch>,
        file_id_column: Option<String>,
    ) -> DeltaScanStream {
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;

        let input_schema = input_batches
            .first()
            .map(|b| b.schema())
            .unwrap_or_else(|| Arc::clone(&scan_plan.contract.output_schema));
        let input_file_id_column = scan_plan.contract.file_id_field.name().clone();
        let mut public_file_ids = super::super::PublicFileIdMap::default();
        for file_id in selection_vectors.keys() {
            public_file_ids.insert(file_id.clone(), file_id.clone());
        }
        for batch in &input_batches {
            if let Ok(file_id_idx) = file_id_column_idx(batch, &input_file_id_column) {
                for (file_id, _) in
                    split_by_file_id_runs(batch, file_id_idx).expect("valid test file ids")
                {
                    public_file_ids.entry(file_id.clone()).or_insert(file_id);
                }
            }
        }

        let input = Box::pin(RecordBatchStreamAdapter::new(
            input_schema,
            futures::stream::iter(input_batches.into_iter().map(Ok)),
        ));

        let schema_adapter =
            super::super::SchemaAdapter::new(Arc::clone(&scan_plan.contract.result_schema));
        let row_index_field = scan_plan.contract.retained_row_index_field();
        let entries = (!selection_vectors.is_empty()).then(|| {
            Arc::new(
                selection_vectors
                    .into_iter()
                    .map(|(id, mask)| {
                        (
                            id,
                            DeletionVectorEntry {
                                keep_mask: Some(mask),
                                row_count: Some(100),
                            },
                        )
                    })
                    .collect(),
            )
        });
        DeltaScanStream {
            scan_plan,
            kernel_type,
            input,
            baseline_metrics: BaselineMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            transforms: Arc::new(HashMap::new()),
            entries,
            rebase_after_decode: None,
            skip_decoded_rebase: false,
            public_file_ids: Arc::new(public_file_ids),
            input_file_id_column,
            file_id_column,
            row_index_field,
            row_index_by_file: HashMap::new(),
            pending: VecDeque::new(),
            schema_adapter,
        }
    }

    fn retain_row_index(scan_plan: Arc<KernelScanPlan>, column: &str) -> Arc<KernelScanPlan> {
        let mut scan_plan = scan_plan.as_ref().clone();
        let row_index_field = Arc::new(Field::new(column, DataType::UInt64, false));
        let mut fields = scan_plan.contract.result_schema.fields().to_vec();
        // Keep the same row index field order as ProjectedScanContract::try_new.
        fields.push(row_index_field.clone());
        scan_plan.contract.output_schema = Arc::new(Schema::new(fields));
        scan_plan.contract.row_index_field = Some(row_index_field);
        scan_plan.contract.retain_row_index = true;
        Arc::new(scan_plan)
    }

    fn row_ordinals(batch: &RecordBatch, column: &str) -> Vec<u64> {
        batch
            .column_by_name(column)
            .expect("row ordinal column")
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec()
    }

    #[tokio::test]
    async fn test_required_input_distribution_tracks_retained_row_index_contract() -> TestResult {
        let (_kernel_type, scan_plan) = int32_scan_plan().await?;
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let distribution = exec.input_distribution_requirements();
        assert!(
            matches!(
                distribution.child_distribution(0),
                Some(Distribution::UnspecifiedDistribution)
            ),
            "unexpected distribution: {distribution:?}"
        );

        let retained_exec = DeltaScanExec::new(
            retain_row_index(scan_plan, "row_ordinal"),
            Arc::clone(&exec.input),
            Arc::clone(&exec.transforms),
            exec.dv_state.clone(),
            Arc::clone(&exec.public_file_ids),
            exec.partition_stats.clone(),
            exec.metrics.clone(),
        );

        let distribution = retained_exec.input_distribution_requirements();
        assert!(
            matches!(
                distribution.child_distribution(0),
                Some(Distribution::SinglePartition)
            ),
            "unexpected distribution: {distribution:?}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_retained_row_index_execute_rejects_multi_partition_child() -> TestResult {
        let (_kernel_type, scan_plan) = int32_scan_plan().await?;
        let table = TestTables::Simple.table_builder()?.load().await?;
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("expected DeltaScanExec");

        let repartitioned_input = Arc::new(RepartitionExec::try_new(
            Arc::clone(&exec.input),
            Partitioning::RoundRobinBatch(2),
        )?);

        let retained_exec = DeltaScanExec::new(
            retain_row_index(scan_plan, "row_ordinal"),
            repartitioned_input,
            Arc::clone(&exec.transforms),
            exec.dv_state.clone(),
            Arc::clone(&exec.public_file_ids),
            exec.partition_stats.clone(),
            exec.metrics.clone(),
        );

        let err = match retained_exec.execute(0, session.task_ctx()) {
            Ok(_) => panic!("retained row-index scans must reject multi-partition children"),
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("retained row indexes require a single input partition"),
            "unexpected error: {err}"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_repartitioned_recomputes_properties_and_executes_all_rows() -> TestResult {
        let (_kernel_type, scan_plan) = int32_scan_plan().await?;
        let first = value_and_file_id_batch(&[10], &[Some("f1")], false)?;
        let second = value_and_file_id_batch(&[20], &[Some("f2")], false)?;
        let input_schema = first.schema();
        let table = MemTable::try_new(input_schema, vec![vec![first, second]])?;
        let session = Arc::new(create_session().into_inner());
        let input = table.scan(&session.state(), None, &[], None).await?;

        let mut public_file_ids = super::super::PublicFileIdMap::default();
        public_file_ids.insert("f1".to_string(), "f1".to_string());
        public_file_ids.insert("f2".to_string(), "f2".to_string());
        let exec = DeltaScanExec::new(
            scan_plan,
            input,
            Arc::new(HashMap::new()),
            DvExecutionState::NotPresent,
            Arc::new(public_file_ids),
            HashMap::new(),
            ExecutionPlanMetricsSet::new(),
        );

        let repartitioned = exec
            .repartitioned(2, &ConfigOptions::new())?
            .expect("MemoryExec::repartitioned returned None for two batches");
        let child_partition_count = repartitioned.children()[0]
            .properties()
            .partitioning
            .partition_count();

        assert_eq!(child_partition_count, 2);
        assert_eq!(
            repartitioned.properties().partitioning.partition_count(),
            child_partition_count,
            "wrapper partition count must match its child"
        );

        let row_count = collect(repartitioned, session.task_ctx())
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>();
        assert_eq!(row_count, 2, "repartitioned plan must return two rows");
        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_appends_row_ordinals_from_scan_contract() -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let batch = value_and_file_id_batch(&[10, 11], &[Some("f1"), Some("f1")], false)?;

        let mut stream = test_scan_stream(scan_plan, kernel_type, HashMap::new(), Vec::new(), None);

        assert!(stream.schema().column_with_name("row_ordinal").is_some());
        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(row_ordinals(&outputs[0], "row_ordinal"), vec![1, 2]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_resets_row_ordinals_per_file() -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let batch = value_and_file_id_batch(
            &[10, 11, 20, 21],
            &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
            false,
        )?;

        let mut stream = test_scan_stream(scan_plan, kernel_type, HashMap::new(), Vec::new(), None);

        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 2);
        assert_eq!(row_ordinals(&outputs[0], "row_ordinal"), vec![1, 2]);
        assert_eq!(row_ordinals(&outputs[1], "row_ordinal"), vec![1, 2]);

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_continues_row_ordinals_across_batches_for_same_file() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let first = value_and_file_id_batch(&[10, 11], &[Some("f1"), Some("f1")], false)?;
        let second = value_and_file_id_batch(&[12, 13], &[Some("f1"), Some("f1")], false)?;

        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::new(),
            vec![first, second],
            None,
        );

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());
        assert_eq!(row_ordinals(&batch1, "row_ordinal"), vec![1, 2]);
        assert_eq!(row_ordinals(&batch2, "row_ordinal"), vec![3, 4]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_splits_mixed_file_batches_for_dv_masks() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 11, 20, 21],
                &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
                false,
            )?,
            vec![0, 1, 0, 1],
        )?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let runs = split_by_file_id_runs(&batch, file_id_idx)?;
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].0, "f1");
        assert_eq!(runs[1].0, "f2");
        assert!(selection_vectors.contains_key("f1"));
        assert!(selection_vectors.contains_key("f2"));

        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            selection_vectors,
            Vec::new(),
            None,
        );

        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 2);

        let out1 = outputs[0]
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let out2 = outputs[1]
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(out1.values(), &[10]);
        assert_eq!(out2.values(), &[21]);

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_buffers_fanout_batches() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 11, 20, 21],
                &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
                false,
            )?,
            vec![0, 1, 0, 1],
        )?;

        let mut stream =
            test_scan_stream(scan_plan, kernel_type, selection_vectors, vec![batch], None);

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());

        let out1 = batch1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let out2 = batch2
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(out1.values(), &[10]);
        assert_eq!(out2.values(), &[21]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_handles_interleaved_file_ids() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 20, 11, 21],
                &[Some("f1"), Some("f2"), Some("f1"), Some("f2")],
                false,
            )?,
            vec![0, 0, 1, 1],
        )?;

        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            selection_vectors,
            Vec::new(),
            None,
        );

        let outputs = stream.batch_project(batch)?;
        let kept: Vec<i32> = outputs
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect();

        assert_eq!(kept, vec![10, 21]);

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_handles_position_before_file_id() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let batch = with_positions(
            value_and_file_id_batch(&[10, 11], &[Some("f1"), Some("f1")], false)?,
            vec![0, 1],
        )?
        .project(&[0, 2, 1])?;
        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::from([("f1".to_string(), vec![true, false])]),
            Vec::new(),
            None,
        );

        let outputs = stream.batch_project(batch)?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0]
                .column(0)
                .as_primitive::<arrow::datatypes::Int32Type>()
                .values(),
            &[10]
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_deletion_follows_physical_position_when_batches_arrive_out_of_order() -> TestResult
    {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let first = with_positions(
            value_and_file_id_batch(&[11], &[Some("f1")], false)?,
            vec![1],
        )?;
        let second = with_positions(
            value_and_file_id_batch(&[10], &[Some("f1")], false)?,
            vec![0],
        )?;
        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::from([("f1".to_string(), vec![true, false])]),
            vec![first, second],
            None,
        );

        let mut kept = Vec::new();
        while let Some(batch) = stream.next().await.transpose()? {
            kept.extend(
                batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int32Type>()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        assert_eq!(kept, vec![10]);
        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_empty_batch_uses_contract_output_schema_without_metadata()
    -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            HashMap::new(),
            Vec::new(),
            None,
        );
        let batches = stream.batch_project(RecordBatch::new_empty(Arc::clone(
            &scan_plan.contract.output_schema,
        )))?;
        let columns = batches[0].columns();

        assert_eq!(batches[0].schema(), scan_plan.contract.output_schema);
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].data_type(), &DataType::Int32);
        assert!(columns[0].is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn test_batch_project_empty_batch_uses_contract_output_schema_with_row_index()
    -> TestResult {
        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let scan_plan = retain_row_index(scan_plan, "row_ordinal");
        let mut stream = test_scan_stream(
            Arc::clone(&scan_plan),
            kernel_type,
            HashMap::new(),
            Vec::new(),
            None,
        );

        let batches = stream.batch_project(RecordBatch::new_empty(Arc::clone(
            &scan_plan.contract.output_schema,
        )))?;

        assert_eq!(batches[0].schema(), scan_plan.contract.output_schema);
        let schema = batches[0].schema();
        let row_ordinal = schema
            .column_with_name("row_ordinal")
            .expect("row ordinal column")
            .1;
        assert_eq!(row_ordinal.data_type(), &DataType::UInt64);
        assert_eq!(batches[0].num_rows(), 0);
        Ok(())
    }

    #[test]
    fn test_split_by_file_id_runs_invalid_type_returns_error() -> TestResult {
        use arrow::datatypes::{Field, Schema};
        use arrow_array::Int32Array;

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(FILE_ID_COLUMN_DEFAULT, DataType::Int32, false),
        ]));

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let err = split_by_file_id_runs(&batch, file_id_idx).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("Dictionary<UInt16"));
        assert!(message.contains("Int32"));

        Ok(())
    }

    #[test]
    fn test_split_by_file_id_runs_null_file_id_returns_error() -> TestResult {
        let batch = value_and_file_id_batch(&[1, 2], &[Some("f1"), None], true)?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let err = split_by_file_id_runs(&batch, file_id_idx).unwrap_err();
        assert!(err.to_string().contains("file id value must not be null"));

        Ok(())
    }

    #[test]
    fn test_split_by_file_id_runs_preserves_dictionary_key_mapping() -> TestResult {
        use arrow::datatypes::{Field, Schema};
        use arrow_array::{DictionaryArray, Int32Array, StringArray, UInt16Array};

        let schema = Arc::new(Schema::new(vec![
            Field::new("value", DataType::Int32, false),
            Field::new(
                FILE_ID_COLUMN_DEFAULT,
                DataType::Dictionary(DataType::UInt16.into(), DataType::Utf8.into()),
                false,
            ),
        ]));

        // Dictionary keys intentionally start with key=1 to ensure run labels are taken from keys,
        // not from row indexes.
        let keys = UInt16Array::from(vec![Some(1), Some(1), Some(0), Some(0), Some(1)]);
        let values = StringArray::from(vec!["f0", "f1"]);
        let file_ids = DictionaryArray::new(keys, Arc::new(values));

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![10, 11, 20, 21, 12])),
                Arc::new(file_ids),
            ],
        )?;

        let file_id_idx = file_id_column_idx(&batch, FILE_ID_COLUMN_DEFAULT)?;
        let runs = split_by_file_id_runs(&batch, file_id_idx)?;
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].0, "f1");
        assert_eq!(runs[1].0, "f0");
        assert_eq!(runs[2].0, "f1");

        let run0 = runs[0]
            .1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let run1 = runs[1]
            .1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        let run2 = runs[2]
            .1
            .column(0)
            .as_primitive::<arrow::datatypes::Int32Type>();
        assert_eq!(run0.values(), &[10, 11]);
        assert_eq!(run1.values(), &[20, 21]);
        assert_eq!(run2.values(), &[12]);

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_fanout_preserves_file_ids() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let selection_vectors = selection_vectors_f1_f2();

        let batch = with_positions(
            value_and_file_id_batch(
                &[10, 11, 20, 21],
                &[Some("f1"), Some("f1"), Some("f2"), Some("f2")],
                false,
            )?,
            vec![0, 1, 0, 1],
        )?;

        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            selection_vectors,
            vec![batch],
            Some(FILE_ID_COLUMN_DEFAULT.to_string()),
        );

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());

        assert_eq!(batch1.num_columns(), 2);
        assert_eq!(batch2.num_columns(), 2);

        let file_id1 = batch1
            .column(1)
            .as_dictionary::<UInt16Type>()
            .downcast_dict::<StringArray>()
            .unwrap()
            .value(0)
            .to_string();
        let file_id2 = batch2
            .column(1)
            .as_dictionary::<UInt16Type>()
            .downcast_dict::<StringArray>()
            .unwrap()
            .value(0)
            .to_string();

        assert_eq!(file_id1, "f1");
        assert_eq!(file_id2, "f2");

        Ok(())
    }

    #[tokio::test]
    async fn test_poll_next_rematerializes_public_file_ids_across_batches() -> TestResult {
        use futures::StreamExt;

        let (kernel_type, scan_plan) = int32_scan_plan().await?;
        let first = value_and_file_id_batch(&[10, 11], &[Some("0"), Some("0")], false)?;
        let second = value_and_file_id_batch(&[12, 13], &[Some("0"), Some("0")], false)?;
        let public_file_id = "file:///table/very/long/path/part-00000.parquet";

        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::new(),
            vec![first, second],
            Some("file_id".to_string()),
        );
        stream.public_file_ids = Arc::new(
            [("0".to_string(), public_file_id.to_string())]
                .into_iter()
                .collect(),
        );

        let batch1 = stream.next().await.transpose()?.expect("first batch");
        let batch2 = stream.next().await.transpose()?.expect("second batch");
        assert!(stream.next().await.is_none());

        for batch in [batch1, batch2] {
            let file_id = batch
                .column_by_name("file_id")
                .expect("file_id column")
                .as_dictionary::<UInt16Type>()
                .downcast_dict::<StringArray>()
                .unwrap();
            assert_eq!(file_id.len(), 2);
            assert_eq!(file_id.value(0), public_file_id);
            assert_eq!(file_id.value(1), public_file_id);
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_dv_rejects_invalid_physical_positions_and_unknown_file() -> TestResult {
        let (kernel_type, scan_plan) = dv_kernel_type_and_int32_scan_plan().await?;
        let mut stream = test_scan_stream(
            scan_plan,
            kernel_type,
            HashMap::from([("f1".to_string(), vec![true, false])]),
            Vec::new(),
            None,
        );
        stream.entries = Some(Arc::new(HashMap::from([(
            "f1".to_string(),
            DeletionVectorEntry {
                keep_mask: Some(vec![true, false]),
                row_count: Some(3),
            },
        )])));
        for position in [None, Some(-1), Some(3), Some(i64::MAX)] {
            let batch = with_positions(
                value_and_file_id_batch(&[10], &[Some("f1")], false)?,
                vec![position],
            )?;
            assert!(stream.batch_project(batch).is_err());
        }
        let unknown = with_positions(
            value_and_file_id_batch(&[10], &[Some("unknown")], false)?,
            vec![0],
        )?;
        assert!(stream.batch_project(unknown).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_with_runtime_filter_accepts_coalesced_input() -> TestResult {
        // A runtime file filter only skips whole files, so a scan with deletion vectors accepts
        // its Parquet filter, and the inputs that optimizer rules create, such as a merge of its
        // partitions.
        let table = open_fs_path(DV_TABLE_PATH);
        let predicates = Arc::new(std::sync::OnceLock::new());
        let provider = crate::delta_datafusion::table_provider::next::DeltaScan::builder()
            .with_log_store(table.log_store())
            .build()
            .await?
            .with_runtime_file_filter(Arc::clone(&predicates));
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");
        assert!(exec.has_deletion_vectors());

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(Arc::clone(&exec.input)));
        let scan = Arc::new(exec.clone()).replace_children(
            vec![coalesced],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )?;

        // Skip all files. The scan reads its rebuilt input and returns no rows.
        predicates
            .set(vec![datafusion::prelude::lit(false)])
            .unwrap();
        let batches = datafusion::physical_plan::collect(scan, session.task_ctx()).await?;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_dv_scan_rejects_repartition_anywhere_in_child() -> TestResult {
        let table = open_fs_path(DV_TABLE_PATH);
        let provider = table.table_provider().await?;
        let session = Arc::new(create_session().into_inner());
        let scan = provider.scan(&session.state(), None, &[], None).await?;
        let exec = scan
            .downcast_ref::<DeltaScanExec>()
            .expect("planner must return DeltaScanExec");

        let guarded = Arc::new(rebase::RebaseCoverageExec::new(Arc::clone(&exec.input)))
            as Arc<dyn ExecutionPlan>;
        let above_guard = Arc::new(RepartitionExec::try_new(
            guarded,
            Partitioning::RoundRobinBatch(2),
        )?) as Arc<dyn ExecutionPlan>;

        let below_guard = Arc::new(RepartitionExec::try_new(
            Arc::clone(&exec.input),
            Partitioning::RoundRobinBatch(2),
        )?) as Arc<dyn ExecutionPlan>;
        let below_guard =
            Arc::new(rebase::RebaseCoverageExec::new(below_guard)) as Arc<dyn ExecutionPlan>;

        for (position, input) in [
            ("above the coverage guard", above_guard),
            ("below the coverage guard", below_guard),
        ] {
            // Model an optimizer that mutates the child without calling replace_children. The
            // final execution-time validation must still reject the unsafe topology.
            let final_plan = exec.with_new_input_same_properties(Arc::clone(&input));
            let execution_error = match final_plan.execute(0, session.task_ctx()) {
                Ok(_) => panic!("a repartition {position} reached execution"),
                Err(error) => error,
            };
            assert!(
                execution_error
                    .to_string()
                    .contains("contains RepartitionExec"),
                "final-plan validation missed a repartition {position}: {execution_error}"
            );
            assert!(final_plan.dv_child_topology_validation.get().is_some());
            let repeated_error = match final_plan.execute(0, session.task_ctx()) {
                Ok(_) => panic!("the cached invalid topology reached execution"),
                Err(error) => error,
            };
            assert_eq!(repeated_error.to_string(), execution_error.to_string());

            let error = Arc::new(exec.clone())
                .replace_children(
                    vec![input],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )
                .unwrap_err();
            assert!(
                error.to_string().contains("contains RepartitionExec"),
                "a repartition {position} must be rejected: {error}"
            );
        }
        Ok(())
    }
}
