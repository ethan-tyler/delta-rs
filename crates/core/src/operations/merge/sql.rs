use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::UInt64Array;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use datafusion::catalog::streaming::StreamingTable;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    Column, DFSchema, DataFusionError, Result, TableReference, exec_err, plan_err,
};
use datafusion::datasource::provider_as_source;
use datafusion::execution::{SessionState, TaskContext};
use datafusion::logical_expr::dml::{MergeIntoAction, MergeIntoClause, MergeIntoClauseKind};
use datafusion::logical_expr::{Expr, LogicalPlanBuilder};
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    Partitioning, PhysicalExpr, PlanProperties, ReplaceChildrenOptions, SendableRecordBatchStream,
};
use datafusion::prelude::DataFrame;
use delta_kernel::engine::arrow_conversion::TryIntoArrow as _;
use futures::stream;

use super::{
    MergeBuilder, MergeOperationConfig, OperationType, disable_collect_left_for_streaming_merge,
};
use crate::DeltaTableError;
use crate::delta_datafusion::{DeltaColumn, Expression, SessionFallbackPolicy};
use crate::kernel::transaction::TransactionError;
use crate::kernel::{EagerSnapshot, Snapshot};
use crate::logstore::LogStoreRef;

pub(crate) fn plan_sql_merge(
    log_store: LogStoreRef,
    snapshot: Snapshot,
    state: &SessionState,
    source: Arc<dyn ExecutionPlan>,
    merge_schema: &DFSchema,
    on: Expr,
    clauses: Vec<MergeIntoClause>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let target_schema: Schema = snapshot
        .table_configuration()
        .logical_schema()
        .as_ref()
        .try_into_arrow()?;
    let target_len = target_schema.fields().len();
    let source_schema = source.schema();
    let expected_len = target_len + source_schema.fields().len();
    if merge_schema.fields().len() != expected_len {
        return plan_err!(
            "Delta MERGE INTO schema has {} fields, expected {expected_len} across target and source",
            merge_schema.fields().len()
        );
    }
    for (index, (logical, physical)) in merge_schema
        .fields()
        .iter()
        .zip(target_schema.fields().iter().chain(source_schema.fields()))
        .enumerate()
    {
        if logical.name() != physical.name()
            || !DFSchema::datatype_is_logically_equal(logical.data_type(), physical.data_type())
        {
            let side = if index < target_len {
                "target"
            } else {
                "source"
            };
            return plan_err!(
                "Delta MERGE INTO {side} field '{}' ({}) differs from planned field '{}' ({})",
                physical.name(),
                physical.data_type(),
                logical.name(),
                logical.data_type()
            );
        }
    }
    if let Some(field) = merge_schema
        .fields()
        .iter()
        .find(|field| field.name().starts_with("__delta_rs_"))
    {
        return plan_err!(
            "Delta MERGE INTO column '{}' conflicts with reserved merge columns",
            field.name()
        );
    }
    if source.boundedness().is_unbounded() {
        return plan_err!("Delta MERGE INTO requires a bounded source");
    }
    if clauses.is_empty() {
        return plan_err!("Delta MERGE INTO requires at least one WHEN clause");
    }

    let target_qualifier = merge_schema
        .iter()
        .take(target_len)
        .find_map(|(q, _)| q)
        .ok_or_else(|| {
            DataFusionError::Plan("Delta MERGE INTO requires a target qualifier".into())
        })?;
    let source_alias = merge_schema
        .iter()
        .skip(target_len)
        .find_map(|(q, _)| q)
        .map_or_else(|| "__delta_merge_source".into(), TableReference::to_string);
    // Use the short target name in merge predicates when it still distinguishes the two sides.
    let target_alias = if target_qualifier.table() == source_alias {
        target_qualifier.to_string()
    } else {
        target_qualifier.table().to_owned()
    };
    if source_alias == target_alias {
        return plan_err!(
            "Delta MERGE INTO target and source resolve to the same alias '{target_alias}'"
        );
    }
    // Binding the source under one alias requires unique output column names.
    DFSchema::try_from_qualified_schema(
        TableReference::bare(source_alias.as_str()),
        &source_schema,
    )?;

    // Resolve against SQL's scope before binding to the two relations in MergeBuilder.
    let bind = |expr: Expr, allowed: Range<usize>| -> Result<Expr> {
        expr.transform(|expr| match expr {
            Expr::Column(column) => {
                let (qualifier, field) = merge_schema.qualified_field_from_column(&column)?;
                let index =
                    merge_schema.index_of_column(&Column::new(qualifier.cloned(), field.name()))?;
                if !allowed.contains(&index) {
                    return plan_err!("Column '{column}' is unavailable in this MERGE INTO clause");
                }
                let alias = if index < target_len {
                    &target_alias
                } else {
                    &source_alias
                };
                Ok(Transformed::yes(Expr::Column(Column::new(
                    Some(TableReference::bare(alias.as_str())),
                    field.name(),
                ))))
            }
            Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::SetComparison(_)
            | Expr::ScalarSubquery(_)
            | Expr::OuterReferenceColumn(..) => {
                plan_err!("Delta MERGE INTO does not support subqueries in ON or WHEN clauses")
            }
            _ => Ok(Transformed::no(expr)),
        })
        .map(|result| result.data)
    };

    let len = merge_schema.fields().len();
    let on = bind(on, 0..len)?;
    let mut operations = Vec::with_capacity(clauses.len());
    use MergeIntoClauseKind::{Matched, NotMatched, NotMatchedBySource, NotMatchedByTarget};
    for MergeIntoClause {
        kind,
        predicate,
        action,
    } in clauses
    {
        let columns = match kind {
            Matched => 0..len,
            NotMatchedBySource => 0..target_len,
            NotMatched | NotMatchedByTarget => target_len..len,
        };
        let predicate = predicate
            .map(|expr| bind(expr, columns.clone()))
            .transpose()?
            .map(Expression::from);
        let (operation, assignments) = match (kind, action) {
            (Matched | NotMatchedBySource, MergeIntoAction::Update(assignments)) => {
                (OperationType::Update, assignments)
            }
            (Matched | NotMatchedBySource, MergeIntoAction::Delete) => {
                (OperationType::Delete, vec![])
            }
            (
                NotMatched | NotMatchedByTarget,
                MergeIntoAction::Insert {
                    mut columns,
                    values,
                },
            ) => {
                if columns.is_empty() {
                    // Positional SQL values follow the provider's order, including partition columns.
                    columns.extend(
                        merge_schema
                            .fields()
                            .iter()
                            .take(target_len)
                            .map(|f| f.name().clone()),
                    );
                }
                if columns.len() != values.len() {
                    return plan_err!(
                        "Delta MERGE INTO INSERT has {} columns and {} values",
                        columns.len(),
                        values.len()
                    );
                }
                (
                    OperationType::Insert,
                    columns.into_iter().zip(values).collect(),
                )
            }
            (kind, action) => {
                return plan_err!("Unsupported Delta MERGE INTO action {action:?} for {kind:?}");
            }
        };
        let mut bound = HashMap::new();
        for (name, value) in assignments {
            target_schema.field_with_name(&name)?;
            let key = DeltaColumn::from(Column::new_unqualified(&name));
            let value = bind(value, columns.clone())?;
            if bound.insert(key, value.into()).is_some() {
                return plan_err!("Duplicate Delta MERGE INTO assignment for column '{name}'");
            }
        }
        operations.push((
            kind,
            MergeOperationConfig::new(predicate, bound, operation)?,
        ));
    }

    let schema = Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::UInt64,
        false,
    )]));
    Ok(Arc::new(DeltaMergeExec {
        log_store,
        snapshot,
        state: state.clone(),
        source,
        on,
        operations,
        target_alias,
        source_alias,
        properties: Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        )),
    }))
}

#[derive(Debug)]
struct MergeSourcePartition {
    source: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    partition: usize,
    context: Arc<TaskContext>,
}

impl PartitionStream for MergeSourcePartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _merge_context: Arc<TaskContext>) -> SendableRecordBatchStream {
        // The nested merge plans its target and writes separately. The source belongs to the
        // outer SQL execution and must receive that execution's context.
        match self
            .source
            .execute(self.partition, Arc::clone(&self.context))
        {
            Ok(stream) => stream,
            Err(error) => Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                stream::iter([Err(error)]),
            )),
        }
    }
}

#[derive(Clone, Debug)]
struct DeltaMergeExec {
    log_store: LogStoreRef,
    snapshot: Snapshot,
    state: SessionState,
    source: Arc<dyn ExecutionPlan>,
    on: Expr,
    operations: Vec<(MergeIntoClauseKind, MergeOperationConfig)>,
    target_alias: String,
    source_alias: String,
    properties: Arc<PlanProperties>,
}

impl DeltaMergeExec {
    async fn run(mut self, context: Arc<TaskContext>) -> Result<RecordBatch> {
        let schema = self.source.schema();
        let partitions = (0..self.source.output_partitioning().partition_count())
            .map(|partition| {
                Arc::new(MergeSourcePartition {
                    source: Arc::clone(&self.source),
                    schema: Arc::clone(&schema),
                    partition,
                    context: Arc::clone(&context),
                }) as Arc<dyn PartitionStream>
            })
            .collect();
        let provider = Arc::new(StreamingTable::try_new(schema, partitions)?);
        let source_plan = LogicalPlanBuilder::scan(
            TableReference::bare(self.source_alias.as_str()),
            provider_as_source(provider),
            None,
        )?
        .build()?;
        disable_collect_left_for_streaming_merge(&mut self.state);
        let source = DataFrame::new(self.state.clone(), source_plan);

        let read_version = self.snapshot.version();
        let snapshot =
            EagerSnapshot::try_new_with_snapshot(self.log_store.as_ref(), Arc::new(self.snapshot))
                .await?;
        let mut merge = MergeBuilder::new(self.log_store, Some(snapshot), self.on, source)
            .with_session_state(Arc::new(self.state))
            .with_session_fallback_policy(SessionFallbackPolicy::RequireSessionState)
            .with_target_alias(&self.target_alias)
            .with_source_alias(self.source_alias)
            // A SQL source query can be volatile. Read it only once.
            .with_streaming(true);
        for (kind, operation) in self.operations {
            match kind {
                MergeIntoClauseKind::Matched => merge.match_operations.push(operation),
                MergeIntoClauseKind::NotMatched | MergeIntoClauseKind::NotMatchedByTarget => {
                    merge.not_match_operations.push(operation);
                }
                MergeIntoClauseKind::NotMatchedBySource => {
                    merge.not_match_source_operations.push(operation)
                }
            }
        }
        let (_, metrics) = merge.await.map_err(|error| {
            if matches!(
                &error,
                DeltaTableError::Transaction { source: TransactionError::CommitConflict(_) }
            ) {
                return DataFusionError::from(error).context(format!(
                    "Delta MERGE INTO '{}' conflicted while using registered version {read_version}. \
                     Reopen and re-register the target before retrying",
                    self.target_alias
                ));
            }
            error.into()
        })?;
        let count = metrics.num_target_rows_inserted as u64
            + metrics.num_target_rows_updated as u64
            + metrics.num_target_rows_deleted as u64;
        Ok(RecordBatch::try_new(
            Arc::clone(self.properties.equivalence_properties().schema()),
            vec![Arc::new(UInt64Array::from(vec![count]))],
        )?)
    }
}

impl ExecutionPlan for DeltaMergeExec {
    fn name(&self) -> &str {
        Self::static_name()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.source]
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [source] = children.as_slice() else {
            return plan_err!("DeltaMergeExec requires one source child");
        };
        if source.schema() != self.source.schema() || source.boundedness().is_unbounded() {
            return plan_err!(
                "DeltaMergeExec requires a bounded replacement source with the same schema"
            );
        }
        Ok(Arc::new(Self {
            source: Arc::clone(source),
            ..self.as_ref().clone()
        }))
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

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return exec_err!("DeltaMergeExec has one output partition, got {partition}");
        }
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream::once(self.clone().run(context)),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
}

impl DisplayAs for DeltaMergeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} target={} on=({}) clauses=[",
            self.name(),
            self.target_alias,
            self.on
        )?;
        for (index, (kind, _)) in self.operations.iter().enumerate() {
            if index > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{kind}")?;
        }
        f.write_str("]")
    }
}
