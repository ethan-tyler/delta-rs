//! Historical raw JSON bounds must never drive opted-out scans or optimizer constants.
use super::*;
use crate::delta_datafusion::DeltaSessionExt as _;
use crate::delta_datafusion::table_provider::next::DeltaScan;
use crate::kernel::arrow::engine_ext::StructDataExt as _;
use crate::table::config::{TablePropertiesExt, TableProperty};
use datafusion::common::{Column, ScalarValue, stats::Precision};
use datafusion::physical_optimizer::pruning::PruningStatistics;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};
use datafusion::prelude::{col, lit};
use rstest::rstest;
use serde_json::json;
use std::collections::HashMap;

const TRUST_KEY: &str = "delta-rs.temporalLogStatsTrusted";
const LOGICAL_DAY: i32 = -354_226;

async fn historical_table(
    trusted: Option<bool>,
    dv: bool,
) -> TestResult<(tempfile::TempDir, crate::DeltaTable)> {
    use delta_kernel::actions::deletion_vector_writer::{
        KernelDeletionVector, StreamingDeletionVectorWriter,
    };
    let dir = tempfile::tempdir()?;
    std::fs::create_dir(dir.path().join("_delta_log"))?;
    let mut configuration = serde_json::Map::new();
    if let Some(trusted) = trusted {
        configuration.insert(TRUST_KEY.into(), json!(trusted.to_string()));
    }
    if dv {
        configuration.insert("delta.enableDeletionVectors".into(), json!("true"));
    }
    let schema = json!({"type":"struct","fields":[
        {"name":"id","type":"integer","nullable":false,"metadata":{}},
        {"name":"d","type":"date","nullable":true,"metadata":{}},
        {"name":"ts","type":"timestamp","nullable":true,"metadata":{}},
        {"name":"ntz","type":"timestamp_ntz","nullable":true,"metadata":{}},
        {"name":"nested","type":{"type":"struct","fields":[{"name":"d","type":"date","nullable":true,"metadata":{}},{"name":"id","type":"integer","nullable":false,"metadata":{}}]},"nullable":true,"metadata":{}},
        {"name":"p","type":"date","nullable":false,"metadata":{}}
    ]});
    let mut actions = vec![
        json!({"protocol":{"minReaderVersion":3,"minWriterVersion":7,
            "readerFeatures":if dv {vec!["timestampNtz","deletionVectors"]} else {vec!["timestampNtz"]},
            "writerFeatures":if dv {vec!["timestampNtz","deletionVectors"]} else {vec!["timestampNtz"]}}}),
        json!({"metaData":{"id":"61940000-0000-0000-0000-000000000001","format":{"provider":"parquet","options":{}},"schemaString":schema.to_string(),"partitionColumns":["p"],"configuration":configuration}}),
    ];
    for (name, day, ids, raw, partition) in [
        (
            "ancient.parquet",
            LOGICAL_DAY,
            vec![1, 2, 3],
            "1000-03-06",
            "1000-03-01",
        ),
        (
            "modern.parquet",
            18_262,
            vec![10, 11],
            "2020-01-01",
            "2020-01-01",
        ),
    ] {
        let values: Vec<_> = ids.iter().map(|id| (*id != 3).then_some(day)).collect();
        let dates: ArrayRef = Arc::new(Date32Array::from(values.clone()));
        let timestamp: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(
                values
                    .iter()
                    .map(|v| v.map(|v| i64::from(v) * 86_400_000_000))
                    .collect::<Vec<_>>(),
            )
            .with_timezone("UTC"),
        );
        let ntz: ArrayRef = Arc::new(TimestampMicrosecondArray::from(
            values
                .iter()
                .map(|v| v.map(|v| i64::from(v) * 86_400_000_000))
                .collect::<Vec<_>>(),
        ));
        let integers: ArrayRef = Arc::new(Int32Array::from(ids.clone()));
        let nested: ArrayRef = Arc::new(arrow_array::StructArray::new(
            vec![
                Arc::new(Field::new("d", DataType::Date32, true)),
                Arc::new(Field::new("id", DataType::Int32, false)),
            ]
            .into(),
            vec![dates.clone(), integers.clone()],
            None,
        ));
        let batch = RecordBatch::try_from_iter([
            ("id", integers),
            ("d", dates),
            ("ts", timestamp),
            ("ntz", ntz),
            ("nested", nested),
        ])?;
        let bytes = write_arrow_test_parquet(
            &batch,
            vec![KeyValue::new(
                "org.apache.spark.version".into(),
                Some("4.2.0".into()),
            )],
        )?;
        let size = bytes.len();
        std::fs::write(dir.path().join(name), bytes)?;
        let nulls = usize::from(day == LOGICAL_DAY);
        let bounds = json!({"id":ids[0],"d":raw,"ts":format!("{raw}T00:00:00.000Z"),"ntz":format!("{raw}T00:00:00.000"),"nested":{"d":raw,"id":ids[0]}});
        let mut max = bounds.clone();
        max["id"] = json!(ids.last().unwrap());
        max["nested"]["id"] = json!(ids.last().unwrap());
        let stats = json!({"numRecords":ids.len(),"minValues":bounds,"maxValues":max,"nullCount":{"id":0,"d":nulls,"ts":nulls,"ntz":nulls,"nested":{"d":nulls,"id":0}}});
        let mut add = json!({"path":name,"partitionValues":{"p":partition},"size":size,"modificationTime":0,"dataChange":true,"stats":stats.to_string()});
        if dv && day == LOGICAL_DAY {
            let path = dir.path().join("dv.bin");
            let mut file = std::fs::File::create(&path)?;
            let mut writer = StreamingDeletionVectorWriter::new(&mut file);
            let mut vector = KernelDeletionVector::new();
            vector.add_deleted_row_indexes([1]);
            let written = writer.write_deletion_vector(vector)?;
            writer.finalize()?;
            add["deletionVector"] = json!({"storageType":"p","pathOrInlineDv":Url::from_file_path(&path).unwrap(),"offset":written.offset,"sizeInBytes":written.size_in_bytes,"cardinality":1});
        }
        actions.push(json!({"add":add}));
    }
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

async fn trust_session(
    table: &crate::DeltaTable,
    override_value: Option<bool>,
) -> TestResult<SessionContext> {
    let mut config = DeltaScanConfig::new();
    if let Some(trusted) = override_value {
        config = config.with_temporal_log_stats_trusted(trusted);
    }
    let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
    let provider = DeltaScan::new(snapshot, config)?.with_log_store(table.log_store());
    let session = create_session().into_inner();
    session.register_table("historical", Arc::new(provider))?;
    Ok(session)
}

fn date_predicate() -> Expr {
    col("d").eq(lit(ScalarValue::Date32(Some(LOGICAL_DAY))))
}

#[tokio::test]
async fn temporal_trust_01_default_is_backwards_compatible() -> TestResult {
    for value in [None, Some(true)] {
        let (_dir, table) = historical_table(value, false).await?;
        let session = trust_session(&table, None).await?;
        assert!(
            sql_rows(
                &session,
                "SELECT id FROM historical WHERE d = DATE '1000-03-01'"
            )
            .await?
            .is_empty(),
            "trusted raw bounds still demonstrate the historical bad prune"
        );
    }
    Ok(())
}

#[rstest]
#[case::date("d = DATE '1000-03-01'")]
#[case::timestamp("ts = to_timestamp_micros(-30605126400000000)")]
#[case::ntz(
    "ntz = arrow_cast(to_timestamp_micros(-30605126400000000), 'Timestamp(Microsecond, None)')"
)]
#[case::nested("nested.d = DATE '1000-03-01'")]
#[tokio::test]
async fn temporal_trust_02_planned_predicates(#[case] filter: &str) -> TestResult {
    let (_dir, table) = historical_table(Some(false), false).await?;
    let session = trust_session(&table, None).await?;
    assert_eq!(
        sql_rows(
            &session,
            &format!("SELECT id FROM historical WHERE {filter} ORDER BY id")
        )
        .await?,
        vec![vec!["1".to_string()], vec!["2".to_string()]]
    );
    Ok(())
}

#[rstest]
#[case::table_property(Some(false), None)]
#[case::scan_override(None, Some(false))]
#[tokio::test]
async fn temporal_trust_03_runtime_predicates(
    #[case] property: Option<bool>,
    #[case] scan_override: Option<bool>,
) -> TestResult {
    let (_dir, table) = historical_table(property, false).await?;
    let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
    let mut config = DeltaScanConfig::new();
    if let Some(value) = scan_override {
        config = config.with_temporal_log_stats_trusted(value);
    }
    let filter = Arc::new(std::sync::OnceLock::new());
    let provider = DeltaScan::new(snapshot, config)?
        .with_log_store(table.log_store())
        .with_runtime_file_filter(filter.clone());
    let session = create_session().into_inner();
    let plan = provider
        .scan(&session.state(), Some(&vec![0]), &[], None)
        .await?;
    filter
        .set(vec![date_predicate().and(col("id").lt(lit(10)))])
        .unwrap();
    let batches = datafusion::physical_plan::collect(plan, session.task_ctx()).await?;
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        3,
        "runtime predicates keep whole matching files, including their null row"
    );
    Ok(())
}

#[rstest]
#[case::filter("SELECT id FROM historical WHERE d = DATE '1000-03-01' ORDER BY id", 2)]
#[case::topk(
    "SELECT id FROM historical WHERE d = DATE '1000-03-01' ORDER BY ts DESC LIMIT 1",
    1
)]
#[case::limit("SELECT id FROM historical WHERE d = DATE '1000-03-01' LIMIT 1", 1)]
#[tokio::test]
async fn temporal_trust_04_execution_shapes(
    #[case] sql: &str,
    #[case] count: usize,
    #[values(false, true)] pushdown: bool,
) -> TestResult {
    let (_dir, table) = historical_table(Some(false), false).await?;
    let session = trust_session(&table, None).await?;
    {
        let state = session.state_ref();
        let mut state = state.write();
        let options = state.config_mut().options_mut();
        options.execution.parquet.pushdown_filters = pushdown;
        options.execution.target_partitions = 4;
        options.optimizer.repartition_file_scans = true;
        options.optimizer.repartition_file_min_size = 0;
    }
    let plan = session.sql(sql).await?.create_physical_plan().await?;
    let plan = Arc::new(
        datafusion::physical_plan::repartition::RepartitionExec::try_new(
            plan,
            datafusion::physical_expr::Partitioning::RoundRobinBatch(4),
        )?,
    );
    let batches = datafusion::physical_plan::collect(plan, session.task_ctx()).await?;
    let rows: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(rows.len(), count);
    assert!(rows.iter().all(|row| *row == 1 || *row == 2));
    Ok(())
}

#[rstest]
#[tokio::test]
async fn temporal_trust_05_deletion_vectors(#[values(false, true)] dv: bool) -> TestResult {
    let (_dir, table) = historical_table(Some(false), dv).await?;
    let session = trust_session(&table, None).await?;
    let rows = sql_rows(
        &session,
        "SELECT id FROM historical WHERE d = DATE '1000-03-01' ORDER BY id",
    )
    .await?;
    assert_eq!(rows.len(), if dv { 1 } else { 2 });
    assert_eq!(rows[0][0], "1");
    Ok(())
}

#[rstest]
#[tokio::test]
async fn temporal_trust_06_file_and_plan_statistics(#[values(false, true)] dv: bool) -> TestResult {
    let (_dir, table) = historical_table(Some(false), dv).await?;
    let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
    let config = DeltaScanConfig::new();
    let predicate = col("d")
        .is_not_null()
        .and(col("ts").is_not_null())
        .and(col("ntz").is_not_null())
        .and(col("id").gt(lit(0)));
    let plan = KernelScanPlan::try_new(
        &snapshot,
        None,
        std::slice::from_ref(&predicate),
        &config,
        None,
    )?;
    let files = replay_files(
        table.log_store().engine(),
        &plan,
        config.clone(),
        plan.scan.scan_metadata(table.log_store().engine()),
        None,
        None,
    )
    .await?;
    assert_eq!(files.files.len(), 2);
    let schema = config.table_schema(snapshot.table_configuration())?;
    for file in files.files {
        for name in ["d", "ts", "ntz"] {
            let index = schema.index_of(name)?;
            assert_eq!(
                file.stats.column_statistics[index].min_value,
                Precision::Absent,
                "{name}"
            );
            assert_eq!(
                file.stats.column_statistics[index].max_value,
                Precision::Absent,
                "{name}"
            );
            assert!(!matches!(
                file.stats.column_statistics[index].null_count,
                Precision::Absent
            ));
        }
        assert!(matches!(
            file.stats.column_statistics[0].min_value,
            Precision::Exact(_)
        ));
        assert!(matches!(file.stats.num_rows, Precision::Exact(_)));
    }
    let provider = DeltaScan::new(snapshot, config)?.with_log_store(table.log_store());
    let session = create_session().into_inner();
    let plan = provider
        .scan(&session.state(), None, &[predicate], None)
        .await?;
    let statistics = StatisticsContext::new().compute(plan.as_ref(), &StatisticsArgs::new())?;
    for name in ["d", "ts", "ntz"] {
        let index = plan.schema().index_of(name)?;
        assert_eq!(
            statistics.column_statistics[index].min_value,
            Precision::Absent
        );
        assert_eq!(
            statistics.column_statistics[index].max_value,
            Precision::Absent
        );
        assert!(
            !matches!(
                statistics.column_statistics[index].null_count,
                Precision::Absent
            ),
            "retain {name} null counts, including DV plans"
        );
    }
    Ok(())
}

#[tokio::test]
async fn temporal_trust_07_non_temporal_pruning_and_property() -> TestResult {
    let (_dir, table) = historical_table(Some(false), false).await?;
    let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
    assert!(!snapshot.table_properties().temporal_log_stats_trusted());
    assert_eq!(TRUST_KEY.parse::<TableProperty>()?.as_ref(), TRUST_KEY);
    let scan = snapshot
        .scan_builder()
        .with_predicate(Arc::new(
            delta_kernel::Expression::column(["id"])
                .lt(delta_kernel::expressions::Scalar::Integer(0)),
        ) as delta_kernel::PredicateRef)
        .build()?;
    let mut count = 0;
    let mut batches = scan.scan_metadata(table.log_store().engine());
    while let Some(batch) = batches.try_next().await? {
        count = batch.visit_scan_files(count, |n, _| *n += 1)?;
    }
    assert_eq!(count, 0);
    let invalid = table
        .clone()
        .set_tbl_properties()
        .with_properties(HashMap::from([(TRUST_KEY.into(), "not-a-bool".into())]))
        .await;
    assert!(invalid.is_err());
    Ok(())
}

#[tokio::test]
async fn temporal_trust_08_partition_pruning() -> TestResult {
    let (_dir, table) = historical_table(Some(false), false).await?;
    let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
    let scan = snapshot
        .scan_builder()
        .with_predicate(Arc::new(
            delta_kernel::Expression::column(["p"])
                .eq(delta_kernel::expressions::Scalar::Date(LOGICAL_DAY)),
        ) as delta_kernel::PredicateRef)
        .build()?;
    let mut paths = Vec::new();
    let mut batches = scan.scan_metadata(table.log_store().engine());
    while let Some(batch) = batches.try_next().await? {
        paths = batch.visit_scan_files(paths, |paths, file| paths.push(file.path))?;
    }
    assert_eq!(paths, ["ancient.parquet"]);
    let session = create_session().into_inner();
    let state = session.state();
    state.ensure_log_store_registered(table.log_store().as_ref())?;
    let files = crate::delta_datafusion::find_files(
        &snapshot,
        table.log_store(),
        &state,
        Some(col("p").eq(lit(ScalarValue::Date32(Some(LOGICAL_DAY))))),
    )
    .await?;
    assert_eq!(files.candidates.len(), 1);
    Ok(())
}

#[rstest]
#[case::find("find")]
#[case::delete("delete")]
#[case::update("update")]
#[case::merge("merge")]
#[tokio::test]
async fn temporal_trust_09_dml(#[case] operation: &str) -> TestResult {
    let (_dir, table) = historical_table(Some(false), false).await?;
    match operation {
        "find" => {
            let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
            let session = create_session().into_inner();
            let state = session.state();
            state.ensure_log_store_registered(table.log_store().as_ref())?;
            table.update_datafusion_session(&state)?;
            let files = crate::delta_datafusion::find_files(
                &snapshot,
                table.log_store(),
                &state,
                Some(date_predicate()),
            )
            .await?;
            assert_eq!(files.candidates.len(), 1);
        }
        "delete" => {
            let (_, metrics) = table.delete().with_predicate(date_predicate()).await?;
            assert_eq!(metrics.num_deleted_rows, Some(2));
        }
        "update" => {
            let (_, metrics) = table
                .update()
                .with_predicate(date_predicate())
                .with_update("id", lit(99))
                .await?;
            assert_eq!(metrics.num_updated_rows, 2);
        }
        "merge" => {
            let session = create_session().into_inner();
            let source = session.sql("SELECT DATE '1000-03-01' AS d").await?;
            let (_, metrics) = table
                .merge(source, col("target.d").eq(col("source.d")))
                .with_source_alias("source")
                .with_target_alias("target")
                .when_matched_update(|update| update.update("id", lit(99)))?
                .await?;
            assert_eq!(metrics.num_target_rows_updated, 2);
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[rstest]
#[tokio::test]
async fn temporal_trust_10_compatibility_and_conflict_read_sets(
    #[values(false, true)] checkpoint: bool,
) -> TestResult {
    let (_dir, table) = historical_table(Some(false), false).await?;
    if checkpoint {
        crate::checkpoints::create_checkpoint(&table).await?;
    }
    let snapshot = Snapshot::try_new(table.log_store().as_ref(), None).await?;
    let (_trusted_dir, trusted_table) = historical_table(None, false).await?;
    let trusted_snapshot = Snapshot::try_new(trusted_table.log_store().as_ref(), None).await?;
    let old_batches = trusted_snapshot
        .active_add_batches(
            trusted_table.log_store().as_ref(),
            crate::kernel::ActiveAddOptions {
                predicate: None,
                stats: crate::kernel::AddStatsPolicy::Parsed,
            },
        )
        .await?;
    let old_data = crate::kernel::LogDataHandler::new(&old_batches, snapshot.table_configuration());
    assert_eq!(
        crate::delta_datafusion::files_matching_predicate(
            old_data,
            &[date_predicate().and(col("id").lt(lit(10)))]
        )?
        .count(),
        1
    );
    let read_set = snapshot
        .conflict_read_set(table.log_store().as_ref())
        .await?;
    assert_eq!(
        crate::delta_datafusion::files_matching_predicate(
            read_set.log_data(),
            &[date_predicate().and(col("id").lt(lit(10)))]
        )?
        .count(),
        1
    );
    let snapshot = Arc::new(snapshot)
        .ensure_materialized_files(table.log_store().as_ref())
        .await?;
    let data = snapshot.try_materialized_log_data()?;
    let values = data.min_values(&Column::from_name("d"));
    assert!(values.is_none_or(|values| values.null_count() == values.len()));
    assert_eq!(
        crate::delta_datafusion::files_matching_predicate(
            data,
            &[date_predicate().and(col("id").lt(lit(10)))]
        )?
        .count(),
        1
    );
    let files: Vec<_> = snapshot
        .file_views(&table.log_store(), None)
        .try_collect()
        .await?;
    for file in files {
        let raw: serde_json::Value = serde_json::from_str(&file.stats().unwrap())?;
        assert!(
            raw["minValues"]["d"].as_str().is_some(),
            "raw JSON retained for Add fidelity"
        );
        let min = file.min_values().unwrap();
        let delta_kernel::expressions::Scalar::Struct(min) = min else {
            panic!("min struct")
        };
        assert!(min.values()[min.index_of("d").unwrap()].is_null());
        let delta_kernel::expressions::Scalar::Struct(nested) =
            &min.values()[min.index_of("nested").unwrap()]
        else {
            panic!("nested")
        };
        assert!(nested.values()[nested.index_of("d").unwrap()].is_null());
        assert!(!nested.values()[nested.index_of("id").unwrap()].is_null());
    }
    Ok(())
}

#[rstest]
#[case::absent_to_false(None, false, 2)]
#[case::true_to_false(Some(true), false, 2)]
#[case::false_to_true(Some(false), true, 0)]
#[tokio::test]
async fn temporal_trust_11_scan_override(
    #[case] property: Option<bool>,
    #[case] trusted: bool,
    #[case] expected: usize,
) -> TestResult {
    let (_dir, table) = historical_table(property, false).await?;
    let session = trust_session(&table, Some(trusted)).await?;
    assert_eq!(
        sql_rows(
            &session,
            "SELECT id FROM historical WHERE d = DATE '1000-03-01'"
        )
        .await?
        .len(),
        expected
    );
    assert_eq!(
        table.snapshot()?.metadata().configuration().get(TRUST_KEY),
        property.map(|value| value.to_string()).as_ref()
    );
    let mut serialized = serde_json::to_value(DeltaScanConfig::new())?;
    serialized
        .as_object_mut()
        .unwrap()
        .remove("temporal_log_stats_trusted");
    let _: DeltaScanConfig = serde_json::from_value(serialized)?;
    Ok(())
}

#[tokio::test]
async fn temporal_trust_12_restore_and_update_preserve_false() -> TestResult {
    let (_dir, mut stale) = historical_table(None, false).await?;
    let table = stale
        .clone()
        .set_tbl_properties()
        .with_properties(HashMap::from([(TRUST_KEY.into(), "false".into())]))
        .await?;
    stale.update_state().await?;
    assert!(
        !stale
            .snapshot()?
            .snapshot()
            .table_properties()
            .temporal_log_stats_trusted()
    );
    assert_eq!(
        sql_rows(
            &trust_session(&stale, None).await?,
            "SELECT id FROM historical WHERE d = DATE '1000-03-01'"
        )
        .await?
        .len(),
        2
    );
    let (restored, _) = table.restore().with_version_to_restore(0).await?;
    assert_eq!(
        restored
            .snapshot()?
            .metadata()
            .configuration()
            .get(TRUST_KEY)
            .map(String::as_str),
        Some("false")
    );
    assert_eq!(
        sql_rows(
            &trust_session(&restored, None).await?,
            "SELECT id FROM historical WHERE d = DATE '1000-03-01'"
        )
        .await?
        .len(),
        2
    );
    Ok(())
}
