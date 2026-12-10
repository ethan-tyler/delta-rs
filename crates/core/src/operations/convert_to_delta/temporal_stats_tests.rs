use std::sync::Arc;

use arrow_array::{
    ArrayRef, Date32Array, Int32Array, RecordBatch, StringArray, StructArray,
    TimestampMicrosecondArray, TimestampMillisecondArray,
};
use arrow_schema::{DataType, Field, TimeUnit};
use futures::TryStreamExt;
use parquet::file::metadata::KeyValue;
use rstest::rstest;
use serde_json::{Value, json};

use super::ConvertToDeltaBuilder;
use crate::DeltaTable;
use crate::test_utils::{TestResult, write_arrow_test_parquet};

const LOGICAL_DAY: i32 = -354_226; // 1000-03-01, the series' Spark rebase vector.
const RAW_DAY: i32 = -354_221;
const MICROS_PER_DAY: i64 = 86_400_000_000;

fn spark_metadata(version: Option<&str>, marker: bool) -> Vec<KeyValue> {
    let mut metadata = Vec::new();
    if let Some(version) = version {
        metadata.push(KeyValue::new(
            "org.apache.spark.version".into(),
            Some(version.into()),
        ));
    }
    if marker {
        metadata.push(KeyValue::new(
            "org.apache.spark.legacyDateTime".into(),
            Some(String::new()),
        ));
    }
    metadata.push(KeyValue::new(
        "org.apache.spark.timeZone".into(),
        Some("UTC".into()),
    ));
    metadata
}

fn temporal_file(version: Option<&str>, marker: bool, legacy: bool) -> TestResult<Vec<u8>> {
    let day = if legacy { RAW_DAY } else { LOGICAL_DAY };
    let date: ArrayRef = Arc::new(Date32Array::from(vec![Some(day), Some(day), None]));
    let timestamp: ArrayRef = Arc::new(
        TimestampMicrosecondArray::from(vec![
            Some(i64::from(day) * MICROS_PER_DAY),
            Some(i64::from(day) * MICROS_PER_DAY),
            None,
        ])
        .with_timezone("UTC"),
    );
    let millis: ArrayRef = Arc::new(
        TimestampMillisecondArray::from(vec![
            Some(i64::from(day) * 86_400_000),
            Some(i64::from(day) * 86_400_000),
            None,
        ])
        .with_timezone("UTC"),
    );
    let integer: ArrayRef = Arc::new(Int32Array::from(vec![Some(7), Some(9), None]));
    let fields = vec![
        Arc::new(Field::new("d", DataType::Date32, true)),
        Arc::new(Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        )),
    ];
    let nested: ArrayRef = Arc::new(StructArray::new(
        fields.clone().into(),
        vec![date.clone(), timestamp.clone()],
        None,
    ));
    let mixed: ArrayRef = Arc::new(StructArray::new(
        vec![
            fields[0].clone(),
            Arc::new(Field::new("i", DataType::Int32, true)),
        ]
        .into(),
        vec![date.clone(), integer.clone()],
        None,
    ));
    let batch = RecordBatch::try_from_iter([
        ("d", date),
        ("ts", timestamp),
        ("ms", millis),
        (
            "ntz",
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(i64::from(LOGICAL_DAY) * MICROS_PER_DAY),
                Some(i64::from(LOGICAL_DAY) * MICROS_PER_DAY),
                None,
            ])) as ArrayRef,
        ),
        ("i", integer),
        (
            "s",
            Arc::new(StringArray::from(vec![Some("a"), Some("z"), None])) as ArrayRef,
        ),
        ("nested", nested),
        ("mixed", mixed),
    ])?;
    write_arrow_test_parquet(&batch, spark_metadata(version, marker))
}

async fn convert_file(
    bytes: Vec<u8>,
    collect_stats: bool,
) -> TestResult<(tempfile::TempDir, DeltaTable)> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("foreign.parquet"), bytes)?;
    let builder = ConvertToDeltaBuilder::new().with_location(dir.path().to_str().unwrap());
    let table = if collect_stats {
        builder.await?
    } else {
        builder.without_stats().await?
    };
    Ok((dir, table))
}

async fn converted_stats(table: &DeltaTable) -> TestResult<Value> {
    let files: Vec<_> = table
        .snapshot()?
        .snapshot()
        .file_views(&table.log_store(), None)
        .try_collect()
        .await?;
    assert_eq!(files.len(), 1);
    Ok(serde_json::from_str(
        &files[0].stats().expect("converted JSON stats"),
    )?)
}

#[rstest]
#[case::legacy_marker(Some("4.2.0"), true, true)]
#[case::old_spark(Some("2.4.8"), false, true)]
#[case::corrected(Some("4.2.0"), false, false)]
#[case::unmarked(None, false, false)]
#[case::unattributed_marker(None, true, false)]
#[tokio::test]
async fn convert_temporal_footer_stats(
    #[case] version: Option<&str>,
    #[case] marker: bool,
    #[case] legacy: bool,
) -> TestResult {
    let (_dir, table) = convert_file(temporal_file(version, marker, legacy)?, true).await?;
    let stats = converted_stats(&table).await?;
    assert_eq!(stats["numRecords"], 3);
    let nulls = json!({"d":1,"ts":1,"ms":1,"ntz":1,"i":1,"s":1,"nested":{"d":1,"ts":1},"mixed":{"d":1,"i":1}});
    assert_eq!(stats["nullCount"], nulls);
    for bound in ["minValues", "maxValues"] {
        let expected_int = if bound == "minValues" { 7 } else { 9 };
        let expected_string = if bound == "minValues" { "a" } else { "z" };
        assert_eq!(stats[bound]["i"], expected_int);
        assert_eq!(stats[bound]["s"], expected_string);
        assert_eq!(stats[bound]["mixed"]["i"], expected_int);
        assert!(
            stats[bound]["ntz"]
                .as_str()
                .unwrap()
                .starts_with("1000-03-01")
        );
        for path in ["/d", "/ts", "/ms", "/nested/d", "/nested/ts", "/mixed/d"] {
            let value = stats[bound].pointer(path);
            if legacy {
                assert!(
                    value.is_none(),
                    "raw LEGACY bound at {bound}{path}: {value:?}"
                );
            } else {
                assert!(value.unwrap().as_str().unwrap().starts_with("1000-03-01"));
            }
        }
        if legacy {
            assert!(
                stats[bound].get("nested").is_none(),
                "no empty temporal-only containers"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn convert_temporal_stats_disabled() -> TestResult {
    let (dir, table) = convert_file(temporal_file(Some("4.2.0"), true, true)?, false).await?;
    let files: Vec<_> = table
        .snapshot()?
        .snapshot()
        .file_views(&table.log_store(), None)
        .try_collect()
        .await?;
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].num_records(), None);
    let commit = std::fs::read_to_string(dir.path().join("_delta_log/00000000000000000000.json"))?;
    let actions: Vec<Value> = commit
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let add = actions.iter().find_map(|action| action.get("add")).unwrap();
    assert!(add.get("stats").is_none_or(Value::is_null));
    Ok(())
}

#[tokio::test]
async fn convert_temporal_int96_has_no_bounds() -> TestResult {
    use parquet::data_type::{Int32Type, Int96, Int96Type};
    use parquet::file::{properties::WriterProperties, writer::SerializedFileWriter};
    use parquet::schema::parser::parse_message_type;

    let schema = Arc::new(parse_message_type(
        "message legacy { OPTIONAL INT96 ts; REQUIRED INT32 id; }",
    )?);
    let mut metadata = spark_metadata(Some("4.2.0"), false);
    metadata.push(KeyValue::new(
        "org.apache.spark.legacyINT96".into(),
        Some(String::new()),
    ));
    let properties = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(metadata))
            .build(),
    );
    let mut bytes = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut bytes, schema, properties)?;
    let mut group = writer.next_row_group()?;
    let mut column = group.next_column()?.unwrap();
    let nanos = 0_u64;
    let mut timestamp = Int96::new();
    timestamp.set_data(
        nanos as u32,
        (nanos >> 32) as u32,
        (i64::from(RAW_DAY) + 2_440_588) as u32,
    );
    column
        .typed::<Int96Type>()
        .write_batch(&[timestamp], Some(&[1, 0]), None)?;
    column.close()?;
    let mut column = group.next_column()?.unwrap();
    column
        .typed::<Int32Type>()
        .write_batch(&[7, 9], None, None)?;
    column.close()?;
    group.close()?;
    writer.close()?;
    let (_dir, table) = convert_file(bytes, true).await?;
    let stats = converted_stats(&table).await?;
    assert_eq!(stats["numRecords"], 2);
    assert_eq!(stats["nullCount"]["ts"], 1);
    assert_eq!(stats["minValues"], json!({"id":7}));
    assert_eq!(stats["maxValues"], json!({"id":9}));
    Ok(())
}

#[cfg(feature = "datafusion")]
#[rstest]
#[case::date("d")]
#[case::timestamp("ts")]
#[case::nested_date("nested.d")]
#[case::nested_timestamp("nested.ts")]
#[tokio::test]
async fn convert_temporal_filtered_queries_and_dml(
    #[case] column: &str,
    #[values(false, true)] pushdown: bool,
) -> TestResult {
    use crate::delta_datafusion::{DeltaSessionExt, create_session, find_files};
    use datafusion::common::ScalarValue;
    use datafusion::prelude::{col, lit};

    let (_dir, table) = convert_file(temporal_file(Some("4.2.0"), true, true)?, true).await?;
    let session = create_session().into_inner();
    session
        .state_ref()
        .write()
        .config_mut()
        .options_mut()
        .execution
        .parquet
        .pushdown_filters = pushdown;
    session.register_table("converted", table.table_provider().await?)?;
    let value = if column.ends_with('d') {
        ScalarValue::Date32(Some(LOGICAL_DAY))
    } else {
        ScalarValue::TimestampMicrosecond(
            Some(i64::from(LOGICAL_DAY) * MICROS_PER_DAY),
            Some("UTC".into()),
        )
    };
    // DML candidate discovery reads logical rows after its own kernel file selection.
    let predicate = if let Some((parent, leaf)) = column.split_once('.') {
        datafusion::functions::core::expr_fn::get_field(col(parent), leaf).eq(lit(value))
    } else {
        col(column).eq(lit(value))
    };
    let batches = session
        .table("converted")
        .await?
        .filter(predicate.clone())?
        .select_columns(&["i"])?
        .collect()
        .await?;
    let query_rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
    let state = session.state();
    state.ensure_log_store_registered(table.log_store().as_ref())?;
    table.update_datafusion_session(&state)?;
    let snapshot = crate::kernel::Snapshot::try_new(table.log_store().as_ref(), None).await?;
    let files = find_files(&snapshot, table.log_store(), &state, Some(predicate)).await?;
    let integer = find_files(
        &snapshot,
        table.log_store(),
        &state,
        Some(col("i").eq(lit(-1))),
    )
    .await?;
    assert!(
        integer.candidates.is_empty(),
        "non-temporal pruning still works"
    );
    assert_eq!(
        (query_rows, files.candidates.len()),
        (2, 1),
        "logical query rows and DML candidates must survive footer-derived log stats"
    );
    Ok(())
}
