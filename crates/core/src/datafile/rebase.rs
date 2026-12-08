//! Spark legacy-calendar rebasing shared by Delta Parquet data-file readers.
//!
//! Spark writes DATE and adjusted-to-UTC TIMESTAMP_MILLIS/TIMESTAMP_MICROS values using a
//! Julian/Gregorian hybrid calendar in LEGACY mode. The Parquet physical values must be rebased
//! to the proleptic Gregorian calendar before Delta transforms or user filters see them.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use crate::{DeltaResult, DeltaTableError};
use arrow_array::{
    Array, ArrayRef, Date32Array, FixedSizeListArray, LargeListArray, ListArray, MapArray,
    RecordBatch, StructArray, TimestampMicrosecondArray, TimestampMillisecondArray, cast::AsArray,
};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use parquet::{
    arrow::parquet_to_arrow_schema,
    basic::{ConvertedType, LogicalType, TimeUnit as ParquetTimeUnit, Type as ParquetPhysicalType},
    file::metadata::{KeyValue, ParquetMetaData},
};

const SPARK_VERSION_KEY: &str = "org.apache.spark.version";
const SPARK_LEGACY_DATETIME_KEY: &str = "org.apache.spark.legacyDateTime";
const SPARK_LEGACY_INT96_KEY: &str = "org.apache.spark.legacyINT96";
const SPARK_TIMEZONE_KEY: &str = "org.apache.spark.timeZone";

const GREGORIAN_CUTOVER_DAY: i32 = -141_427; // 1582-10-15
const JULIAN_DAY_OF_1970_01_01: i64 = 2_440_588;
const MILLIS_PER_DAY: i64 = 86_400_000;
const MICROS_PER_DAY: i64 = 86_400_000_000;
const LAST_SWITCH_JULIAN_MICROS: i64 = -2_208_988_800_000_000; // 1900-01-01T00:00:00Z
const LAST_SWITCH_JULIAN_MILLIS: i64 = -2_208_988_800_000;

// Spark v4.0.0 RebaseDateTime.scala lines 72-85. The first switch is Julian 0001-01-01;
// Spark falls back to calendar arithmetic for BCE values.
const JULIAN_GREGORIAN_DIFFS: [i32; 14] = [2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, 0];
const JULIAN_GREGORIAN_SWITCH_DAYS: [i32; 14] = [
    -719_164, -682_945, -646_420, -609_895, -536_845, -500_320, -463_795, -390_745, -354_220,
    -317_695, -244_645, -208_120, -171_595, -141_427,
];

/// Per-file Spark legacy-calendar behavior.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DateTimeRebaseSpec {
    legacy_date_leaves: HashSet<LeafPath>,
    legacy_adjusted_timestamp_leaves: HashSet<LeafPath>,
    legacy_int96_leaves: HashSet<LeafPath>,
    timestamp_mode: Option<LegacyTimestampMode>,
}

impl DateTimeRebaseSpec {
    fn path_has_legacy_descendant(&self, path: &LeafPath) -> bool {
        self.legacy_date_leaves
            .iter()
            .chain(&self.legacy_adjusted_timestamp_leaves)
            .chain(&self.legacy_int96_leaves)
            .any(|leaf| leaf.0.starts_with(&path.0))
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct LeafPath(Vec<String>);

impl LeafPath {
    fn root(name: &str) -> Self {
        Self(vec![name.to_owned()])
    }

    fn child(&self, name: &str) -> Self {
        let mut path = self.0.clone();
        path.push(name.to_owned());
        Self(path)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PhysicalTemporalType {
    Date,
    AdjustedTimestamp,
    Int96,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PhysicalLeaf {
    path: LeafPath,
    temporal_type: PhysicalTemporalType,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum LegacyTimestampMode {
    Utc,
    Zone(String),
}

/// Classify a raw Parquet file when no Delta target schema is available. A timezone-less Arrow
/// timestamp produced from INT96 is not evidence of TIMESTAMP_NTZ in this path.
pub(crate) fn datetime_rebase_mode_without_delta_target(
    metadata: &ParquetMetaData,
    read_schema: &Schema,
    session_timezone: Option<&str>,
) -> DeltaResult<Option<DateTimeRebaseSpec>> {
    datetime_rebase_mode_impl(metadata, read_schema, session_timezone, false)
}

fn datetime_rebase_mode_impl(
    metadata: &ParquetMetaData,
    read_schema: &Schema,
    session_timezone: Option<&str>,
    target_schema_is_delta: bool,
) -> DeltaResult<Option<DateTimeRebaseSpec>> {
    let key_values = metadata
        .file_metadata()
        .key_value_metadata()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let Some(policy) = footer_rebase_policy(key_values) else {
        // This is the overwhelmingly common path. In particular, do not inspect or reconcile
        // schemas for an unmarked file: it cannot need calendar rebasing, and a harmless
        // projected/physical leaf mismatch must not turn into a read error.
        return Ok(None);
    };
    let schema_descr = metadata.file_metadata().schema_descr();
    let physical_arrow_schema =
        parquet_to_arrow_schema(schema_descr, metadata.file_metadata().key_value_metadata())?;
    let mut paths = Vec::new();
    collect_schema_leaf_paths(&physical_arrow_schema, &mut paths);
    let columns = schema_descr.columns();
    if paths.len() != columns.len() {
        return Err(rebase_error(format!(
            "Parquet physical schema has {} leaves but its Arrow schema has {}",
            columns.len(),
            paths.len()
        )));
    }
    let projected_types = schema_leaf_data_types(read_schema);
    let physical_leaves = columns
        .iter()
        .zip(paths)
        .filter_map(|(column, path)| {
            let target_type = projected_types.get(&path)?;
            let temporal_type = physical_temporal_type(column)?;
            // Spark's ParquetRowConverter does not rebase INT96 when Delta reads it as
            // TIMESTAMP_NTZ. The physical descriptor alone is insufficient; the target leaf is
            // the deciding schema hint.
            if target_schema_is_delta
                && temporal_type == PhysicalTemporalType::Int96
                && matches!(target_type, DataType::Timestamp(_, None))
            {
                return None;
            }
            Some(PhysicalLeaf {
                path,
                temporal_type,
            })
        })
        .collect();
    datetime_rebase_mode_with_policy(key_values, policy, session_timezone, physical_leaves)
}

/// Return the Parquet-derived Arrow schema with INT96 leaves represented at Delta's microsecond
/// precision. Arrow's default nanosecond conversion cannot represent Delta's year-1 timestamps.
pub(crate) fn arrow_schema_with_int96_micros(metadata: &ParquetMetaData) -> DeltaResult<SchemaRef> {
    let schema_descr = metadata.file_metadata().schema_descr();
    let arrow_schema =
        parquet_to_arrow_schema(schema_descr, metadata.file_metadata().key_value_metadata())?;
    let mut paths = Vec::new();
    collect_schema_leaf_paths(&arrow_schema, &mut paths);
    let columns = schema_descr.columns();
    if paths.len() != columns.len() {
        return Err(rebase_error(format!(
            "Parquet physical schema has {} leaves but its Arrow schema has {}",
            columns.len(),
            paths.len()
        )));
    }
    let int96_paths = columns
        .iter()
        .zip(paths)
        .filter_map(|(column, path)| {
            (column.physical_type() == ParquetPhysicalType::INT96).then_some(path)
        })
        .collect::<HashSet<_>>();
    if int96_paths.is_empty() {
        return Ok(Arc::new(arrow_schema));
    }
    let fields = arrow_schema
        .fields()
        .iter()
        .map(|field| coerce_int96_field(field, &LeafPath::root(field.name()), &int96_paths))
        .collect::<Vec<_>>();
    Ok(Arc::new(Schema::new_with_metadata(
        fields,
        arrow_schema.metadata().clone(),
    )))
}

fn coerce_int96_field(
    field: &FieldRef,
    path: &LeafPath,
    int96_paths: &HashSet<LeafPath>,
) -> FieldRef {
    Arc::new(
        field
            .as_ref()
            .clone()
            .with_data_type(coerce_int96_data_type(field.data_type(), path, int96_paths)),
    )
}

fn coerce_int96_data_type(
    data_type: &DataType,
    path: &LeafPath,
    int96_paths: &HashSet<LeafPath>,
) -> DataType {
    match data_type {
        DataType::Timestamp(_, timezone) if int96_paths.contains(path) => {
            DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, timezone.clone())
        }
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .map(|field| coerce_int96_field(field, &path.child(field.name()), int96_paths))
                .collect(),
        ),
        DataType::List(field) => DataType::List(coerce_int96_field(field, path, int96_paths)),
        DataType::LargeList(field) => {
            DataType::LargeList(coerce_int96_field(field, path, int96_paths))
        }
        DataType::FixedSizeList(field, size) => {
            DataType::FixedSizeList(coerce_int96_field(field, path, int96_paths), *size)
        }
        DataType::Map(field, ordered) => {
            let entries = match field.data_type() {
                DataType::Struct(fields) => DataType::Struct(
                    fields
                        .iter()
                        .enumerate()
                        .map(|(index, entry)| {
                            coerce_int96_field(
                                entry,
                                &map_leaf_child_path(path, entry.name(), index),
                                int96_paths,
                            )
                        })
                        .collect(),
                ),
                data_type => coerce_int96_data_type(data_type, path, int96_paths),
            };
            DataType::Map(
                Arc::new(field.as_ref().clone().with_data_type(entries)),
                *ordered,
            )
        }
        DataType::Dictionary(key_type, value_type) => DataType::Dictionary(
            key_type.clone(),
            Box::new(coerce_int96_data_type(value_type, path, int96_paths)),
        ),
        _ => data_type.clone(),
    }
}

#[cfg(test)]
fn datetime_rebase_mode_from_parts(
    key_values: &[KeyValue],
    session_timezone: Option<&str>,
    physical_leaves: Vec<PhysicalLeaf>,
) -> DeltaResult<Option<DateTimeRebaseSpec>> {
    let Some(policy) = footer_rebase_policy(key_values) else {
        return Ok(None);
    };
    datetime_rebase_mode_with_policy(key_values, policy, session_timezone, physical_leaves)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FooterRebasePolicy {
    legacy_datetime: bool,
    legacy_int96: bool,
}

fn footer_rebase_policy(key_values: &[KeyValue]) -> Option<FooterRebasePolicy> {
    let entry = |key: &str| key_values.iter().find(|entry| entry.key == key);
    // Spark's metadata map contains only key/value pairs with a defined value. An empty string is
    // a present marker; a Parquet null value is not.
    let has_marker = |key: &str| entry(key).and_then(|entry| entry.value.as_ref()).is_some();
    spark_footer_rebase_policy(
        entry(SPARK_VERSION_KEY).and_then(|entry| entry.value.as_deref()),
        has_marker(SPARK_LEGACY_DATETIME_KEY),
        has_marker(SPARK_LEGACY_INT96_KEY),
    )
}

fn spark_footer_rebase_policy(
    version: Option<&str>,
    has_legacy_datetime_marker: bool,
    has_legacy_int96_marker: bool,
) -> Option<FooterRebasePolicy> {
    // Spark only trusts the legacy markers when it also recognizes the writer as Spark.
    let version = version?;
    let legacy_datetime = spark_version_predates(version, "3.0.0") || has_legacy_datetime_marker;
    let legacy_int96 = spark_version_predates(version, "3.1.0") || has_legacy_int96_marker;
    (legacy_datetime || legacy_int96).then_some(FooterRebasePolicy {
        legacy_datetime,
        legacy_int96,
    })
}

fn datetime_rebase_mode_with_policy(
    key_values: &[KeyValue],
    policy: FooterRebasePolicy,
    session_timezone: Option<&str>,
    physical_leaves: Vec<PhysicalLeaf>,
) -> DeltaResult<Option<DateTimeRebaseSpec>> {
    let entry = |key: &str| key_values.iter().find(|entry| entry.key == key);
    let mut legacy_date_leaves = HashSet::new();
    let mut legacy_adjusted_timestamp_leaves = HashSet::new();
    let mut legacy_int96_leaves = HashSet::new();
    for leaf in physical_leaves {
        match leaf.temporal_type {
            PhysicalTemporalType::Date if policy.legacy_datetime => {
                legacy_date_leaves.insert(leaf.path);
            }
            PhysicalTemporalType::AdjustedTimestamp if policy.legacy_datetime => {
                legacy_adjusted_timestamp_leaves.insert(leaf.path);
            }
            PhysicalTemporalType::Int96 if policy.legacy_int96 => {
                legacy_int96_leaves.insert(leaf.path);
            }
            _ => {}
        }
    }
    let timestamp_mode =
        if !legacy_adjusted_timestamp_leaves.is_empty() || !legacy_int96_leaves.is_empty() {
            let timezone = entry(SPARK_TIMEZONE_KEY)
                .and_then(|entry| entry.value.as_deref())
                .or(session_timezone)
                // Spark uses the JVM default for old files without a footer zone. delta-rs has no
                // JVM default, so its documented fallback is the DataFusion session zone, then UTC.
                .unwrap_or("UTC");
            Some(resolve_legacy_timestamp_mode(timezone))
        } else {
            None
        };

    if legacy_date_leaves.is_empty()
        && legacy_adjusted_timestamp_leaves.is_empty()
        && legacy_int96_leaves.is_empty()
    {
        return Ok(None);
    }
    Ok(Some(DateTimeRebaseSpec {
        legacy_date_leaves,
        legacy_adjusted_timestamp_leaves,
        legacy_int96_leaves,
        timestamp_mode,
    }))
}

fn physical_temporal_type(
    column: &parquet::schema::types::ColumnDescriptor,
) -> Option<PhysicalTemporalType> {
    let info = column.get_basic_info();
    match column.physical_type() {
        ParquetPhysicalType::INT32
            if matches!(info.logical_type_ref(), Some(LogicalType::Date))
                || (info.logical_type_ref().is_none()
                    && info.converted_type() == ConvertedType::DATE) =>
        {
            Some(PhysicalTemporalType::Date)
        }
        ParquetPhysicalType::INT64 => match info.logical_type_ref() {
            Some(LogicalType::Timestamp(timestamp))
                if timestamp.is_adjusted_to_u_t_c
                    && matches!(
                        timestamp.unit,
                        ParquetTimeUnit::MILLIS | ParquetTimeUnit::MICROS
                    ) =>
            {
                Some(PhysicalTemporalType::AdjustedTimestamp)
            }
            None if matches!(
                info.converted_type(),
                ConvertedType::TIMESTAMP_MILLIS | ConvertedType::TIMESTAMP_MICROS
            ) =>
            {
                Some(PhysicalTemporalType::AdjustedTimestamp)
            }
            // Spark's ParquetRowConverter.scala:402-415 also rebases an unadjusted INT64 when the
            // requested Spark type is TimestampType. Descriptor routing intentionally does not:
            // Delta contract F classifies isAdjustedToUTC=false as NTZ, independent of a later
            // Arrow/Delta cast, so it must never inherit the datetime policy.
            _ => None,
        },
        ParquetPhysicalType::INT96 => Some(PhysicalTemporalType::Int96),
        _ => None,
    }
}

fn spark_version_predates(version: &str, minimum: &str) -> bool {
    // Spark's DataSourceUtils.getRebaseSpec compares SPARK_VERSION_SHORT strings directly.
    version < minimum
}

fn is_utc(timezone: &str) -> bool {
    // These named zones have tables byte-for-byte identical to UTC in Spark 4.0.0's
    // julian-gregorian-rebase-micros.json. The zero-offset spellings are also UTC-identical.
    matches!(
        timezone.trim(),
        "Antarctica/Troll"
            | "Etc/GMT"
            | "Etc/GMT+0"
            | "Etc/GMT-0"
            | "Etc/GMT0"
            | "Etc/Greenwich"
            | "Etc/UCT"
            | "Etc/UTC"
            | "Etc/Universal"
            | "Etc/Zulu"
            | "GMT"
            | "GMT0"
            | "Greenwich"
            | "UCT"
            | "UTC"
            | "Universal"
            | "WET"
            | "Zulu"
            | "Z"
            | "+00:00"
            | "-00:00"
    )
}

fn resolve_legacy_timestamp_mode(timezone: &str) -> LegacyTimestampMode {
    let timezone = timezone.trim();
    if is_utc(timezone) {
        LegacyTimestampMode::Utc
    } else {
        // Spark/Java region IDs are case-sensitive. Keep the exact trimmed spelling for lookup.
        LegacyTimestampMode::Zone(timezone.to_owned())
    }
}

#[cfg(test)]
fn schema_leaf_paths(schema: &Schema) -> HashSet<LeafPath> {
    let mut paths = Vec::new();
    collect_schema_leaf_paths(schema, &mut paths);
    paths.into_iter().collect()
}

fn schema_leaf_data_types(schema: &Schema) -> HashMap<LeafPath, DataType> {
    let mut leaves = HashMap::new();
    for field in schema.fields() {
        collect_data_type_leaf_types(field.data_type(), LeafPath::root(field.name()), &mut leaves);
    }
    leaves
}

fn collect_data_type_leaf_types(
    data_type: &DataType,
    path: LeafPath,
    leaves: &mut HashMap<LeafPath, DataType>,
) {
    match data_type {
        DataType::Struct(fields) => {
            for field in fields {
                collect_data_type_leaf_types(field.data_type(), path.child(field.name()), leaves);
            }
        }
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            collect_data_type_leaf_types(field.data_type(), path, leaves);
        }
        DataType::Map(field, _) => match field.data_type() {
            DataType::Struct(fields) => {
                for (index, field) in fields.iter().enumerate() {
                    collect_data_type_leaf_types(
                        field.data_type(),
                        map_leaf_child_path(&path, field.name(), index),
                        leaves,
                    );
                }
            }
            data_type => collect_data_type_leaf_types(data_type, path, leaves),
        },
        DataType::Dictionary(_, value_type) => {
            collect_data_type_leaf_types(value_type, path, leaves);
        }
        _ => {
            leaves.insert(path, data_type.clone());
        }
    }
}

fn map_leaf_child_path(path: &LeafPath, name: &str, index: usize) -> LeafPath {
    let canonical = match (index, name) {
        (0, "key" | "keys") => "key",
        (1, "value" | "values") => "value",
        _ => name,
    };
    path.child(canonical)
}

fn collect_schema_leaf_paths(schema: &Schema, paths: &mut Vec<LeafPath>) {
    for field in schema.fields() {
        collect_data_type_leaf_paths(field.data_type(), LeafPath::root(field.name()), paths);
    }
}

fn collect_data_type_leaf_paths(data_type: &DataType, path: LeafPath, paths: &mut Vec<LeafPath>) {
    match data_type {
        DataType::Struct(fields) => {
            for field in fields {
                collect_data_type_leaf_paths(field.data_type(), path.child(field.name()), paths);
            }
        }
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            collect_data_type_leaf_paths(field.data_type(), path, paths);
        }
        DataType::Map(field, _) => {
            if let DataType::Struct(fields) = field.data_type() {
                for (index, field) in fields.iter().enumerate() {
                    collect_data_type_leaf_paths(
                        field.data_type(),
                        map_leaf_child_path(&path, field.name(), index),
                        paths,
                    );
                }
            } else {
                collect_data_type_leaf_paths(field.data_type(), path, paths);
            }
        }
        DataType::Dictionary(_, value_type) => {
            collect_data_type_leaf_paths(value_type, path, paths);
        }
        _ => paths.push(path),
    }
}

pub(crate) fn data_type_contains_rebaseable_datetime(data_type: &DataType) -> bool {
    match data_type {
        DataType::Date32 => true,
        DataType::Timestamp(_, _) => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| data_type_contains_rebaseable_datetime(field.data_type())),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => data_type_contains_rebaseable_datetime(field.data_type()),
        DataType::Dictionary(_, value_type) => {
            data_type_contains_rebaseable_datetime(value_type.as_ref())
        }
        _ => false,
    }
}

/// Spark's `rebaseJulianToGregorianDays` for its standard 1582-10-15 cutover.
///
/// This is an exact computation equivalent to Spark's generated switch/difference table: decode
/// the pre-cutover epoch day in the Julian calendar and encode the same civil fields in the
/// proleptic Gregorian calendar. The arithmetic intentionally normalizes Julian-only leap days in
/// the same way as the switch table (for example 1000-02-29 maps to Gregorian 1000-03-01).
pub(crate) fn rebase_julian_to_gregorian_days(days: i32) -> i32 {
    i32::try_from(rebase_julian_to_gregorian_days_wide(i64::from(days)))
        .expect("rebasing an i32 epoch day stays within the i32 range")
}

fn rebase_julian_to_gregorian_days_wide(days: i64) -> i64 {
    if days >= i64::from(GREGORIAN_CUTOVER_DAY) {
        return days;
    }

    if days >= i64::from(JULIAN_GREGORIAN_SWITCH_DAYS[0]) {
        let index =
            JULIAN_GREGORIAN_SWITCH_DAYS.partition_point(|switch| i64::from(*switch) <= days) - 1;
        return days + i64::from(JULIAN_GREGORIAN_DIFFS[index]);
    }

    // Spark's BCE fallback (RebaseDateTime.scala lines 107-126), expressed as integer calendar
    // arithmetic to avoid a runtime date/time dependency.
    let julian_day = days + JULIAN_DAY_OF_1970_01_01;
    let (year, month, day) = julian_day_to_julian_date(julian_day);
    let gregorian_day = gregorian_date_to_julian_day(year, month, day);
    gregorian_day - JULIAN_DAY_OF_1970_01_01
}

/// Spark's UTC `rebaseJulianToGregorianMicros`.
pub(crate) fn rebase_julian_to_gregorian_micros(micros: i64) -> i64 {
    rebase_timestamp_unit(micros, MICROS_PER_DAY)
}

/// The TIMESTAMP_MILLIS equivalent of Spark's UTC microsecond rebase.
pub(crate) fn rebase_julian_to_gregorian_millis(millis: i64) -> DeltaResult<i64> {
    rebase_timestamp_unit_checked(millis, MILLIS_PER_DAY)
}

fn rebase_timestamp_unit(value: i64, units_per_day: i64) -> i64 {
    rebase_timestamp_unit_checked(value, units_per_day)
        .expect("an i64 microsecond timestamp day always fits i32")
}

fn rebase_timestamp_unit_checked(value: i64, units_per_day: i64) -> DeltaResult<i64> {
    let day = value.div_euclid(units_per_day);
    if day >= i64::from(GREGORIAN_CUTOVER_DAY) {
        return Ok(value);
    }
    let time_of_day = value.rem_euclid(units_per_day);
    rebase_julian_to_gregorian_days_wide(day)
        .checked_mul(units_per_day)
        .and_then(|value| value.checked_add(time_of_day))
        .ok_or_else(|| {
            rebase_error(format!(
                "rebased Spark LEGACY timestamp {value} is outside the i64 range"
            ))
        })
}

enum ResolvedTimestampMode {
    Utc,
}

fn resolve_timestamp_mode(mode: &LegacyTimestampMode) -> DeltaResult<ResolvedTimestampMode> {
    match mode {
        LegacyTimestampMode::Utc => Ok(ResolvedTimestampMode::Utc),
        LegacyTimestampMode::Zone(zone) => Err(rebase_error(format!(
            "Spark LEGACY timestamp rebase before 1900-01-01 requires the non-UTC zone table for '{zone}'"
        ))),
    }
}

fn rebase_timestamp_resolved(
    value: i64,
    mode: &ResolvedTimestampMode,
    units_per_second: i64,
) -> DeltaResult<i64> {
    match mode {
        ResolvedTimestampMode::Utc if units_per_second == 1_000_000 => {
            Ok(rebase_julian_to_gregorian_micros(value))
        }
        ResolvedTimestampMode::Utc => rebase_julian_to_gregorian_millis(value),
    }
}

fn julian_day_to_julian_date(julian_day: i64) -> (i64, i64, i64) {
    // Fliegel-Van Flandern conversion, using Euclidean division for dates before its origin.
    let c = julian_day + 32_082;
    let d = (4 * c + 3).div_euclid(1_461);
    let e = c - (1_461 * d).div_euclid(4);
    let m = (5 * e + 2).div_euclid(153);
    let day = e - (153 * m + 2).div_euclid(5) + 1;
    let month = m + 3 - 12 * m.div_euclid(10);
    let year = d - 4_800 + m.div_euclid(10);
    (year, month, day)
}

fn gregorian_date_to_julian_day(year: i64, month: i64, day: i64) -> i64 {
    // This arithmetic also gives Spark's normalization for a Julian-only leap day.
    let a = (14 - month).div_euclid(12);
    let year = year + 4_800 - a;
    let month = month + 12 * a - 3;
    day + (153 * month + 2).div_euclid(5) + 365 * year + year.div_euclid(4) - year.div_euclid(100)
        + year.div_euclid(400)
        - 32_045
}

/// Rebase all supported temporal arrays in a batch, including nested structs, lists, and maps.
pub(crate) fn rebase_record_batch(
    batch: RecordBatch,
    spec: &DateTimeRebaseSpec,
) -> DeltaResult<RecordBatch> {
    let columns = batch
        .schema()
        .fields()
        .iter()
        .zip(batch.columns())
        .map(|(field, array)| rebase_array(array, spec, &LeafPath::root(field.name())))
        .collect::<DeltaResult<Vec<_>>>()?;
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

fn rebase_array(
    array: &ArrayRef,
    spec: &DateTimeRebaseSpec,
    path: &LeafPath,
) -> DeltaResult<ArrayRef> {
    if !spec.path_has_legacy_descendant(path) {
        return Ok(Arc::clone(array));
    }
    let date = spec.legacy_date_leaves.contains(path);
    let adjusted_timestamp = spec.legacy_adjusted_timestamp_leaves.contains(path);
    let int96 = spec.legacy_int96_leaves.contains(path);
    let rebased: ArrayRef = match array.data_type() {
        DataType::Date32 if date => {
            let array = array
                .as_any()
                .downcast_ref::<Date32Array>()
                .ok_or_else(|| rebase_error("Date32 array downcast failed"))?;
            if !array
                .iter()
                .flatten()
                .any(|value| value < GREGORIAN_CUTOVER_DAY)
            {
                return Ok(Arc::new(array.clone()));
            }
            Arc::new(Date32Array::from_iter(
                array
                    .iter()
                    .map(|value| value.map(rebase_julian_to_gregorian_days)),
            ))
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, timezone)
            if adjusted_timestamp || int96 =>
        {
            let array = array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| rebase_error("TimestampMicrosecond array downcast failed"))?;
            rebase_micros_array(array, timezone.clone(), spec)?
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, timezone)
            if adjusted_timestamp || int96 =>
        {
            let array = array
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .ok_or_else(|| rebase_error("TimestampMillisecond array downcast failed"))?;
            rebase_millis_array(array, timezone.clone(), spec)?
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, None) if date => {
            let array = array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| rebase_error("TimestampMicrosecond array downcast failed"))?;
            if !array
                .iter()
                .flatten()
                .any(|value| value.div_euclid(MICROS_PER_DAY) < i64::from(GREGORIAN_CUTOVER_DAY))
            {
                return Ok(Arc::new(array.clone()));
            }
            let values = array.iter().map(|value| {
                value.map(|value| {
                    let day = value.div_euclid(MICROS_PER_DAY);
                    let time = value.rem_euclid(MICROS_PER_DAY);
                    rebase_julian_to_gregorian_days_wide(day) * MICROS_PER_DAY + time
                })
            });
            Arc::new(TimestampMicrosecondArray::from_iter(values))
        }
        DataType::Struct(fields) => {
            let array = array
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| rebase_error("Struct downcast failed"))?;
            let columns = array
                .columns()
                .iter()
                .zip(fields)
                .map(|(array, field)| rebase_array(array, spec, &path.child(field.name())))
                .collect::<DeltaResult<Vec<_>>>()?;
            Arc::new(StructArray::try_new(
                fields.clone(),
                columns,
                array.nulls().cloned(),
            )?)
        }
        DataType::List(field) => {
            let array = array
                .as_any()
                .downcast_ref::<ListArray>()
                .ok_or_else(|| rebase_error("List downcast failed"))?;
            Arc::new(ListArray::try_new(
                field.clone(),
                array.offsets().clone(),
                rebase_array(array.values(), spec, path)?,
                array.nulls().cloned(),
            )?)
        }
        DataType::LargeList(field) => {
            let array = array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .ok_or_else(|| rebase_error("LargeList downcast failed"))?;
            Arc::new(LargeListArray::try_new(
                field.clone(),
                array.offsets().clone(),
                rebase_array(array.values(), spec, path)?,
                array.nulls().cloned(),
            )?)
        }
        DataType::FixedSizeList(field, size) => {
            let array = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| rebase_error("FixedSizeList downcast failed"))?;
            Arc::new(FixedSizeListArray::try_new(
                field.clone(),
                *size,
                rebase_array(array.values(), spec, path)?,
                array.nulls().cloned(),
            )?)
        }
        DataType::Map(field, ordered) => {
            let array = array
                .as_any()
                .downcast_ref::<MapArray>()
                .ok_or_else(|| rebase_error("Map downcast failed"))?;
            let entries = array.entries();
            let columns = entries
                .columns()
                .iter()
                .zip(entries.fields())
                .enumerate()
                .map(|(index, (array, field))| {
                    rebase_array(array, spec, &map_leaf_child_path(path, field.name(), index))
                })
                .collect::<DeltaResult<Vec<_>>>()?;
            let entries =
                StructArray::try_new(entries.fields().clone(), columns, entries.nulls().cloned())?;
            Arc::new(MapArray::try_new(
                field.clone(),
                array.offsets().clone(),
                entries,
                array.nulls().cloned(),
                *ordered,
            )?)
        }
        DataType::Dictionary(_, value_type)
            if data_type_contains_rebaseable_datetime(value_type) =>
        {
            let dictionary = array.as_any_dictionary();
            dictionary.with_values(rebase_array(dictionary.values(), spec, path)?)
        }
        // Native TIMESTAMP_NTZ is never classified as a legacy leaf. A timezone-less Arrow
        // timestamp reaches a rebase branch only when its physical source was DATE or INT96.
        _ => Arc::clone(array),
    };
    Ok(rebased)
}

fn rebase_micros_array(
    array: &TimestampMicrosecondArray,
    timezone: Option<Arc<str>>,
    spec: &DateTimeRebaseSpec,
) -> DeltaResult<ArrayRef> {
    let Some(mode) = &spec.timestamp_mode else {
        return Ok(Arc::new(array.clone()));
    };
    let needs_rebase = array
        .iter()
        .flatten()
        .any(|value| timestamp_needs_rebase(value, mode, MICROS_PER_DAY));
    if !needs_rebase {
        return Ok(Arc::new(array.clone()));
    }
    let mode = resolve_timestamp_mode(mode)?;
    let values = array
        .iter()
        .map(|value| {
            value
                .map(|value| rebase_timestamp_resolved(value, &mode, 1_000_000))
                .transpose()
        })
        .collect::<DeltaResult<Vec<_>>>()?;
    Ok(Arc::new(
        TimestampMicrosecondArray::from(values).with_timezone_opt(timezone),
    ))
}

fn rebase_millis_array(
    array: &TimestampMillisecondArray,
    timezone: Option<Arc<str>>,
    spec: &DateTimeRebaseSpec,
) -> DeltaResult<ArrayRef> {
    let Some(mode) = &spec.timestamp_mode else {
        return Ok(Arc::new(array.clone()));
    };
    let needs_rebase = array
        .iter()
        .flatten()
        .any(|value| timestamp_needs_rebase(value, mode, MILLIS_PER_DAY));
    if !needs_rebase {
        return Ok(Arc::new(array.clone()));
    }
    let mode = resolve_timestamp_mode(mode)?;
    let values = array
        .iter()
        .map(|value| {
            value
                .map(|value| rebase_timestamp_resolved(value, &mode, 1_000))
                .transpose()
        })
        .collect::<DeltaResult<Vec<_>>>()?;
    Ok(Arc::new(
        TimestampMillisecondArray::from(values).with_timezone_opt(timezone),
    ))
}

fn timestamp_needs_rebase(value: i64, mode: &LegacyTimestampMode, units_per_day: i64) -> bool {
    match mode {
        LegacyTimestampMode::Utc => {
            value.div_euclid(units_per_day) < i64::from(GREGORIAN_CUTOVER_DAY)
        }
        LegacyTimestampMode::Zone(_) if units_per_day == MICROS_PER_DAY => {
            value < LAST_SWITCH_JULIAN_MICROS
        }
        LegacyTimestampMode::Zone(_) => value < LAST_SWITCH_JULIAN_MILLIS,
    }
}

fn rebase_error(message: impl Into<String>) -> DeltaTableError {
    DeltaTableError::Generic(message.into())
}

#[cfg(test)]
mod tests {
    use arrow_array::{
        Array, Date32Array, DictionaryArray, Int8Array, TimestampMicrosecondArray,
        TimestampMillisecondArray,
        builder::{Date32Builder, ListBuilder, MapBuilder, StringBuilder},
        types::Int8Type,
    };
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use parquet::{
        data_type::{Int96, Int96Type},
        file::{
            metadata::KeyValue,
            properties::WriterProperties,
            reader::{FileReader, SerializedFileReader},
            writer::SerializedFileWriter,
        },
        schema::parser::parse_message_type,
    };

    use super::*;

    fn path(parts: &[&str]) -> LeafPath {
        LeafPath(parts.iter().map(|part| (*part).to_owned()).collect())
    }

    fn leaf(parts: &[&str], temporal_type: PhysicalTemporalType) -> PhysicalLeaf {
        PhysicalLeaf {
            path: path(parts),
            temporal_type,
        }
    }

    fn utc_spec() -> DateTimeRebaseSpec {
        DateTimeRebaseSpec {
            legacy_date_leaves: HashSet::from([path(&["d"])]),
            legacy_adjusted_timestamp_leaves: HashSet::from([path(&["ts"]), path(&["ts_millis"])]),
            legacy_int96_leaves: HashSet::new(),
            timestamp_mode: Some(LegacyTimestampMode::Utc),
        }
    }

    fn date_spec() -> DateTimeRebaseSpec {
        DateTimeRebaseSpec {
            legacy_date_leaves: HashSet::from([path(&["d"])]),
            legacy_adjusted_timestamp_leaves: HashSet::new(),
            legacy_int96_leaves: HashSet::new(),
            timestamp_mode: None,
        }
    }

    #[test]
    fn spark_rebase_date_vectors() {
        // Spark RebaseDateTimeSuite-style fixed vectors. The left side is the hybrid-Julian
        // Parquet day; the right side is the proleptic-Gregorian epoch day.
        let cases = [
            (-719_164, -719_162),     // 0001-01-01
            (-354_221, -354_226),     // Julian 1000-02-29 normalizes to Gregorian 1000-03-01
            (-171_655, -171_664),     // 1500-01-01
            (-141_428, -141_438),     // 1582-10-04
            (-141_427, -141_427),     // 1582-10-15 (cutover)
            (0, 0),                   // 1970-01-01
            (20_790, 20_790),         // 2026-12-03
            (-1_121_305, -1_121_294), // -1100-01-01 (Spark suite BCE vector)
            (-1_100_787, -1_100_777), // -1044-03-05 (Spark suite BCE vector)
            (-735_537, -735_535),     // -0044-03-05 (Spark suite BCE vector)
        ];
        for (julian, gregorian) in cases {
            assert_eq!(rebase_julian_to_gregorian_days(julian), gregorian);
        }
    }

    #[test]
    fn spark_rebase_timestamp_micros_and_millis_vectors() -> DeltaResult<()> {
        let micros = [
            (-62_135_769_600_000_000, -62_135_596_800_000_000),
            (-30_604_649_103_876_544, -30_605_081_103_876_544),
            (-30_604_690_676_876_544, -30_605_122_676_876_544), // 1000-02-29 01:02:03.123456
            (-12_219_292_800_000_001, -12_220_156_800_000_001),
            (-12_219_292_800_000_000, -12_219_292_800_000_000),
            (0, 0),
        ];
        for (julian, gregorian) in micros {
            assert_eq!(rebase_julian_to_gregorian_micros(julian), gregorian);
        }

        for (julian, gregorian) in micros {
            assert_eq!(
                rebase_julian_to_gregorian_millis(julian.div_euclid(1_000))?,
                gregorian.div_euclid(1_000)
            );
        }
        assert_ne!(rebase_julian_to_gregorian_millis(i64::MIN)?, i64::MIN);
        Ok(())
    }

    #[test]
    fn spark_switch_tables_match_at_every_utc_boundary() {
        for index in 0..JULIAN_GREGORIAN_SWITCH_DAYS.len() {
            let switch = JULIAN_GREGORIAN_SWITCH_DAYS[index];
            let diff = JULIAN_GREGORIAN_DIFFS[index];
            assert_eq!(rebase_julian_to_gregorian_days(switch), switch + diff);
            let switch_micros = i64::from(switch) * MICROS_PER_DAY;
            assert_eq!(
                rebase_julian_to_gregorian_micros(switch_micros),
                switch_micros + i64::from(diff) * MICROS_PER_DAY
            );
            if index > 0 {
                let previous_diff = JULIAN_GREGORIAN_DIFFS[index - 1];
                assert_eq!(
                    rebase_julian_to_gregorian_days(switch - 1),
                    switch - 1 + previous_diff
                );
            }
        }
    }

    #[test]
    fn footer_decision_matches_spark_rules() -> DeltaResult<()> {
        let key = |key: &str, value: &str| KeyValue::new(key.into(), Some(value.into()));
        let date_leaf = || vec![leaf(&["d"], PhysicalTemporalType::Date)];

        assert_eq!(
            datetime_rebase_mode_from_parts(&[key(SPARK_VERSION_KEY, "2.4.8")], None, date_leaf(),)?,
            Some(date_spec())
        );
        assert_eq!(
            datetime_rebase_mode_from_parts(
                &[
                    key(SPARK_VERSION_KEY, "4.2.0"),
                    key(SPARK_LEGACY_DATETIME_KEY, ""),
                ],
                None,
                date_leaf(),
            )?,
            Some(date_spec())
        );
        assert_eq!(
            datetime_rebase_mode_from_parts(&[key(SPARK_VERSION_KEY, "3.0.0")], None, date_leaf(),)?,
            None
        );

        let int96_spec = datetime_rebase_mode_from_parts(
            &[key(SPARK_VERSION_KEY, "3.0.3")],
            None,
            vec![leaf(&["ts"], PhysicalTemporalType::Int96)],
        )?
        .expect("Spark before 3.1 wrote legacy INT96");
        assert_eq!(
            int96_spec.legacy_int96_leaves,
            HashSet::from([path(&["ts"])])
        );
        assert_eq!(
            datetime_rebase_mode_from_parts(
                &[key(SPARK_LEGACY_DATETIME_KEY, "")],
                None,
                date_leaf(),
            )?,
            None,
            "a legacy marker without a Spark writer version is ignored"
        );
        Ok(())
    }

    #[test]
    fn physical_type_policy_null_marker_and_date_to_ntz_widening() -> DeltaResult<()> {
        let key = |key: &str, value: &str| KeyValue::new(key.into(), Some(value.into()));
        let metadata = [
            key(SPARK_VERSION_KEY, "4.2.0"),
            key(SPARK_LEGACY_DATETIME_KEY, ""),
        ];
        let spec = datetime_rebase_mode_from_parts(
            &metadata,
            None,
            vec![
                leaf(&["d"], PhysicalTemporalType::Date),
                leaf(&["int64_ts"], PhysicalTemporalType::AdjustedTimestamp),
                leaf(&["int96_ts"], PhysicalTemporalType::Int96),
            ],
        )?
        .expect("datetime LEGACY leaves must be classified");
        assert_eq!(spec.legacy_date_leaves, HashSet::from([path(&["d"])]));
        assert_eq!(
            spec.legacy_adjusted_timestamp_leaves,
            HashSet::from([path(&["int64_ts"])])
        );
        assert!(spec.legacy_int96_leaves.is_empty());

        let null_marker = [
            key(SPARK_VERSION_KEY, "4.2.0"),
            KeyValue::new(SPARK_LEGACY_DATETIME_KEY.into(), None),
        ];
        assert!(
            datetime_rebase_mode_from_parts(
                &null_marker,
                None,
                vec![leaf(&["d"], PhysicalTemporalType::Date)],
            )?
            .is_none()
        );

        let widened_schema = Schema::new(vec![Field::new(
            "d",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        )]);
        let widened = datetime_rebase_mode_from_parts(
            &metadata,
            None,
            vec![leaf(&["d"], PhysicalTemporalType::Date)],
        )?
        .expect("physical DATE widened to NTZ must be classified");
        let batch = RecordBatch::try_new(
            Arc::new(widened_schema),
            vec![Arc::new(TimestampMicrosecondArray::from(vec![Some(
                -719_164 * MICROS_PER_DAY,
            )]))],
        )?;
        let rebased = rebase_record_batch(batch, &widened)?;
        assert_eq!(
            rebased
                .column(0)
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            -719_162 * MICROS_PER_DAY
        );
        Ok(())
    }

    #[test]
    fn int96_targeted_to_delta_ntz_is_not_rebased() -> DeltaResult<()> {
        let parquet_schema = Arc::new(parse_message_type("message test { REQUIRED INT96 ts; }")?);
        let properties = Arc::new(
            WriterProperties::builder()
                .set_key_value_metadata(Some(vec![
                    KeyValue::new(SPARK_VERSION_KEY.into(), Some("4.2.0".into())),
                    KeyValue::new(SPARK_LEGACY_INT96_KEY.into(), Some("".into())),
                    KeyValue::new(SPARK_TIMEZONE_KEY.into(), Some("UTC".into())),
                ]))
                .build(),
        );
        let mut bytes = Vec::new();
        let mut writer = SerializedFileWriter::new(&mut bytes, parquet_schema, properties)?;
        let mut row_group = writer.next_row_group()?;
        let mut column = row_group.next_column()?.expect("INT96 column");
        column
            .typed::<Int96Type>()
            .write_batch(&[Int96::new()], None, None)?;
        column.close()?;
        row_group.close()?;
        writer.close()?;
        let reader = SerializedFileReader::new(bytes::Bytes::from(bytes))?;
        let metadata = reader.metadata();

        let ntz = Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        )]);
        assert_eq!(datetime_rebase_mode_impl(metadata, &ntz, None, true)?, None);

        let adjusted = Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("added_date", DataType::Date32, true),
        ]);
        assert!(datetime_rebase_mode_impl(metadata, &adjusted, None, true)?.is_some());
        Ok(())
    }

    #[test]
    fn map_leaf_aliases_are_normalized_only_in_map_context() {
        let map = |key: &str, value: &str| {
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(
                        vec![
                            Field::new(key, DataType::Utf8, false),
                            Field::new(value, DataType::Date32, true),
                        ]
                        .into(),
                    ),
                    false,
                )),
                false,
            )
        };
        let singular = schema_leaf_paths(&Schema::new(vec![Field::new(
            "m",
            map("key", "value"),
            true,
        )]));
        let plural = schema_leaf_paths(&Schema::new(vec![Field::new(
            "m",
            map("keys", "values"),
            true,
        )]));
        assert_eq!(singular, plural);

        let ordinary_struct = schema_leaf_paths(&Schema::new(vec![Field::new(
            "s",
            DataType::Struct(vec![Field::new("values", DataType::Date32, true)].into()),
            true,
        )]));
        assert!(ordinary_struct.contains(&path(&["s", "values"])));
        assert!(!ordinary_struct.contains(&path(&["s", "value"])));
    }

    #[test]
    fn legacy_int96_is_applied_per_physical_column() -> DeltaResult<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "int96_ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
            Field::new(
                "logical_ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
        ]));
        let raw = -12_219_292_800_000_001;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![Some(raw)]).with_timezone("UTC")),
                Arc::new(TimestampMicrosecondArray::from(vec![Some(raw)]).with_timezone("UTC")),
            ],
        )?;
        let spec = DateTimeRebaseSpec {
            legacy_date_leaves: HashSet::new(),
            legacy_adjusted_timestamp_leaves: HashSet::new(),
            legacy_int96_leaves: HashSet::from([path(&["int96_ts"])]),
            timestamp_mode: Some(LegacyTimestampMode::Utc),
        };
        let rebased = rebase_record_batch(batch, &spec)?;
        assert_eq!(
            rebased
                .column(0)
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            -12_220_156_800_000_001
        );
        assert_eq!(
            rebased
                .column(1)
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            raw
        );
        Ok(())
    }

    #[test]
    fn ntz_is_unchanged_and_adjusted_timestamps_require_utc() -> DeltaResult<()> {
        let key = |key: &str, value: &str| KeyValue::new(key.into(), Some(value.into()));
        let metadata = [
            key(SPARK_VERSION_KEY, "4.2.0"),
            key(SPARK_LEGACY_DATETIME_KEY, ""),
            key(SPARK_TIMEZONE_KEY, "America/Los_Angeles"),
        ];
        assert_eq!(
            datetime_rebase_mode_from_parts(&metadata, None, Vec::new())?,
            None
        );

        assert_eq!(
            datetime_rebase_mode_from_parts(
                &metadata,
                None,
                vec![leaf(&["ts"], PhysicalTemporalType::AdjustedTimestamp)],
            )?,
            Some(DateTimeRebaseSpec {
                legacy_date_leaves: HashSet::new(),
                legacy_adjusted_timestamp_leaves: HashSet::from([path(&["ts"])]),
                legacy_int96_leaves: HashSet::new(),
                timestamp_mode: Some(LegacyTimestampMode::Zone("America/Los_Angeles".to_string())),
            })
        );

        let metadata_without_zone = [
            key(SPARK_VERSION_KEY, "4.2.0"),
            key(SPARK_LEGACY_DATETIME_KEY, ""),
        ];
        assert_eq!(
            datetime_rebase_mode_from_parts(
                &metadata_without_zone,
                Some("America/Los_Angeles"),
                vec![leaf(&["ts"], PhysicalTemporalType::AdjustedTimestamp)],
            )?,
            Some(DateTimeRebaseSpec {
                legacy_date_leaves: HashSet::new(),
                legacy_adjusted_timestamp_leaves: HashSet::from([path(&["ts"])]),
                legacy_int96_leaves: HashSet::new(),
                timestamp_mode: Some(LegacyTimestampMode::Zone("America/Los_Angeles".to_string())),
            }),
            "a missing footer zone falls back to the session zone"
        );
        Ok(())
    }

    #[test]
    fn arrays_rebase_nulls_and_leave_ntz_unchanged() -> DeltaResult<()> {
        let date: ArrayRef = Arc::new(Date32Array::from(vec![Some(-719_164), None, Some(0)]));
        let micros: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(-62_135_769_600_000_000), None, Some(0)])
                .with_timezone("UTC"),
        );
        let millis: ArrayRef = Arc::new(
            TimestampMillisecondArray::from(vec![Some(-62_135_769_600_000), None, Some(0)])
                .with_timezone("UTC"),
        );
        let ntz: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![Some(
            -62_135_769_600_000_000,
        )]));

        assert_eq!(
            rebase_array(&date, &utc_spec(), &path(&["d"]))?
                .as_any()
                .downcast_ref::<Date32Array>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(-719_162), None, Some(0)]
        );
        assert_eq!(
            rebase_array(&micros, &utc_spec(), &path(&["ts"]))?
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .unwrap()
                .value(0),
            -62_135_596_800_000_000
        );
        assert_eq!(
            rebase_array(&millis, &utc_spec(), &path(&["ts_millis"]))?
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .unwrap()
                .value(0),
            -62_135_596_800_000
        );
        assert!(Arc::ptr_eq(
            &ntz,
            &rebase_array(&ntz, &utc_spec(), &path(&["ntz"]))?
        ));

        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(
            Int8Array::from(vec![Some(0), None, Some(1)]),
            Arc::new(Date32Array::from(vec![-719_164, 0])),
        )?);
        let rebased = rebase_array(&dictionary, &date_spec(), &path(&["d"]))?;
        let rebased = rebased
            .as_any()
            .downcast_ref::<DictionaryArray<Int8Type>>()
            .unwrap();
        assert_eq!(
            rebased.keys(),
            &Int8Array::from(vec![Some(0), None, Some(1)])
        );
        assert_eq!(
            rebased
                .values()
                .as_primitive::<arrow_array::types::Date32Type>()
                .values(),
            &[-719_162, 0]
        );
        Ok(())
    }

    #[test]
    fn nested_struct_list_and_map_values_are_rebased() -> DeltaResult<()> {
        let struct_array: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("d", DataType::Date32, true)),
            Arc::new(Date32Array::from(vec![Some(-719_164), None])) as ArrayRef,
        )]));
        let mut nested_spec = date_spec();
        nested_spec.legacy_date_leaves = HashSet::from([path(&["nested", "d"])]);
        let rebased = rebase_array(&struct_array, &nested_spec, &path(&["nested"]))?;
        let dates = rebased
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap()
            .column(0)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap();
        assert_eq!(dates.value(0), -719_162);
        assert!(dates.is_null(1));

        let mut list_builder = ListBuilder::new(Date32Builder::new());
        list_builder.values().append_value(-719_164);
        list_builder.values().append_null();
        list_builder.append(true);
        list_builder.append(false);
        let list: ArrayRef = Arc::new(list_builder.finish());
        let mut list_spec = date_spec();
        list_spec.legacy_date_leaves = HashSet::from([path(&["list"])]);
        let rebased = rebase_array(&list, &list_spec, &path(&["list"]))?;
        let values = rebased
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap()
            .values()
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap();
        assert_eq!(values.value(0), -719_162);
        assert!(values.is_null(1));

        let mut map_builder = MapBuilder::new(None, StringBuilder::new(), Date32Builder::new());
        map_builder.keys().append_value("d");
        map_builder.values().append_value(-719_164);
        map_builder.append(true)?;
        let map: ArrayRef = Arc::new(map_builder.finish());
        let mut map_spec = date_spec();
        map_spec.legacy_date_leaves = schema_leaf_paths(&Schema::new(vec![Field::new(
            "map",
            map.data_type().clone(),
            true,
        )]));
        let rebased = rebase_array(&map, &map_spec, &path(&["map"]))?;
        let values = rebased
            .as_any()
            .downcast_ref::<MapArray>()
            .unwrap()
            .entries()
            .column(1)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap();
        assert_eq!(values.value(0), -719_162);
        Ok(())
    }

    #[test]
    fn timestamp_and_int96_rebase_exactly_only_when_needed() -> DeltaResult<()> {
        let metadata = [
            KeyValue::new(SPARK_VERSION_KEY.into(), Some("4.2.0".into())),
            KeyValue::new(SPARK_LEGACY_INT96_KEY.into(), Some("".into())),
        ];
        let spec = datetime_rebase_mode_from_parts(
            &metadata,
            None,
            vec![leaf(&["ts"], PhysicalTemporalType::Int96)],
        )?
        .expect("legacy INT96 must be classified");

        let post_cutover: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(-12_219_292_800_000_000), Some(0)])
                .with_timezone("UTC"),
        );
        let unchanged = rebase_array(&post_cutover, &spec, &path(&["ts"]))?;
        assert_eq!(unchanged.to_data(), post_cutover.to_data());

        let pre_cutover: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(-12_219_292_800_000_001)])
                .with_timezone("UTC"),
        );
        assert_eq!(
            rebase_array(&pre_cutover, &spec, &path(&["ts"]))?
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            -12_220_156_800_000_001
        );

        let etc_utc = DateTimeRebaseSpec {
            timestamp_mode: Some(if is_utc("Etc/UTC") {
                LegacyTimestampMode::Utc
            } else {
                LegacyTimestampMode::Zone("Etc/UTC".into())
            }),
            ..spec
        };
        assert_eq!(
            rebase_array(&pre_cutover, &etc_utc, &path(&["ts"]))?
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            -12_220_156_800_000_001
        );
        Ok(())
    }

    #[test]
    fn non_utc_modes_rebase_or_error_only_when_needed() -> DeltaResult<()> {
        let spec = DateTimeRebaseSpec {
            legacy_date_leaves: HashSet::new(),
            legacy_adjusted_timestamp_leaves: HashSet::from([path(&["ts"])]),
            legacy_int96_leaves: HashSet::new(),
            timestamp_mode: Some(LegacyTimestampMode::Zone("America/Los_Angeles".into())),
        };
        let post_1900: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(LAST_SWITCH_JULIAN_MICROS), Some(0)])
                .with_timezone("UTC"),
        );
        assert_eq!(
            rebase_array(&post_1900, &spec, &path(&["ts"]))?.to_data(),
            post_1900.to_data(),
            "a non-UTC file must not error when no value needs rebasing"
        );
        let pre_1900: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(LAST_SWITCH_JULIAN_MICROS - 1)])
                .with_timezone("UTC"),
        );
        let error = rebase_array(&pre_1900, &spec, &path(&["ts"]))
            .expect_err("the zone table arrives in the next stacked patch");
        assert!(
            error
                .to_string()
                .contains("requires the non-UTC zone table")
        );
        Ok(())
    }
}
