//! Spark legacy-calendar rebasing shared by Delta Parquet data-file readers.
//!
//! Spark writes DATE and adjusted-to-UTC TIMESTAMP_MILLIS/TIMESTAMP_MICROS values using a
//! Julian/Gregorian hybrid calendar in LEGACY mode. The Parquet physical values must be rebased
//! to the proleptic Gregorian calendar before Delta transforms or user filters see them.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};

use arrow_array::{
    Array, ArrayRef, Date32Array, FixedSizeListArray, LargeListArray, ListArray, MapArray,
    RecordBatch, StructArray, TimestampMicrosecondArray, TimestampMillisecondArray, cast::AsArray,
};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use parquet::{
    arrow::parquet_to_arrow_schema,
    basic::{ConvertedType, LogicalType, TimeUnit as ParquetTimeUnit, Type as ParquetPhysicalType},
    file::metadata::{KeyValue, ParquetMetaData, ParquetMetaDataBuilder},
};
use serde::Deserialize;

use crate::{DeltaResult, DeltaTableError};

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

    fn legacy_root_columns(&self) -> HashSet<String> {
        // Descriptor paths and adapter expressions both use physical names. A contradictory file
        // that reuses a column-mapping field ID under an unexpected physical name cannot be
        // matched by ID here; the wrapped Delta adapter rejects or null-fills that schema rather
        // than letting this pruning set silently reinterpret the leaf.
        self.legacy_date_leaves
            .iter()
            .chain(&self.legacy_adjusted_timestamp_leaves)
            .chain(&self.legacy_int96_leaves)
            .filter_map(|leaf| leaf.0.first().cloned())
            .collect()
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
    FixedOffset(i32),
    Zone(String),
}

/// Determine whether a Parquet file needs legacy rebasing according to Spark's footer rules.
pub(crate) fn datetime_rebase_mode(
    metadata: &ParquetMetaData,
    read_schema: &Schema,
    session_timezone: Option<&str>,
) -> DeltaResult<Option<DateTimeRebaseSpec>> {
    datetime_rebase_mode_impl(metadata, read_schema, session_timezone, true)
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

/// Physical DATE and adjusted INT64 TIMESTAMP leaves whose footer bounds use Spark's legacy
/// calendar. No Arrow schema conversion or timezone resolution is needed to omit these bounds.
pub(crate) fn legacy_datetime_stats_paths(metadata: &ParquetMetaData) -> HashSet<Vec<String>> {
    if !metadata
        .file_metadata()
        .key_value_metadata()
        .and_then(|entries| footer_rebase_policy(entries))
        .is_some_and(|policy| policy.legacy_datetime)
    {
        return HashSet::new();
    }
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .filter(|column| {
            matches!(
                physical_temporal_type(column),
                Some(PhysicalTemporalType::Date | PhysicalTemporalType::AdjustedTimestamp)
            )
        })
        .map(|column| column.path().parts().to_vec())
        .collect()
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
    let timestamp_mode = if !legacy_adjusted_timestamp_leaves.is_empty()
        || !legacy_int96_leaves.is_empty()
    {
        let footer_timezone = entry(SPARK_TIMEZONE_KEY).and_then(|entry| entry.value.as_deref());
        // Spark uses the JVM default for old files without a footer zone. delta-rs has no JVM
        // default, so its documented fallback is the DataFusion session zone, then UTC. A
        // session offset is already a resolved zone and must not inherit Java TimeZone's raw
        // footer-string fallback to GMT.
        Some(match footer_timezone {
            Some(timezone) => resolve_footer_legacy_timestamp_mode(timezone),
            None => resolve_session_legacy_timestamp_mode(session_timezone.unwrap_or("UTC")),
        })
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

fn resolve_footer_legacy_timestamp_mode(timezone: &str) -> LegacyTimestampMode {
    resolve_legacy_timestamp_mode(timezone, false)
}

fn resolve_session_legacy_timestamp_mode(timezone: &str) -> LegacyTimestampMode {
    resolve_legacy_timestamp_mode(timezone, true)
}

fn resolve_legacy_timestamp_mode(timezone: &str, session_timezone: bool) -> LegacyTimestampMode {
    let timezone = timezone.trim();
    if is_utc(timezone) {
        LegacyTimestampMode::Utc
    } else if let Some(mode) = java_short_time_zone(timezone) {
        mode
    } else if session_timezone && let Some(offset) = parse_session_offset(timezone) {
        LegacyTimestampMode::FixedOffset(offset)
    } else if parse_spark_zone_offset(timezone).is_some() {
        // Spark validates a bare offset through ZoneId, but ParquetWriteSupport stores the
        // original session string and the legacy writer fallback passes that raw string to
        // TimeZone.getTimeZone(String). Java treats non-GMT-prefixed custom IDs as GMT.
        LegacyTimestampMode::Utc
    } else if parse_utc_or_ut_offset(timezone).is_some() {
        // ZoneId accepts UTC/UT-prefixed offsets, but TimeZone.getTimeZone(String) only parses
        // custom IDs beginning with GMT (OpenJDK 17 TimeZone.java:577-583, 796-803). Spark passes
        // the raw footer string to TimeZone, so UTC+5 and UT+5 fall back to GMT as well.
        LegacyTimestampMode::Utc
    } else if let Some(offset) = parse_fixed_offset(timezone) {
        LegacyTimestampMode::FixedOffset(offset)
    } else {
        // Spark/Java region IDs are case-sensitive. Keep the exact trimmed spelling for lookup.
        LegacyTimestampMode::Zone(timezone.to_owned())
    }
}

fn java_short_time_zone(timezone: &str) -> Option<LegacyTimestampMode> {
    // OpenJDK 17 ZoneInfoFile.java:219-245 installs these legacy aliases for TimeZone. With the
    // default `sun.timezone.ids.oldmapping=false`, lines 269-280 keep EST/MST/HST as fixed offsets.
    let zone = match timezone {
        "ACT" => "Australia/Darwin",
        "AET" => "Australia/Sydney",
        "AGT" => "America/Argentina/Buenos_Aires",
        "ART" => "Africa/Cairo",
        "AST" => "America/Anchorage",
        "BET" => "America/Sao_Paulo",
        "BST" => "Asia/Dhaka",
        "CAT" => "Africa/Harare",
        "CNT" => "America/St_Johns",
        "CST" => "America/Chicago",
        "CTT" => "Asia/Shanghai",
        "EAT" => "Africa/Addis_Ababa",
        "ECT" => "Europe/Paris",
        "IET" => "America/Indiana/Indianapolis",
        "IST" => "Asia/Kolkata",
        "JST" => "Asia/Tokyo",
        "MIT" => "Pacific/Apia",
        "NET" => "Asia/Yerevan",
        "NST" => "Pacific/Auckland",
        "PLT" => "Asia/Karachi",
        "PNT" => "America/Phoenix",
        "PRT" => "America/Puerto_Rico",
        "PST" => "America/Los_Angeles",
        "SST" => "Pacific/Guadalcanal",
        "VST" => "Asia/Ho_Chi_Minh",
        "EST" => return Some(LegacyTimestampMode::FixedOffset(-5 * 3_600)),
        "MST" => return Some(LegacyTimestampMode::FixedOffset(-7 * 3_600)),
        "HST" => return Some(LegacyTimestampMode::FixedOffset(-10 * 3_600)),
        _ => return None,
    };
    Some(LegacyTimestampMode::Zone(zone.to_string()))
}

fn parse_fixed_offset(timezone: &str) -> Option<i32> {
    let body = timezone.strip_prefix("GMT")?;
    // Java also accepts the irregular `GMT+:30`. Deliberately leave that compatibility corner
    // unsupported: Spark cannot produce it from a valid session ZoneId, and accepting it would
    // complicate the otherwise strict custom-offset parser for no real Parquet writer case.
    parse_offset_body(body)
}

fn parse_utc_or_ut_offset(timezone: &str) -> Option<i32> {
    timezone
        .strip_prefix("UTC")
        .or_else(|| timezone.strip_prefix("UT"))
        .and_then(parse_offset_body)
}

fn parse_offset_body(body: &str) -> Option<i32> {
    let (sign, body) = match body.as_bytes().first() {
        Some(b'+') => (1_i32, &body[1..]),
        Some(b'-') => (-1_i32, &body[1..]),
        _ => return None,
    };
    let (hours, minutes) = match body.split_once(':') {
        Some((hours, minutes)) if minutes.len() == 2 => (hours, minutes),
        None if body.len() <= 2 => (body, "0"),
        None if body.len() <= 4 => body.split_at(body.len() - 2),
        _ => return None,
    };
    if hours.is_empty()
        || hours.len() > 2
        || !hours.bytes().all(|byte| byte.is_ascii_digit())
        || !minutes.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let hours = hours.parse::<i32>().ok()?;
    let minutes = minutes.parse::<i32>().ok()?;
    (hours <= 23 && minutes <= 59).then_some(sign * (hours * 3_600 + minutes * 60))
}

fn parse_session_offset(timezone: &str) -> Option<i32> {
    parse_spark_zone_offset(timezone).or_else(|| parse_utc_or_ut_offset(timezone))
}

fn parse_spark_zone_offset(timezone: &str) -> Option<i32> {
    let (sign, body) = match timezone.as_bytes().first() {
        Some(b'+') => (1_i32, &timezone[1..]),
        Some(b'-') => (-1_i32, &timezone[1..]),
        _ => return None,
    };
    let parts = body.split(':').collect::<Vec<_>>();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let valid_digits = |part: &str, allow_one: bool| {
        ((!part.is_empty() && part.len() <= 2) && (allow_one || part.len() == 2))
            && part.bytes().all(|byte| byte.is_ascii_digit())
    };
    if !valid_digits(parts[0], parts.len() > 1) {
        return None;
    }
    if parts.iter().skip(1).any(|part| !valid_digits(part, true)) {
        return None;
    }
    let hours = parts[0].parse::<u8>().ok();
    let minutes = parts
        .get(1)
        .and_then(|part| part.parse::<u8>().ok())
        .unwrap_or(0);
    let seconds = parts
        .get(2)
        .and_then(|part| part.parse::<u8>().ok())
        .unwrap_or(0);
    let hours = hours?;
    (hours <= 17 && minutes <= 59 && seconds <= 59 || hours == 18 && minutes == 0 && seconds == 0)
        .then_some(sign * (i32::from(hours) * 3_600 + i32::from(minutes) * 60 + i32::from(seconds)))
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
        // Keep timezone-less timestamps: a physical Parquet DATE can be widened to Delta
        // TIMESTAMP_NTZ, so the logical Arrow type alone cannot prove that this scan is native NTZ.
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

#[derive(Deserialize)]
struct SparkMicrosRebaseRecord {
    tz: String,
    switches: Vec<i64>,
    diffs: Vec<i64>,
}

// Unmodified data from Apache Spark v4.0.0's `julian-gregorian-rebase-micros.json`, licensed
// under Apache-2.0 (https://github.com/apache/spark/blob/v4.0.0/LICENSE). Whitespace is minified;
// all 602 records are byte-for-byte value-equivalent to Spark's resource. The 204 KiB JSON is
// embedded in the library binary. `rebase_micros_array` checks the pre-1900 threshold before this
// parser is reachable, and the `OnceLock` ensures parsing happens at most once.
const SPARK_MICROS_REBASE_JSON: &str = include_str!("julian-gregorian-rebase-micros.json");
static SPARK_MICROS_REBASE_TABLES: OnceLock<
    std::result::Result<HashMap<String, SparkMicrosRebaseRecord>, String>,
> = OnceLock::new();

fn spark_micros_rebase_tables() -> DeltaResult<&'static HashMap<String, SparkMicrosRebaseRecord>> {
    SPARK_MICROS_REBASE_TABLES
        .get_or_init(|| {
            let records: Vec<SparkMicrosRebaseRecord> =
                serde_json::from_str(SPARK_MICROS_REBASE_JSON).map_err(|err| err.to_string())?;
            Ok(records
                .into_iter()
                .map(|record| (record.tz.clone(), record))
                .collect())
        })
        .as_ref()
        .map_err(|message| rebase_error(format!("invalid embedded Spark rebase table: {message}")))
}

enum ResolvedTimestampMode<'a> {
    Utc,
    FixedOffset(i32),
    Zone {
        record: &'a SparkMicrosRebaseRecord,
        utc: &'a SparkMicrosRebaseRecord,
    },
}

fn resolve_timestamp_mode(mode: &LegacyTimestampMode) -> DeltaResult<ResolvedTimestampMode<'_>> {
    let LegacyTimestampMode::Zone(zone) = mode else {
        return Ok(match mode {
            LegacyTimestampMode::Utc => ResolvedTimestampMode::Utc,
            LegacyTimestampMode::FixedOffset(offset) => ResolvedTimestampMode::FixedOffset(*offset),
            LegacyTimestampMode::Zone(_) => unreachable!(),
        });
    };
    let tables = spark_micros_rebase_tables()?;
    let record = tables.get(zone).ok_or_else(|| {
        // Do not emulate TimeZone's generic unknown-ID-to-GMT fallback. The file was written
        // against its JVM's tzdb, and an ID absent from Spark's bundled table is undecidable:
        // silently choosing GMT could return a wrong instant.
        rebase_error(format!(
            "Spark LEGACY timestamp time zone '{zone}' is absent from Spark's rebase table"
        ))
    })?;
    validate_zone_record(zone, record)?;
    let utc = tables
        .get("UTC")
        .ok_or_else(|| rebase_error("embedded Spark rebase table has no UTC entry"))?;
    validate_zone_record("UTC", utc)?;
    Ok(ResolvedTimestampMode::Zone { record, utc })
}

fn validate_zone_record(zone: &str, record: &SparkMicrosRebaseRecord) -> DeltaResult<()> {
    if record.switches.len() != record.diffs.len()
        || record.switches.is_empty()
        || !record.switches.windows(2).all(|pair| pair[0] < pair[1])
        || record.diffs.last() != Some(&0)
    {
        return Err(rebase_error(format!(
            "Spark LEGACY timestamp table for '{zone}' is contradictory"
        )));
    }
    Ok(())
}

fn rebase_timestamp_resolved(
    value: i64,
    mode: &ResolvedTimestampMode<'_>,
    units_per_second: i64,
) -> DeltaResult<i64> {
    let units_per_day = 86_400_i64
        .checked_mul(units_per_second)
        .ok_or_else(|| rebase_error("Spark timestamp unit overflow"))?;
    match mode {
        ResolvedTimestampMode::Utc if units_per_second == 1_000_000 => {
            Ok(rebase_julian_to_gregorian_micros(value))
        }
        ResolvedTimestampMode::Utc => rebase_julian_to_gregorian_millis(value),
        ResolvedTimestampMode::FixedOffset(offset) => {
            let offset = i64::from(*offset)
                .checked_mul(units_per_second)
                .ok_or_else(|| rebase_error("Spark fixed-offset overflow"))?;
            value
                .checked_add(offset)
                .ok_or_else(|| rebase_error("Spark fixed-offset local-time overflow"))
                .and_then(|local| rebase_timestamp_unit_checked(local, units_per_day))?
                .checked_sub(offset)
                .ok_or_else(|| rebase_error("Spark fixed-offset instant overflow"))
        }
        ResolvedTimestampMode::Zone { record, utc } => {
            rebase_zone_timestamp(value, record, utc, units_per_second)
        }
    }
}

fn rebase_zone_timestamp(
    value: i64,
    record: &SparkMicrosRebaseRecord,
    utc: &SparkMicrosRebaseRecord,
    units_per_second: i64,
) -> DeltaResult<i64> {
    let first_switch = record.switches[0]
        .checked_mul(units_per_second)
        .ok_or_else(|| rebase_error("Spark rebase switch overflow"))?;
    let diff_seconds = if value < first_switch {
        // Spark falls back to Calendar/ZoneId arithmetic before the first table switch. The first
        // switch and diff encode the stable source and target offsets used in that BCE interval,
        // so perform the same local-civil conversion directly. Applying a constant correction to
        // UTC would be wrong around zone-local Julian day boundaries.
        let source_offset_seconds = utc.switches[0] - record.switches[0];
        let target_offset_seconds = source_offset_seconds - (record.diffs[0] - utc.diffs[0]);
        let units_per_day = 86_400_i64
            .checked_mul(units_per_second)
            .ok_or_else(|| rebase_error("Spark timestamp unit overflow"))?;
        let local = value
            .checked_add(source_offset_seconds * units_per_second)
            .ok_or_else(|| rebase_error("Spark LEGACY timestamp local-time overflow"))?;
        let day = local.div_euclid(units_per_day);
        let time = local.rem_euclid(units_per_day);
        let rebased_local = rebase_julian_to_gregorian_days_wide(day)
            .checked_mul(units_per_day)
            .and_then(|value| value.checked_add(time))
            .ok_or_else(|| rebase_error("Spark LEGACY timestamp rebase overflow"))?;
        return rebased_local
            .checked_sub(target_offset_seconds * units_per_second)
            .ok_or_else(|| rebase_error("Spark LEGACY timestamp instant overflow"));
    } else {
        let index = record.switches.partition_point(|switch| {
            switch
                .checked_mul(units_per_second)
                .is_some_and(|switch| switch <= value)
        }) - 1;
        record.diffs[index]
    };
    value
        .checked_add(diff_seconds * units_per_second)
        .ok_or_else(|| rebase_error("Spark LEGACY timestamp rebase overflow"))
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
        LegacyTimestampMode::Zone(_) | LegacyTimestampMode::FixedOffset(_)
            if units_per_day == MICROS_PER_DAY =>
        {
            value < LAST_SWITCH_JULIAN_MICROS
        }
        LegacyTimestampMode::Zone(_) | LegacyTimestampMode::FixedOffset(_) => {
            value < LAST_SWITCH_JULIAN_MILLIS
        }
    }
}

fn rebase_error(message: impl Into<String>) -> DeltaTableError {
    DeltaTableError::Generic(message.into())
}

#[cfg(feature = "datafusion")]
mod datafusion_layer {
    use std::{
        cell::RefCell,
        fmt::{self, Debug},
        hash::{Hash, Hasher},
        ops::Range,
        sync::{
            LazyLock, Mutex, Weak,
            atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering},
        },
    };

    use bytes::Bytes;
    use dashmap::DashMap;
    use datafusion::{
        common::{
            DataFusionError, Result, ScalarValue,
            tree_node::{Transformed, TreeNode, TreeNodeRecursion},
        },
        datasource::physical_plan::ParquetFileReaderFactory,
        execution::{SendableRecordBatchStream, TaskContext},
        logical_expr::ColumnarValue,
        physical_expr::{PhysicalExpr, expressions::Column},
        physical_plan::{
            DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, Statistics,
            execution_plan::{CardinalityEffect, LimitBehavior},
            filter_pushdown::{FilterDescription, FilterPushdownPhase},
            statistics::{ChildStats, StatisticsArgs},
        },
    };
    use datafusion_datasource::PartitionedFile;
    use datafusion_physical_expr_adapter::{PhysicalExprAdapter, PhysicalExprAdapterFactory};
    use futures::{FutureExt as _, future::BoxFuture};
    use parquet::{
        arrow::{arrow_reader::ArrowReaderOptions, async_reader::AsyncFileReader},
        errors::ParquetError,
        file::{
            metadata::{ColumnChunkMetaDataBuilder, page_index::PageIndexProvider},
            page_index::{column_index::ColumnIndexMetaData, offset_index::OffsetIndexMetaData},
        },
    };

    use super::*;

    /// Who converts the decoded values of the files of a source.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum RebaseClaim {
        /// The file's expression adapter wraps the columns that DataFusion decodes.
        Adapter,
        /// The consumer converts the decoded batches itself. The Parquet source cannot, because a
        /// scan with virtual columns (deletion vectors) drops the schema metadata that carries the
        /// internal file key.
        Decoded,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(crate) enum CoverageState {
        /// Nobody has taken responsibility for converting this file yet.
        Pending,
        /// The file's expression adapter wraps its LEGACY columns.
        Adapter,
        /// The scan stream converts the decoded batches of this file.
        Dv,
    }

    impl CoverageState {
        const fn code(self) -> u8 {
            match self {
                Self::Pending => 0,
                Self::Adapter => 1,
                Self::Dv => 2,
            }
        }

        fn from_code(code: u8) -> Self {
            match code {
                1 => Self::Adapter,
                2 => Self::Dv,
                _ => Self::Pending,
            }
        }
    }

    /// Proof that one open of a Parquet file will be converted. The reader creates it when it loads
    /// the footer, registers it with the [`CoverageTracker`] of the execution that opened the file,
    /// and whoever converts the file claims it. A LEGACY file whose token is still `Pending` when
    /// its data is read, or when its stream ends, was about to be returned raw: that is an
    /// execution error instead.
    ///
    /// Every open has a token of its own, identified by `open_id`. Nothing is shared between two
    /// opens of the same file, whether they belong to two executions of one plan or run at once.
    ///
    /// `spec` is `None` for a file with nothing to convert: a footer with legacy markers but no
    /// LEGACY leaf, or, for a source whose consumer converts, an unmarked file.
    #[derive(Debug)]
    pub(crate) struct RebaseCoverage {
        spec: Option<Arc<DateTimeRebaseSpec>>,
        file_key: String,
        /// Which open of a file this is, counted over the whole process.
        open_id: usize,
        /// The run of the tracker that this open belongs to.
        generation: u64,
        /// The reader factory (one per Parquet source) and the execution partition that opened it.
        source_id: usize,
        partition_index: usize,
        claim: RebaseClaim,
        state: AtomicU8,
    }

    /// The open tokens, by open id, so that an expression adapter can find the token of the open
    /// it is created for from the key in its schema. It holds no token alive: a token leaves the
    /// index when its last owner drops it.
    static OPEN_INDEX: LazyLock<DashMap<usize, Weak<RebaseCoverage>>> = LazyLock::new(DashMap::new);

    impl Drop for RebaseCoverage {
        fn drop(&mut self) {
            OPEN_INDEX.remove(&self.open_id);
        }
    }

    impl RebaseCoverage {
        fn new(
            spec: Option<Arc<DateTimeRebaseSpec>>,
            file_key: String,
            tracker: &CoverageTracker,
            source_id: usize,
            partition_index: usize,
            claim: RebaseClaim,
        ) -> Arc<Self> {
            let open_id = NEXT_OPEN_ID.fetch_add(1, Ordering::AcqRel);
            let token = Arc::new(Self {
                spec,
                file_key,
                open_id,
                generation: tracker.generation,
                source_id,
                partition_index,
                claim,
                state: AtomicU8::new(CoverageState::Pending.code()),
            });
            OPEN_INDEX.insert(open_id, Arc::downgrade(&token));
            token
        }

        pub(crate) fn spec(&self) -> Option<&Arc<DateTimeRebaseSpec>> {
            self.spec.as_ref()
        }

        pub(crate) fn state(&self) -> CoverageState {
            CoverageState::from_code(self.state.load(Ordering::Acquire))
        }

        fn claim_state(&self, state: CoverageState) {
            let _ = self.state.compare_exchange(
                CoverageState::Pending.code(),
                state.code(),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }

        /// The file's expression adapter takes responsibility for the conversion.
        fn claim_for_adapter(&self) {
            self.claim_state(CoverageState::Adapter);
        }

        /// The scan stream takes responsibility for the conversion, and is about to do it.
        pub(crate) fn claim_for_decoded_batches(&self) {
            self.claim_state(CoverageState::Dv);
        }

        /// Fail unless a LEGACY file has been claimed.
        pub(crate) fn ensure_claimed(&self) -> Result<()> {
            if self.spec.is_some() && self.state() == CoverageState::Pending {
                return Err(DataFusionError::Execution(format!(
                    "Spark LEGACY file '{}' (open {}, source {}, partition {}, run {}) would be \
                     returned without calendar rebasing: no {} took responsibility for converting it",
                    self.file_key,
                    self.open_id,
                    self.source_id,
                    self.partition_index,
                    self.generation,
                    match self.claim {
                        RebaseClaim::Adapter => "expression adapter",
                        RebaseClaim::Decoded => "scan stream",
                    }
                )));
            }
            Ok(())
        }
    }

    /// What one run of one stream knows about the files it opened. Every execution of every
    /// partition of a scan has a tracker of its own, so no stream can see, claim, or be failed by
    /// the opens of another run, however the runs overlap.
    ///
    /// A tracker is created before the child plan is executed (`generation` is taken then), made
    /// current for the synchronous calls into the child (see [`CoverageTracker::scoped`]), and
    /// binds the readers that the child creates during those calls: the reader factory reads it
    /// when DataFusion creates the reader of a file.
    #[derive(Debug)]
    pub(crate) struct CoverageTracker {
        generation: u64,
        /// Opens whose adapter is to claim them. Claimed tokens are dropped from here lazily.
        adapter_opens: Mutex<Vec<Arc<RebaseCoverage>>>,
        /// Opens whose consumer converts, by file key, for the consumer to look up.
        decoded_opens: Mutex<HashMap<String, Vec<Arc<RebaseCoverage>>>>,
    }

    thread_local! {
        static CURRENT_TRACKER: RefCell<Option<Arc<CoverageTracker>>> = const { RefCell::new(None) };
    }

    static NEXT_GENERATION: AtomicU64 = AtomicU64::new(0);

    impl CoverageTracker {
        pub(crate) fn new() -> Arc<Self> {
            Arc::new(Self {
                generation: NEXT_GENERATION.fetch_add(1, Ordering::AcqRel),
                adapter_opens: Mutex::new(Vec::new()),
                decoded_opens: Mutex::new(HashMap::new()),
            })
        }

        /// The tracker that is current while this thread runs a call made through
        /// [`Self::scoped`].
        fn current() -> Option<Arc<Self>> {
            CURRENT_TRACKER.with(|current| current.borrow().clone())
        }

        /// Run `f`, a synchronous call into the child plan, with this tracker current. The
        /// previous one is restored afterwards, also on a panic.
        fn scoped<T>(self: &Arc<Self>, f: impl FnOnce() -> T) -> T {
            struct Restore(Option<Arc<CoverageTracker>>);
            impl Drop for Restore {
                fn drop(&mut self) {
                    let previous = self.0.take();
                    CURRENT_TRACKER.with(|current| *current.borrow_mut() = previous);
                }
            }
            let previous = CURRENT_TRACKER.with(|current| current.replace(Some(Arc::clone(self))));
            let _restore = Restore(previous);
            f()
        }

        fn register(&self, token: &Arc<RebaseCoverage>) {
            match token.claim {
                RebaseClaim::Adapter => {
                    let mut opens = self
                        .adapter_opens
                        .lock()
                        .expect("coverage tracker poisoned");
                    if opens.len() >= 64 {
                        opens.retain(|open| open.state() == CoverageState::Pending);
                    }
                    opens.push(Arc::clone(token));
                }
                RebaseClaim::Decoded => self
                    .decoded_opens
                    .lock()
                    .expect("coverage tracker poisoned")
                    .entry(token.file_key.clone())
                    .or_default()
                    .push(Arc::clone(token)),
            }
        }

        /// The token of the open that produced the rows of `file_key` in this run, for a consumer
        /// that converts them. A file with no open in this run, or with two, is an error.
        pub(crate) fn decoded_open(&self, file_key: &str) -> Result<Arc<RebaseCoverage>> {
            let opens = self
                .decoded_opens
                .lock()
                .expect("coverage tracker poisoned");
            match opens.get(file_key).map(Vec::as_slice) {
                Some([token]) => Ok(Arc::clone(token)),
                Some([]) | None => Err(DataFusionError::Execution(format!(
                    "rows of file '{file_key}' reached a scan stream that converts Spark LEGACY \
                     values, but this run has no record of opening the file (run {})",
                    self.generation
                ))),
                Some(more) => Err(DataFusionError::Execution(format!(
                    "file '{file_key}' was opened {} times in one run ({}): its rows cannot be \
                     matched to one conversion",
                    more.len(),
                    self.generation
                ))),
            }
        }

        /// The completion check of a stream that has run to its natural end: every open of this
        /// run whose adapter was to convert the file must have been claimed. Every file the stream
        /// opened has then run through its adapter stage, so a token that is still `Pending` is a
        /// file that was opened and not converted, possibly pruned with its raw statistics so that
        /// no row and no byte was ever returned.
        fn ensure_adapter_claims(&self) -> Result<()> {
            let opens = self
                .adapter_opens
                .lock()
                .expect("coverage tracker poisoned");
            opens.iter().try_for_each(|token| token.ensure_claimed())
        }
    }

    /// The tokens a test has seen created, to show that readers are really bound to trackers.
    #[cfg(test)]
    pub(crate) static TRACKED_OPENS: AtomicUsize = AtomicUsize::new(0);

    /// Test probe: bytes that a rebase-aware reader handed out for a LEGACY file whose conversion
    /// nobody had claimed yet. The reader refuses such reads, so this stays zero. It is counted
    /// where the bytes leave the reader, so bytes that an inner layer (for example a footer-tail
    /// cache) answered from memory are counted as well.
    #[cfg(test)]
    pub(crate) static PENDING_BYTES_SERVED: AtomicUsize = AtomicUsize::new(0);

    /// Test probe: data reads that a rebase-aware reader refused because the file was unclaimed.
    #[cfg(test)]
    pub(crate) static PENDING_READS_REFUSED: AtomicUsize = AtomicUsize::new(0);

    /// A stream whose files' tokens are tracked, and that checks them at its natural end.
    ///
    /// What counts as a violation: the stream is exhausted (it returned its last batch and then
    /// ended on its own), and a token of its own run, created for an adapter to claim, is still
    /// `Pending`. An exhausted stream has finished every open it started, so the adapter of each
    /// has had its turn.
    ///
    /// What does not: a stream that is dropped before its end (cancellation, LIMIT or TopK above
    /// it, an abandoned concurrent run), whatever its opens were doing; a stream that ended
    /// because the limit that was pushed into its source was reached, which can leave opens that
    /// were planned and not finished; opens that were dropped before the footer was loaded, which
    /// have no token; and any other run, because its tokens are in its own tracker.
    struct CoverageStream {
        inner: SendableRecordBatchStream,
        tracker: Arc<CoverageTracker>,
        fetch: Option<usize>,
        rows: usize,
        finished: bool,
    }

    impl futures::Stream for CoverageStream {
        type Item = Result<RecordBatch>;

        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            use std::task::Poll;
            if self.finished {
                return Poll::Ready(None);
            }
            let this = &mut *self;
            let tracker = Arc::clone(&this.tracker);
            match tracker.scoped(|| this.inner.as_mut().poll_next(cx)) {
                Poll::Ready(Some(Ok(batch))) => {
                    this.rows += batch.num_rows();
                    Poll::Ready(Some(Ok(batch)))
                }
                Poll::Ready(None) => {
                    this.finished = true;
                    let limit_reached = this.fetch.is_some_and(|fetch| this.rows >= fetch);
                    if limit_reached {
                        return Poll::Ready(None);
                    }
                    match this.tracker.ensure_adapter_claims() {
                        Ok(()) => Poll::Ready(None),
                        Err(err) => Poll::Ready(Some(Err(err))),
                    }
                }
                other => other,
            }
        }
    }

    impl datafusion::execution::RecordBatchStream for CoverageStream {
        fn schema(&self) -> SchemaRef {
            self.inner.schema()
        }
    }

    /// A transparent plan node above one Parquet scan. It makes a [`CoverageTracker`] for each
    /// execution of each partition of the scan, binds the readers that the scan creates to it, and
    /// runs the completion check when the partition's stream ends (see [`CoverageStream`]).
    ///
    /// It must sit directly on the scan: only the calls that it makes into the scan are scoped, so
    /// a repartition between them would run the scan, and create its readers, in other tasks. It
    /// therefore declines to benefit from a repartitioned input, and the optimizer puts the
    /// repartition above it.
    ///
    /// Everything else passes through: the schema, partitioning and ordering of the scan,
    /// statistics, filter pushdown, and a limit, which it moves to the scan.
    #[derive(Debug)]
    pub(crate) struct RebaseCoverageExec {
        input: Arc<dyn ExecutionPlan>,
    }

    impl RebaseCoverageExec {
        pub(crate) fn new(input: Arc<dyn ExecutionPlan>) -> Self {
            Self { input }
        }

        pub(crate) fn input(&self) -> &Arc<dyn ExecutionPlan> {
            &self.input
        }
    }

    impl DisplayAs for RebaseCoverageExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "RebaseCoverageExec")
        }
    }

    impl ExecutionPlan for RebaseCoverageExec {
        fn name(&self) -> &'static str {
            "RebaseCoverageExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            self.input.properties()
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }

        fn with_new_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            if children.len() != 1 {
                return Err(DataFusionError::Internal(format!(
                    "RebaseCoverageExec expected one child, got {}",
                    children.len()
                )));
            }
            Ok(Arc::new(Self::new(children.remove(0))))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            // A scan whose consumer converts shares the tracker of that consumer's run; any other
            // gets one of its own. Either way it is created, with its generation, before the child
            // is executed.
            let tracker = context
                .session_config()
                .get_extension::<CoverageTracker>()
                .unwrap_or_else(CoverageTracker::new);
            let inner = tracker.scoped(|| self.input.execute(partition, Arc::clone(&context)))?;
            Ok(Box::pin(CoverageStream {
                inner,
                tracker,
                fetch: self.input.fetch(),
                rows: 0,
                finished: false,
            }))
        }

        fn cardinality_effect(&self) -> CardinalityEffect {
            CardinalityEffect::Equal
        }

        fn maintains_input_order(&self) -> Vec<bool> {
            vec![true]
        }

        fn benefits_from_input_partitioning(&self) -> Vec<bool> {
            vec![false]
        }

        fn supports_limit_pushdown(&self) -> bool {
            true
        }

        fn limit_behavior(&self) -> LimitBehavior {
            LimitBehavior::MoveToInput
        }

        fn fetch(&self) -> Option<usize> {
            self.input.fetch()
        }

        fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
            self.input
                .with_fetch(limit)
                .map(|input| Arc::new(Self::new(input)) as Arc<dyn ExecutionPlan>)
        }

        fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
            vec![ChildStats::At(partition)]
        }

        fn statistics_from_inputs(
            &self,
            input_stats: &[Arc<Statistics>],
            _args: &StatisticsArgs,
        ) -> Result<Arc<Statistics>> {
            Ok(input_stats
                .first()
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::new(Statistics::new_unknown(self.schema().as_ref()))))
        }

        fn gather_filters_for_pushdown(
            &self,
            _phase: FilterPushdownPhase,
            parent_filters: Vec<Arc<dyn PhysicalExpr>>,
            _config: &datafusion::common::config::ConfigOptions,
        ) -> Result<FilterDescription> {
            FilterDescription::from_children(parent_filters, &self.children())
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }
    }

    static NEXT_SOURCE_ID: AtomicUsize = AtomicUsize::new(0);
    static NEXT_OPEN_ID: AtomicUsize = AtomicUsize::new(0);

    pub(crate) const REBASE_FILE_KEY_METADATA: &str = "delta-rs.internal.sparkLegacyRebaseFileKey";

    /// Per-file expression adapter that converts Spark LEGACY values where DataFusion decodes
    /// them.
    ///
    /// The wrapped Delta adapter runs first and still handles field IDs, missing columns and
    /// nested nullability, so column names below are the physical file names. For a file whose
    /// footer marks LEGACY leaves, every remaining `Column` that reads such a root column is
    /// wrapped in a [`LegacyRebaseExpr`]. Nothing else is touched, in particular no `Literal`:
    /// DataFusion substitutes constants it derives from the Delta-log statistics, which are
    /// logical already, in `prepare_open_file` before this adapter exists, so every value that
    /// is decoded from the file is converted exactly once and no substituted constant is.
    #[derive(Debug)]
    pub(crate) struct RebaseAwarePhysicalExprAdapterFactory {
        inner: Arc<dyn PhysicalExprAdapterFactory>,
    }

    impl RebaseAwarePhysicalExprAdapterFactory {
        pub(crate) fn new(inner: Arc<dyn PhysicalExprAdapterFactory>) -> Self {
            Self { inner }
        }
    }

    impl PhysicalExprAdapterFactory for RebaseAwarePhysicalExprAdapterFactory {
        fn create(
            &self,
            logical_file_schema: SchemaRef,
            physical_file_schema: SchemaRef,
        ) -> Result<Arc<dyn PhysicalExprAdapter>> {
            let inner = self.inner.create(
                Arc::clone(&logical_file_schema),
                Arc::clone(&physical_file_schema),
            )?;
            let metadata = physical_file_schema.metadata();
            // The reader publishes the descriptor-derived leaf spec before returning metadata.
            // DataFusion copies this internal file key into the physical Arrow schema, including
            // after INT96 coercion, so this path never infers INT96 from an Arrow timestamp type.
            let mode = match metadata.get(REBASE_FILE_KEY_METADATA) {
                Some(open_key) => {
                    // The key names one open of one file: `<file key>#<open id>`.
                    let coverage = open_key
                        .rsplit_once('#')
                        .and_then(|(file_key, open_id)| {
                            let token = OPEN_INDEX
                                .get(&open_id.parse::<usize>().ok()?)?
                                .value()
                                .upgrade()?;
                            (token.file_key == file_key).then_some(token)
                        })
                        .ok_or_else(|| {
                            DataFusionError::Execution(format!(
                                "Spark LEGACY rebase file key '{open_key}' has no classified file"
                            ))
                        })?;
                    coverage.claim_for_adapter();
                    match coverage.spec() {
                        Some(spec) => AdapterMode::Rebase(Arc::clone(spec)),
                        None => AdapterMode::Unmarked,
                    }
                }
                None => {
                    // Without the key a LEGACY file could not be converted. A schema that still
                    // carries the Spark LEGACY footer markers has lost it: fail loudly rather than
                    // return raw values.
                    if spark_footer_rebase_policy(
                        metadata.get(SPARK_VERSION_KEY).map(String::as_str),
                        metadata.contains_key(SPARK_LEGACY_DATETIME_KEY),
                        metadata.contains_key(SPARK_LEGACY_INT96_KEY),
                    )
                    .is_some()
                    {
                        return Err(DataFusionError::Execution(
                            "a schema with Spark LEGACY footer metadata lost the internal rebase \
                             file key, so its values would not be converted"
                                .into(),
                        ));
                    }
                    AdapterMode::Unmarked
                }
            };
            Ok(Arc::new(RebaseAwarePhysicalExprAdapter { inner, mode }))
        }
    }

    /// Fault injection for tests: breaks the hand-over between the reader and the adapter.
    #[cfg(test)]
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum AdapterFault {
        /// The adapter's schema lost the internal file key.
        DropKey,
        /// The adapter's schema names a file that no footer produced.
        UnknownKey,
        /// The scan has no rebase-aware adapter at all.
        Bypass,
    }

    #[cfg(test)]
    #[derive(Debug)]
    struct FaultyAdapterFactory {
        inner: Arc<dyn PhysicalExprAdapterFactory>,
        fault: AdapterFault,
        /// With `Some(n)` only the first `n` adapters of LEGACY files are broken.
        remaining: Option<AtomicUsize>,
    }

    #[cfg(test)]
    impl PhysicalExprAdapterFactory for FaultyAdapterFactory {
        fn create(
            &self,
            logical_file_schema: SchemaRef,
            physical_file_schema: SchemaRef,
        ) -> Result<Arc<dyn PhysicalExprAdapter>> {
            if let Some(remaining) = &self.remaining {
                let is_legacy = physical_file_schema
                    .metadata()
                    .contains_key(REBASE_FILE_KEY_METADATA);
                let still_broken = is_legacy
                    && remaining
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                            left.checked_sub(1)
                        })
                        .is_ok();
                if !still_broken {
                    return self.inner.create(logical_file_schema, physical_file_schema);
                }
            }
            let mut metadata = physical_file_schema.metadata().clone();
            match self.fault {
                AdapterFault::DropKey => {
                    metadata.remove(REBASE_FILE_KEY_METADATA);
                }
                AdapterFault::UnknownKey => {
                    metadata.insert(
                        REBASE_FILE_KEY_METADATA.to_string(),
                        "no-such-file".to_string(),
                    );
                }
                AdapterFault::Bypass => {
                    return datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory
                        .create(logical_file_schema, physical_file_schema);
                }
            }
            let physical = Arc::new(Schema::new_with_metadata(
                physical_file_schema.fields().clone(),
                metadata,
            ));
            self.inner.create(logical_file_schema, physical)
        }
    }

    /// Fault injection for tests: puts `fault` in front of the expression adapter of every Parquet
    /// scan in `plan`.
    #[cfg(test)]
    pub(crate) fn inject_adapter_fault(
        plan: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
        fault: AdapterFault,
    ) -> Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
        inject_adapter_fault_with(plan, fault, false)
    }

    /// Like [`inject_adapter_fault`], but the fault hits only the first LEGACY file that each
    /// scan opens, in the first run that opens one. The same plan then runs healthy.
    #[cfg(test)]
    pub(crate) fn inject_adapter_fault_once(
        plan: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
        fault: AdapterFault,
    ) -> Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
        inject_adapter_fault_with(plan, fault, true)
    }

    #[cfg(test)]
    fn inject_adapter_fault_with(
        plan: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
        fault: AdapterFault,
        once: bool,
    ) -> Result<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
        use datafusion::datasource::{
            physical_plan::{FileScanConfigBuilder, ParquetSource},
            source::DataSourceExec,
        };
        plan.transform_up(|node| {
            let Some(source) = node.downcast_ref::<DataSourceExec>() else {
                return Ok(Transformed::no(node));
            };
            let Some((config, _)) = source.downcast_to_file_source::<ParquetSource>() else {
                return Ok(Transformed::no(node));
            };
            let Some(inner) = config.expr_adapter_factory.clone() else {
                return Ok(Transformed::no(node));
            };
            let config = FileScanConfigBuilder::from(config.clone())
                .with_expr_adapter(Some(Arc::new(FaultyAdapterFactory {
                    inner,
                    fault,
                    remaining: once.then(|| AtomicUsize::new(1)),
                })))
                .build();
            Ok(Transformed::yes(DataSourceExec::from_data_source(config)
                as Arc<dyn datafusion::physical_plan::ExecutionPlan>))
        })
        .map(|transformed| transformed.data)
    }

    #[derive(Debug)]
    enum AdapterMode {
        /// No LEGACY leaf in this file: leave every expression exactly as the Delta adapter made it.
        Unmarked,
        /// Wrap every read of a root column that has a LEGACY leaf in this file.
        Rebase(Arc<DateTimeRebaseSpec>),
    }

    #[derive(Debug)]
    struct RebaseAwarePhysicalExprAdapter {
        inner: Arc<dyn PhysicalExprAdapter>,
        mode: AdapterMode,
    }

    impl PhysicalExprAdapter for RebaseAwarePhysicalExprAdapter {
        fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
            let expr = self.inner.rewrite(expr)?;
            match &self.mode {
                AdapterMode::Unmarked => Ok(expr),
                AdapterMode::Rebase(spec) => wrap_legacy_columns(expr, spec),
            }
        }
    }

    /// Wraps every `Column` that reads a root column with a LEGACY leaf. `Literal`s and every other
    /// node are left alone. This is one rule for projections, predicates and dynamic filters.
    fn wrap_legacy_columns(
        expr: Arc<dyn PhysicalExpr>,
        spec: &Arc<DateTimeRebaseSpec>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let roots = spec.legacy_root_columns();
        if roots.is_empty() {
            return Ok(expr);
        }
        expr.transform_up(|node| {
            Ok(match node.downcast_ref::<Column>() {
                Some(column) if roots.contains(column.name()) => {
                    Transformed::yes(Arc::new(LegacyRebaseExpr {
                        root: column.name().to_owned(),
                        child: Arc::clone(&node),
                        spec: Arc::clone(spec),
                    }) as Arc<dyn PhysicalExpr>)
                }
                _ => Transformed::no(node),
            })
        })
        .map(|transformed| transformed.data)
    }

    /// The logical value of a column that Spark wrote in LEGACY mode: its decoded child, rebased
    /// from the hybrid Julian/Gregorian calendar to the proleptic Gregorian one.
    ///
    /// The data type and nullability are the child's. The spec is the file's, derived from the
    /// Parquet descriptor, so INT96 and INT64, nested leaves and zone modes follow
    /// [`rebase_array`]. Arrays that need no change are returned as they are.
    ///
    /// DataFusion's pruning builders only recognise a `Column`, a cast or a negation of one as an
    /// operand, so a comparison over this expression is not translated into row-group statistics,
    /// page index or bloom filter pruning (`datafusion-pruning` 56.0.0
    /// `pruning_predicate.rs:1230-1303`, `:1455`, `:1610`; `datafusion-physical-expr` 56.0.0
    /// `utils/guarantee.rs:483,495,522`). Those hold raw values for these leaves. A pushed row
    /// filter evaluates this expression, so it sees the logical value.
    ///
    /// It exists only inside the opener of one file. It is not part of a serialized plan, whose
    /// predicate is the one DataFusion was given before any file adapter ran.
    #[derive(Debug, Eq)]
    pub(crate) struct LegacyRebaseExpr {
        child: Arc<dyn PhysicalExpr>,
        /// Root column of this file whose leaves the spec lists.
        root: String,
        spec: Arc<DateTimeRebaseSpec>,
    }

    impl PartialEq for LegacyRebaseExpr {
        fn eq(&self, other: &Self) -> bool {
            self.root == other.root
                && self.child.as_ref() == other.child.as_ref()
                && (Arc::ptr_eq(&self.spec, &other.spec) || self.spec == other.spec)
        }
    }

    impl Hash for LegacyRebaseExpr {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.root.hash(state);
            self.child.as_ref().hash(state);
        }
    }

    impl fmt::Display for LegacyRebaseExpr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "legacy_rebase({})", self.child)
        }
    }

    impl PhysicalExpr for LegacyRebaseExpr {
        fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
            self.child.data_type(input_schema)
        }

        fn nullable(&self, input_schema: &Schema) -> Result<bool> {
            self.child.nullable(input_schema)
        }

        fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
            let array = self.child.evaluate(batch)?.into_array(batch.num_rows())?;
            let rebased = rebase_array(&array, &self.spec, &LeafPath::root(&self.root))
                .map_err(DataFusionError::from)?;
            Ok(ColumnarValue::Array(rebased))
        }

        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![&self.child]
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn PhysicalExpr>>,
        ) -> Result<Arc<dyn PhysicalExpr>> {
            let [child] = <[_; 1]>::try_from(children).map_err(|children| {
                DataFusionError::Internal(format!(
                    "LegacyRebaseExpr expects one child, got {}",
                    children.len()
                ))
            })?;
            Ok(Arc::new(Self {
                child,
                root: self.root.clone(),
                spec: Arc::clone(&self.spec),
            }))
        }

        fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "legacy_rebase(")?;
            self.child.fmt_sql(f)?;
            write!(f, ")")
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum RebaseFileKey {
        Location,
        PartitionValue(usize),
    }

    impl RebaseFileKey {
        fn get(self, file: &PartitionedFile) -> Result<String> {
            match self {
                Self::Location => Ok(file.object_meta.location.to_string()),
                Self::PartitionValue(index) => {
                    scalar_string(file.partition_values.get(index).ok_or_else(|| {
                        DataFusionError::Internal(format!(
                            "Parquet file has no rebase key partition value at index {index}"
                        ))
                    })?)
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        DataFusionError::Internal("Parquet file rebase key is not a string".into())
                    })
                }
            }
        }
    }

    fn scalar_string(value: &ScalarValue) -> Option<&str> {
        match value {
            ScalarValue::Dictionary(_, value) => scalar_string(value),
            ScalarValue::Utf8(Some(value))
            | ScalarValue::Utf8View(Some(value))
            | ScalarValue::LargeUtf8(Some(value)) => Some(value),
            _ => None,
        }
    }

    #[derive(Debug)]
    pub(crate) struct RebaseAwareParquetFileReaderFactory {
        inner: Arc<dyn ParquetFileReaderFactory>,
        read_schema: Arc<Schema>,
        session_timezone: Option<String>,
        file_key: RebaseFileKey,
        claim: RebaseClaim,
        source_id: usize,
    }

    impl RebaseAwareParquetFileReaderFactory {
        pub(crate) fn new(
            inner: Arc<dyn ParquetFileReaderFactory>,
            read_schema: Arc<Schema>,
            session_timezone: Option<String>,
            file_key: RebaseFileKey,
            claim: RebaseClaim,
        ) -> Self {
            Self {
                inner,
                read_schema,
                session_timezone,
                file_key,
                claim,
                source_id: NEXT_SOURCE_ID.fetch_add(1, Ordering::Relaxed),
            }
        }
    }

    impl ParquetFileReaderFactory for RebaseAwareParquetFileReaderFactory {
        fn create_reader(
            &self,
            partition_index: usize,
            file: PartitionedFile,
            metadata_size_hint: Option<usize>,
            metrics: &datafusion::physical_plan::metrics::ExecutionPlanMetricsSet,
        ) -> Result<Box<dyn AsyncFileReader + Send>> {
            let file_key = self.file_key.get(&file)?;
            let inner =
                self.inner
                    .create_reader(partition_index, file, metadata_size_hint, metrics)?;
            Ok(Box::new(RebaseAwareAsyncFileReader {
                inner,
                file_key,
                read_schema: Arc::clone(&self.read_schema),
                session_timezone: self.session_timezone.clone(),
                claim: self.claim,
                source_id: self.source_id,
                partition_index,
                // The run that is creating this reader, if the call came from a guarded scan.
                tracker: CoverageTracker::current(),
                coverage: None,
            }))
        }
    }

    struct RebaseAwareAsyncFileReader {
        inner: Box<dyn AsyncFileReader + Send>,
        file_key: String,
        read_schema: Arc<Schema>,
        session_timezone: Option<String>,
        claim: RebaseClaim,
        source_id: usize,
        partition_index: usize,
        /// The run that created this reader. A LEGACY file cannot be opened without one.
        tracker: Option<Arc<CoverageTracker>>,
        /// Set once this reader has classified the footer.
        coverage: Option<Arc<RebaseCoverage>>,
    }

    #[derive(Debug)]
    struct LegacySafePageIndex {
        inner: Arc<dyn PageIndexProvider>,
        temporal_columns: HashSet<usize>,
        row_group_count: usize,
        leaf_count: usize,
    }

    impl PageIndexProvider for LegacySafePageIndex {
        fn has_offset_indexes(&self) -> bool {
            self.inner.has_offset_indexes()
        }

        fn has_column_indexes(&self) -> bool {
            (0..self.row_group_count).any(|row_group_idx| {
                (0..self.leaf_count).any(|column_idx| {
                    !self.temporal_columns.contains(&column_idx)
                        && self.inner.column_index(row_group_idx, column_idx).is_some()
                })
            })
        }

        fn column_index(
            &self,
            row_group_idx: usize,
            column_idx: usize,
        ) -> Option<&ColumnIndexMetaData> {
            (!self.temporal_columns.contains(&column_idx))
                .then(|| self.inner.column_index(row_group_idx, column_idx))
                .flatten()
        }

        fn offset_index(
            &self,
            row_group_idx: usize,
            column_idx: usize,
        ) -> Option<&OffsetIndexMetaData> {
            self.inner.offset_index(row_group_idx, column_idx)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn legacy_temporal_column_indexes(
        physical_arrow_schema: &Schema,
        parquet_leaf_count: usize,
        spec: &DateTimeRebaseSpec,
    ) -> parquet::errors::Result<HashSet<usize>> {
        let mut paths = Vec::new();
        collect_schema_leaf_paths(physical_arrow_schema, &mut paths);
        if paths.len() != parquet_leaf_count {
            return Err(ParquetError::General(format!(
                "Parquet physical schema has {parquet_leaf_count} leaves but its Arrow schema has \
                 {} while disabling LEGACY temporal pruning",
                paths.len()
            )));
        }
        Ok(paths
            .iter()
            .enumerate()
            .filter_map(|(index, path)| spec.path_has_legacy_descendant(path).then_some(index))
            .collect())
    }

    /// Hide only the raw temporal pruning metadata of a LEGACY file whose decoded batches are
    /// converted by its DV scan stream. Non-temporal columns and every unmarked/CORRECTED file
    /// keep their original row-group, page-index and bloom-filter pruning metadata. `None` means
    /// the original metadata can be reused without an intermediate clone.
    fn without_legacy_temporal_pruning(
        metadata: &ParquetMetaData,
        spec: &DateTimeRebaseSpec,
    ) -> parquet::errors::Result<Option<ParquetMetaData>> {
        let schema_descr = metadata.file_metadata().schema_descr();
        let physical_arrow_schema =
            parquet_to_arrow_schema(schema_descr, metadata.file_metadata().key_value_metadata())?;
        let temporal_columns = legacy_temporal_column_indexes(
            &physical_arrow_schema,
            schema_descr.columns().len(),
            spec,
        )?;
        if temporal_columns.is_empty() {
            return Ok(None);
        }

        let mut builder = ParquetMetaDataBuilder::new_from_metadata(metadata.clone());
        let mut row_groups = builder.take_row_groups();
        for row_group in &mut row_groups {
            for &column_idx in &temporal_columns {
                let column = row_group.column(column_idx).clone();
                row_group.columns_mut()[column_idx] = ColumnChunkMetaDataBuilder::from(column)
                    .clear_statistics()
                    .set_column_index_offset(None)
                    .set_column_index_length(None)
                    .set_bloom_filter_offset(None)
                    .set_bloom_filter_length(None)
                    .build()?;
            }
        }
        let page_index = builder.take_page_index().map(|inner| {
            Arc::new(LegacySafePageIndex {
                inner,
                temporal_columns,
                row_group_count: row_groups.len(),
                leaf_count: schema_descr.columns().len(),
            }) as Arc<dyn PageIndexProvider>
        });
        Ok(Some(
            builder
                .set_row_groups(row_groups)
                .set_page_index(page_index)
                .build(),
        ))
    }

    #[cfg(test)]
    pub(crate) fn without_legacy_temporal_pruning_for_test(
        metadata: &ParquetMetaData,
    ) -> DeltaResult<Option<ParquetMetaData>> {
        let schema = parquet_to_arrow_schema(
            metadata.file_metadata().schema_descr(),
            metadata.file_metadata().key_value_metadata(),
        )?;
        let Some(spec) = datetime_rebase_mode_without_delta_target(metadata, &schema, None)? else {
            return Ok(None);
        };
        without_legacy_temporal_pruning(metadata, &spec).map_err(DeltaTableError::from)
    }

    impl RebaseAwareAsyncFileReader {
        /// No byte of a LEGACY file's data is served unless somebody has taken responsibility for
        /// converting it. DataFusion creates the file's expression adapter after the footer and
        /// before it reads any data, so an unclaimed file here means that the adapter never ran
        /// or did not find this file.
        fn ensure_claimed(&self) -> parquet::errors::Result<()> {
            let claimed = match &self.coverage {
                Some(coverage) if coverage.claim == RebaseClaim::Adapter => coverage
                    .ensure_claimed()
                    .map_err(|err| ParquetError::General(err.to_string())),
                _ => Ok(()),
            };
            #[cfg(test)]
            if claimed.is_err() {
                PENDING_READS_REFUSED.fetch_add(1, Ordering::Relaxed);
            }
            claimed
        }

        /// Whether this is a LEGACY file whose conversion is still unclaimed, which is the state
        /// in which `ensure_claimed` refuses data reads. Only tests look at it.
        #[cfg(test)]
        fn is_pending_legacy(&self) -> bool {
            matches!(
                &self.coverage,
                Some(coverage) if coverage.claim == RebaseClaim::Adapter
                    && coverage.spec.is_some()
                    && coverage.state() == CoverageState::Pending
            )
        }

        #[cfg(not(test))]
        fn is_pending_legacy(&self) -> bool {
            false
        }
    }

    /// Records the bytes of `read` in [`PENDING_BYTES_SERVED`] if it was started for a pending
    /// LEGACY file. Without tests this is the identity.
    #[cfg(test)]
    fn watch_pending<'a, T: Send + 'a>(
        pending: bool,
        len: fn(&T) -> usize,
        read: BoxFuture<'a, parquet::errors::Result<T>>,
    ) -> BoxFuture<'a, parquet::errors::Result<T>> {
        async move {
            let result = read.await;
            if pending && let Ok(value) = &result {
                PENDING_BYTES_SERVED.fetch_add(len(value), Ordering::Relaxed);
            }
            result
        }
        .boxed()
    }

    #[cfg(not(test))]
    #[inline(always)]
    fn watch_pending<'a, T: Send + 'a>(
        _pending: bool,
        _len: fn(&T) -> usize,
        read: BoxFuture<'a, parquet::errors::Result<T>>,
    ) -> BoxFuture<'a, parquet::errors::Result<T>> {
        read
    }

    impl AsyncFileReader for RebaseAwareAsyncFileReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            if let Err(err) = self.ensure_claimed() {
                return futures::future::ready(Err(err)).boxed();
            }
            let pending = self.is_pending_legacy();
            watch_pending(
                pending,
                |bytes: &Bytes| bytes.len(),
                self.inner.get_bytes(range),
            )
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            if let Err(err) = self.ensure_claimed() {
                return futures::future::ready(Err(err)).boxed();
            }
            let pending = self.is_pending_legacy();
            watch_pending(
                pending,
                |chunks: &Vec<Bytes>| chunks.iter().map(Bytes::len).sum(),
                self.inner.get_byte_ranges(ranges),
            )
        }

        fn get_metadata<'a>(
            &'a mut self,
            options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            async move {
                let metadata = self.inner.get_metadata(options).await?;
                let key_values = metadata
                    .file_metadata()
                    .key_value_metadata()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let marked = footer_rebase_policy(key_values).is_some();
                // A source whose consumer converts needs a token for every file, so that the
                // consumer can tell a file with nothing to convert from one it never saw open.
                // Any other source has a token only for a file with legacy markers.
                if !marked && self.claim == RebaseClaim::Adapter {
                    return Ok(metadata);
                }
                let spec = if marked {
                    datetime_rebase_mode(
                        metadata.as_ref(),
                        self.read_schema.as_ref(),
                        self.session_timezone.as_deref(),
                    )
                    .map_err(|err| ParquetError::General(err.to_string()))?
                } else {
                    None
                };
                // This open's own token, registered with the run that created the reader. The same
                // file can be opened again, by a later execution of the plan or at the same time,
                // and each open is covered on its own. A reader that no run created cannot be
                // covered, and a LEGACY file is not read without coverage.
                let Some(tracker) = self.tracker.clone() else {
                    return Err(ParquetError::General(format!(
                        "file '{}' was opened outside of a coverage scope, so its Spark LEGACY \
                         values could not be guaranteed to be converted",
                        self.file_key
                    )));
                };
                let coverage = RebaseCoverage::new(
                    spec.map(Arc::new),
                    self.file_key.clone(),
                    &tracker,
                    self.source_id,
                    self.partition_index,
                    self.claim,
                );
                tracker.register(&coverage);
                #[cfg(test)]
                TRACKED_OPENS.fetch_add(1, Ordering::Relaxed);
                let map_key = format!("{}#{}", self.file_key, coverage.open_id);
                self.coverage = Some(coverage);
                if !marked {
                    return Ok(metadata);
                }
                // A DV scan converts after decode, so raw LEGACY temporal footer metadata cannot
                // prune its rows. Other columns and corrected files retain their metadata.
                let metadata = match self
                    .coverage
                    .as_ref()
                    .filter(|coverage| coverage.claim == RebaseClaim::Decoded)
                    .and_then(|coverage| coverage.spec())
                {
                    Some(spec) => match without_legacy_temporal_pruning(&metadata, spec)? {
                        Some(filtered) => Arc::new(filtered),
                        None => metadata,
                    },
                    None => metadata,
                };
                // Give the per-file adapter a stable key for the descriptor-derived rebase spec.
                // Only a marked footer reaches this metadata rebuild; the cached footer is not
                // mutated.
                let mut key_values = metadata
                    .file_metadata()
                    .key_value_metadata()
                    .cloned()
                    .unwrap_or_default();
                key_values.retain(|entry| entry.key != REBASE_FILE_KEY_METADATA);
                key_values.push(KeyValue::new(
                    REBASE_FILE_KEY_METADATA.to_string(),
                    Some(map_key),
                ));
                Ok(Arc::new(
                    ParquetMetaDataBuilder::new_from_metadata(metadata.as_ref().clone())
                        .set_key_value_metadata(Some(key_values))
                        .build(),
                ))
            }
            .boxed()
        }
    }

    #[cfg(test)]
    mod tests {
        use std::collections::HashSet;

        use arrow_array::{Date32Array, Int32Array, Int64Array};
        use arrow_schema::Field;
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
        use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory;
        use deltalake_kernel_executor::query::scan::expr_adapter::DeltaPhysicalExprAdapterFactory;
        use parquet::{
            arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY},
            file::{
                properties::WriterProperties,
                reader::{FileReader, SerializedFileReader},
                serialized_reader::ReadOptionsBuilder,
            },
        };

        use super::*;

        fn date_spec() -> DateTimeRebaseSpec {
            DateTimeRebaseSpec {
                legacy_date_leaves: HashSet::from([LeafPath::root("d")]),
                legacy_adjusted_timestamp_leaves: HashSet::new(),
                legacy_int96_leaves: HashSet::new(),
                timestamp_mode: None,
            }
        }

        /// An open of "legacy.parquet", registered with `tracker`, as the reader makes it.
        fn open_in(
            tracker: &Arc<CoverageTracker>,
            spec: Option<DateTimeRebaseSpec>,
            claim: RebaseClaim,
        ) -> Arc<RebaseCoverage> {
            let token = RebaseCoverage::new(
                spec.map(Arc::new),
                "legacy.parquet".into(),
                tracker,
                7,
                3,
                claim,
            );
            tracker.register(&token);
            token
        }

        fn open_key(token: &RebaseCoverage) -> String {
            format!("{}#{}", token.file_key, token.open_id)
        }

        fn reader_over(
            inner: Box<dyn AsyncFileReader + Send>,
            file_key: &str,
            read_schema: Arc<Schema>,
            tracker: Option<&Arc<CoverageTracker>>,
            claim: RebaseClaim,
        ) -> RebaseAwareAsyncFileReader {
            RebaseAwareAsyncFileReader {
                inner,
                file_key: file_key.into(),
                read_schema,
                session_timezone: None,
                claim,
                source_id: 7,
                partition_index: 3,
                tracker: tracker.map(Arc::clone),
                coverage: None,
            }
        }

        struct MetadataOnlyReader {
            metadata: Arc<ParquetMetaData>,
        }

        impl AsyncFileReader for MetadataOnlyReader {
            fn get_bytes(
                &mut self,
                _range: Range<u64>,
            ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
                async { Err(ParquetError::General("unexpected byte read".into())) }.boxed()
            }

            fn get_metadata<'a>(
                &'a mut self,
                _options: Option<&'a ArrowReaderOptions>,
            ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
                let metadata = Arc::clone(&self.metadata);
                async move { Ok(metadata) }.boxed()
            }
        }

        fn date_metadata(key_values: Option<Vec<KeyValue>>) -> Result<Arc<ParquetMetaData>> {
            let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, false)]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Date32Array::from(vec![-719_164]))],
            )?;
            let properties = WriterProperties::builder()
                .set_key_value_metadata(key_values)
                .build();
            let mut bytes = Vec::new();
            let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(properties))?;
            writer.write(&batch)?;
            writer.close()?;
            let reader = SerializedFileReader::new(Bytes::from(bytes))?;
            Ok(Arc::new(reader.metadata().clone()))
        }

        fn marked_footer() -> Result<Arc<ParquetMetaData>> {
            date_metadata(Some(vec![
                KeyValue::new(SPARK_VERSION_KEY.into(), Some("4.2.0".into())),
                KeyValue::new(SPARK_LEGACY_DATETIME_KEY.into(), Some(String::new())),
            ]))
        }

        fn read_schema() -> Arc<Schema> {
            Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, false)]))
        }

        #[test]
        fn legacy_temporal_pruning_rejects_leaf_count_mismatch() {
            let schema = Schema::new(vec![Field::new("d", DataType::Date32, false)]);
            let error = legacy_temporal_column_indexes(&schema, 2, &date_spec())
                .expect_err("a mismatched leaf index must not be used");
            assert!(
                error
                    .to_string()
                    .contains("2 leaves but its Arrow schema has 1"),
                "{error}"
            );
        }

        #[test]
        fn legacy_safe_page_index_reports_surviving_column_indexes() -> Result<()> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("d", DataType::Date32, false),
                Field::new("id", DataType::Int32, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Date32Array::from(vec![-719_164, 0])),
                    Arc::new(Int32Array::from(vec![1, 2])),
                ],
            )?;
            let mut bytes = Vec::new();
            let mut writer = ArrowWriter::try_new(
                &mut bytes,
                schema,
                Some(WriterProperties::builder().build()),
            )?;
            writer.write(&batch)?;
            writer.close()?;

            let options = ReadOptionsBuilder::new().with_page_index().build();
            let reader = SerializedFileReader::new_with_options(Bytes::from(bytes), options)?;
            let metadata = reader.metadata();
            let page_index = Arc::clone(
                metadata
                    .page_index()
                    .expect("page statistics produce a page index"),
            );

            let non_temporal_survives = LegacySafePageIndex {
                inner: Arc::clone(&page_index),
                temporal_columns: HashSet::from([0]),
                row_group_count: metadata.num_row_groups(),
                leaf_count: 2,
            };
            assert!(non_temporal_survives.has_column_indexes());
            assert!(non_temporal_survives.column_index(0, 0).is_none());
            assert!(non_temporal_survives.column_index(0, 1).is_some());

            let all_hidden = LegacySafePageIndex {
                inner: page_index,
                temporal_columns: HashSet::from([0, 1]),
                row_group_count: metadata.num_row_groups(),
                leaf_count: 2,
            };
            assert!(!all_hidden.has_column_indexes());
            Ok(())
        }

        #[tokio::test]
        async fn metadata_is_only_augmented_for_spark_rebase_files() -> Result<()> {
            let tracker = CoverageTracker::new();

            // An unmarked file gets no token and no extra work, and needs no tracker.
            let original = date_metadata(None)?;
            let mut reader = reader_over(
                Box::new(MetadataOnlyReader {
                    metadata: Arc::clone(&original),
                }),
                "unmarked.parquet",
                read_schema(),
                None,
                RebaseClaim::Adapter,
            );
            let returned = reader.get_metadata(None).await?;
            assert!(Arc::ptr_eq(&original, &returned));
            assert!(tracker.adapter_opens.lock().unwrap().is_empty());

            // A marked one gets this open's token, registered with the run's tracker, and a key
            // that names the open.
            let mut reader = reader_over(
                Box::new(MetadataOnlyReader {
                    metadata: marked_footer()?,
                }),
                "legacy.parquet",
                read_schema(),
                Some(&tracker),
                RebaseClaim::Adapter,
            );
            let returned = reader.get_metadata(None).await?;
            let key = returned
                .file_metadata()
                .key_value_metadata()
                .and_then(|metadata| {
                    metadata
                        .iter()
                        .find(|entry| entry.key == REBASE_FILE_KEY_METADATA)
                })
                .and_then(|entry| entry.value.clone())
                .expect("the adapter's key");
            let opens = tracker.adapter_opens.lock().unwrap().clone();
            let [token] = opens.as_slice() else {
                panic!("exactly one open expected, got {}", opens.len());
            };
            assert_eq!(key, open_key(token));
            assert_eq!(
                token.spec().expect("LEGACY spec").legacy_root_columns(),
                HashSet::from(["d".to_string()])
            );
            assert_eq!(token.state(), CoverageState::Pending);
            assert_eq!(
                (token.source_id, token.partition_index, token.generation),
                (7, 3, tracker.generation)
            );

            // Opening the same file again is a second, separate open.
            let mut again = reader_over(
                Box::new(MetadataOnlyReader {
                    metadata: marked_footer()?,
                }),
                "legacy.parquet",
                read_schema(),
                Some(&tracker),
                RebaseClaim::Adapter,
            );
            again.get_metadata(None).await?;
            let opens = tracker.adapter_opens.lock().unwrap().clone();
            assert_eq!(opens.len(), 2);
            assert_ne!(opens[0].open_id, opens[1].open_id);
            Ok(())
        }

        #[tokio::test]
        async fn legacy_file_cannot_be_opened_outside_a_coverage_scope() -> Result<()> {
            let mut reader = reader_over(
                Box::new(MetadataOnlyReader {
                    metadata: marked_footer()?,
                }),
                "legacy.parquet",
                read_schema(),
                None,
                RebaseClaim::Adapter,
            );
            let err = reader.get_metadata(None).await.unwrap_err().to_string();
            assert!(err.contains("outside of a coverage scope"), "{err}");
            Ok(())
        }

        #[tokio::test]
        async fn source_whose_consumer_converts_has_a_token_for_every_file() -> Result<()> {
            let tracker = CoverageTracker::new();
            let original = date_metadata(None)?;
            let mut reader = reader_over(
                Box::new(MetadataOnlyReader {
                    metadata: Arc::clone(&original),
                }),
                "unmarked.parquet",
                read_schema(),
                Some(&tracker),
                RebaseClaim::Decoded,
            );
            let returned = reader.get_metadata(None).await?;
            // Nothing to convert, and the footer is not copied; but the run knows the file opened.
            assert!(Arc::ptr_eq(&original, &returned));
            let token = tracker.decoded_open("unmarked.parquet")?;
            assert!(token.spec().is_none());
            token.ensure_claimed()?;
            Ok(())
        }

        #[tokio::test]
        async fn reader_refuses_the_data_of_a_legacy_file_nobody_claimed() -> Result<()> {
            let tracker = CoverageTracker::new();
            let open = |claim| {
                let mut reader = reader_over(
                    Box::new(MetadataOnlyReader {
                        metadata: marked_footer().unwrap(),
                    }),
                    "legacy.parquet",
                    read_schema(),
                    Some(&tracker),
                    claim,
                );
                async move {
                    reader.get_metadata(None).await?;
                    Ok::<_, ParquetError>(reader)
                }
            };

            // The adapter never claimed the file: no data is served, and the error says why.
            let mut reader = open(RebaseClaim::Adapter).await?;
            let err = reader.get_bytes(0..8).await.unwrap_err().to_string();
            assert!(err.contains("without calendar rebasing"), "{err}");
            assert!(
                reader
                    .get_byte_ranges(std::iter::once(0..8).collect())
                    .await
                    .is_err()
            );

            // Once the adapter has claimed it, the read goes through to the inner reader.
            let token = Arc::clone(tracker.adapter_opens.lock().unwrap().last().unwrap());
            token.claim_for_adapter();
            let err = reader.get_bytes(0..8).await.unwrap_err().to_string();
            assert!(err.contains("unexpected byte read"), "{err}");

            // A source whose consumer converts the decoded batches does not need the adapter.
            let mut reader = open(RebaseClaim::Decoded).await?;
            let err = reader.get_bytes(0..8).await.unwrap_err().to_string();
            assert!(err.contains("unexpected byte read"), "{err}");
            Ok(())
        }

        #[test]
        fn coverage_is_claimed_once_and_checked_only_for_legacy_leaves() {
            let tracker = CoverageTracker::new();
            let token = open_in(&tracker, Some(date_spec()), RebaseClaim::Decoded);
            assert!(token.ensure_claimed().is_err());
            token.claim_for_decoded_batches();
            assert_eq!(token.state(), CoverageState::Dv);
            token.claim_for_adapter(); // the first claim wins
            assert_eq!(token.state(), CoverageState::Dv);
            assert!(token.ensure_claimed().is_ok());

            // A footer with legacy markers but no LEGACY leaf has nothing to convert.
            let nothing = open_in(&tracker, None, RebaseClaim::Adapter);
            assert!(nothing.ensure_claimed().is_ok());
        }

        #[test]
        fn trackers_do_not_see_each_others_opens() {
            let first = CoverageTracker::new();
            let second = CoverageTracker::new();
            assert!(second.generation > first.generation);
            let stuck = open_in(&first, Some(date_spec()), RebaseClaim::Adapter);
            let other = open_in(&second, Some(date_spec()), RebaseClaim::Adapter);

            // `first` has an open that nobody claimed. `second` is unaffected, however the two
            // runs interleave, and claiming one run's open does not settle the other's.
            other.claim_for_adapter();
            assert!(second.ensure_adapter_claims().is_ok());
            assert!(first.ensure_adapter_claims().is_err());
            stuck.claim_for_adapter();
            assert!(first.ensure_adapter_claims().is_ok());
        }

        #[test]
        fn decoded_open_is_an_error_unless_the_run_opened_the_file_once() {
            let tracker = CoverageTracker::new();
            let err = tracker
                .decoded_open("legacy.parquet")
                .unwrap_err()
                .to_string();
            assert!(err.contains("no record of opening the file"), "{err}");
            let first = open_in(&tracker, Some(date_spec()), RebaseClaim::Decoded);
            assert_eq!(
                tracker.decoded_open("legacy.parquet").unwrap().open_id,
                first.open_id
            );
            open_in(&tracker, Some(date_spec()), RebaseClaim::Decoded);
            let err = tracker
                .decoded_open("legacy.parquet")
                .unwrap_err()
                .to_string();
            assert!(err.contains("opened 2 times"), "{err}");
            // Another run has its own opens.
            assert!(
                CoverageTracker::new()
                    .decoded_open("legacy.parquet")
                    .is_err()
            );
        }

        #[test]
        fn tracker_scope_nests_and_restores() {
            assert!(CoverageTracker::current().is_none());
            let outer = CoverageTracker::new();
            let inner = CoverageTracker::new();
            outer.scoped(|| {
                assert_eq!(
                    CoverageTracker::current().unwrap().generation,
                    outer.generation
                );
                inner.scoped(|| {
                    assert_eq!(
                        CoverageTracker::current().unwrap().generation,
                        inner.generation
                    );
                });
                assert_eq!(
                    CoverageTracker::current().unwrap().generation,
                    outer.generation
                );
            });
            assert!(CoverageTracker::current().is_none());
            // Also when the scoped call panics.
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                outer.scoped(|| panic!("x"))
            }));
            assert!(panicked.is_err());
            assert!(CoverageTracker::current().is_none());
        }

        fn batch_stream(batches: usize) -> SendableRecordBatchStream {
            let batch = legacy_date_batch(vec![Some(0), Some(1)]).unwrap();
            let schema = batch.schema();
            Box::pin(
                datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                    schema,
                    futures::stream::iter((0..batches).map(move |_| Ok(batch.clone()))),
                ),
            )
        }

        fn guarded(
            tracker: &Arc<CoverageTracker>,
            batches: usize,
            fetch: Option<usize>,
        ) -> CoverageStream {
            CoverageStream {
                inner: batch_stream(batches),
                tracker: Arc::clone(tracker),
                fetch,
                rows: 0,
                finished: false,
            }
        }

        #[tokio::test]
        async fn stream_checks_its_own_tracker_at_its_natural_end() {
            use futures::TryStreamExt as _;
            let tracker = CoverageTracker::new();
            let stuck = open_in(&tracker, Some(date_spec()), RebaseClaim::Adapter);

            // A violation: the stream is exhausted and the open was never claimed.
            let err = guarded(&tracker, 2, None)
                .try_collect::<Vec<_>>()
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("without calendar rebasing"),
                "{err}"
            );

            // Not violations:
            // - the limit that was pushed into the source is reached, so the end is not natural;
            let rows = guarded(&tracker, 2, Some(4))
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(rows.len(), 2);
            // - the stream is dropped before its end;
            let mut early = guarded(&tracker, 3, None);
            assert!(early.try_next().await.unwrap().is_some());
            drop(early);
            // - another run has the stuck open, not this one;
            let other = CoverageTracker::new();
            guarded(&other, 2, None)
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            // - and a claimed open is fine.
            stuck.claim_for_adapter();
            guarded(&tracker, 2, None)
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
        }

        fn legacy_date_batch(days: Vec<Option<i32>>) -> Result<RecordBatch> {
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("d", DataType::Date32, true),
                    Field::new("id", DataType::Int64, true),
                ])),
                vec![
                    Arc::new(Date32Array::from(days.clone())),
                    Arc::new(Int64Array::from_iter_values(0..days.len() as i64)),
                ],
            )?)
        }

        #[test]
        fn rebase_expr_converts_decoded_values_once_and_keeps_literals() -> Result<()> {
            let spec = Arc::new(date_spec());
            let batch = legacy_date_batch(vec![Some(-354_221), None, Some(0)])?;
            // `d = DATE 1000-03-01` (-354_226) and a literal arithmetic partner that must not move.
            let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(Column::new("d", 0)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Date32(Some(-354_226)))),
            ));
            let wrapped = wrap_legacy_columns(Arc::clone(&predicate), &spec)?;
            let binary = wrapped.downcast_ref::<BinaryExpr>().expect("binary");
            assert!(binary.left().downcast_ref::<LegacyRebaseExpr>().is_some());
            assert_eq!(
                binary
                    .right()
                    .downcast_ref::<Literal>()
                    .expect("literal untouched")
                    .value(),
                &ScalarValue::Date32(Some(-354_226))
            );
            let result = wrapped.evaluate(&batch)?.into_array(3)?;
            let result = result
                .as_any()
                .downcast_ref::<arrow_array::BooleanArray>()
                .unwrap();
            assert_eq!(
                result.iter().collect::<Vec<_>>(),
                vec![Some(true), None, Some(false)]
            );

            // A column that is not LEGACY in this file, and a bare literal, are not wrapped.
            let other: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", 1));
            assert!(Arc::ptr_eq(
                &wrap_legacy_columns(Arc::clone(&other), &spec)?,
                &other
            ));
            let constant: Arc<dyn PhysicalExpr> =
                Arc::new(Literal::new(ScalarValue::Date32(Some(-354_226))));
            assert!(Arc::ptr_eq(
                &wrap_legacy_columns(Arc::clone(&constant), &spec)?,
                &constant
            ));
            Ok(())
        }

        #[test]
        fn rebase_expr_keeps_type_nullability_and_identity() -> Result<()> {
            let spec = Arc::new(date_spec());
            let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("d", 0));
            let wrapped = wrap_legacy_columns(Arc::clone(&column), &spec)?;
            assert_eq!(wrapped.data_type(&schema)?, DataType::Date32);
            assert!(wrapped.nullable(&schema)?);
            assert_eq!(wrapped.to_string(), "legacy_rebase(d@0)");
            // Same file, same column: equal and with equal hashes.
            let again = wrap_legacy_columns(Arc::clone(&column), &Arc::new(date_spec()))?;
            assert!(wrapped.as_ref() == again.as_ref());
            // `with_new_children` rebuilds the wrapper around a re-indexed column.
            let moved = Arc::clone(&wrapped)
                .with_new_children(vec![Arc::new(Column::new("d", 3)) as Arc<dyn PhysicalExpr>])?;
            assert_eq!(moved.to_string(), "legacy_rebase(d@3)");
            assert!(Arc::clone(&wrapped).with_new_children(vec![]).is_err());
            Ok(())
        }

        #[test]
        fn rebase_expr_leaves_arrays_without_legacy_values_alone() -> Result<()> {
            let spec = Arc::new(date_spec());
            let batch = legacy_date_batch(vec![Some(0), Some(20_790), None])?;
            let wrapped = wrap_legacy_columns(Arc::new(Column::new("d", 0)), &spec)?;
            let rebased = wrapped.evaluate(&batch)?.into_array(3)?;
            assert_eq!(&rebased, batch.column(0));
            Ok(())
        }

        /// Raw footer statistics, page index and bloom filters of a LEGACY file hold the hybrid
        /// calendar values. DataFusion's pruning builders only translate an operand that is a
        /// `Column`, or a cast or negation of one, so a conjunct over a wrapped column must stay
        /// "unknown" (`always_true`) and give no literal guarantee for bloom filters. The plain
        /// column controls show that the same predicates would be translated otherwise.
        #[test]
        fn wrapped_columns_are_never_translated_into_pruning() -> Result<()> {
            use datafusion::physical_expr::expressions::{
                IsNotNullExpr, IsNullExpr, NotExpr, in_list,
            };
            use datafusion::physical_expr::utils::LiteralGuarantee;
            use datafusion::physical_optimizer::pruning::PruningPredicateBuilder;

            let spec = Arc::new(date_spec());
            let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, true)]));
            let day = |days| -> Arc<dyn PhysicalExpr> {
                Arc::new(Literal::new(ScalarValue::Date32(Some(days))))
            };
            let compare = |left: Arc<dyn PhysicalExpr>, op| -> Arc<dyn PhysicalExpr> {
                Arc::new(BinaryExpr::new(left, op, day(-354_226)))
            };
            let predicates = |column: &dyn Fn() -> Result<Arc<dyn PhysicalExpr>>| -> Result<Vec<(&'static str, Arc<dyn PhysicalExpr>)>> {
                Ok(vec![
                    ("eq", compare(column()?, Operator::Eq)),
                    ("lt", compare(column()?, Operator::Lt)),
                    ("not eq", Arc::new(NotExpr::new(compare(column()?, Operator::Eq)))),
                    (
                        "in list",
                        in_list(column()?, vec![day(-354_226), day(0)], &false, schema.as_ref())?,
                    ),
                    ("is null", Arc::new(IsNullExpr::new(column()?))),
                    ("is not null", Arc::new(IsNotNullExpr::new(column()?))),
                    (
                        "and",
                        Arc::new(BinaryExpr::new(
                            compare(column()?, Operator::GtEq),
                            Operator::And,
                            compare(column()?, Operator::Lt),
                        )),
                    ),
                ])
            };
            let plain = || -> Result<Arc<dyn PhysicalExpr>> { Ok(Arc::new(Column::new("d", 0))) };
            let wrapped = || -> Result<Arc<dyn PhysicalExpr>> {
                wrap_legacy_columns(Arc::new(Column::new("d", 0)), &spec)
            };

            for (name, predicate) in predicates(&plain)? {
                // DataFusion itself does not translate `NOT (col = lit)`.
                if name == "not eq" {
                    continue;
                }
                let pruning = PruningPredicateBuilder::new()
                    .with_file_schema(Arc::clone(&schema))
                    .try_build(predicate)?;
                assert!(!pruning.always_true(), "control {name} must be translated");
            }
            for (name, predicate) in predicates(&wrapped)? {
                let pruning = PruningPredicateBuilder::new()
                    .with_file_schema(Arc::clone(&schema))
                    .try_build(Arc::clone(&predicate))?;
                assert!(
                    pruning.always_true(),
                    "{name}: a predicate over a wrapped column must not prune"
                );
                assert!(
                    pruning.literal_guarantees().is_empty()
                        && LiteralGuarantee::analyze(&predicate).is_empty(),
                    "{name}: a wrapped column must not produce bloom filter guarantees"
                );
            }
            for (name, predicate) in predicates(&plain)? {
                if name == "eq" || name == "in list" {
                    assert!(
                        !LiteralGuarantee::analyze(&predicate).is_empty(),
                        "control {name} must produce a guarantee"
                    );
                }
            }
            Ok(())
        }

        fn adapter_factory() -> RebaseAwarePhysicalExprAdapterFactory {
            RebaseAwarePhysicalExprAdapterFactory::new(Arc::new(DeltaPhysicalExprAdapterFactory))
        }

        #[test]
        fn adapter_wraps_only_the_files_with_a_spec_and_claims_them() -> Result<()> {
            let physical = |key: Option<&str>| {
                Arc::new(Schema::new_with_metadata(
                    vec![
                        Field::new("d", DataType::Date32, true),
                        Field::new("id", DataType::Int64, true),
                    ],
                    key.map(|key| {
                        HashMap::from([(REBASE_FILE_KEY_METADATA.to_string(), key.to_string())])
                    })
                    .unwrap_or_default(),
                ))
            };
            let tracker = CoverageTracker::new();
            let legacy = open_in(&tracker, Some(date_spec()), RebaseClaim::Adapter);
            let corrected = open_in(&tracker, None, RebaseClaim::Adapter);
            let factory = adapter_factory();
            let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
                Arc::new(Column::new("d", 0)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Date32(Some(-354_226)))),
            ));
            let rewrite = |key: Option<&str>| -> Result<Arc<dyn PhysicalExpr>> {
                let schema = physical(key);
                factory
                    .create(Arc::clone(&schema), schema)?
                    .rewrite(Arc::clone(&predicate))
            };
            assert_eq!(legacy.state(), CoverageState::Pending);
            let wrapped = rewrite(Some(&open_key(&legacy)))?;
            assert!(
                wrapped
                    .downcast_ref::<BinaryExpr>()
                    .unwrap()
                    .left()
                    .downcast_ref::<LegacyRebaseExpr>()
                    .is_some()
            );
            assert_eq!(legacy.state(), CoverageState::Adapter);

            // A classified footer without a LEGACY leaf: nothing is wrapped, and the expression is
            // the one the Delta adapter produced.
            let unmarked = rewrite(Some(&open_key(&corrected)))?;
            assert!(
                unmarked
                    .downcast_ref::<BinaryExpr>()
                    .unwrap()
                    .left()
                    .downcast_ref::<Column>()
                    .is_some()
            );
            // A file that has no marker at all and no key is untouched too.
            assert!(
                rewrite(None)?
                    .downcast_ref::<BinaryExpr>()
                    .unwrap()
                    .left()
                    .downcast_ref::<Column>()
                    .is_some()
            );

            // Fault injection: a key that names no open is an error, not "unmarked": a file name
            // alone, an open that never existed, and an open of another file.
            for key in [
                "legacy.parquet".to_string(),
                "legacy.parquet#999999999".to_string(),
                format!("other.parquet#{}", legacy.open_id),
            ] {
                let err = rewrite(Some(&key)).unwrap_err().to_string();
                assert!(err.contains("has no classified file"), "{key}: {err}");
            }
            // And so is the key of an open that has been dropped.
            let gone = open_key(&open_in(
                &CoverageTracker::new(),
                None,
                RebaseClaim::Adapter,
            ));
            assert!(rewrite(Some(&gone)).is_err());
            Ok(())
        }

        /// Fault injection: the internal file key is lost between the reader and the adapter, which
        /// is what DataFusion does for scans with virtual columns. The schema still has the Spark
        /// LEGACY footer markers, so the adapter must fail instead of returning raw values, with
        /// or without column mapping and field IDs.
        #[test]
        fn schema_that_lost_its_file_key_is_an_error() -> Result<()> {
            let field_with_id = |name: &str| {
                Field::new(name, DataType::Date32, true).with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    "7".to_string(),
                )]))
            };
            let marked = |version: &str, extra: Option<&str>| {
                let mut metadata = HashMap::from([(SPARK_VERSION_KEY.to_string(), version.into())]);
                if let Some(key) = extra {
                    metadata.insert(key.to_string(), String::new());
                }
                metadata
            };
            let factory = adapter_factory();

            // Name mode: the logical and the physical name differ.
            let logical = Arc::new(Schema::new(vec![field_with_id("renamed_date")]));
            let physical = Arc::new(Schema::new_with_metadata(
                vec![field_with_id("col-physical")],
                marked("4.2.0", Some(SPARK_LEGACY_DATETIME_KEY)),
            ));
            let err = factory.create(logical, physical).unwrap_err().to_string();
            assert!(err.contains("lost the internal rebase file key"), "{err}");

            // Plain names, an old Spark (LEGACY by version), and an INT96 marker.
            for metadata in [
                marked("4.2.0", Some(SPARK_LEGACY_DATETIME_KEY)),
                marked("2.4.8", None),
                marked("3.0.2", Some(SPARK_LEGACY_INT96_KEY)),
            ] {
                let schema = Arc::new(Schema::new_with_metadata(
                    vec![Field::new("d", DataType::Date32, false)],
                    metadata,
                ));
                assert!(factory.create(Arc::clone(&schema), schema).is_err());
            }

            // A Spark footer that is not LEGACY (a recent version, no markers) is not an error.
            let corrected = Arc::new(Schema::new_with_metadata(
                vec![Field::new("d", DataType::Date32, false)],
                marked("4.2.0", None),
            ));
            assert!(factory.create(Arc::clone(&corrected), corrected).is_ok());
            Ok(())
        }
    }
}

#[cfg(feature = "datafusion")]
pub(crate) use datafusion_layer::CoverageTracker;
#[cfg(all(feature = "datafusion", test))]
pub(crate) use datafusion_layer::{
    AdapterFault, PENDING_BYTES_SERVED, PENDING_READS_REFUSED, TRACKED_OPENS, inject_adapter_fault,
    inject_adapter_fault_once, without_legacy_temporal_pruning_for_test,
};
#[cfg(feature = "datafusion")]
pub(crate) use datafusion_layer::{
    RebaseAwareParquetFileReaderFactory, RebaseAwarePhysicalExprAdapterFactory, RebaseClaim,
    RebaseCoverageExec, RebaseFileKey,
};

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

        let corrected = [key(SPARK_VERSION_KEY, "4.2.0")];
        assert!(
            footer_rebase_policy(&corrected).is_none(),
            "a CORRECTED Spark footer must not be marked for LEGACY handling"
        );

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
        assert_eq!(datetime_rebase_mode(metadata, &ntz, None)?, None);

        let adjusted = Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("added_date", DataType::Date32, true),
        ]);
        assert!(datetime_rebase_mode(metadata, &adjusted, None)?.is_some());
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
        assert_eq!(
            datetime_rebase_mode_from_parts(
                &metadata_without_zone,
                Some("+05:30"),
                vec![leaf(&["ts"], PhysicalTemporalType::AdjustedTimestamp)],
            )?
            .expect("session offset must classify the timestamp")
            .timestamp_mode,
            Some(LegacyTimestampMode::FixedOffset(19_800)),
            "a session offset is an already-resolved real offset"
        );
        let footer_offset = [
            key(SPARK_VERSION_KEY, "4.2.0"),
            key(SPARK_LEGACY_DATETIME_KEY, ""),
            key(SPARK_TIMEZONE_KEY, "+05:30"),
        ];
        assert_eq!(
            datetime_rebase_mode_from_parts(
                &footer_offset,
                Some("-03:00"),
                vec![leaf(&["ts"], PhysicalTemporalType::AdjustedTimestamp)],
            )?
            .expect("footer offset must classify the timestamp")
            .timestamp_mode,
            Some(LegacyTimestampMode::Utc),
            "the raw footer string follows TimeZone.getTimeZone and wins over the session"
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

        let non_utc = DateTimeRebaseSpec {
            legacy_date_leaves: HashSet::new(),
            legacy_adjusted_timestamp_leaves: HashSet::from([path(&["ts"])]),
            legacy_int96_leaves: HashSet::new(),
            timestamp_mode: Some(LegacyTimestampMode::Zone("America/Los_Angeles".to_string())),
        };
        let rebased_post_cutover = rebase_array(&post_cutover, &non_utc, &path(&["ts"]))?;
        let rebased_post_cutover =
            rebased_post_cutover.as_primitive::<arrow_array::types::TimestampMicrosecondType>();
        assert_eq!(rebased_post_cutover.value(0), -12_220_157_222_000_000);
        assert_eq!(rebased_post_cutover.value(1), 0);
        let la_1700: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(-8_520_336_000_000_000)])
                .with_timezone("UTC"),
        );
        assert_eq!(
            rebase_array(&la_1700, &non_utc, &path(&["ts"]))?
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            -8_520_336_422_000_000
        );
        let la_1900: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(LAST_SWITCH_JULIAN_MICROS)])
                .with_timezone("UTC"),
        );
        assert_eq!(
            rebase_array(&la_1900, &non_utc, &path(&["ts"]))?.to_data(),
            la_1900.to_data()
        );

        let etc_utc = DateTimeRebaseSpec {
            timestamp_mode: Some(if is_utc("Etc/UTC") {
                LegacyTimestampMode::Utc
            } else {
                LegacyTimestampMode::Zone("Etc/UTC".into())
            }),
            ..non_utc.clone()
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
        let key = |key: &str, value: &str| KeyValue::new(key.into(), Some(value.into()));
        let metadata = [
            key(SPARK_VERSION_KEY, "4.2.0"),
            key(SPARK_LEGACY_DATETIME_KEY, ""),
            key(SPARK_TIMEZONE_KEY, "  GMT+5:30  "),
        ];
        let spec = datetime_rebase_mode_from_parts(
            &metadata,
            None,
            vec![leaf(&["ts"], PhysicalTemporalType::AdjustedTimestamp)],
        )?
        .expect("fixed-offset LEGACY timestamp must be classified");
        assert_eq!(
            spec.timestamp_mode,
            Some(LegacyTimestampMode::FixedOffset(19_800))
        );
        assert_eq!(
            resolve_footer_legacy_timestamp_mode("+05:30"),
            LegacyTimestampMode::Utc,
            "Spark's raw TimeZone.getTimeZone(String) fallback treats bare offsets as GMT"
        );
        assert_eq!(
            resolve_footer_legacy_timestamp_mode("GMT+0530"),
            LegacyTimestampMode::FixedOffset(19_800)
        );

        let raw = -62_135_769_600_000_000;
        let offset = 19_800_i64 * 1_000_000;
        let array: ArrayRef =
            Arc::new(TimestampMicrosecondArray::from(vec![Some(raw)]).with_timezone("UTC"));
        let expected = rebase_julian_to_gregorian_micros(raw + offset) - offset;
        assert_eq!(
            rebase_array(&array, &spec, &path(&["ts"]))?
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            expected
        );

        let unknown = DateTimeRebaseSpec {
            timestamp_mode: Some(LegacyTimestampMode::Zone("america/los_angeles".into())),
            ..spec
        };
        let post_1900: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(LAST_SWITCH_JULIAN_MICROS), Some(0)])
                .with_timezone("UTC"),
        );
        assert_eq!(
            rebase_array(&post_1900, &unknown, &path(&["ts"]))?.to_data(),
            post_1900.to_data(),
            "an undecidable zone must not error when no value needs rebasing"
        );
        let error = rebase_array(&array, &unknown, &path(&["ts"]))
            .expect_err("case-mismatched region IDs must remain unknown");
        assert!(
            error
                .to_string()
                .contains("absent from Spark's rebase table")
        );
        Ok(())
    }

    #[test]
    fn java_short_ids_and_prefixed_offsets_follow_time_zone_defaults() {
        for (short, zone) in [
            ("PST", "America/Los_Angeles"),
            ("IST", "Asia/Kolkata"),
            ("JST", "Asia/Tokyo"),
        ] {
            assert_eq!(
                resolve_footer_legacy_timestamp_mode(short),
                LegacyTimestampMode::Zone(zone.to_string())
            );
        }
        assert_eq!(
            resolve_footer_legacy_timestamp_mode("EST"),
            LegacyTimestampMode::FixedOffset(-5 * 3_600)
        );
        assert_eq!(
            resolve_footer_legacy_timestamp_mode("MST"),
            LegacyTimestampMode::FixedOffset(-7 * 3_600)
        );
        assert_eq!(
            resolve_footer_legacy_timestamp_mode("HST"),
            LegacyTimestampMode::FixedOffset(-10 * 3_600)
        );
        for timezone in ["UTC+5", "UTC-05:30", "UT+5", "UT-05:30"] {
            assert_eq!(
                resolve_footer_legacy_timestamp_mode(timezone),
                LegacyTimestampMode::Utc,
                "raw TimeZone footer ID {timezone} must fall back to GMT"
            );
        }
        assert_eq!(
            resolve_session_legacy_timestamp_mode("UTC+5"),
            LegacyTimestampMode::FixedOffset(5 * 3_600)
        );
    }
}
