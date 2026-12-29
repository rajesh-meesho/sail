// SPDX-License-Identifier: Apache-2.0

//! Finds the columns of a Parquet file that Spark wrote in its legacy hybrid calendar, from the
//! footer keys that Spark reads in `DataSourceUtils.getRebaseSpec`.
//!
//! A file without `org.apache.spark.version` keeps its stored values. Spark reads such a file in
//! the mode of `spark.sql.parquet.datetimeRebaseModeInRead`, whose default keeps them in Spark 4
//! and fails on values before the calendars agree in Spark 3.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion::datasource::physical_plan::parquet::ParquetFileReaderFactory;
use datafusion::parquet::arrow::arrow_reader::ArrowReaderOptions;
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::parquet::basic::{
    ConvertedType, LogicalType, TimeUnit as ParquetTimeUnit, Type as PhysicalType,
};
use datafusion::parquet::errors::{ParquetError, Result};
use datafusion::parquet::file::metadata::{FileMetaData, KeyValue, ParquetMetaData};
use datafusion::parquet::file::statistics::Statistics;
use datafusion::parquet::schema::types::ColumnDescriptor;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_datasource::PartitionedFile;
use futures::future::BoxFuture;
use sail_common::utils::datetime::get_system_timezone;
use sail_common::utils::parquet::SPARK_VERSION_METADATA_KEY;
use sail_common_datafusion::spark_calendar::rebase::{LAST_SWITCH_DAY, LAST_SWITCH_MICROS};
use sail_common_datafusion::spark_calendar::{LegacyCalendarColumns, SPARK_CALENDAR_METADATA_KEY};

use super::reader::without_column_statistics;

const SPARK_LEGACY_DATETIME_METADATA_KEY: &str = "org.apache.spark.legacyDateTime";
const SPARK_LEGACY_INT96_METADATA_KEY: &str = "org.apache.spark.legacyINT96";
const SPARK_TIMEZONE_METADATA_KEY: &str = "org.apache.spark.timeZone";

/// Files written by Spark before this version store dates and INT64 timestamps in the hybrid
/// calendar.
const SPARK_DATETIME_REBASE_MIN_VERSION: &str = "3.0.0";
/// Files written by Spark before this version store INT96 timestamps in the hybrid calendar.
const SPARK_INT96_REBASE_MIN_VERSION: &str = "3.1.0";

/// Which values of a Parquet file Spark wrote in the hybrid calendar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkLegacyCalendar {
    /// Dates and INT64 timestamps adjusted to UTC.
    pub datetime: bool,
    pub int96: bool,
    /// The time zone of the local times of timestamps.
    pub time_zone: Option<String>,
}

impl SparkLegacyCalendar {
    /// Reads the footer keys as Spark does. A key without a value counts as missing, and a file
    /// without `org.apache.spark.version` is in the proleptic Gregorian calendar. The version is
    /// compared as a string, as in Spark.
    pub fn from_key_value_metadata(metadata: Option<&Vec<KeyValue>>) -> Option<Self> {
        let metadata = metadata?;
        let find = |key: &str| {
            metadata
                .iter()
                .find(|kv| kv.key == key)
                .and_then(|kv| kv.value.as_deref())
        };
        let version = find(SPARK_VERSION_METADATA_KEY)?;
        let datetime = version < SPARK_DATETIME_REBASE_MIN_VERSION
            || find(SPARK_LEGACY_DATETIME_METADATA_KEY).is_some();
        let int96 = version < SPARK_INT96_REBASE_MIN_VERSION
            || find(SPARK_LEGACY_INT96_METADATA_KEY).is_some();
        (datetime || int96).then(|| Self {
            datetime,
            int96,
            time_zone: find(SPARK_TIMEZONE_METADATA_KEY).map(str::to_string),
        })
    }
}

/// The kind of a leaf column whose values Spark rebases when it reads the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegacyLeaf {
    Date,
    Int96,
    /// An INT64 timestamp adjusted to UTC, in milliseconds or microseconds.
    Timestamp(ParquetTimeUnit),
}

impl LegacyLeaf {
    fn of(column: &ColumnDescriptor, calendar: &SparkLegacyCalendar) -> Option<Self> {
        match column.physical_type() {
            PhysicalType::INT96 if calendar.int96 => Some(Self::Int96),
            PhysicalType::INT32 if calendar.datetime => {
                let date = matches!(column.logical_type_ref(), Some(LogicalType::Date))
                    || column.converted_type() == ConvertedType::DATE;
                date.then_some(Self::Date)
            }
            PhysicalType::INT64 if calendar.datetime => match column.logical_type_ref() {
                Some(LogicalType::Timestamp(timestamp))
                    if timestamp.is_adjusted_to_u_t_c
                        && matches!(
                            timestamp.unit,
                            ParquetTimeUnit::MILLIS | ParquetTimeUnit::MICROS
                        ) =>
                {
                    Some(Self::Timestamp(timestamp.unit))
                }
                Some(_) => None,
                None => match column.converted_type() {
                    ConvertedType::TIMESTAMP_MILLIS => {
                        Some(Self::Timestamp(ParquetTimeUnit::MILLIS))
                    }
                    ConvertedType::TIMESTAMP_MICROS => {
                        Some(Self::Timestamp(ParquetTimeUnit::MICROS))
                    }
                    _ => None,
                },
            },
            _ => None,
        }
    }

    /// Whether the column chunk may have values that the rebase changes. INT96 statistics have
    /// no defined order, so INT96 chunks are always rebased.
    fn may_change(&self, statistics: Option<&Statistics>) -> bool {
        match (self, statistics) {
            (Self::Date, Some(Statistics::Int32(statistics))) => statistics
                .min_opt()
                .is_none_or(|min| *min < LAST_SWITCH_DAY),
            (Self::Timestamp(unit), Some(Statistics::Int64(statistics))) => {
                let last_switch = match unit {
                    ParquetTimeUnit::MILLIS => LAST_SWITCH_MICROS / 1_000,
                    _ => LAST_SWITCH_MICROS,
                };
                statistics.min_opt().is_none_or(|min| *min < last_switch)
            }
            _ => true,
        }
    }
}

/// The top-level columns whose dates or timestamps Spark would rebase, and the indices of their
/// leaves to rebase. Leaves whose statistics show no value before the calendars agree are left
/// out. Returns `None` if no column is rebased.
pub fn spark_legacy_calendar_columns(
    metadata: &ParquetMetaData,
) -> Option<(LegacyCalendarColumns, Vec<usize>)> {
    let file_metadata = metadata.file_metadata();
    let calendar =
        SparkLegacyCalendar::from_key_value_metadata(file_metadata.key_value_metadata())?;
    let schema = file_metadata.schema_descr();
    let mut leaves = vec![];
    let mut columns = LegacyCalendarColumns::default();
    for (index, column) in schema.columns().iter().enumerate() {
        let Some(leaf) = LegacyLeaf::of(column, &calendar) else {
            continue;
        };
        let may_change = metadata
            .row_groups()
            .iter()
            .any(|group| leaf.may_change(group.column(index).statistics()));
        if !may_change {
            continue;
        }
        leaves.push(index);
        let name = schema.get_column_root(index).name().to_string();
        let names = match leaf {
            LegacyLeaf::Date => &mut columns.date_columns,
            LegacyLeaf::Int96 | LegacyLeaf::Timestamp(_) => &mut columns.timestamp_columns,
        };
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if leaves.is_empty() {
        return None;
    }
    columns.time_zone = match calendar.time_zone {
        Some(time_zone) => time_zone,
        // Spark uses the default time zone of the JVM.
        None => get_system_timezone().unwrap_or_else(|_| "GMT".to_string()),
    };
    Some((columns, leaves))
}

/// Records the [`spark_legacy_calendar_columns`] of a file in its footer key-value metadata,
/// under [`SPARK_CALENDAR_METADATA_KEY`], and drops the statistics, column index and bloom
/// filter of their leaves, whose bounds are in the hybrid calendar.
pub fn mark_spark_legacy_calendar(metadata: Arc<ParquetMetaData>) -> Result<Arc<ParquetMetaData>> {
    let Some((columns, leaves)) = spark_legacy_calendar_columns(&metadata) else {
        return Ok(metadata);
    };
    let file_metadata = metadata.file_metadata();
    let value = columns
        .encode()
        .map_err(|e| ParquetError::General(e.to_string()))?;
    let mut key_value_metadata = file_metadata
        .key_value_metadata()
        .cloned()
        .unwrap_or_default();
    key_value_metadata.retain(|kv| kv.key != SPARK_CALENDAR_METADATA_KEY);
    key_value_metadata.push(KeyValue::new(
        SPARK_CALENDAR_METADATA_KEY.to_string(),
        value,
    ));
    let file_metadata = FileMetaData::new(
        file_metadata.version(),
        file_metadata.num_rows(),
        file_metadata.created_by().map(str::to_string),
        Some(key_value_metadata),
        file_metadata.schema_descr_ptr(),
        file_metadata.column_orders().cloned(),
    );
    without_column_statistics(&metadata, file_metadata, &leaves)
}

/// Wraps an inner `ParquetFileReaderFactory`, applying [`mark_spark_legacy_calendar`] to the
/// metadata of each file.
#[derive(Debug)]
pub struct SparkCalendarParquetReaderFactory(pub Arc<dyn ParquetFileReaderFactory>);

impl ParquetFileReaderFactory for SparkCalendarParquetReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        let inner = self
            .0
            .create_reader(partition_index, file, metadata_size_hint, metrics)?;
        Ok(Box::new(SparkCalendarParquetReader { inner }))
    }
}

struct SparkCalendarParquetReader {
    inner: Box<dyn AsyncFileReader + Send>,
}

impl AsyncFileReader for SparkCalendarParquetReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
        self.inner.get_bytes(range)
    }

    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, Result<Vec<Bytes>>> {
        self.inner.get_byte_ranges(ranges)
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
        Box::pin(async move {
            let metadata = self.inner.get_metadata(options).await?;
            mark_spark_legacy_calendar(metadata)
        })
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{
        ArrayRef, Date32Array, RecordBatch, StructArray, TimestampMicrosecondArray,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, TimeUnit};
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::parquet::file::metadata::ParquetMetaDataReader;
    use datafusion::parquet::file::properties::WriterProperties;

    use super::*;

    fn footer(keys: &[(&str, &str)]) -> Vec<KeyValue> {
        keys.iter()
            .map(|(key, value)| KeyValue::new(key.to_string(), value.to_string()))
            .collect()
    }

    #[test]
    fn the_footer_rule_follows_spark() {
        let rule = |keys: &[(&str, &str)]| {
            SparkLegacyCalendar::from_key_value_metadata(Some(&footer(keys)))
                .map(|calendar| (calendar.datetime, calendar.int96))
        };
        let version = SPARK_VERSION_METADATA_KEY;
        assert_eq!(rule(&[]), None);
        assert_eq!(rule(&[(SPARK_LEGACY_DATETIME_METADATA_KEY, "")]), None);
        assert_eq!(rule(&[(version, "2.4.8")]), Some((true, true)));
        assert_eq!(rule(&[(version, "3.0.3")]), Some((false, true)));
        assert_eq!(rule(&[(version, "3.5.4")]), None);
        assert_eq!(
            rule(&[(version, "3.5.4"), (SPARK_LEGACY_DATETIME_METADATA_KEY, "")]),
            Some((true, false))
        );
        assert_eq!(
            rule(&[(version, "3.5.4"), (SPARK_LEGACY_INT96_METADATA_KEY, "")]),
            Some((false, true))
        );
        // A key without a value counts as missing, as in the footer map that Spark reads.
        let without_value = |key: &str| KeyValue {
            key: key.to_string(),
            value: None,
        };
        assert_eq!(
            SparkLegacyCalendar::from_key_value_metadata(Some(&vec![without_value(version)])),
            None
        );
        let mut keys = footer(&[(version, "3.5.4")]);
        keys.push(without_value(SPARK_LEGACY_INT96_METADATA_KEY));
        assert_eq!(
            SparkLegacyCalendar::from_key_value_metadata(Some(&keys)),
            None
        );
        let calendar = SparkLegacyCalendar::from_key_value_metadata(Some(&footer(&[
            (version, "2.4.8"),
            (SPARK_TIMEZONE_METADATA_KEY, "IST"),
        ])));
        assert_eq!(
            calendar.and_then(|calendar| calendar.time_zone),
            Some("IST".to_string())
        );
    }

    /// Writes dates and timestamps with the footer keys of Spark 3.5 in the legacy rebase mode.
    fn write_legacy_file(dates: Vec<i32>) -> Result<Arc<ParquetMetaData>> {
        let timestamp = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        let nested = Fields::from(vec![Field::new("d", DataType::Date32, true)]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("d", DataType::Date32, true),
            Field::new("modern", DataType::Date32, true),
            Field::new("t", timestamp.clone(), true),
            Field::new(
                "ntz",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            ),
            Field::new("s", DataType::Struct(nested.clone()), true),
        ]));
        let ancient_micros = i64::from(dates[0]) * 86_400_000_000;
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Date32Array::from(dates.clone())),
            Arc::new(Date32Array::from(vec![0; dates.len()])),
            Arc::new(
                TimestampMicrosecondArray::from(vec![ancient_micros; dates.len()])
                    .with_timezone("UTC"),
            ),
            Arc::new(TimestampMicrosecondArray::from(vec![
                ancient_micros;
                dates.len()
            ])),
            Arc::new(StructArray::try_new(
                nested,
                vec![Arc::new(Date32Array::from(dates.clone()))],
                None,
            )?),
        ];
        let properties = WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_key_value_metadata(Some(footer(&[
                (SPARK_VERSION_METADATA_KEY, "3.5.4"),
                (SPARK_LEGACY_DATETIME_METADATA_KEY, ""),
                (SPARK_LEGACY_INT96_METADATA_KEY, ""),
                (SPARK_TIMEZONE_METADATA_KEY, "Asia/Kolkata"),
            ])))
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(properties))?;
        writer.write(&RecordBatch::try_new(schema, columns)?)?;
        let bytes = Bytes::from(writer.into_inner()?);
        Ok(Arc::new(
            ParquetMetaDataReader::new().parse_and_finish(&bytes)?,
        ))
    }

    fn recorded_columns(metadata: &ParquetMetaData) -> Result<Option<LegacyCalendarColumns>> {
        metadata
            .file_metadata()
            .key_value_metadata()
            .into_iter()
            .flatten()
            .find(|kv| kv.key == SPARK_CALENDAR_METADATA_KEY)
            .and_then(|kv| kv.value.as_deref())
            .map(|value| {
                serde_json::from_str(value).map_err(|e| ParquetError::General(e.to_string()))
            })
            .transpose()
    }

    #[test]
    fn columns_with_ancient_values_are_recorded_without_statistics() -> Result<()> {
        let metadata = mark_spark_legacy_calendar(write_legacy_file(vec![-354280, 0])?)?;
        assert_eq!(
            recorded_columns(&metadata)?,
            Some(LegacyCalendarColumns {
                time_zone: "Asia/Kolkata".to_string(),
                date_columns: vec!["d".to_string(), "s".to_string()],
                timestamp_columns: vec!["t".to_string()],
            })
        );
        let group = metadata.row_group(0);
        for (index, rebased) in [(0, true), (1, false), (2, true), (3, false), (4, true)] {
            let chunk = group.column(index);
            assert_eq!(chunk.statistics().is_none(), rebased, "{index}");
            assert_eq!(chunk.bloom_filter_offset().is_none(), rebased, "{index}");
        }
        Ok(())
    }

    #[test]
    fn files_without_ancient_values_are_unchanged() -> Result<()> {
        let metadata = write_legacy_file(vec![0, 1])?;
        let marked = mark_spark_legacy_calendar(Arc::clone(&metadata))?;
        // INT64 timestamps from 1970 on and dates from 1970 on need no rebase.
        assert!(Arc::ptr_eq(&metadata, &marked));
        Ok(())
    }
}
