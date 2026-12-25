// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use chrono::{FixedOffset, NaiveDate, NaiveDateTime, Offset, TimeZone};
use datafusion::arrow::array::{
    Array, Date32Array, Date64Array, StringArray, StringBuilder, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray,
};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, TimeUnit};
use datafusion::arrow::temporal_conversions::{
    as_datetime, date32_to_datetime, date64_to_datetime,
};
use datafusion_common::cast::{as_large_string_array, as_string_array, as_string_view_array};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use sail_common_datafusion::utils::datetime::SparkZone;
use sail_common_datafusion::utils::items::ItemTaker;

use crate::scalar::datetime::timestamp::TimestampParser;
use crate::scalar::datetime::utils::format::{
    DateTimeFormat, DateTimeFormatInput, TimePrecision, TimeZoneDisplay, TimestampKind,
};

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DateFormat {
    session_timezone: Arc<str>,
    nullable: bool,
    signature: Signature,
}

impl DateFormat {
    pub fn new(session_timezone: Arc<str>) -> Self {
        Self {
            session_timezone,
            nullable: false,
            signature: Signature::variadic_any(Volatility::Immutable),
        }
    }

    pub fn new_nullable(session_timezone: Arc<str>) -> Self {
        Self {
            nullable: true,
            ..Self::new(session_timezone)
        }
    }

    pub fn session_timezone(&self) -> &str {
        &self.session_timezone
    }

    pub fn nullable(&self) -> bool {
        self.nullable
    }
}

impl ScalarUDFImpl for DateFormat {
    fn name(&self) -> &str {
        "spark_date_format"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [timestamp_field, format_field] = take_function_args(self.name(), args.arg_fields)?;
        // Spark casts string input to Timestamp before `DateFormatClass` (`Cast.forceNullable = true`).
        // Sail parses string input internally and returns NULL on unparseable strings.
        // `from_unixtime` uses `DateFormat::new_nullable`, matching Spark's `FromUnixTime`
        // (`override def nullable: Boolean = true`).
        let nullable = self.nullable
            || matches!(
                timestamp_field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
            )
            || timestamp_field.is_nullable()
            || format_field.is_nullable()
            || format_field.data_type().is_null();
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, nullable)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs { args, .. } = args;
        if args.len() != 2 {
            return exec_err!("spark_date_format requires 2 arguments");
        }
        let (timestamp_arg, format_arg) = args.two()?;

        // Spark formats instants and parsed strings in the session time zone.
        let timezone = match timestamp_arg.data_type() {
            DataType::Timestamp(_, Some(_))
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View => Some(&self.session_timezone),
            _ => None,
        };

        match (timestamp_arg, format_arg) {
            (ColumnarValue::Array(array), ColumnarValue::Scalar(scalar)) => {
                let format_str = match scalar.try_as_str().flatten() {
                    Some(s) => s,
                    None => return Ok(null_string_array(array.len())),
                };

                let format = DateTimeFormat::for_formatting(format_str)?;

                let result: StringArray = match array.data_type() {
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                        format_string_array_as_timestamp(&array, &self.session_timezone, &format)?
                    }
                    DataType::Date32 => format_date32_array(&array, &format)?,
                    DataType::Date64 => format_date64_array(&array, &format)?,
                    DataType::Timestamp(TimeUnit::Microsecond, _) => {
                        format_timestamp_array_microsecond(&array, timezone, &format)?
                    }
                    DataType::Timestamp(TimeUnit::Millisecond, _) => {
                        format_timestamp_array_millisecond(&array, timezone, &format)?
                    }
                    DataType::Timestamp(TimeUnit::Second, _) => {
                        format_timestamp_array_second(&array, timezone, &format)?
                    }
                    DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                        format_timestamp_array_nanosecond(&array, timezone, &format)?
                    }
                    _ => {
                        return exec_err!(
                            "spark_date_format: expected date or timestamp array, got {:?}",
                            array.data_type()
                        );
                    }
                };

                Ok(ColumnarValue::Array(Arc::new(result)))
            }
            (ColumnarValue::Array(timestamp_array), ColumnarValue::Array(format_array)) => {
                format_timestamp_array_dynamic(&timestamp_array, &format_array, timezone)
            }
            (ColumnarValue::Scalar(scalar), ColumnarValue::Scalar(format_scalar)) => {
                let format_str = match format_scalar.try_as_str().flatten() {
                    Some(s) => s,
                    None => return Ok(ColumnarValue::Scalar(ScalarValue::Utf8(None))),
                };

                let format = DateTimeFormat::for_formatting(format_str)?;

                let result = match scalar {
                    ScalarValue::Utf8(Some(value))
                    | ScalarValue::LargeUtf8(Some(value))
                    | ScalarValue::Utf8View(Some(value)) => {
                        let parser = TimestampParser::Ltz {
                            default_timezone: self.session_timezone.to_string(),
                        };
                        let micros = parse_timestamp_string(&parser, &value);
                        match micros {
                            Some(micros) => format_timestamp_value(
                                micros,
                                &TimeUnit::Microsecond,
                                Some(&self.session_timezone),
                                &format,
                            )?,
                            None => return Ok(ColumnarValue::Scalar(ScalarValue::Utf8(None))),
                        }
                    }
                    ScalarValue::TimestampMicrosecond(Some(value), _) => {
                        format_timestamp_value(value, &TimeUnit::Microsecond, timezone, &format)?
                    }
                    ScalarValue::TimestampMillisecond(Some(value), _) => {
                        format_timestamp_value(value, &TimeUnit::Millisecond, timezone, &format)?
                    }
                    ScalarValue::TimestampSecond(Some(value), _) => {
                        format_timestamp_value(value, &TimeUnit::Second, timezone, &format)?
                    }
                    ScalarValue::TimestampNanosecond(Some(value), _) => {
                        format_timestamp_value(value, &TimeUnit::Nanosecond, timezone, &format)?
                    }
                    ScalarValue::Date32(Some(value)) => format_date32_value(value, &format)?,
                    ScalarValue::Date64(Some(value)) => format_date64_value(value, &format)?,
                    ScalarValue::Utf8(None)
                    | ScalarValue::LargeUtf8(None)
                    | ScalarValue::Utf8View(None)
                    | ScalarValue::TimestampMicrosecond(None, _)
                    | ScalarValue::TimestampMillisecond(None, _)
                    | ScalarValue::TimestampSecond(None, _)
                    | ScalarValue::TimestampNanosecond(None, _)
                    | ScalarValue::Date32(None)
                    | ScalarValue::Date64(None) => {
                        return Ok(ColumnarValue::Scalar(ScalarValue::Utf8(None)));
                    }
                    _ => {
                        return exec_err!(
                            "spark_date_format: expected timestamp scalar, got {:?}",
                            scalar
                        );
                    }
                };

                Ok(ColumnarValue::Scalar(ScalarValue::Utf8(Some(result))))
            }
            (ColumnarValue::Scalar(scalar), ColumnarValue::Array(format_array)) => {
                let (timestamps, formats) = ColumnarValue::values_to_arrays(&[
                    ColumnarValue::Scalar(scalar),
                    ColumnarValue::Array(format_array),
                ])?
                .two()?;
                format_timestamp_array_dynamic(&timestamps, &formats, timezone)
            }
        }
    }
}

fn null_string_array(len: usize) -> ColumnarValue {
    ColumnarValue::Array(Arc::new(StringArray::from(vec![
        Option::<String>::None;
        len
    ])))
}

/// Reads a string as a TIMESTAMP in microseconds since the epoch, as Spark casts the string
/// argument of `date_format`. Text that is not a timestamp gives `None`.
fn parse_timestamp_string(parser: &TimestampParser, value: &str) -> Option<i64> {
    parser.parse_unformatted(value).ok()
}

/// Parse a string array to a TimestampMicrosecondArray.
fn parse_string_array_to_timestamp(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    timezone: &str,
) -> Result<TimestampMicrosecondArray> {
    let mut builder = TimestampMicrosecondArray::builder(array.len());
    let parser = TimestampParser::Ltz {
        default_timezone: timezone.to_string(),
    };

    match array.data_type() {
        DataType::Utf8 => {
            let string_array = as_string_array(array)?;
            for value in string_array.iter() {
                match value {
                    Some(v) => match parse_timestamp_string(&parser, v) {
                        Some(micros) => builder.append_value(micros),
                        None => builder.append_null(),
                    },
                    None => builder.append_null(),
                }
            }
        }
        DataType::LargeUtf8 => {
            let string_array = as_large_string_array(array)?;
            for value in string_array.iter() {
                match value {
                    Some(v) => match parse_timestamp_string(&parser, v) {
                        Some(micros) => builder.append_value(micros),
                        None => builder.append_null(),
                    },
                    None => builder.append_null(),
                }
            }
        }
        DataType::Utf8View => {
            let string_array = as_string_view_array(array)?;
            for value in string_array.iter() {
                match value {
                    Some(v) => match parse_timestamp_string(&parser, v) {
                        Some(micros) => builder.append_value(micros),
                        None => builder.append_null(),
                    },
                    None => builder.append_null(),
                }
            }
        }
        _ => {
            return exec_err!(
                "parse_string_array_to_timestamp: expected string array, got {:?}",
                array.data_type()
            );
        }
    }

    Ok(builder.finish())
}

/// Format a string array by first parsing strings as timestamps, then formatting.
fn format_string_array_as_timestamp(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    timezone: &str,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let timestamp_array = parse_string_array_to_timestamp(array, timezone)?;
    let tz: Arc<str> = Arc::from(timezone);
    let timestamp_array: Arc<dyn datafusion::arrow::array::Array> = Arc::new(timestamp_array);
    format_timestamp_array_microsecond(&timestamp_array, Some(&tz), format)
}

fn format_timestamp_array_dynamic(
    timestamp_array: &Arc<dyn datafusion::arrow::array::Array>,
    format_array: &Arc<dyn datafusion::arrow::array::Array>,
    tz: Option<&Arc<str>>,
) -> Result<ColumnarValue> {
    if timestamp_array.len() != format_array.len() {
        return exec_err!(
            "spark_date_format: timestamp and format arrays must have the same length"
        );
    }
    let mut cache = HashMap::<String, DateTimeFormat>::new();
    let result = match format_array.data_type() {
        DataType::Utf8 => {
            let formats = as_string_array(format_array)?;
            format_timestamp_array_with_formats(timestamp_array, formats.iter(), tz, &mut cache)?
        }
        DataType::LargeUtf8 => {
            let formats = as_large_string_array(format_array)?;
            format_timestamp_array_with_formats(timestamp_array, formats.iter(), tz, &mut cache)?
        }
        DataType::Utf8View => {
            let formats = as_string_view_array(format_array)?;
            format_timestamp_array_with_formats(timestamp_array, formats.iter(), tz, &mut cache)?
        }
        _ => return exec_err!("spark_date_format: expected string array for format argument"),
    };
    Ok(ColumnarValue::Array(Arc::new(result)))
}

fn format_timestamp_array_with_formats<'f>(
    timestamp_array: &Arc<dyn datafusion::arrow::array::Array>,
    formats: impl Iterator<Item = Option<&'f str>>,
    tz: Option<&Arc<str>>,
    cache: &mut HashMap<String, DateTimeFormat>,
) -> Result<StringArray> {
    match timestamp_array.data_type() {
        DataType::Date32 => {
            let values = timestamp_array
                .as_any()
                .downcast_ref::<Date32Array>()
                .ok_or_else(|| {
                    exec_datafusion_err!("spark_date_format: failed to downcast to Date32Array")
                })?;
            format_date32_values(values.iter(), formats, cache)
        }
        DataType::Date64 => {
            let values = timestamp_array
                .as_any()
                .downcast_ref::<Date64Array>()
                .ok_or_else(|| {
                    exec_datafusion_err!("spark_date_format: failed to downcast to Date64Array")
                })?;
            format_date64_values(values.iter(), formats, cache)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            let values = timestamp_array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "spark_date_format: failed to downcast to TimestampMicrosecondArray"
                    )
                })?;
            format_timestamp_values(values.iter(), formats, &TimeUnit::Microsecond, tz, cache)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            let values = timestamp_array
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "spark_date_format: failed to downcast to TimestampMillisecondArray"
                    )
                })?;
            format_timestamp_values(values.iter(), formats, &TimeUnit::Millisecond, tz, cache)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            let values = timestamp_array
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "spark_date_format: failed to downcast to TimestampSecondArray"
                    )
                })?;
            format_timestamp_values(values.iter(), formats, &TimeUnit::Second, tz, cache)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            let values = timestamp_array
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "spark_date_format: failed to downcast to TimestampNanosecondArray"
                    )
                })?;
            format_timestamp_values(values.iter(), formats, &TimeUnit::Nanosecond, tz, cache)
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            // Handle string arrays by parsing them as timestamps
            let tz_str = tz.map(|s| s.as_ref()).unwrap_or_else(|| {
                // This shouldn't happen in practice since we always pass a timezone
                // from the caller, but we provide a fallback
                "UTC"
            });
            let timestamp_array = parse_string_array_to_timestamp(timestamp_array, tz_str)?;
            let timestamp_array: Arc<dyn datafusion::arrow::array::Array> =
                Arc::new(timestamp_array);
            // Recursively call with the parsed timestamp array
            format_timestamp_array_with_formats(&timestamp_array, formats, tz, cache)
        }
        _ => exec_err!(
            "spark_date_format: expected date or timestamp array, got {:?}",
            timestamp_array.data_type()
        ),
    }
}

fn format_date32_values<'v, 'f>(
    values: impl Iterator<Item = Option<i32>>,
    formats: impl Iterator<Item = Option<&'f str>>,
    cache: &mut HashMap<String, DateTimeFormat>,
) -> Result<StringArray> {
    values
        .zip(formats)
        .map(|(value, format)| match (value, format) {
            (Some(value), Some(format)) => {
                let format = get_or_parse_format(cache, format)?;
                format_date32_value(value, format).map(Some)
            }
            _ => Ok(None),
        })
        .collect::<Result<StringArray>>()
}

fn format_date64_values<'v, 'f>(
    values: impl Iterator<Item = Option<i64>>,
    formats: impl Iterator<Item = Option<&'f str>>,
    cache: &mut HashMap<String, DateTimeFormat>,
) -> Result<StringArray> {
    values
        .zip(formats)
        .map(|(value, format)| match (value, format) {
            (Some(value), Some(format)) => {
                let format = get_or_parse_format(cache, format)?;
                format_date64_value(value, format).map(Some)
            }
            _ => Ok(None),
        })
        .collect::<Result<StringArray>>()
}

fn format_timestamp_values<'v, 'f>(
    values: impl Iterator<Item = Option<i64>>,
    formats: impl Iterator<Item = Option<&'f str>>,
    time_unit: &TimeUnit,
    tz: Option<&Arc<str>>,
    cache: &mut HashMap<String, DateTimeFormat>,
) -> Result<StringArray> {
    let zone = parse_zone(tz)?;
    values
        .zip(formats)
        .map(|(value, format)| match (value, format) {
            (Some(value), Some(format)) => {
                let format = get_or_parse_format(cache, format)?;
                format_timestamp_in_zone(value, time_unit, zone.as_ref(), format).map(Some)
            }
            _ => Ok(None),
        })
        .collect::<Result<StringArray>>()
}

fn get_or_parse_format<'a>(
    cache: &'a mut HashMap<String, DateTimeFormat>,
    pattern: &str,
) -> Result<&'a DateTimeFormat> {
    if !cache.contains_key(pattern) {
        cache.insert(
            pattern.to_string(),
            DateTimeFormat::for_formatting(pattern)?,
        );
    }
    cache
        .get(pattern)
        .ok_or_else(|| exec_datafusion_err!("spark_date_format: missing format {pattern}"))
}

pub(crate) fn format_timestamp_value(
    value: i64,
    time_unit: &TimeUnit,
    tz: Option<&Arc<str>>,
    format: &DateTimeFormat,
) -> Result<String> {
    let zone = parse_zone(tz)?;
    format_timestamp_in_zone(value, time_unit, zone.as_ref(), format)
}

/// A time zone name with its parsed zone, parsed once for all the values of an array.
type ZoneArg<'a> = (&'a str, SparkZone);

fn parse_zone(tz: Option<&Arc<str>>) -> Result<Option<ZoneArg<'_>>> {
    tz.map(|name| Ok((name.as_ref(), SparkZone::parse(name)?)))
        .transpose()
}

fn format_timestamp_in_zone(
    value: i64,
    time_unit: &TimeUnit,
    zone: Option<&ZoneArg<'_>>,
    format: &DateTimeFormat,
) -> Result<String> {
    let (datetime, offset) = to_local(value, time_unit, zone)?;
    let mut output = String::new();
    format_local_into(datetime, offset, zone, format, &mut output)?;
    Ok(output)
}

/// The wall-clock time of a timestamp in the zone, and the offset of the zone at that instant.
fn to_local(
    value: i64,
    time_unit: &TimeUnit,
    zone: Option<&ZoneArg<'_>>,
) -> Result<(NaiveDateTime, Option<FixedOffset>)> {
    let naive_datetime = match time_unit {
        TimeUnit::Microsecond => {
            as_datetime::<datafusion::arrow::datatypes::TimestampMicrosecondType>(value)
        }
        TimeUnit::Millisecond => {
            as_datetime::<datafusion::arrow::datatypes::TimestampMillisecondType>(value)
        }
        TimeUnit::Second => as_datetime::<datafusion::arrow::datatypes::TimestampSecondType>(value),
        TimeUnit::Nanosecond => {
            as_datetime::<datafusion::arrow::datatypes::TimestampNanosecondType>(value)
        }
    }
    .ok_or_else(|| {
        exec_datafusion_err!(
            "spark_date_format: cannot convert timestamp value {} to datetime",
            value
        )
    })?;
    let Some((_, zone)) = zone else {
        return Ok((naive_datetime, None));
    };
    let offset = match zone {
        SparkZone::Fixed(offset) => *offset,
        SparkZone::Named(zone) => zone.offset_from_utc_datetime(&naive_datetime).fix(),
    };
    // The wall-clock time can be out of Chrono's range near its limits.
    let datetime = naive_datetime.checked_add_offset(offset).ok_or_else(|| {
        exec_datafusion_err!(
            "spark_date_format: cannot convert timestamp value {} to datetime",
            value
        )
    })?;
    Ok((datetime, Some(offset)))
}

/// Appends a wall-clock time with the offset and name of its zone, if any.
fn format_local_into(
    datetime: NaiveDateTime,
    offset: Option<FixedOffset>,
    zone: Option<&ZoneArg<'_>>,
    format: &DateTimeFormat,
    output: &mut String,
) -> Result<()> {
    let name = zone.map(|(name, _)| *name);
    format.format_into(
        DateTimeFormatInput {
            datetime,
            timezone: offset.map(|offset| TimeZoneDisplay { offset, name }),
            zone_id: name,
            timestamp_kind: TimestampKind::Normal,
            precision: TimePrecision::Microsecond,
        },
        output,
    )
}

/// Formats the values into a string array through one reused buffer. When the text depends
/// only on the local date, a value on the same day as the previous value reuses its text.
fn format_array<T>(
    values: impl Iterator<Item = Option<T>>,
    len: usize,
    zone: Option<&ZoneArg<'_>>,
    format: &DateTimeFormat,
    mut to_local: impl FnMut(T) -> Result<(NaiveDateTime, Option<FixedOffset>)>,
) -> Result<StringArray> {
    let by_date = format.depends_only_on_date();
    let mut builder = StringBuilder::with_capacity(len, len.saturating_mul(16));
    let mut text = String::new();
    let mut last_date: Option<NaiveDate> = None;
    for value in values {
        let Some(value) = value else {
            builder.append_null();
            continue;
        };
        let (datetime, offset) = to_local(value)?;
        if !by_date || last_date != Some(datetime.date()) {
            text.clear();
            format_local_into(datetime, offset, zone, format, &mut text)?;
            last_date = by_date.then(|| datetime.date());
        }
        builder.append_value(&text);
    }
    Ok(builder.finish())
}

fn format_date32_value(value: i32, format: &DateTimeFormat) -> Result<String> {
    let datetime = date32_to_datetime(value).ok_or_else(|| {
        exec_datafusion_err!("spark_date_format: cannot convert date32 value {value} to datetime")
    })?;
    format.format(DateTimeFormatInput {
        datetime,
        timezone: None,
        zone_id: None,
        timestamp_kind: TimestampKind::Normal,
        precision: TimePrecision::Microsecond,
    })
}

fn format_date64_value(value: i64, format: &DateTimeFormat) -> Result<String> {
    let datetime = date64_to_datetime(value).ok_or_else(|| {
        exec_datafusion_err!("spark_date_format: cannot convert date64 value {value} to datetime")
    })?;
    format.format(DateTimeFormatInput {
        datetime,
        timezone: None,
        zone_id: None,
        timestamp_kind: TimestampKind::Normal,
        precision: TimePrecision::Microsecond,
    })
}

fn format_date32_array(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let date_array = array
        .as_any()
        .downcast_ref::<Date32Array>()
        .ok_or_else(|| {
            exec_datafusion_err!("spark_date_format: failed to downcast to Date32Array")
        })?;

    format_array(date_array.iter(), date_array.len(), None, format, |value| {
        let datetime = date32_to_datetime(value).ok_or_else(|| {
            exec_datafusion_err!(
                "spark_date_format: cannot convert date32 value {value} to datetime"
            )
        })?;
        Ok((datetime, None))
    })
}

fn format_date64_array(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let date_array = array
        .as_any()
        .downcast_ref::<Date64Array>()
        .ok_or_else(|| {
            exec_datafusion_err!("spark_date_format: failed to downcast to Date64Array")
        })?;

    format_array(date_array.iter(), date_array.len(), None, format, |value| {
        let datetime = date64_to_datetime(value).ok_or_else(|| {
            exec_datafusion_err!(
                "spark_date_format: cannot convert date64 value {value} to datetime"
            )
        })?;
        Ok((datetime, None))
    })
}

fn format_timestamp_array_microsecond(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    tz: Option<&Arc<str>>,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let ts_array = array
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .ok_or_else(|| {
            exec_datafusion_err!(
                "spark_date_format: failed to downcast to TimestampMicrosecondArray"
            )
        })?;

    let zone = parse_zone(tz)?;
    format_array(
        ts_array.iter(),
        ts_array.len(),
        zone.as_ref(),
        format,
        |value| to_local(value, &TimeUnit::Microsecond, zone.as_ref()),
    )
}

fn format_timestamp_array_millisecond(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    tz: Option<&Arc<str>>,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let ts_array = array
        .as_any()
        .downcast_ref::<TimestampMillisecondArray>()
        .ok_or_else(|| {
            exec_datafusion_err!(
                "spark_date_format: failed to downcast to TimestampMillisecondArray"
            )
        })?;

    let zone = parse_zone(tz)?;
    format_array(
        ts_array.iter(),
        ts_array.len(),
        zone.as_ref(),
        format,
        |value| to_local(value, &TimeUnit::Millisecond, zone.as_ref()),
    )
}

fn format_timestamp_array_second(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    tz: Option<&Arc<str>>,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let ts_array = array
        .as_any()
        .downcast_ref::<TimestampSecondArray>()
        .ok_or_else(|| {
            exec_datafusion_err!("spark_date_format: failed to downcast to TimestampSecondArray")
        })?;

    let zone = parse_zone(tz)?;
    format_array(
        ts_array.iter(),
        ts_array.len(),
        zone.as_ref(),
        format,
        |value| to_local(value, &TimeUnit::Second, zone.as_ref()),
    )
}

fn format_timestamp_array_nanosecond(
    array: &Arc<dyn datafusion::arrow::array::Array>,
    tz: Option<&Arc<str>>,
    format: &DateTimeFormat,
) -> Result<StringArray> {
    let ts_array = array
        .as_any()
        .downcast_ref::<TimestampNanosecondArray>()
        .ok_or_else(|| {
            exec_datafusion_err!(
                "spark_date_format: failed to downcast to TimestampNanosecondArray"
            )
        })?;

    let zone = parse_zone(tz)?;
    format_array(
        ts_array.iter(),
        ts_array.len(),
        zone.as_ref(),
        format,
        |value| to_local(value, &TimeUnit::Nanosecond, zone.as_ref()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_timestamp_value_wall_clock_out_of_range() -> Result<()> {
        let format = DateTimeFormat::for_formatting("yyyy-MM-dd HH:mm")?;
        // +262142-12-31 23:59:59.999999 UTC, the last instant Chrono represents.
        let value = 8_210_266_876_799_999_999;
        let los_angeles: Arc<str> = Arc::from("America/Los_Angeles");
        assert_eq!(
            format_timestamp_value(value, &TimeUnit::Microsecond, Some(&los_angeles), &format)?,
            "262142-12-31 15:59"
        );
        // The wall-clock time is past Chrono's range, which is an error rather than a panic.
        let shanghai: Arc<str> = Arc::from("Asia/Shanghai");
        assert!(
            format_timestamp_value(value, &TimeUnit::Microsecond, Some(&shanghai), &format)
                .is_err()
        );
        Ok(())
    }
}
