// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use datafusion::arrow::array::{Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::catalog::Session;
use datafusion::common::runtime::SpawnedTask;
use datafusion::datasource::file_format::csv::CsvFormat;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::dml::InsertOp;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan};
use datafusion_common::config::CsvOptions;
use datafusion_common::parsers::CsvQuoteStyle;
use datafusion_common::{DataFusionError, Result, not_impl_err};
use datafusion_datasource::display::FileGroupDisplay;
use datafusion_datasource::file_format::FileFormat;
use datafusion_datasource::file_sink_config::{FileSink, FileSinkConfig};
use datafusion_datasource::sink::{DataSink, DataSinkExec};
use datafusion_datasource::write::BatchSerializer;
use datafusion_datasource::write::demux::DemuxedStreamReceiver;
use datafusion_datasource::write::orchestration::spawn_writer_tasks_and_join;
use object_store::ObjectStore;

use crate::listing::source::{ListingSinkInput, WriteFormat};
use crate::options::r#gen::CsvWriteOptions;

#[derive(Debug, Clone)]
pub struct CsvWriteFormat {
    pub(super) options: CsvWriteOptions,
}

#[async_trait]
impl WriteFormat for CsvWriteFormat {
    async fn sink(
        &self,
        _ctx: &dyn Session,
        mut input: ListingSinkInput,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let options = self
            .options
            .clone()
            .into_table_options()
            .map_err(DataFusionError::from)?;
        let format = CsvFormat::default().with_options(options.clone());
        input.sink.file_extension = if let Some(file_compression_type) = format.compression_type() {
            format.get_ext_with_compression(&file_compression_type)?
        } else {
            format.get_ext()
        };
        let sink = CsvSink::try_new(input.sink, options)?;
        Ok(Arc::new(DataSinkExec::new(
            input.input,
            Arc::new(sink),
            input.sort_order,
        )))
    }

    fn catalog_write_options(&self) -> Vec<(String, String)> {
        let quote = self
            .options
            .quote
            .unwrap_or(CsvOptions::default().quote as char);
        let escape = self
            .options
            .escape
            .map(|c| c.to_string())
            .unwrap_or_default();
        let compression = crate::listing::catalog_commit::resolve_write_compression(
            self.options
                .clone()
                .into_table_options()
                .map(|o| o.compression),
            &self.options.compression,
        );
        vec![
            ("delimiter".to_string(), self.options.delimiter.to_string()),
            ("quote".to_string(), quote.to_string()),
            ("escape".to_string(), escape),
            ("header".to_string(), self.options.header.to_string()),
            ("nullValue".to_string(), self.options.null_value.clone()),
            ("lineSep".to_string(), "\n".to_string()),
            ("comment".to_string(), String::new()),
            ("compression".to_string(), compression),
        ]
    }
}

/// Writes CSV files in the format of the Arrow CSV writer, except that a non-null empty
/// string is written as the two characters `""`, as Spark writes it, so that a reader can
/// tell it from a null.
#[derive(Debug)]
pub struct CsvSink {
    config: FileSinkConfig,
    options: CsvOptions,
}

impl CsvSink {
    pub fn try_new(config: FileSinkConfig, options: CsvOptions) -> Result<Self> {
        if config.insert_op != InsertOp::Append {
            return not_impl_err!("Overwrites are not implemented yet for CSV");
        }
        Ok(Self { config, options })
    }

    pub fn config(&self) -> &FileSinkConfig {
        &self.config
    }

    pub fn options(&self) -> &CsvOptions {
        &self.options
    }
}

impl DisplayAs for CsvSink {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "CsvSink(file_groups=")?;
                FileGroupDisplay(&self.config.file_group).fmt_as(t, f)?;
                write!(f, ")")
            }
            DisplayFormatType::TreeRender => {
                writeln!(f, "format: csv")?;
                write!(f, "file={}", self.config.original_url)
            }
        }
    }
}

#[async_trait]
impl FileSink for CsvSink {
    fn config(&self) -> &FileSinkConfig {
        &self.config
    }

    async fn spawn_writer_tasks_and_join(
        &self,
        context: &Arc<TaskContext>,
        demux_task: SpawnedTask<Result<()>>,
        file_stream_rx: DemuxedStreamReceiver,
        object_store: Arc<dyn ObjectStore>,
    ) -> Result<u64> {
        let serializer = Arc::new(CsvSerializer::new(&self.options)) as _;
        spawn_writer_tasks_and_join(
            context,
            serializer,
            self.options.compression.into(),
            self.options.compression_level,
            object_store,
            demux_task,
            file_stream_rx,
        )
        .await
    }
}

#[async_trait]
impl DataSink for CsvSink {
    fn schema(&self) -> &SchemaRef {
        self.config.output_schema()
    }

    async fn write_all(
        &self,
        data: SendableRecordBatchStream,
        context: &Arc<TaskContext>,
    ) -> Result<u64> {
        FileSink::write_all(self, data, context).await
    }
}

/// Serializes record batches with the settings the Arrow CSV writer takes from [`CsvOptions`].
struct CsvSerializer {
    writer: csv_core::Writer,
    header: bool,
    null_value: String,
    date_format: Option<String>,
    datetime_format: Option<String>,
    timestamp_format: Option<String>,
    timestamp_tz_format: Option<String>,
    time_format: Option<String>,
    ignore_leading_whitespace: bool,
    ignore_trailing_whitespace: bool,
}

impl CsvSerializer {
    fn new(options: &CsvOptions) -> Self {
        let quote_style = match options.quote_style {
            CsvQuoteStyle::Always => csv_core::QuoteStyle::Always,
            CsvQuoteStyle::Necessary => csv_core::QuoteStyle::Necessary,
            CsvQuoteStyle::NonNumeric => csv_core::QuoteStyle::NonNumeric,
            CsvQuoteStyle::Never => csv_core::QuoteStyle::Never,
        };
        let writer = csv_core::WriterBuilder::new()
            .delimiter(options.delimiter)
            .quote(options.quote)
            .escape(options.escape.unwrap_or(b'\\'))
            .double_quote(options.double_quote.unwrap_or(true))
            .quote_style(quote_style)
            .build();
        Self {
            writer,
            header: options.has_header.unwrap_or(true),
            null_value: options.null_value.clone().unwrap_or_default(),
            date_format: options.date_format.clone(),
            datetime_format: options.datetime_format.clone(),
            timestamp_format: options.timestamp_format.clone(),
            timestamp_tz_format: options.timestamp_tz_format.clone(),
            time_format: options.time_format.clone(),
            ignore_leading_whitespace: options.ignore_leading_whitespace.unwrap_or(false),
            ignore_trailing_whitespace: options.ignore_trailing_whitespace.unwrap_or(false),
        }
    }

    /// Appends a field, quoted when the quote style requires it.
    fn write_field(&self, output: &mut Vec<u8>, field: &[u8]) {
        if !self.writer.should_quote(field) {
            output.extend_from_slice(field);
            return;
        }
        let quote = self.writer.get_quote();
        output.push(quote);
        let start = output.len();
        output.resize(start + 2 * field.len(), 0);
        let (_, _, written) = csv_core::quote(
            field,
            &mut output[start..],
            quote,
            self.writer.get_escape(),
            self.writer.get_double_quote(),
        );
        output.truncate(start + written);
        output.push(quote);
    }

    fn write_record<'a>(&self, output: &mut Vec<u8>, fields: impl Iterator<Item = CsvField<'a>>) {
        let start = output.len();
        for (index, field) in fields.enumerate() {
            if index > 0 {
                output.push(self.writer.get_delimiter());
            }
            match field {
                CsvField::Value(value) => self.write_field(output, value),
                CsvField::EmptyString => self.write_empty_string(output),
            }
        }
        // A record of one empty field is quoted so that it is not read as an empty line.
        if output.len() == start {
            output.extend_from_slice(&[self.writer.get_quote(); 2]);
        }
        output.push(b'\n');
    }

    /// Appends a non-null empty string as Spark's default `emptyValue`, the two characters `""`.
    /// They are written as they are when they form a quoted empty field, and as a field
    /// value otherwise.
    fn write_empty_string(&self, output: &mut Vec<u8>) {
        const EMPTY_VALUE: &[u8] = b"\"\"";
        if self.writer.get_quote() == b'"' {
            output.extend_from_slice(EMPTY_VALUE);
        } else {
            self.write_field(output, EMPTY_VALUE);
        }
    }

    fn trim<'a>(&self, value: &'a str, data_type: &DataType) -> &'a str {
        if !matches!(
            data_type,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
            return value;
        }
        let mut value = value;
        if self.ignore_leading_whitespace {
            value = value.trim_start();
        }
        if self.ignore_trailing_whitespace {
            value = value.trim_end();
        }
        value
    }
}

enum CsvField<'a> {
    Value(&'a [u8]),
    /// A non-null empty string, which Spark writes apart from a null.
    EmptyString,
}

/// Returns whether values of the type are strings, including dictionary and run-end
/// encoded strings.
fn is_string(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, value_type) => is_string(value_type),
        DataType::RunEndEncoded(_, values) => is_string(values.data_type()),
        _ => false,
    }
}

fn csv_error(message: String) -> DataFusionError {
    DataFusionError::ArrowError(Box::new(ArrowError::CsvError(message)), None)
}

impl BatchSerializer for CsvSerializer {
    fn serialize(&self, batch: RecordBatch, initial: bool) -> Result<Bytes> {
        let mut output = Vec::with_capacity(4096);
        if initial && self.header {
            let schema = batch.schema();
            self.write_record(
                &mut output,
                schema
                    .fields()
                    .iter()
                    .map(|field| CsvField::Value(field.name().as_bytes())),
            );
        }
        let options = FormatOptions::default()
            .with_null(&self.null_value)
            .with_date_format(self.date_format.as_deref())
            .with_datetime_format(self.datetime_format.as_deref())
            .with_timestamp_format(self.timestamp_format.as_deref())
            .with_timestamp_tz_format(self.timestamp_tz_format.as_deref())
            .with_time_format(self.time_format.as_deref());
        let columns = batch
            .columns()
            .iter()
            .map(|array| {
                if array.data_type().is_nested() {
                    Err(csv_error(format!(
                        "Nested type {} is not supported in CSV",
                        array.data_type()
                    )))
                } else {
                    Ok((
                        array,
                        is_string(array.data_type()),
                        array.logical_nulls(),
                        ArrayFormatter::try_new(array.as_ref(), &options)?,
                    ))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut values = vec![String::new(); columns.len()];
        for row in 0..batch.num_rows() {
            for (column, ((array, _, _, formatter), value)) in
                columns.iter().zip(values.iter_mut()).enumerate()
            {
                value.clear();
                formatter.value(row).write(value).map_err(|e| {
                    csv_error(format!(
                        "Error processing row {}, col {}: {e}",
                        row + 1,
                        column + 1
                    ))
                })?;
                let trimmed = self.trim(value, array.data_type());
                if trimmed.len() != value.len() {
                    let trimmed = trimmed.to_string();
                    *value = trimmed;
                }
            }
            self.write_record(
                &mut output,
                columns
                    .iter()
                    .zip(&values)
                    .map(|((_, is_string, nulls, _), value)| {
                        let is_null = nulls.as_ref().is_some_and(|nulls| nulls.is_null(row));
                        if *is_string && value.is_empty() && !is_null {
                            CsvField::EmptyString
                        } else {
                            CsvField::Value(value.as_bytes())
                        }
                    }),
            );
        }
        Ok(Bytes::from(output))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{
        ArrayRef, BooleanArray, Date32Array, Decimal128Array, DictionaryArray, Float64Array,
        Int32Array, Int64Array, LargeStringArray, ListArray, RecordBatch, StringArray,
        StringViewArray, TimestampMicrosecondArray,
    };
    use datafusion::arrow::csv::WriterBuilder;
    use datafusion::arrow::datatypes::Int32Type;
    use datafusion::arrow::error::ArrowError;
    use datafusion_common::config::CsvOptions;
    use datafusion_common::file_options::csv_writer::CsvWriterOptions;
    use datafusion_common::parsers::CsvQuoteStyle;
    use datafusion_common::{DataFusionError, Result};
    use datafusion_datasource::write::BatchSerializer;

    use super::CsvSerializer;

    fn batch(strings: Vec<Option<&str>>) -> Result<RecordBatch> {
        let rows = strings.len();
        let column = |f: fn(usize) -> ArrayRef| f(rows);
        Ok(RecordBatch::try_from_iter(vec![
            ("s,\"q\"", Arc::new(StringArray::from(strings)) as ArrayRef),
            (
                "i'j",
                column(|n| {
                    Arc::new(Int64Array::from_iter(
                        (0..n).map(|i| (i != 1).then_some(i as i64 - 2)),
                    ))
                }),
            ),
            (
                "f",
                column(|n| {
                    Arc::new(Float64Array::from_iter(
                        (0..n).map(|i| Some(i as f64 / 3.0)),
                    ))
                }),
            ),
            (
                "b",
                column(|n| Arc::new(BooleanArray::from_iter((0..n).map(|i| Some(i % 2 == 0))))),
            ),
            (
                "d",
                column(|n| Arc::new(Date32Array::from_iter((0..n).map(|i| Some(i as i32 * 400))))),
            ),
            (
                "t",
                column(|n| {
                    Arc::new(
                        TimestampMicrosecondArray::from_iter(
                            (0..n).map(|i| Some(i as i64 * 1_234_567_890_123)),
                        )
                        .with_timezone("UTC"),
                    )
                }),
            ),
            (
                "m",
                column(|n| {
                    Arc::new(
                        Decimal128Array::from_iter((0..n).map(|i| Some(i as i128 * 12345)))
                            .with_precision_and_scale(10, 2)
                            .unwrap_or_else(|_| Decimal128Array::from(vec![None; n])),
                    )
                }),
            ),
        ])?)
    }

    fn arrow_output(options: &CsvOptions, batch: &RecordBatch, initial: bool) -> Result<String> {
        let builder: WriterBuilder = CsvWriterOptions::try_from(options)?.writer_options;
        let header = builder.header() && initial;
        let mut output = Vec::new();
        let mut writer = builder.with_header(header).build(&mut output);
        writer.write(batch)?;
        drop(writer);
        Ok(String::from_utf8_lossy(&output).to_string())
    }

    fn sail_output(options: &CsvOptions, batch: &RecordBatch, initial: bool) -> Result<String> {
        let output = CsvSerializer::new(options).serialize(batch.clone(), initial)?;
        Ok(String::from_utf8_lossy(&output).to_string())
    }

    fn option_sets() -> Vec<CsvOptions> {
        vec![
            CsvOptions::default(),
            CsvOptions {
                has_header: Some(false),
                delimiter: b';',
                null_value: Some("NA".to_string()),
                ..Default::default()
            },
            CsvOptions {
                quote: b'\'',
                escape: Some(b'\\'),
                double_quote: Some(false),
                null_value: Some("a,b".to_string()),
                ..Default::default()
            },
            CsvOptions {
                quote_style: CsvQuoteStyle::Always,
                date_format: Some("%d/%m/%Y".to_string()),
                ..Default::default()
            },
            CsvOptions {
                quote_style: CsvQuoteStyle::NonNumeric,
                ignore_leading_whitespace: Some(true),
                ignore_trailing_whitespace: Some(true),
                ..Default::default()
            },
        ]
    }

    #[test]
    fn test_csv_serializer_matches_arrow_without_empty_strings() -> Result<()> {
        let batch = batch(vec![
            Some("plain"),
            None,
            Some("a,b"),
            Some("say \"hi\""),
            Some(" padded "),
            Some("line\nbreak"),
            Some("it's"),
        ])?;
        for options in option_sets() {
            for initial in [true, false] {
                assert_eq!(
                    sail_output(&options, &batch, initial)?,
                    arrow_output(&options, &batch, initial)?,
                    "{options:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_csv_serializer_quotes_empty_strings() -> Result<()> {
        let options = CsvOptions {
            null_value: Some("NA".to_string()),
            ..Default::default()
        };
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec![Some(""), None, Some("x")])),
            Arc::new(LargeStringArray::from(vec![Some(""), None, Some("x")])),
            Arc::new(StringViewArray::from(vec![Some(""), None, Some("x")])),
        ];
        let batch = RecordBatch::try_from_iter(["a", "b", "c"].into_iter().zip(columns))?;
        assert_eq!(
            sail_output(&options, &batch, true)?,
            "a,b,c\n\"\",\"\",\"\"\nNA,NA,NA\nx,x,x\n"
        );
        // A null written as an empty `nullValue` stays unquoted.
        let batch = RecordBatch::try_from_iter(vec![
            (
                "a",
                Arc::new(StringArray::from(vec![Some(""), None])) as ArrayRef,
            ),
            (
                "b",
                Arc::new(Int64Array::from(vec![Some(1), None])) as ArrayRef,
            ),
        ])?;
        assert_eq!(
            sail_output(&CsvOptions::default(), &batch, false)?,
            "\"\",1\n,\n"
        );
        // A record of one empty field is quoted, as the Arrow writer does.
        let batch = RecordBatch::try_from_iter(vec![(
            "a",
            Arc::new(StringArray::from(vec![Some(""), None])) as ArrayRef,
        )])?;
        assert_eq!(
            sail_output(&CsvOptions::default(), &batch, false)?,
            "\"\"\n\"\"\n"
        );
        // With another quote character, an empty string is still written as `""`.
        for (options, expected) in [
            (
                CsvOptions {
                    quote: b'\'',
                    ..Default::default()
                },
                "\"\",1\n,\n",
            ),
            (
                CsvOptions {
                    quote: b'\'',
                    quote_style: CsvQuoteStyle::Always,
                    ..Default::default()
                },
                "'\"\"','1'\n'',''\n",
            ),
            (
                CsvOptions {
                    quote_style: CsvQuoteStyle::Always,
                    ..Default::default()
                },
                "\"\",\"1\"\n\"\",\"\"\n",
            ),
        ] {
            let batch = RecordBatch::try_from_iter(vec![
                (
                    "a",
                    Arc::new(StringArray::from(vec![Some(""), None])) as ArrayRef,
                ),
                (
                    "b",
                    Arc::new(Int64Array::from(vec![Some(1), None])) as ArrayRef,
                ),
            ])?;
            assert_eq!(
                sail_output(&options, &batch, false)?,
                expected,
                "{options:?}"
            );
        }
        // Dictionary strings are written as their values, with a null value as `nullValue`.
        let keys = Int32Array::from(vec![Some(0), Some(1), None, Some(2)]);
        let values = Arc::new(StringArray::from(vec![Some(""), None, Some("x")]));
        let batch = RecordBatch::try_from_iter(vec![(
            "a",
            Arc::new(DictionaryArray::try_new(keys, values)?) as ArrayRef,
        )])?;
        assert_eq!(sail_output(&options, &batch, false)?, "\"\"\nNA\nNA\nx\n");
        Ok(())
    }

    #[test]
    fn test_csv_serializer_reports_nested_types_as_csv_errors() -> Result<()> {
        let batch = RecordBatch::try_from_iter(vec![(
            "a",
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
                Some(vec![Some(1)]),
            ])) as ArrayRef,
        )])?;
        let error = CsvSerializer::new(&CsvOptions::default())
            .serialize(batch, true)
            .err();
        assert!(
            matches!(&error, Some(DataFusionError::ArrowError(e, _)) if matches!(e.as_ref(), ArrowError::CsvError(_))),
            "{error:?}"
        );
        Ok(())
    }
}
