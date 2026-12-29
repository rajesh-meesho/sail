// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::physical_plan::parquet::ParquetFileReaderFactory;
use datafusion::parquet::arrow::arrow_reader::ArrowReaderOptions;
use datafusion::parquet::arrow::async_reader::AsyncFileReader;
use datafusion::parquet::basic::{ConvertedType, LogicalType, Type as PhysicalType};
use datafusion::parquet::errors::{ParquetError, Result};
use datafusion::parquet::file::metadata::page_index::PageIndexBuilder;
use datafusion::parquet::file::metadata::{
    FileMetaData, ParquetMetaData, ParquetMetaDataBuilder, RowGroupMetaData,
};
use datafusion::parquet::file::statistics::{Statistics, ValueStatistics};
use datafusion::parquet::schema::types::{SchemaDescriptor, Type, TypePtr};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_datasource::PartitionedFile;
use futures::future::BoxFuture;
use sail_common_datafusion::parquet_schema::SAIL_PARQUET_STORAGE_METADATA_KEY;
use sail_common_datafusion::variant::{is_marked_variant_storage_type, is_variant_storage_field};

/// Reads the original byte sequences for decimal columns projected as binary or string.
/// The Arrow decimal decoder discards redundant leading sign-extension bytes.
/// Drops floating-point maximums that may leave out NaN (see [`drop_float_maximums_below_nan`]).
#[derive(Debug)]
pub struct ListingParquetReaderFactory(pub Arc<dyn ParquetFileReaderFactory>);

impl ParquetFileReaderFactory for ListingParquetReaderFactory {
    fn create_reader(
        &self,
        partition_index: usize,
        file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> datafusion_common::Result<Box<dyn AsyncFileReader + Send>> {
        let mut raw_columns = Vec::new();
        if let Some(schema) = &file.arrow_schema {
            for (index, field) in schema
                .flattened_fields()
                .into_iter()
                .filter(|field| !field.data_type().is_nested())
                .enumerate()
            {
                if field
                    .metadata()
                    .get(SAIL_PARQUET_STORAGE_METADATA_KEY)
                    .is_some_and(|ty| ty == "BYTE_ARRAY")
                {
                    raw_columns.push(index);
                }
            }
        }
        let inner = self
            .0
            .create_reader(partition_index, file, metadata_size_hint, metrics)?;
        Ok(Box::new(ListingParquetReader { inner, raw_columns }))
    }
}

struct ListingParquetReader {
    inner: Box<dyn AsyncFileReader + Send>,
    raw_columns: Vec<usize>,
}

impl AsyncFileReader for ListingParquetReader {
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
            let metadata = drop_float_maximums_below_nan(self.inner.get_metadata(options).await?)?;
            if self.raw_columns.is_empty() {
                return Ok(metadata);
            }
            raw_decimal_metadata(&metadata, &self.raw_columns).map(Arc::new)
        })
    }
}

fn raw_decimal_metadata(
    metadata: &ParquetMetaData,
    raw_columns: &[usize],
) -> Result<ParquetMetaData> {
    let file = metadata.file_metadata();
    let schema = file.schema_descr();
    // Arrow and Parquet traverse nested leaves in the same order, including MAP and LIST wrappers.
    let mut leaf = 0;
    let root = raw_decimal_schema(&schema.root_schema_ptr(), raw_columns, &mut leaf)?;
    let file = FileMetaData::new(
        file.version(),
        file.num_rows(),
        file.created_by().map(str::to_owned),
        file.key_value_metadata().cloned(),
        Arc::new(SchemaDescriptor::new(root)),
        file.column_orders().cloned(),
    );
    // Decimal min/max use signed numeric order. They cannot prune binary or string projections.
    // Clear the on-disk page index locations as the reader can load indexes after this call.
    let mut builder = ParquetMetaDataBuilder::new(file);
    for group in metadata.row_groups() {
        let mut group = group.clone().into_builder();
        let mut columns = group.take_columns();
        for &index in raw_columns {
            let column = columns.get_mut(index).ok_or_else(|| {
                ParquetError::General(format!(
                    "Missing Parquet column {index} for raw decimal read"
                ))
            })?;
            *column = column
                .clone()
                .into_builder()
                .clear_statistics()
                .set_column_index_offset(None)
                .set_column_index_length(None)
                .build()?;
        }
        builder = builder.add_row_group(
            group
                .set_column_metadata(columns)
                .set_sorting_columns(None)
                .build()?,
        );
    }
    if let Some(indexes) = metadata.page_index() {
        let num_columns = schema.num_columns();
        let mut page_index = PageIndexBuilder::try_new(metadata.num_row_groups(), num_columns)?;
        for row_group in 0..metadata.num_row_groups() {
            for column in 0..num_columns {
                if !raw_columns.contains(&column)
                    && let Some(index) = indexes.column_index(row_group, column)
                {
                    page_index.try_put_column_index(index.clone(), row_group, column)?;
                }
                if let Some(index) = indexes.offset_index(row_group, column) {
                    page_index.try_put_offset_index(index.clone(), row_group, column)?;
                }
            }
        }
        builder = builder.set_page_index(Some(Arc::new(page_index.build())));
    }
    Ok(builder.build())
}

fn raw_decimal_schema(node: &TypePtr, raw_columns: &[usize], leaf: &mut usize) -> Result<TypePtr> {
    match node.as_ref() {
        Type::GroupType { basic_info, fields } => {
            let fields = fields
                .iter()
                .map(|field| raw_decimal_schema(field, raw_columns, leaf))
                .collect::<Result<_>>()?;
            Ok(Arc::new(Type::GroupType {
                basic_info: basic_info.clone(),
                fields,
            }))
        }
        Type::PrimitiveType {
            basic_info,
            physical_type,
            ..
        } => {
            let index = *leaf;
            *leaf += 1;
            if raw_columns.binary_search(&index).is_err() {
                return Ok(Arc::clone(node));
            }
            if *physical_type != PhysicalType::BYTE_ARRAY
                || basic_info.converted_type() != ConvertedType::DECIMAL
            {
                return Err(ParquetError::General(format!(
                    "Expected BYTE_ARRAY DECIMAL for raw Parquet column {index}"
                )));
            }
            Ok(Arc::new(
                Type::primitive_type_builder(node.name(), *physical_type)
                    .with_repetition(basic_info.repetition())
                    .with_id(basic_info.has_id().then(|| basic_info.id()))
                    .build()?,
            ))
        }
    }
}

fn float_columns(schema: &SchemaDescriptor) -> Vec<usize> {
    schema
        .columns()
        .iter()
        .enumerate()
        .filter_map(|(idx, col)| {
            let is_float = matches!(
                col.physical_type(),
                PhysicalType::FLOAT | PhysicalType::DOUBLE
            ) || matches!(col.logical_type_ref(), Some(LogicalType::Float16));
            is_float.then_some(idx)
        })
        .collect()
}

/// Drops the maximum, page index and bloom filter of each floating-point column chunk that may
/// hold NaN, which Spark orders above all other values. parquet-mr writes NaN as the maximum of
/// such a chunk. Other writers leave NaN out of the bounds, as the Parquet format specifies, so
/// their maximum bounds the chunk only when its NaN count is zero.
pub fn drop_float_maximums_below_nan(
    metadata: Arc<ParquetMetaData>,
) -> Result<Arc<ParquetMetaData>> {
    let file = metadata.file_metadata();
    if file
        .created_by()
        .is_some_and(|writer| writer.starts_with("parquet-mr version "))
    {
        return Ok(metadata);
    }
    let float_columns = float_columns(file.schema_descr());
    let may_hold_nan = |group: &RowGroupMetaData, column: usize| {
        group
            .column(column)
            .statistics()
            .map(Statistics::nan_count_opt)
            != Some(Some(0))
    };
    if !metadata.row_groups().iter().any(|group| {
        float_columns
            .iter()
            .any(|&column| may_hold_nan(group, column))
    }) {
        return Ok(metadata);
    }

    let mut builder = ParquetMetaDataBuilder::new(file.clone());
    for group in metadata.row_groups() {
        let mut builder_group = group.clone().into_builder();
        let mut columns = builder_group.take_columns();
        for &index in &float_columns {
            if !may_hold_nan(group, index) {
                continue;
            }
            let column = &mut columns[index];
            let mut chunk = column
                .clone()
                .into_builder()
                .set_column_index_offset(None)
                .set_column_index_length(None)
                .set_bloom_filter_offset(None)
                .set_bloom_filter_length(None);
            if let Some(statistics) = column.statistics() {
                chunk = match without_maximum(statistics) {
                    Some(statistics) => chunk.set_statistics(statistics),
                    None => chunk.clear_statistics(),
                };
            }
            *column = chunk.build()?;
        }
        builder = builder.add_row_group(builder_group.set_column_metadata(columns).build()?);
    }
    if let Some(indexes) = metadata.page_index() {
        let num_columns = file.schema_descr().num_columns();
        let mut page_index = PageIndexBuilder::try_new(metadata.num_row_groups(), num_columns)?;
        for (row_group, group) in metadata.row_groups().iter().enumerate() {
            for column in 0..num_columns {
                if (float_columns.binary_search(&column).is_err() || !may_hold_nan(group, column))
                    && let Some(index) = indexes.column_index(row_group, column)
                {
                    page_index.try_put_column_index(index.clone(), row_group, column)?;
                }
                if let Some(index) = indexes.offset_index(row_group, column) {
                    page_index.try_put_offset_index(index.clone(), row_group, column)?;
                }
            }
        }
        builder = builder.set_page_index(Some(Arc::new(page_index.build())));
    }
    Ok(Arc::new(builder.build()))
}

fn without_maximum(statistics: &Statistics) -> Option<Statistics> {
    fn keep_minimum<T: Clone>(value: &ValueStatistics<T>, deprecated: bool) -> ValueStatistics<T> {
        ValueStatistics::new(
            value.min_opt().cloned(),
            None,
            value.distinct_count(),
            value.null_count_opt(),
            deprecated,
        )
        .with_min_is_exact(value.min_is_exact())
        .with_nan_count(value.nan_count_opt())
        .with_backwards_compatible_min_max(value.is_min_max_backwards_compatible())
    }
    let deprecated = statistics.is_min_max_deprecated();
    match statistics {
        Statistics::Float(value) => Some(Statistics::Float(keep_minimum(value, deprecated))),
        Statistics::Double(value) => Some(Statistics::Double(keep_minimum(value, deprecated))),
        Statistics::FixedLenByteArray(value) => Some(Statistics::FixedLenByteArray(keep_minimum(
            value, deprecated,
        ))),
        _ => None,
    }
}

/// Returns `true` if `schema` recursively contains any `Float16`, `Float32`, `Float64`, or
/// Variant storage field (`is_variant_storage_field`, which may shred physical float leaves).
pub fn schema_contains_float_or_variant(schema: &Schema) -> bool {
    schema
        .fields()
        .iter()
        .any(|f| field_contains_float_or_variant(f.as_ref()))
}

fn field_contains_float_or_variant(field: &Field) -> bool {
    is_variant_storage_field(field) || data_type_contains_float_or_variant(field.data_type())
}

fn data_type_contains_float_or_variant(dt: &DataType) -> bool {
    if is_marked_variant_storage_type(dt) {
        return true;
    }
    match dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| field_contains_float_or_variant(f.as_ref())),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::Map(f, _)
        | DataType::RunEndEncoded(_, f) => field_contains_float_or_variant(f.as_ref()),
        DataType::Dictionary(_, val) => data_type_contains_float_or_variant(val.as_ref()),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, f)| field_contains_float_or_variant(f.as_ref())),
        _ => false,
    }
}

/// Wraps an inner `ParquetFileReaderFactory`, sanitizing `ParquetMetaData` on float leaf columns
/// (`PhysicalType::FLOAT | PhysicalType::DOUBLE` or `LogicalType::Float16`) by clearing only their
/// statistics, column_index, and bloom_filter offsets while preserving `offset_index` and all
/// non-float column pruning metadata.
#[derive(Debug)]
pub struct FloatSafeParquetReaderFactory(pub Arc<dyn ParquetFileReaderFactory>);

impl ParquetFileReaderFactory for FloatSafeParquetReaderFactory {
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
        Ok(Box::new(FloatSafeParquetReader { inner }))
    }
}

struct FloatSafeParquetReader {
    inner: Box<dyn AsyncFileReader + Send>,
}

impl AsyncFileReader for FloatSafeParquetReader {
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
            sanitize_float_parquet_metadata(metadata)
        })
    }
}

fn sanitize_float_parquet_metadata(metadata: Arc<ParquetMetaData>) -> Result<Arc<ParquetMetaData>> {
    let schema = metadata.file_metadata().schema_descr();
    let float_columns = float_columns(schema);
    if float_columns.is_empty() {
        return Ok(metadata);
    }
    without_column_statistics(&metadata, metadata.file_metadata().clone(), &float_columns)
}

/// Copies `metadata` with `file_metadata`, without the statistics, column index and bloom filter
/// of the leaf columns at the sorted indices `columns`, and with the sorting columns of each row
/// group cut before the first of them.
pub(super) fn without_column_statistics(
    metadata: &ParquetMetaData,
    file_metadata: FileMetaData,
    columns: &[usize],
) -> Result<Arc<ParquetMetaData>> {
    let schema = metadata.file_metadata().schema_descr();
    let mut builder = ParquetMetaDataBuilder::new(file_metadata);
    for group in metadata.row_groups() {
        let filtered_sorting = group.sorting_columns().map(|sorting| {
            sorting
                .iter()
                .take_while(|sc| {
                    usize::try_from(sc.column_idx)
                        .ok()
                        .is_none_or(|idx| columns.binary_search(&idx).is_err())
                })
                .cloned()
                .collect::<Vec<_>>()
        });
        let mut group = group.clone().into_builder();
        let mut chunks = group.take_columns();
        for &index in columns {
            let column = chunks.get_mut(index).ok_or_else(|| {
                ParquetError::General(format!(
                    "Missing Parquet column {index} while dropping its statistics"
                ))
            })?;
            *column = column
                .clone()
                .into_builder()
                .clear_statistics()
                .set_column_index_offset(None)
                .set_column_index_length(None)
                .set_bloom_filter_offset(None)
                .set_bloom_filter_length(None)
                .build()?;
        }
        let next_sorting = filtered_sorting.filter(|v| !v.is_empty());
        builder = builder.add_row_group(
            group
                .set_column_metadata(chunks)
                .set_sorting_columns(next_sorting)
                .build()?,
        );
    }
    if let Some(indexes) = metadata.page_index() {
        let num_columns = schema.num_columns();
        let mut page_index = PageIndexBuilder::try_new(metadata.num_row_groups(), num_columns)?;
        for row_group in 0..metadata.num_row_groups() {
            for column in 0..num_columns {
                if columns.binary_search(&column).is_err()
                    && let Some(index) = indexes.column_index(row_group, column)
                {
                    page_index.try_put_column_index(index.clone(), row_group, column)?;
                }
                if let Some(index) = indexes.offset_index(row_group, column) {
                    page_index.try_put_offset_index(index.clone(), row_group, column)?;
                }
            }
        }
        builder = builder.set_page_index(Some(Arc::new(page_index.build())));
    }
    Ok(Arc::new(builder.build()))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Float64Array, RecordBatch};
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::parquet::file::metadata::ParquetMetaDataReader;
    use datafusion::parquet::file::properties::WriterProperties;

    use super::*;

    /// Writes one row group for each slice of values.
    fn write(created_by: Option<&str>, row_groups: &[&[f64]]) -> Result<Arc<ParquetMetaData>> {
        let schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Float64, false)]));
        let mut properties = WriterProperties::builder().set_bloom_filter_enabled(true);
        if let Some(created_by) = created_by {
            properties = properties.set_created_by(created_by.to_string());
        }
        let mut writer =
            ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(properties.build()))?;
        for values in row_groups {
            let column = Arc::new(Float64Array::from(values.to_vec()));
            writer.write(&RecordBatch::try_new(Arc::clone(&schema), vec![column])?)?;
            writer.flush()?;
        }
        let bytes = Bytes::from(writer.into_inner()?);
        Ok(Arc::new(
            ParquetMetaDataReader::new().parse_and_finish(&bytes)?,
        ))
    }

    fn bounds(metadata: &ParquetMetaData, row_group: usize) -> (Option<f64>, Option<f64>) {
        match metadata.row_group(row_group).column(0).statistics() {
            Some(Statistics::Double(value)) => (value.min_opt().copied(), value.max_opt().copied()),
            _ => (None, None),
        }
    }

    #[test]
    fn float_maximums_that_may_leave_out_nan_are_dropped() -> Result<()> {
        let metadata =
            drop_float_maximums_below_nan(write(None, &[&[1.0, f64::NAN], &[2.0, 3.0]])?)?;
        assert_eq!(bounds(&metadata, 0), (Some(1.0), None));
        assert_eq!(bounds(&metadata, 1), (Some(2.0), Some(3.0)));
        let chunk = metadata.row_group(0).column(0);
        assert_eq!(chunk.column_index_offset(), None);
        assert_eq!(chunk.bloom_filter_offset(), None);
        let chunk = metadata.row_group(1).column(0);
        assert!(chunk.column_index_offset().is_some());
        assert!(chunk.bloom_filter_offset().is_some());
        Ok(())
    }

    #[test]
    fn float_maximums_are_kept_without_nan_or_from_parquet_mr() -> Result<()> {
        for metadata in [
            write(None, &[&[1.0, 2.0]])?,
            write(Some("parquet-mr version 1.13.1"), &[&[1.0, f64::NAN]])?,
        ] {
            let result = drop_float_maximums_below_nan(Arc::clone(&metadata))?;
            assert!(Arc::ptr_eq(&metadata, &result));
        }
        Ok(())
    }
}
