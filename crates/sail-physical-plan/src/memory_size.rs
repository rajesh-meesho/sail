// SPDX-License-Identifier: Apache-2.0

//! The memory size of the rows of a batch, apart from the allocations that hold them.

use datafusion::arrow::array::{Array, ArrayData};
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::record_batch::RecordBatch;

/// Returns the size of the values of a batch, whose arrays can be slices of larger arrays.
pub(crate) fn batch_memory_size(batch: &RecordBatch) -> usize {
    batch
        .columns()
        .iter()
        .map(|column| slice_size(&column.to_data()))
        .sum()
}

/// Returns the size of the values of an array, which can be a slice of a larger array, so
/// that the slices of an array add up to the size of the array rather than each counting
/// the whole array.
fn slice_size(data: &ArrayData) -> usize {
    let len = data.len();
    let nulls = data.nulls().map_or(0, |_| len.div_ceil(8));
    let child = |start: usize, length: usize| {
        data.child_data()
            .first()
            .map_or(0, |child| slice_size(&child.slice(start, length)))
    };
    match data.data_type() {
        DataType::List(_) | DataType::Map(_, _) => {
            let offsets = data.buffer::<i32>(0);
            let (start, end) = (offsets[0] as usize, offsets[len] as usize);
            nulls + (len + 1) * 4 + child(start, end - start)
        }
        DataType::LargeList(_) => {
            let offsets = data.buffer::<i64>(0);
            let (start, end) = (offsets[0] as usize, offsets[len] as usize);
            nulls + (len + 1) * 8 + child(start, end - start)
        }
        DataType::FixedSizeList(_, size) => {
            let size = *size as usize;
            nulls + child(data.offset() * size, len * size)
        }
        DataType::Utf8View | DataType::BinaryView => {
            // A view refers to bytes in a data buffer when its value is not inlined.
            let referenced = data.buffer::<u128>(0)[..len]
                .iter()
                .map(|view| *view as u32 as usize)
                .filter(|&length| length > 12)
                .sum::<usize>();
            nulls + len * 16 + referenced
        }
        DataType::Struct(_) => {
            // The children of a slice of a struct are slices themselves.
            nulls + data.child_data().iter().map(slice_size).sum::<usize>()
        }
        DataType::Dictionary(key, _) => {
            // The values are shared by the slices of the array.
            let values = data.child_data().first().map_or(0, slice_size);
            nulls + len * key.primitive_width().unwrap_or(0) + values
        }
        _ => data
            .get_slice_memory_size()
            .unwrap_or_else(|_| data.get_array_memory_size()),
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use datafusion::arrow::datatypes::Field;

    use super::*;

    #[test]
    fn slices_of_an_array_add_up_to_its_size() {
        use datafusion::arrow::array::{
            DictionaryArray, ListArray, StringArray, StringViewArray, StructArray,
        };
        use datafusion::arrow::datatypes::{Int32Type, Int64Type};

        let rows = 1 << 16;
        let total = |array: ArrayRef| -> (usize, usize) {
            let whole = slice_size(&array.to_data());
            // An aggregate returns its output as slices of one large array.
            let slices = (0..rows)
                .step_by(512)
                .map(|offset| slice_size(&array.slice(offset, 512).to_data()))
                .sum::<usize>();
            (whole, slices)
        };
        let integers: ArrayRef = Arc::new(Int64Array::from_iter_values(0..rows as i64));
        let strings = (0..rows).map(|x| format!("{x:032}")).collect::<Vec<_>>();
        let lists: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            (0..rows).map(|x| Some(vec![Some(x as i64); 4])),
        ));
        let structs: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("a", DataType::Int64, false)),
            Arc::clone(&integers),
        )]));
        for array in [
            Arc::clone(&integers),
            Arc::new(StringArray::from_iter_values(&strings)) as ArrayRef,
            Arc::new(StringViewArray::from_iter_values(&strings)),
            lists,
            structs,
        ] {
            let (whole, slices) = total(array);
            assert!(whole >= rows * 8, "{whole}");
            assert!(slices <= whole + (rows / 512) * 8, "{slices} > {whole}");
            assert!(slices >= whole / 2, "{slices} < {whole}");
        }
        // A dictionary is counted once per slice, which is small when the values are few.
        let keys = (0..rows).map(|x| (x % 4) as i32).collect::<Vec<_>>();
        let dictionary: ArrayRef = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                keys.into(),
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
            )
            .unwrap(),
        );
        let (whole, slices) = total(dictionary);
        assert!(slices <= whole + (rows / 512) * 64);
    }
}
