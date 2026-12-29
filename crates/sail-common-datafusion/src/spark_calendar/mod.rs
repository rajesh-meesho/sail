// SPDX-License-Identifier: Apache-2.0

//! Reading dates and timestamps that Spark wrote to Parquet files in its legacy hybrid calendar.
//!
//! A Parquet reader finds the columns to rebase from the footer of each file and records them in
//! the file schema metadata under [`SPARK_CALENDAR_METADATA_KEY`]. The expression adapter of the
//! scan then reads those columns through [`SparkCalendarRebaseExpr`].

pub mod rebase;

use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, FixedSizeListArray, LargeListArray, ListArray, MapArray,
    PrimitiveArray, RecordBatch, StructArray,
};
use datafusion::arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Field, Schema, SchemaRef, TimeUnit,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{Result, ScalarValue, exec_datafusion_err, exec_err};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr_adapter::PhysicalExprAdapter;
use datafusion::physical_plan::ColumnarValue;
use serde::{Deserialize, Serialize};

use crate::spark_calendar::rebase::{
    LAST_SWITCH_DAY, LAST_SWITCH_MICROS, RebaseZone, rebase_julian_to_gregorian_days,
};

/// The file schema metadata key under which a Parquet reader records the
/// [`LegacyCalendarColumns`] of a file. Query results and file writers do not carry it.
pub const SPARK_CALENDAR_METADATA_KEY: &str = "SAIL::parquet::spark_calendar";

/// The top-level columns of a Parquet file whose dates or timestamps may be in the hybrid
/// calendar, and the time zone of the local times of its timestamps.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyCalendarColumns {
    pub time_zone: String,
    /// Columns whose `Date32` values are rebased.
    pub date_columns: Vec<String>,
    /// Columns whose timestamp values with a time zone are rebased. Timestamps without a time
    /// zone keep their values, as in Spark.
    pub timestamp_columns: Vec<String>,
}

impl LegacyCalendarColumns {
    pub fn is_empty(&self) -> bool {
        self.date_columns.is_empty() && self.timestamp_columns.is_empty()
    }

    pub fn encode(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| exec_datafusion_err!("{e}"))
    }

    pub fn from_schema(schema: &Schema) -> Result<Option<Self>> {
        schema
            .metadata()
            .get(SPARK_CALENDAR_METADATA_KEY)
            .map(|value| {
                serde_json::from_str(value).map_err(|e| {
                    exec_datafusion_err!("invalid {SPARK_CALENDAR_METADATA_KEY} metadata: {e}")
                })
            })
            .transpose()
    }
}

/// Wraps an expression adapter so that the columns that the physical file schema records under
/// [`SPARK_CALENDAR_METADATA_KEY`] are read through [`SparkCalendarRebaseExpr`].
pub fn with_spark_calendar_rebase(
    adapter: Arc<dyn PhysicalExprAdapter>,
    physical_file_schema: &SchemaRef,
) -> Result<Arc<dyn PhysicalExprAdapter>> {
    let Some(columns) = LegacyCalendarColumns::from_schema(physical_file_schema)? else {
        return Ok(adapter);
    };
    if columns.is_empty() {
        return Ok(adapter);
    }
    let zone = Arc::new(RebaseZone::try_new(&columns.time_zone)?);
    let mut rebased = HashMap::<String, RebaseKind>::new();
    for name in &columns.date_columns {
        rebased.entry(name.clone()).or_default().dates = true;
    }
    for name in &columns.timestamp_columns {
        rebased.entry(name.clone()).or_default().timestamps = true;
    }
    Ok(Arc::new(SparkCalendarRebaseAdapter {
        inner: adapter,
        physical_file_schema: Arc::clone(physical_file_schema),
        time_zone: columns.time_zone,
        zone,
        columns: rebased,
    }))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
struct RebaseKind {
    dates: bool,
    timestamps: bool,
}

#[derive(Debug)]
struct SparkCalendarRebaseAdapter {
    inner: Arc<dyn PhysicalExprAdapter>,
    physical_file_schema: SchemaRef,
    time_zone: String,
    zone: Arc<RebaseZone>,
    columns: HashMap<String, RebaseKind>,
}

impl SparkCalendarRebaseAdapter {
    /// The values to rebase if the expression is a recorded column of the file.
    fn rebase_kind(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<RebaseKind> {
        let column = expr.downcast_ref::<Column>()?;
        let field = self.physical_file_schema.fields().get(column.index())?;
        if field.name() != column.name() {
            return None;
        }
        self.columns.get(column.name()).copied()
    }
}

impl PhysicalExprAdapter for SparkCalendarRebaseAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        self.inner
            .rewrite(expr)?
            .transform_up(|expr| {
                let Some(kind) = self.rebase_kind(&expr) else {
                    return Ok(Transformed::no(expr));
                };
                let rebased: Arc<dyn PhysicalExpr> = Arc::new(SparkCalendarRebaseExpr {
                    child: expr,
                    kind,
                    time_zone: self.time_zone.clone(),
                    zone: Arc::clone(&self.zone),
                });
                Ok(Transformed::yes(rebased))
            })
            .data()
    }
}

/// Converts the dates and the timestamps with a time zone in the value of its child, including
/// those nested in structs, lists and maps, from the hybrid calendar to the proleptic Gregorian
/// calendar.
#[derive(Debug)]
pub struct SparkCalendarRebaseExpr {
    child: Arc<dyn PhysicalExpr>,
    kind: RebaseKind,
    time_zone: String,
    zone: Arc<RebaseZone>,
}

impl PartialEq for SparkCalendarRebaseExpr {
    fn eq(&self, other: &Self) -> bool {
        self.child.as_ref() == other.child.as_ref()
            && self.kind == other.kind
            && self.time_zone == other.time_zone
    }
}

impl Eq for SparkCalendarRebaseExpr {}

impl Hash for SparkCalendarRebaseExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.child.hash(state);
        self.kind.hash(state);
        self.time_zone.hash(state);
    }
}

impl Display for SparkCalendarRebaseExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "spark_calendar_rebase({}", self.child)?;
        if self.kind.timestamps {
            write!(f, ", {}", self.time_zone)?;
        }
        write!(f, ")")
    }
}

impl PhysicalExpr for SparkCalendarRebaseExpr {
    fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(self, f)
    }

    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        self.child.data_type(input_schema)
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        self.child.nullable(input_schema)
    }

    fn return_field(&self, input_schema: &Schema) -> Result<Arc<Field>> {
        self.child.return_field(input_schema)
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.child]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [child] = <[_; 1]>::try_from(children)
            .map_err(|_| exec_datafusion_err!("spark_calendar_rebase takes one child"))?;
        Ok(Arc::new(Self {
            child,
            kind: self.kind,
            time_zone: self.time_zone.clone(),
            zone: Arc::clone(&self.zone),
        }))
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        match self.child.evaluate(batch)? {
            ColumnarValue::Array(array) => Ok(ColumnarValue::Array(self.rebase(&array)?)),
            ColumnarValue::Scalar(scalar) => {
                let array = self.rebase(&scalar.to_array()?)?;
                Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                    &array, 0,
                )?))
            }
        }
    }
}

impl SparkCalendarRebaseExpr {
    fn rebase(&self, array: &ArrayRef) -> Result<ArrayRef> {
        match array.data_type() {
            DataType::Date32 if self.kind.dates => {
                rebase_primitive::<Date32Type>(array, LAST_SWITCH_DAY, |days| {
                    rebase_julian_to_gregorian_days(days)
                })
            }
            DataType::Timestamp(unit, Some(_)) if self.kind.timestamps => match unit {
                TimeUnit::Second => self.rebase_timestamps::<TimestampSecondType>(array, 1_000_000),
                TimeUnit::Millisecond => {
                    self.rebase_timestamps::<TimestampMillisecondType>(array, 1_000)
                }
                TimeUnit::Microsecond => {
                    self.rebase_timestamps::<TimestampMicrosecondType>(array, 1)
                }
                TimeUnit::Nanosecond => rebase_primitive::<TimestampNanosecondType>(
                    array,
                    LAST_SWITCH_MICROS.saturating_mul(1_000),
                    |nanos| {
                        let micros = self.zone.rebase_micros(nanos.div_euclid(1_000))?;
                        micros
                            .checked_mul(1_000)?
                            .checked_add(nanos.rem_euclid(1_000))
                    },
                ),
            },
            DataType::Struct(_) => {
                let array = array.as_struct();
                let columns = array
                    .columns()
                    .iter()
                    .map(|column| self.rebase(column))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(StructArray::try_new(
                    array.fields().clone(),
                    columns,
                    array.nulls().cloned(),
                )?))
            }
            DataType::List(field) => {
                let array = array.as_list::<i32>();
                Ok(Arc::new(ListArray::try_new(
                    Arc::clone(field),
                    array.offsets().clone(),
                    self.rebase(array.values())?,
                    array.nulls().cloned(),
                )?))
            }
            DataType::LargeList(field) => {
                let array = array.as_list::<i64>();
                Ok(Arc::new(LargeListArray::try_new(
                    Arc::clone(field),
                    array.offsets().clone(),
                    self.rebase(array.values())?,
                    array.nulls().cloned(),
                )?))
            }
            DataType::FixedSizeList(field, size) => {
                let array = array.as_fixed_size_list();
                Ok(Arc::new(FixedSizeListArray::try_new(
                    Arc::clone(field),
                    *size,
                    self.rebase(array.values())?,
                    array.nulls().cloned(),
                )?))
            }
            DataType::Map(field, ordered) => {
                let array = array.as_map();
                let entries: ArrayRef = Arc::new(array.entries().clone());
                let entries = self.rebase(&entries)?;
                Ok(Arc::new(MapArray::try_new(
                    Arc::clone(field),
                    array.offsets().clone(),
                    entries.as_struct().clone(),
                    array.nulls().cloned(),
                    *ordered,
                )?))
            }
            DataType::Dictionary(_, _) => {
                let array = array.as_any_dictionary();
                Ok(array.with_values(self.rebase(array.values())?))
            }
            _ => Ok(Arc::clone(array)),
        }
    }

    fn rebase_timestamps<T: ArrowPrimitiveType<Native = i64>>(
        &self,
        array: &ArrayRef,
        micros_per_unit: i64,
    ) -> Result<ArrayRef> {
        rebase_primitive::<T>(array, LAST_SWITCH_MICROS / micros_per_unit, |value| {
            let micros = self
                .zone
                .rebase_micros(value.checked_mul(micros_per_unit)?)?;
            Some(micros.div_euclid(micros_per_unit))
        })
    }
}

/// Rebases the valid values of a primitive array that are below `last_switch`, keeping its data
/// type, including the time zone of a timestamp.
fn rebase_primitive<T: ArrowPrimitiveType>(
    array: &ArrayRef,
    last_switch: T::Native,
    rebase: impl Fn(T::Native) -> Option<T::Native>,
) -> Result<ArrayRef>
where
    T::Native: PartialOrd,
{
    let values: &PrimitiveArray<T> = array.as_primitive();
    if values.values().iter().all(|value| *value >= last_switch) {
        return Ok(Arc::clone(array));
    }
    let rebased = values
        .try_unary::<_, T, _>(|value| {
            if value >= last_switch {
                Ok(value)
            } else {
                rebase(value).ok_or(())
            }
        })
        .or_else(|_| {
            exec_err!(
                "{} value out of range for the conversion from the Spark legacy hybrid calendar",
                array.data_type()
            )
        })?;
    Ok(Arc::new(rebased.with_data_type(array.data_type().clone())))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Date32Array, Int32Array, TimestampMicrosecondArray};
    use datafusion::arrow::datatypes::Fields;

    use super::*;

    fn rebase_expr(kind: RebaseKind, time_zone: &str) -> Result<SparkCalendarRebaseExpr> {
        Ok(SparkCalendarRebaseExpr {
            child: Arc::new(Column::new("c", 0)),
            kind,
            time_zone: time_zone.to_string(),
            zone: Arc::new(RebaseZone::try_new(time_zone)?),
        })
    }

    #[test]
    fn dates_and_timestamps_are_rebased_in_nested_values() -> Result<()> {
        let expr = rebase_expr(
            RebaseKind {
                dates: true,
                timestamps: true,
            },
            "UTC",
        )?;
        // 1000-01-01 in the Julian calendar, and 2024-01-01.
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![Some(-354280), None, Some(19723)]));
        let micros = -354_280 * 86_400 * 1_000_000;
        let timestamps: ArrayRef = Arc::new(
            TimestampMicrosecondArray::from(vec![Some(micros), Some(0), None]).with_timezone("UTC"),
        );
        let ntz: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            Some(micros),
            None,
            None,
        ]));
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![-354280, 1, 2]));
        let fields = Fields::from(vec![
            Field::new("d", DataType::Date32, true),
            Field::new("t", timestamps.data_type().clone(), true),
            Field::new("n", ntz.data_type().clone(), true),
            Field::new("i", DataType::Int32, true),
        ]);
        let array: ArrayRef = Arc::new(StructArray::try_new(
            fields,
            vec![dates, timestamps, Arc::clone(&ntz), Arc::clone(&ints)],
            None,
        )?);
        let rebased = expr.rebase(&array)?;
        let rebased = rebased.as_struct();
        let dates = rebased.column(0).as_primitive::<Date32Type>();
        // 1000-01-01 keeps its fields: day -354280 in the Julian calendar is day -354285 in the
        // proleptic Gregorian calendar.
        assert_eq!(
            dates.iter().collect::<Vec<_>>(),
            vec![Some(-354285), None, Some(19723)]
        );
        let timestamps = rebased.column(1).as_primitive::<TimestampMicrosecondType>();
        assert_eq!(timestamps.timezone(), Some("UTC"));
        assert_eq!(
            timestamps.iter().collect::<Vec<_>>(),
            vec![Some(micros - 5 * 86_400 * 1_000_000), Some(0), None]
        );
        assert_eq!(rebased.column(2), &ntz);
        assert_eq!(rebased.column(3), &ints);
        Ok(())
    }

    #[test]
    fn only_the_recorded_kinds_are_rebased() -> Result<()> {
        let expr = rebase_expr(
            RebaseKind {
                dates: false,
                timestamps: true,
            },
            "UTC",
        )?;
        let dates: ArrayRef = Arc::new(Date32Array::from(vec![-354280]));
        assert_eq!(&expr.rebase(&dates)?, &dates);
        Ok(())
    }

    #[test]
    fn the_adapter_rebases_only_recorded_file_columns() -> Result<()> {
        #[derive(Debug)]
        struct Identity;
        impl PhysicalExprAdapter for Identity {
            fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
                Ok(expr)
            }
        }
        let columns = LegacyCalendarColumns {
            time_zone: "UTC".to_string(),
            date_columns: vec!["d".to_string()],
            timestamp_columns: vec![],
        };
        let schema = Arc::new(
            Schema::new(vec![
                Field::new("d", DataType::Date32, true),
                Field::new("e", DataType::Date32, true),
            ])
            .with_metadata(HashMap::from([(
                SPARK_CALENDAR_METADATA_KEY.to_string(),
                columns.encode()?,
            )])),
        );
        let adapter = with_spark_calendar_rebase(Arc::new(Identity), &schema)?;
        let d = adapter.rewrite(Arc::new(Column::new("d", 0)))?;
        assert_eq!(d.to_string(), "spark_calendar_rebase(d@0)");
        let e = adapter.rewrite(Arc::new(Column::new("e", 1)))?;
        assert_eq!(e.to_string(), "e@1");
        let plain = Arc::new(Schema::new(schema.fields().clone()));
        let adapter = with_spark_calendar_rebase(Arc::new(Identity), &plain)?;
        assert_eq!(
            adapter.rewrite(Arc::new(Column::new("d", 0)))?.to_string(),
            "d@0"
        );
        Ok(())
    }
}
