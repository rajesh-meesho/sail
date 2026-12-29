// SPDX-License-Identifier: Apache-2.0

/// The "created by" property written to the metadata of Parquet files written by Sail.
pub const SAIL_PARQUET_CREATED_BY: &str = concat!("sail version ", env!("CARGO_PKG_VERSION"));

/// The footer key from which Spark readers decide the calendar of dates and timestamps.
pub const SPARK_VERSION_METADATA_KEY: &str = "org.apache.spark.version";

/// The Spark version that Parquet files written by Sail name in their footer.
/// Spark readers use the key only to decide whether the dates and timestamps of a file are in the
/// legacy hybrid calendar: a version before 3.0.0 (3.1.0 for INT96) means they are. A file without
/// the key is read in the mode of `spark.sql.parquet.datetimeRebaseModeInRead`, whose Spark 3
/// default fails on dates before 1582-10-15 and timestamps before 1900. Sail writes them in the
/// proleptic Gregorian calendar.
pub const SPARK_VERSION_METADATA_VALUE: &str = "3.1.0";
