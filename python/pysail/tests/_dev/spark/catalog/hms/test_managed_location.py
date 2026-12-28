# SPDX-License-Identifier: Apache-2.0

"""A dropped table keeps its files, so its default location cannot hold a new table.

`DROP TABLE` in the Hive Metastore catalog removes only the metastore entry. A new
table with the same name and no `LOCATION` would get the same default location, and
would read the rows of the dropped table, so Sail rejects it instead.
"""

from __future__ import annotations

import pytest

_BUCKET = "hms-warehouse"


@pytest.mark.parametrize("table_format", ["delta", "parquet"])
def test_a_new_table_does_not_adopt_the_files_of_a_dropped_table(spark, table_format):
    database = f"managed_location_{table_format}"
    spark.sql(f"DROP DATABASE IF EXISTS {database} CASCADE")
    spark.sql(f"CREATE DATABASE {database} LOCATION 's3://{_BUCKET}/{database}'")
    try:
        spark.sql(f"CREATE TABLE {database}.t (x INT) USING {table_format}")
        assert spark.sql(f"INSERT INTO {database}.t VALUES (1)").collect() == []  # noqa: S608
        spark.sql(f"DROP TABLE {database}.t")

        for statement in [
            f"CREATE TABLE {database}.t (x INT) USING {table_format}",
            f"CREATE TABLE {database}.t USING {table_format} AS SELECT 'z' AS y",
        ]:
            with pytest.raises(Exception, match="LOCATION_ALREADY_EXISTS"):
                spark.sql(statement).collect()
            assert spark.sql(f"SHOW TABLES IN {database}").collect() == []
        with pytest.raises(Exception, match="LOCATION_ALREADY_EXISTS"):
            spark.sql("SELECT 'z' AS y").write.format(table_format).saveAsTable(f"{database}.t")
        assert spark.sql(f"SHOW TABLES IN {database}").collect() == []

        # A table with its own location is not affected.
        spark.sql(
            f"CREATE TABLE {database}.t USING {table_format} LOCATION 's3://{_BUCKET}/{database}/t2' AS SELECT 'z' AS y"
        ).collect()
        assert [row.y for row in spark.sql(f"SELECT y FROM {database}.t").collect()] == ["z"]  # noqa: S608
    finally:
        spark.sql(f"DROP DATABASE IF EXISTS {database} CASCADE")


@pytest.mark.parametrize("table_format", ["delta", "parquet"])
def test_a_dropped_table_without_data_does_not_block_its_name(spark, table_format):
    database = f"managed_location_empty_{table_format}"
    spark.sql(f"DROP DATABASE IF EXISTS {database} CASCADE")
    spark.sql(f"CREATE DATABASE {database} LOCATION 's3://{_BUCKET}/{database}'")
    try:
        spark.sql(f"CREATE TABLE {database}.t (x INT) USING {table_format}")
        if table_format == "delta":
            # A Delta table writes its log when it is created, so its location holds data.
            spark.sql(f"DROP TABLE {database}.t")
            with pytest.raises(Exception, match="LOCATION_ALREADY_EXISTS"):
                spark.sql(f"CREATE TABLE {database}.t (x INT) USING {table_format}").collect()
        else:
            spark.sql(f"DROP TABLE {database}.t")
            spark.sql(f"CREATE TABLE {database}.t (x INT) USING {table_format}")
            assert spark.sql(f"SELECT * FROM {database}.t").collect() == []  # noqa: S608
    finally:
        spark.sql(f"DROP DATABASE IF EXISTS {database} CASCADE")


@pytest.mark.parametrize("table_format", ["delta", "parquet"])
def test_statements_on_an_existing_table_are_not_affected(spark, table_format):
    database = f"managed_location_existing_{table_format}"
    spark.sql(f"DROP DATABASE IF EXISTS {database} CASCADE")
    spark.sql(f"CREATE DATABASE {database} LOCATION 's3://{_BUCKET}/{database}'")
    try:
        spark.sql(f"CREATE TABLE {database}.t (x INT) USING {table_format}")
        assert spark.sql(f"INSERT INTO {database}.t VALUES (1)").collect() == []  # noqa: S608
        spark.sql(f"CREATE TABLE IF NOT EXISTS {database}.t (x INT) USING {table_format}")
        assert [row.x for row in spark.sql(f"SELECT x FROM {database}.t").collect()] == [1]  # noqa: S608
        assert spark.sql(f"INSERT OVERWRITE {database}.t VALUES (2)").collect() == []  # noqa: S608
        assert [row.x for row in spark.sql(f"SELECT x FROM {database}.t").collect()] == [2]  # noqa: S608
        spark.sql("SELECT 3 AS x").write.format(table_format).mode("append").saveAsTable(f"{database}.t")
        assert sorted(row.x for row in spark.sql(f"SELECT x FROM {database}.t").collect()) == [2, 3]  # noqa: S608
        # The Hive Metastore catalog replaces only Delta tables.
        if table_format == "delta":
            spark.sql(f"CREATE OR REPLACE TABLE {database}.t USING delta AS SELECT 4 AS x").collect()
            assert [row.x for row in spark.sql(f"SELECT x FROM {database}.t").collect()] == [4]  # noqa: S608
            spark.sql("SELECT 5 AS x").write.format("delta").mode("overwrite").saveAsTable(f"{database}.t")
            assert [row.x for row in spark.sql(f"SELECT x FROM {database}.t").collect()] == [5]  # noqa: S608
    finally:
        spark.sql(f"DROP DATABASE IF EXISTS {database} CASCADE")
