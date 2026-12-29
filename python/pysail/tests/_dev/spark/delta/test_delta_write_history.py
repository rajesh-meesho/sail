# SPDX-License-Identifier: Apache-2.0

import json

import pytest


def _history(spark, target):
    return spark.sql(f"DESCRIBE HISTORY {target}").orderBy("version").collect()


@pytest.mark.parametrize("mode", ["append", "overwrite", "error", "ignore"])
@pytest.mark.parametrize("partitioned", [False, True], ids=["unpartitioned", "partitioned"])
def test_write_by_path_that_creates_the_table_is_a_write(spark, tmp_path, mode, partitioned):
    path = str(tmp_path / "table")
    writer = spark.range(3).selectExpr("id", "CAST(id % 2 AS INT) AS p").write.format("delta").mode(mode)
    if partitioned:
        writer = writer.partitionBy("p")
    writer.save(path)

    [entry] = _history(spark, f"delta.`{path}`")
    assert (entry.version, entry.operation) == (0, "WRITE")
    expected_mode = {"append": "Append", "overwrite": "Overwrite", "error": "ErrorIfExists", "ignore": "Ignore"}
    assert entry.operationParameters["mode"] == expected_mode[mode]
    if partitioned:
        assert json.loads(entry.operationParameters["partitionBy"]) == ["p"]
    assert entry.operationMetrics["numOutputRows"] == "3"


def test_first_partitioned_append_has_a_write_with_the_added_partitions(spark, tmp_path):
    path = tmp_path / "table"
    spark.range(4).selectExpr("id", "CAST(id % 2 AS INT) AS p").write.format("delta").mode("append").partitionBy(
        "p"
    ).save(str(path))

    writes = [row for row in _history(spark, f"delta.`{path}`") if row.operation in ("WRITE", "UPDATE")]
    version = writes[-1].version
    commit = path / "_delta_log" / f"{version:020d}.json"
    adds = [json.loads(line)["add"] for line in commit.read_text().splitlines() if '"add"' in line]
    assert sorted({add["partitionValues"]["p"] for add in adds}) == ["0", "1"]


def test_save_as_table_that_creates_the_table_is_a_create(spark):
    table = "write_history_save_as_table"
    try:
        spark.range(2).write.format("delta").saveAsTable(table)
        [entry] = _history(spark, table)
        assert entry.operation.startswith("CREATE")
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE delta.`{path}` (id BIGINT) USING delta",
        "CREATE TABLE delta.`{path}` USING delta AS SELECT id FROM range(2)",
    ],
    ids=["create", "create_as_select"],
)
def test_sql_create_by_path_is_a_create(spark, tmp_path, statement):
    path = str(tmp_path / "table")
    spark.sql(statement.format(path=path)).collect()
    [entry] = _history(spark, f"delta.`{path}`")
    # Delta Lake names the query form CREATE TABLE AS SELECT.
    assert (entry.version, entry.operation) == (0, "CREATE TABLE")


def test_dynamic_partition_overwrite_by_path_that_creates_the_table_is_a_write(spark, tmp_path):
    path = str(tmp_path / "table")
    spark.range(4).selectExpr("id", "CAST(id % 2 AS INT) AS p").write.format("delta").mode("overwrite").partitionBy(
        "p"
    ).option("partitionOverwriteMode", "dynamic").save(path)

    [entry] = _history(spark, f"delta.`{path}`")
    assert (entry.version, entry.operation) == (0, "WRITE")
    assert entry.operationParameters["mode"] == "Overwrite"
    assert json.loads(entry.operationParameters["partitionBy"]) == ["p"]
