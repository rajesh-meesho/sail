# SPDX-License-Identifier: Apache-2.0

import pytest

from pysail.tests._dev.spark.delta.utils import _settings

SKIP_EMPTY_COMMITS = "spark.databricks.delta.skipRecordingEmptyCommits"


def _history(spark, path):
    rows = spark.sql(f"DESCRIBE HISTORY delta.`{path}`").orderBy("version").collect()
    return [(row.version, row.operation) for row in rows]


def _write(spark, path, rows, mode):
    spark.range(rows).selectExpr("id", "CAST(1 AS INT) AS p").write.format("delta").mode(mode).partitionBy("p").save(
        path
    )


@pytest.mark.parametrize("skip", [None, "true", "false"])
def test_commits_that_change_no_files(spark, tmp_path, skip):
    path = str(tmp_path / "table")
    _write(spark, path, 8, "overwrite")
    with _settings(spark, **({} if skip is None else {SKIP_EMPTY_COMMITS: skip})):
        spark.sql(f"DELETE FROM delta.`{path}` WHERE id < 0").collect()  # noqa: S608
        spark.sql(
            f"MERGE INTO delta.`{path}` t USING (SELECT -1 AS id, 1 AS p) s ON t.id = s.id "
            "WHEN MATCHED THEN UPDATE SET *"
        ).collect()
        _write(spark, path, 0, "append")
        spark.sql(f"UPDATE delta.`{path}` SET id = id WHERE id < 0").collect()  # noqa: S608
    expected = [(0, "WRITE")]
    if skip == "false":
        expected += [(1, "DELETE"), (2, "MERGE"), (3, "WRITE"), (4, "UPDATE")]
    assert _history(spark, path) == expected
    assert sorted(row.id for row in spark.read.format("delta").load(path).collect()) == list(range(8))


@pytest.mark.parametrize("skip", [None, "false"])
def test_zero_row_overwrite_records_a_write_that_removes_every_file(spark, tmp_path, skip):
    path = str(tmp_path / "table")
    _write(spark, path, 8, "overwrite")
    with _settings(spark, **({} if skip is None else {SKIP_EMPTY_COMMITS: skip})):
        _write(spark, path, 0, "overwrite")
    last = spark.sql(f"DESCRIBE HISTORY delta.`{path}`").orderBy("version", ascending=False).first()
    assert (last.version, last.operation, last.operationMetrics["numOutputRows"]) == (1, "WRITE", "0")
    assert spark.read.format("delta").load(path).count() == 0


@pytest.mark.parametrize("skip", [None, "false"])
def test_write_of_an_applied_transaction_records_nothing(spark, tmp_path, skip):
    path = str(tmp_path / "table")
    with _settings(spark, **({} if skip is None else {SKIP_EMPTY_COMMITS: skip})):
        for _ in range(2):
            spark.range(3).write.format("delta").mode("append").option("txnAppId", "app").option(
                "txnVersion", "1"
            ).save(path)
    assert _history(spark, path) == [(0, "WRITE")]
    assert spark.read.format("delta").load(path).count() == 3


@pytest.mark.parametrize("skip", [None, "false"])
def test_optimize_with_nothing_to_compact_records_nothing(spark, tmp_path, skip):
    path = str(tmp_path / "table")
    spark.range(4).selectExpr("id", "CAST(id % 2 AS INT) AS p").repartition(1).write.format("delta").partitionBy(
        "p"
    ).save(path)
    with _settings(spark, **({} if skip is None else {SKIP_EMPTY_COMMITS: skip})):
        spark.sql(f"OPTIMIZE delta.`{path}`").collect()
    assert _history(spark, path) == [(0, "WRITE")]
