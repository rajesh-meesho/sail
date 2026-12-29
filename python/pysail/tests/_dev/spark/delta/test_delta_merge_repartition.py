# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter

import pytest

from pysail.testing.spark.session import spark_session_factory
from pysail.testing.spark.utils.sql import escape_sql_string_literal

TASKS = 4
DAYS = 4
REPARTITION_CONFIG = "spark.databricks.delta.merge.repartitionBeforeWrite.enabled"


@pytest.fixture
def session(remote):
    with spark_session_factory(remote) as sessions:
        session = sessions.create()
        session.sql(f"SET datafusion.execution.target_partitions = {TASKS}").collect()
        yield session


def _added_files(path):
    """The number of files that the latest commit adds for each value of `dt`."""
    latest = max((path / "_delta_log").glob("*.json"))
    actions = [json.loads(line) for line in latest.read_text().splitlines()]
    return Counter(action["add"]["partitionValues"]["dt"] for action in actions if "add" in action)


def _merge(session, name, path):
    session.sql(
        f"CREATE TABLE {name} (id BIGINT, dt STRING, v BIGINT) USING DELTA PARTITIONED BY (dt) "
        f"LOCATION '{escape_sql_string_literal(str(path))}'"
    )
    # Every task writes every day, so each day starts with several files.
    seed = session.range(0, 40, 1, TASKS).selectExpr("id", f"CAST(id % {DAYS} AS STRING) AS dt", "id AS v")
    seed.write.format("delta").mode("append").saveAsTable(name)
    session.range(20, 60, 1, TASKS).selectExpr(
        "id", f"CAST(id % {DAYS} AS STRING) AS dt", "id * 10 AS v"
    ).createOrReplaceTempView("merge_source")
    session.sql(
        f"MERGE INTO {name} t USING merge_source s ON t.id = s.id AND t.dt = s.dt "
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    )
    rows = session.table(name).selectExpr("count(*) AS n", "sum(v) AS s").first()
    assert (rows.n, rows.s) == (60, sum(range(20)) + sum(v * 10 for v in range(20, 60)))


def _merge_plan(session, name):
    return "\n".join(
        row[0]
        for row in session.sql(
            f"EXPLAIN MERGE INTO {name} t USING merge_source s ON t.id = s.id AND t.dt = s.dt "
            "WHEN MATCHED THEN UPDATE SET *"
        ).collect()
    )


def test_merge_routes_the_parts_of_each_table_partition(session, tmp_path):
    name = "delta_merge_repartition"
    path = tmp_path / name
    try:
        _merge(session, name, path)
        assert _added_files(path) == Counter({str(day): 1 for day in range(DAYS)})
        plan = _merge_plan(session, name)
        # The writer routes the parts of each task instead of a repartitioning by the partition column.
        assert "WriterRouteExec" in plan
        assert not re.search(r"Hash\(\[dt@\d+\]", plan), plan
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


def test_merge_without_repartition_writes_the_parts_of_each_task(session, tmp_path):
    name = "delta_merge_no_repartition"
    path = tmp_path / name
    session.sql(f"SET {REPARTITION_CONFIG} = false").collect()
    try:
        _merge(session, name, path)
        added = _added_files(path)
        assert set(added) == {str(day) for day in range(DAYS)}
        assert max(added.values()) > 1, added
        assert "WriterRouteExec" not in _merge_plan(session, name)
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


def test_merge_with_optimized_write_routes_the_parts_of_each_task(session, tmp_path):
    name = "delta_merge_optimized_write"
    path = tmp_path / name
    session.sql("SET spark.databricks.delta.optimizeWrite.enabled = true").collect()
    session.sql(f"SET {REPARTITION_CONFIG} = false").collect()
    try:
        _merge(session, name, path)
        assert _added_files(path) == Counter({str(day): 1 for day in range(DAYS)})
        assert "WriterRouteExec" in _merge_plan(session, name)
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


def test_merge_writes_a_large_table_partition_with_several_files(session, tmp_path):
    path = tmp_path / "t"
    rows = 20000
    session.range(0, rows, 1, TASKS).selectExpr("id", "'d' AS dt", "id AS v").write.format("delta").partitionBy(
        "dt"
    ).save(str(path))
    session.range(0, rows, 1, TASKS).selectExpr("id", "'d' AS dt", "id * 10 AS v").createOrReplaceTempView(
        "merge_source"
    )
    merge = (
        f"MERGE INTO delta.`{path}` t USING merge_source s ON t.id = s.id AND t.dt = s.dt "
        "WHEN MATCHED THEN UPDATE SET *"
    )
    # The table partition is smaller than the default bin, so one task writes it in one file.
    session.sql(merge).collect()
    assert _added_files(path) == Counter({"d": 1})
    session.sql("SET spark.databricks.delta.optimizeWrite.binSize = 64k").collect()
    session.sql(merge).collect()
    assert _added_files(path)["d"] > 1
    result = session.read.format("delta").load(str(path)).selectExpr("count(*) AS n", "sum(v) AS s").first()
    assert (result.n, result.s) == (rows, 10 * rows * (rows - 1) // 2)


def test_unpartitioned_merge(session, tmp_path):
    path = tmp_path / "t"
    session.range(0, 40, 1, TASKS).selectExpr("id", "id AS v").write.format("delta").save(str(path))
    session.range(20, 60, 1, TASKS).selectExpr("id", "id * 10 AS v").createOrReplaceTempView("merge_source")
    session.sql(
        f"MERGE INTO delta.`{path}` t USING merge_source s ON t.id = s.id "
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    ).collect()
    rows = session.read.format("delta").load(str(path)).selectExpr("count(*) AS n", "sum(v) AS s").first()
    assert (rows.n, rows.s) == (60, sum(range(20)) + sum(v * 10 for v in range(20, 60)))
