# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter

import pytest

from pysail.testing.spark.session import spark_session_factory
from pysail.testing.spark.utils.sql import escape_sql_string_literal

TASKS = 4
DAYS = 3
PROPERTY = "delta.autoOptimize.optimizeWrite"
SESSION_CONFIG = "spark.databricks.delta.optimizeWrite.enabled"
BIN_SIZE_CONFIG = "spark.databricks.delta.optimizeWrite.binSize"


@pytest.fixture
def session(remote):
    with spark_session_factory(remote) as sessions:
        session = sessions.create()
        # The writer has as many tasks as the target partitions.
        session.sql(f"SET datafusion.execution.target_partitions = {TASKS}").collect()
        yield session


def _live_partition_files(path):
    """The number of files in the table for each tuple of partition column names and values."""
    live = {}
    for log in sorted((path / "_delta_log").glob("*.json")):
        for line in log.read_text().splitlines():
            action = json.loads(line)
            if "add" in action:
                live[action["add"]["path"]] = tuple(sorted(action["add"]["partitionValues"].items()))
            elif "remove" in action:
                live.pop(action["remove"]["path"], None)
    return Counter(live.values())


def _live_files(path):
    """The number of files in the table for each value of `dt`, or `None` without partitions."""
    counts = Counter()
    for values, files in _live_partition_files(path).items():
        counts[dict(values).get("dt")] += files
    return counts


def _days(session, rows):
    return session.range(0, rows, 1, TASKS).selectExpr("id", f"CAST(id % {DAYS} AS STRING) AS dt")


def _assert_rows(session, path, rows):
    row = session.read.format("delta").load(str(path)).selectExpr("count(*) AS n", "sum(id) AS s").first()
    assert (row.n, row.s) == (rows, rows * (rows - 1) // 2)


def _create_table(session, name, path, columns, partitioned, enabled):
    partitions = "PARTITIONED BY (dt)" if partitioned else ""
    properties = f"TBLPROPERTIES ('{PROPERTY}' = '{enabled}')" if enabled is not None else ""
    session.sql(
        f"CREATE TABLE {name} ({columns}) USING DELTA {partitions} "
        f"LOCATION '{escape_sql_string_literal(str(path))}' {properties}"
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_optimize_write_partitioned(session, tmp_path, enabled):
    path = tmp_path / "table"
    writer = _days(session, 1000).write.format("delta").partitionBy("dt")
    writer.option("optimizeWrite", str(enabled).lower()).save(str(path))
    files = 1 if enabled else TASKS
    assert _live_files(path) == Counter({str(day): files for day in range(DAYS)})
    _assert_rows(session, path, 1000)


@pytest.mark.parametrize("enabled", [False, True])
def test_optimize_write_unpartitioned(session, tmp_path, enabled):
    path = tmp_path / "table"
    writer = session.range(0, 1000, 1, TASKS).write.format("delta")
    writer.option("optimizeWrite", str(enabled).lower()).save(str(path))
    assert _live_files(path) == Counter({None: 1 if enabled else TASKS})
    _assert_rows(session, path, 1000)


def test_optimize_write_overwrite(session, tmp_path):
    path = tmp_path / "table"
    _days(session, 100).write.format("delta").partitionBy("dt").save(str(path))
    writer = _days(session, 1000).write.format("delta").mode("overwrite")
    writer.option("optimizeWrite", "true").save(str(path))
    assert _live_files(path) == Counter({str(day): 1 for day in range(DAYS)})
    _assert_rows(session, path, 1000)


def test_optimize_write_keeps_large_parts_in_their_tasks(session, tmp_path):
    path = tmp_path / "table"
    # Each task has more rows of the table partition than the bin size before compression.
    session.sql(f"SET {BIN_SIZE_CONFIG} = 2m").collect()
    frame = session.range(0, 1_000_000, 1, TASKS).selectExpr("id", "'a' AS dt")
    frame.write.format("delta").partitionBy("dt").option("optimizeWrite", "true").save(str(path))
    assert _live_files(path) == Counter({"a": TASKS})
    _assert_rows(session, path, 1_000_000)


@pytest.mark.parametrize(
    ("enabled", "target_file_size"),
    [(False, "100000"), (True, "100000"), (True, None)],
    ids=["set_target", "optimized_with_set_target", "optimized"],
)
def test_optimize_write_file_holds_one_bin_unless_the_target_is_set(session, tmp_path, enabled, target_file_size):
    path = tmp_path / "table"
    # Hash strings compress poorly, so each task writes several times 100,000 bytes.
    frame = session.range(0, 40_000, 1, TASKS).selectExpr("id", "sha2(CAST(id AS STRING), 256) AS s", "'a' AS dt")
    writer = frame.write.format("delta").partitionBy("dt").option("write_batch_size", "1000")
    if target_file_size is not None:
        writer = writer.option("target_file_size", target_file_size)
    writer.option("optimizeWrite", str(enabled).lower()).save(str(path))
    files = _live_files(path)["a"]
    if not enabled:
        assert files > TASKS
    elif target_file_size is not None:
        # One task writes all the rows, and closes a file at the target that the write sets.
        assert files > 1
    else:
        assert files == 1
    _assert_rows(session, path, 40_000)


@pytest.mark.parametrize("value", ["0", "1.5g", "big"])
def test_optimize_write_rejects_invalid_bin_size(session, tmp_path, value):
    session.sql(f"SET {BIN_SIZE_CONFIG} = {value}").collect()
    writer = _days(session, 100).write.format("delta").partitionBy("dt").option("optimizeWrite", "true")
    with pytest.raises(Exception, match=BIN_SIZE_CONFIG):
        writer.save(str(tmp_path / "table"))


def test_optimize_write_umbrella_property_does_not_optimize(session, tmp_path):
    # `delta.autoOptimize` turns on auto compaction in Delta Lake, but not optimized writes.
    path = tmp_path / "table"
    name = "delta_optimize_write_umbrella"
    session.sql("SET spark.databricks.delta.autoCompact.enabled = false").collect()
    session.sql(
        f"CREATE TABLE {name} (id BIGINT, dt STRING) USING DELTA PARTITIONED BY (dt) "
        f"LOCATION '{escape_sql_string_literal(str(path))}' TBLPROPERTIES ('delta.autoOptimize' = 'true')"
    )
    try:
        _days(session, 1000).write.format("delta").mode("append").saveAsTable(name)
        assert _live_files(path) == Counter({str(day): TASKS for day in range(DAYS)})
        _assert_rows(session, path, 1000)
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


def test_optimize_write_from_table_property_defaults(session, tmp_path):
    # The first write of a new table reads the property that the session defaults give it.
    path = tmp_path / "table"
    session.sql("SET spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite = true").collect()
    _days(session, 1000).write.format("delta").partitionBy("dt").save(str(path))
    assert _live_files(path) == Counter({str(day): 1 for day in range(DAYS)})
    _assert_rows(session, path, 1000)


def test_optimize_write_one_input_partition_is_not_routed(session, tmp_path):
    path = tmp_path / "table"
    name = "delta_optimize_write_one_input"
    _create_table(session, name, path, "id BIGINT, dt STRING", partitioned=True, enabled="true")
    try:
        plan = session.sql(f"EXPLAIN INSERT INTO {name} VALUES (1, 'a')").collect()[0][0]  # noqa: S608
        assert "WriterRepartitionExec" not in plan
        session.sql(f"INSERT INTO {name} VALUES (1, 'a')").collect()  # noqa: S608
        assert _live_files(path) == Counter({"a": 1})
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


@pytest.mark.parametrize(
    ("table_property", "session_config", "write_option", "optimized"),
    [
        (None, None, None, False),
        ("true", None, None, True),
        ("false", "true", None, True),
        ("true", "false", None, False),
        ("true", None, "false", False),
        ("false", "false", "true", True),
    ],
)
def test_optimize_write_setting_precedence(session, tmp_path, table_property, session_config, write_option, optimized):
    path = tmp_path / "table"
    name = "delta_optimize_write_precedence"
    _create_table(session, name, path, "id BIGINT, dt STRING", partitioned=True, enabled=table_property)
    try:
        if session_config is not None:
            session.sql(f"SET {SESSION_CONFIG} = {session_config}")
        writer = _days(session, 1000).write.format("delta").mode("append")
        if write_option is not None:
            writer = writer.option("optimizeWrite", write_option)
        writer.saveAsTable(name)
        files = 1 if optimized else TASKS
        assert _live_files(path) == Counter({str(day): files for day in range(DAYS)})
        _assert_rows(session, path, 1000)
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


def test_optimize_write_rejects_invalid_property(session, tmp_path):
    path = tmp_path / "table"
    name = "delta_optimize_write_invalid"
    try:
        with pytest.raises(Exception, match=f"invalid boolean value for {PROPERTY}"):
            _create_table(session, name, path, "id BIGINT, dt STRING", partitioned=True, enabled="maybe")
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


@pytest.mark.parametrize(
    ("value", "sort"),
    [
        ("IF(id % 5 = 0, NULL, CAST(id % 3 AS STRING))", True),
        ("'2026-12-19'", False),
    ],
    ids=["values", "constant"],
)
def test_optimize_write_plan(session, tmp_path, value, sort):
    path = tmp_path / "table"
    name = "delta_optimize_write_plan"
    _create_table(session, name, path, "id BIGINT, dt STRING", partitioned=True, enabled="true")
    try:
        plan = session.sql(
            f"EXPLAIN INSERT INTO {name} SELECT id, {value} FROM range(0, 1000, 1, 4)"  # noqa: S608
        ).collect()[0][0]
        operators = [line.strip().split(":")[0].split("(")[0] for line in plan.splitlines() if line.strip()]
        start = operators.index("DeltaWriterExec")
        if sort:
            # Each writer task sorts the rows that it receives, and the rows are not sorted
            # before they are routed.
            assert operators[start : start + 3] == ["DeltaWriterExec", "SortExec", "WriterRepartitionExec"]
            assert operators.count("SortExec") == 1
        else:
            # The rows of a partition value that is the same in every row need no sort.
            assert operators[start : start + 2] == ["DeltaWriterExec", "WriterRepartitionExec"]
            assert "SortExec" not in operators
    finally:
        session.sql(f"DROP TABLE IF EXISTS {name}")


def test_optimize_write_replace_where(session, tmp_path):
    path = tmp_path / "table"
    _days(session, 1000).write.format("delta").partitionBy("dt").option("optimizeWrite", "true").save(str(path))
    # The rewrite writes the new rows and the rows that the condition keeps from the same files.
    writer = _days(session, 500).write.format("delta").mode("overwrite").option("replaceWhere", "id < 500")
    writer.option("optimizeWrite", "true").save(str(path))
    assert _live_files(path) == Counter({str(day): 1 for day in range(DAYS)})
    _assert_rows(session, path, 1000)


def test_optimize_write_one_task(session, tmp_path):
    path = tmp_path / "table"
    session.sql("SET datafusion.execution.target_partitions = 1").collect()
    writer = _days(session, 1000).write.format("delta").partitionBy("dt")
    writer.option("optimizeWrite", "true").save(str(path))
    assert _live_files(path) == Counter({str(day): 1 for day in range(DAYS)})
    _assert_rows(session, path, 1000)


def test_optimize_write_ignores_query_partitions(session, tmp_path):
    path = tmp_path / "table"
    writer = _days(session, 1000).repartition(TASKS).write.format("delta").partitionBy("dt")
    writer.option("optimizeWrite", "true").save(str(path))
    assert _live_files(path) == Counter({str(day): 1 for day in range(DAYS)})
    _assert_rows(session, path, 1000)


def test_optimize_write_null_and_multiple_partition_columns(session, tmp_path):
    path = tmp_path / "table"
    frame = session.range(0, 1200, 1, TASKS).selectExpr(
        "id", "IF(id % 4 = 0, NULL, CAST(id % 3 AS STRING)) AS dt", "CAST(id % 2 AS INT) AS region"
    )
    writer = frame.write.format("delta").partitionBy("dt", "region").option("optimizeWrite", "true")
    writer.save(str(path))
    files = _live_partition_files(path)
    # Null values of `dt` are on even rows only, so there are seven pairs of values.
    assert len(files) == 7
    assert set(files.values()) == {1}
    assert (("dt", None), ("region", "0")) in files
    _assert_rows(session, path, 1200)


@pytest.mark.parametrize(
    "expression",
    ["CAST(id % 3 AS INT)", "DATE_ADD(DATE'2024-01-01', CAST(id % 3 AS INT))"],
    ids=["int", "date"],
)
def test_optimize_write_typed_partition_column(session, tmp_path, expression):
    path = tmp_path / "table"
    frame = session.range(0, 1000, 1, TASKS).selectExpr("id", f"{expression} AS dt")
    frame.write.format("delta").partitionBy("dt").option("optimizeWrite", "true").save(str(path))
    files = _live_files(path)
    assert len(files) == DAYS
    assert set(files.values()) == {1}
    _assert_rows(session, path, 1000)


def test_optimize_write_many_partition_values(session, tmp_path):
    path = tmp_path / "table"
    frame = session.range(0, 20_000, 1, TASKS).selectExpr("id", "CAST(id % 500 AS STRING) AS dt")
    frame.write.format("delta").partitionBy("dt").option("optimizeWrite", "true").save(str(path))
    assert _live_files(path) == Counter({str(day): 1 for day in range(500)})
    _assert_rows(session, path, 20_000)


ROW_LEVEL_STATEMENTS = {
    "update": "UPDATE {name} SET v = v + 1 WHERE id % 7 = 0",
    "delete": "DELETE FROM {name} WHERE id % 7 = 0",
    "merge": (
        "MERGE INTO {name} t "
        "USING (SELECT id, CAST(id % 3 AS STRING) AS dt, id * 10 AS v FROM range(990, 1100, 1, 4)) s "
        "ON t.id = s.id AND t.dt = s.dt "
        "WHEN MATCHED AND s.id % 2 = 0 THEN DELETE "
        "WHEN MATCHED THEN UPDATE SET v = s.v "
        "WHEN NOT MATCHED THEN INSERT *"
    ),
}


def _last_commit(path):
    """The actions of the latest commit of the table."""
    latest = max((path / "_delta_log").glob("*.json"))
    return [json.loads(line) for line in latest.read_text().splitlines()]


@pytest.mark.timeout(300)
@pytest.mark.parametrize("deletion_vectors", [False, True])
@pytest.mark.parametrize("statement", sorted(ROW_LEVEL_STATEMENTS))
def test_optimize_write_row_level(session, tmp_path, statement, deletion_vectors):
    # A MERGE into a partitioned table routes its rows unless this is off, so here the table
    # property alone decides.
    session.sql("SET spark.databricks.delta.merge.repartitionBeforeWrite.enabled = false").collect()
    results = {}
    for enabled in [False, True]:
        name = f"delta_optimize_write_{statement}_{int(deletion_vectors)}_{int(enabled)}"
        path = tmp_path / name
        session.sql(
            f"CREATE TABLE {name} (id BIGINT, dt STRING, v BIGINT) USING DELTA PARTITIONED BY (dt) "
            f"LOCATION '{escape_sql_string_literal(str(path))}' "
            f"TBLPROPERTIES ('{PROPERTY}' = '{str(enabled).lower()}', "
            f"'delta.enableDeletionVectors' = '{str(deletion_vectors).lower()}')"
        )
        try:
            # Every task writes every day, so the rows of each day are in several files.
            seed = session.range(0, 1000, 1, TASKS).selectExpr("id", f"CAST(id % {DAYS} AS STRING) AS dt", "id AS v")
            seed.write.format("delta").mode("append").option("optimizeWrite", "false").saveAsTable(name)
            sql = ROW_LEVEL_STATEMENTS[statement].format(name=name)
            plan = "\n".join(row[0] for row in session.sql(f"EXPLAIN {sql}").collect())
            # A DELETE with deletion vectors writes no rows. The UPDATE reads the small seed
            # files as one partition, whose rows one task writes without a route.
            writes = not (statement == "delete" and deletion_vectors)
            routed = enabled and writes and statement != "update"
            assert ("WriterRepartitionExec" in plan) == routed
            session.sql(sql).collect()
            rows = session.table(name).orderBy("id").collect()
            actions = _last_commit(path)
            metrics = next(action["commitInfo"]["operationMetrics"] for action in actions if "commitInfo" in action)
            # With deletion vectors, the commit also adds the files that it marks rows of.
            added = Counter(
                action["add"]["partitionValues"].get("dt")
                for action in actions
                if "add" in action and not action["add"].get("deletionVector")
            )
            results[enabled] = (rows, {k: v for k, v in metrics.items() if k.endswith("Rows")}, added)
        finally:
            session.sql(f"DROP TABLE IF EXISTS {name}")
    plain_rows, plain_metrics, plain_added = results[False]
    rows, metrics, added = results[True]
    assert rows == plain_rows
    assert metrics == plain_metrics
    # The written rows of each day are in one file.
    assert set(added) == set(plain_added)
    assert all(files == 1 for files in added.values()), added
