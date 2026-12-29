# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from pysail.testing.spark.session import spark_session_factory

AUTO_COMPACT = "delta.autoOptimize.autoCompact"
MIN_FILE_SIZE_CONFIG = "spark.databricks.delta.autoCompact.minFileSize"
ENABLED_CONFIG = "spark.databricks.delta.autoCompact.enabled"
MIN_NUM_FILES_CONFIG = "spark.databricks.delta.autoCompact.minNumFiles"
THROW_ON_ERROR_CONFIG = "spark.databricks.delta.postCommitHook.throwOnError"


@pytest.fixture
def session(remote):
    with spark_session_factory(remote) as sessions:
        yield sessions.create()


def _live_files(path):
    """The sizes of the live data files of the table, by path."""
    live = {}
    for log in sorted((path / "_delta_log").glob("*.json")):
        for line in log.read_text().splitlines():
            action = json.loads(line)
            if "add" in action:
                live[action["add"]["path"]] = action["add"]["size"]
            elif "remove" in action:
                live.pop(action["remove"]["path"], None)
    return live


def _history(session, path):
    """The operation and the operation parameters of each version."""
    rows = session.sql(f"DESCRIBE HISTORY delta.`{path}`").orderBy("version").collect()
    return [(row.operation, dict(row.operationParameters)) for row in rows]


def _operations(session, path):
    return [operation for operation, _ in _history(session, path)]


def _create(session, path, properties, extra="PARTITIONED BY (p)"):
    session.sql(f"CREATE TABLE delta.`{path}` (id BIGINT, p INT) USING delta {extra} TBLPROPERTIES ({properties})")


def _append(session, path, files, rows=8):
    session.range(0, rows, 1, files).selectExpr("id", "CAST(1 AS INT) AS p").write.format("delta").mode("append").save(
        str(path)
    )
    return len(_live_files(path))


def test_a_partition_is_compacted_after_its_first_write_then_at_min_num_files(session, tmp_path):
    path = tmp_path / "t"
    _create(session, path, f"'delta.autoOptimize' = 'true', '{AUTO_COMPACT}' = 'false'")
    assert [_append(session, path, 3) for _ in range(3)] == [1, 4, 7]
    history = _history(session, path)
    assert [operation for operation, _ in history] == ["CREATE TABLE", "WRITE", "OPTIMIZE", "WRITE", "WRITE"]
    assert history[2][1]["auto"] == "true"
    # The predicate text is Sail's; Delta Lake renders the same condition as ('p <=> cast(1 as int)).
    assert json.loads(history[2][1]["predicate"]) == ["(`p` <=> '1')"]
    row = session.read.format("delta").load(str(path)).selectExpr("count(*) AS n", "sum(id) AS s").first()
    assert (row.n, row.s) == (24, 3 * 28)


def test_one_file_per_write_is_not_compacted(session, tmp_path):
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true'")
    assert [_append(session, path, 1) for _ in range(3)] == [1, 2, 3]
    assert _operations(session, path) == ["CREATE TABLE", "WRITE", "WRITE", "WRITE"]


def test_files_above_the_minimum_size_do_not_count(session, tmp_path):
    probe = tmp_path / "probe"
    _append(session, probe, 3, rows=3000)
    single = max(_live_files(probe).values())
    merged = tmp_path / "merged"
    _append(session, merged, 1, rows=3000)
    min_file_size = (single + max(_live_files(merged).values())) // 2
    session.conf.set(MIN_FILE_SIZE_CONFIG, str(min_file_size))
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true'")
    # The compacted file is above the minimum size, so the partition has no count until the
    # next write, which compacts the small files of that write again.
    assert [_append(session, path, 3, rows=3000) for _ in range(4)] == [1, 2, 3, 4]
    assert _operations(session, path) == ["CREATE TABLE"] + ["WRITE", "OPTIMIZE"] * 4


def test_a_clustered_table_is_compacted_as_a_whole(session, tmp_path):
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true'", extra="CLUSTER BY (id)")
    assert [_append(session, path, 3) for _ in range(3)] == [1, 4, 7]
    history = _history(session, path)
    assert [operation for operation, _ in history] == ["CREATE TABLE", "WRITE", "OPTIMIZE", "WRITE", "WRITE"]
    parameters = history[2][1]
    assert (parameters["predicate"], parameters["auto"], parameters["clusterBy"], parameters["isFull"]) == (
        "[]",
        "true",
        '["id"]',
        "false",
    )


def test_a_delete_with_deletion_vectors_is_not_compacted(session, tmp_path):
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true', 'delta.enableDeletionVectors' = 'true'")
    for _ in range(2):
        _append(session, path, 1, rows=30)
    session.sql(f"DELETE FROM delta.`{path}` WHERE id = 3").collect()  # noqa: S608
    assert len(_live_files(path)) == 2
    assert _operations(session, path) == ["CREATE TABLE", "WRITE", "WRITE", "DELETE"]


def test_a_table_created_from_a_query_is_compacted(session, tmp_path):
    path = tmp_path / "t"
    session.sql(
        f"CREATE TABLE delta.`{path}` USING delta PARTITIONED BY (p) TBLPROPERTIES ('{AUTO_COMPACT}' = 'true') "  # noqa: S608
        "AS SELECT id, CAST(1 AS INT) AS p FROM range(0, 30, 1, 3)"
    ).collect()
    operations = _operations(session, path)
    # Delta Lake names the first version CREATE TABLE AS SELECT.
    assert operations[0].startswith("CREATE TABLE")
    assert operations[1:] == ["OPTIMIZE"]
    assert len(_live_files(path)) == 1


def test_a_merge_compacts_files_written_before_the_property(session, tmp_path):
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'false'")
    _append(session, path, 3, rows=30)
    session.sql(f"ALTER TABLE delta.`{path}` SET TBLPROPERTIES ('{AUTO_COMPACT}' = 'true')").collect()
    session.range(25, 35, 1, 2).selectExpr("id", "CAST(1 AS INT) AS p").createOrReplaceTempView("src")
    session.sql(
        f"MERGE INTO delta.`{path}` d USING src s ON d.id = s.id "
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    ).collect()
    assert _operations(session, path)[-2:] == ["MERGE", "OPTIMIZE"]
    assert len(_live_files(path)) == 1
    row = session.read.format("delta").load(str(path)).selectExpr("count(*) AS n", "sum(id) AS s").first()
    assert (row.n, row.s) == (35, 35 * 34 // 2)


def test_an_unpartitioned_table_is_compacted_after_its_first_overwrite(session, tmp_path):
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true'", extra="")
    for _ in range(2):
        session.range(0, 30, 1, 3).selectExpr("id", "CAST(1 AS INT) AS p").write.format("delta").mode("overwrite").save(
            str(path)
        )
    assert _operations(session, path) == ["CREATE TABLE", "WRITE", "OPTIMIZE", "WRITE"]
    assert len(_live_files(path)) == 3


@pytest.mark.parametrize(
    ("property_value", "session_value", "compacted"), [("true", "false", False), ("false", "true", True)]
)
def test_the_session_setting_overrides_the_table_property(session, tmp_path, property_value, session_value, compacted):
    session.conf.set(ENABLED_CONFIG, session_value)
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = '{property_value}'")
    assert _append(session, path, 3) == (1 if compacted else 3)
    assert _operations(session, path) == ["CREATE TABLE"] + (["WRITE", "OPTIMIZE"] if compacted else ["WRITE"])


def test_the_commit_of_a_compaction_lowers_the_file_count(session, tmp_path):
    session.conf.set(MIN_NUM_FILES_CONFIG, "5")
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true'")
    assert [_append(session, path, 3) for _ in range(3)] == [1, 4, 1]
    assert _operations(session, path) == ["CREATE TABLE", "WRITE", "OPTIMIZE", "WRITE", "WRITE", "OPTIMIZE"]


def test_an_invalid_setting_leaves_the_write_uncompacted(session, tmp_path):
    session.conf.set(ENABLED_CONFIG, "auto")
    path = tmp_path / "t"
    _create(session, path, f"'{AUTO_COMPACT}' = 'true'")
    assert _append(session, path, 3) == 3
    assert _operations(session, path) == ["CREATE TABLE", "WRITE"]


def test_throw_on_error_fails_the_statement_after_its_commit(session):
    table = "auto_compact_throw_on_error"
    session.conf.set(ENABLED_CONFIG, "auto")
    session.conf.set(THROW_ON_ERROR_CONFIG, "true")
    try:
        with pytest.raises(Exception, match="Auto compaction settings are invalid"):
            session.sql(
                f"CREATE TABLE {table} USING delta TBLPROPERTIES ('{AUTO_COMPACT}' = 'true') "  # noqa: S608
                "AS SELECT id FROM range(0, 30, 1, 3)"
            ).collect()
        session.conf.unset(THROW_ON_ERROR_CONFIG)
        [entry] = session.sql(f"DESCRIBE HISTORY {table}").collect()
        assert entry.operation.startswith("CREATE")
        assert session.table(table).selectExpr("sum(id) AS s").first().s == 435
    finally:
        session.sql(f"DROP TABLE IF EXISTS {table}").collect()
