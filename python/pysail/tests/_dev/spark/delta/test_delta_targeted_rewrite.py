# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S608
"""A copy-on-write UPDATE or MERGE rewrites exactly the files that hold a changed row, also when it
touches more files than a dynamic filter lists by value."""

import json

from pysail.testing.spark.utils.sql import escape_sql_string_literal

FILES = 400
ROWS_PER_FILE = 5
ROWS = FILES * ROWS_PER_FILE


def _create(spark, path, table):
    spark.sql(
        f"CREATE TABLE {table} (id BIGINT, v BIGINT) USING delta "
        f"LOCATION '{escape_sql_string_literal(str(path))}' "
        "TBLPROPERTIES ('delta.enableDeletionVectors' = 'false')"
    )
    # Each file holds ids 5k to 5k + 4 for one k.
    spark.range(0, ROWS, 1, FILES).selectExpr("id", "id * 10 AS v").write.format("delta").mode("append").save(
        str(path)
    )


def _commits(path):
    return [
        [json.loads(line) for line in commit.read_text().splitlines()]
        for commit in sorted((path / "_delta_log").glob("*.json"))
    ]


def _first_ids(path):
    """The least id of each active file, by its path."""
    files = {}
    for actions in _commits(path):
        for action in actions:
            if "add" in action:
                files[action["add"]["path"]] = json.loads(action["add"]["stats"])["minValues"]["id"]
            elif "remove" in action:
                files.pop(action["remove"]["path"], None)
    return files


def _latest(path):
    actions = _commits(path)[-1]
    removed = {action["remove"]["path"] for action in actions if "remove" in action}
    metrics = next(action["commitInfo"]["operationMetrics"] for action in actions if "commitInfo" in action)
    return removed, metrics


def test_update_rewrites_only_the_files_with_an_updated_row(spark, tmp_path):
    table = "delta_targeted_rewrite_update"
    _create(spark, tmp_path, table)
    try:
        files = _first_ids(tmp_path)
        assert len(files) == FILES
        # The first row of every second file.
        spark.sql(f"UPDATE {table} SET v = v + 1 WHERE id % 10 = 0").collect()
        removed, metrics = _latest(tmp_path)
        assert removed == {path for path, first in files.items() if first % 10 == 0}
        assert len(removed) == FILES // 2
        assert [int(metrics[name]) for name in ("numRemovedFiles", "numUpdatedRows", "numCopiedRows")] == [
            FILES // 2,
            FILES // 2,
            FILES // 2 * (ROWS_PER_FILE - 1),
        ]
        rows = spark.sql(f"SELECT id, v FROM {table} ORDER BY id").collect()
        assert [(row.id, row.v) for row in rows] == [(i, i * 10 + (i % 10 == 0)) for i in range(ROWS)]
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_merge_rewrites_only_the_files_with_a_matched_row(spark, tmp_path):
    table = "delta_targeted_rewrite_merge"
    _create(spark, tmp_path, table)
    try:
        files = _first_ids(tmp_path)
        assert len(files) == FILES
        # The first row of every second file matches, and 50 new ids are inserted.
        spark.sql(
            f"MERGE INTO {table} t "
            f"USING (SELECT id, -id AS v FROM range(0, {ROWS + 50}) WHERE id % 10 = 5 OR id >= {ROWS}) s "
            "ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v WHEN NOT MATCHED THEN INSERT *"
        ).collect()
        removed, metrics = _latest(tmp_path)
        assert removed == {path for path, first in files.items() if first % 10 == 5}
        assert len(removed) == FILES // 2
        names = ("numTargetFilesRemoved", "numTargetRowsUpdated", "numTargetRowsCopied", "numTargetRowsInserted")
        assert [int(metrics[name]) for name in names] == [
            FILES // 2,
            FILES // 2,
            FILES // 2 * (ROWS_PER_FILE - 1),
            50,
        ]
        rows = spark.sql(f"SELECT id, v FROM {table} ORDER BY id").collect()
        expected = [(i, -i if i % 10 == 5 else i * 10) for i in range(ROWS)] + [(i, -i) for i in range(ROWS, ROWS + 50)]
        assert [(row.id, row.v) for row in rows] == expected
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")
