# SPDX-License-Identifier: Apache-2.0

"""`ROW_NUMBER() ... = 1` filters, which keep one row per partition key."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.spark(skip_if_jvm=True, reason="Sail physical plans")

ROWS = 200_000


def _key(i: int, keys: int) -> int | None:
    return None if i % 101 == 0 else i % keys


def _ts(i: int) -> int | None:
    return None if i % 13 == 0 else (i * 31) % 97


def _source(keys: int) -> str:
    return f"""
        SELECT
          id,
          CASE WHEN id % 101 = 0 THEN NULL ELSE id % {keys} END AS k,
          CASE WHEN id % 13 = 0 THEN NULL ELSE (id * 31) % 97 END AS ts,
          concat('v', CAST(id AS STRING)) AS v
        FROM range(0, {ROWS}, 1, 8)
    """  # noqa: S608


@pytest.mark.parametrize("keys", [1_000, 190_000], ids=["repeated-keys", "mostly-distinct-keys"])
def test_row_number_equal_to_one_keeps_a_first_row_of_each_key(spark, keys):
    query = f"""
        SELECT id, k, ts, v, rn FROM (
          SELECT *, row_number() OVER (PARTITION BY k ORDER BY ts DESC NULLS LAST) AS rn
          FROM ({_source(keys)})
        ) WHERE rn = 1
    """  # noqa: S608
    assert "FirstRowPerKeyExec" in spark.sql(query)._explain_string()  # noqa: SLF001

    # Rows that tie on `ts` may be kept in any order, so any of them is a valid answer.
    best: dict[int | None, int | None] = {}
    for i in range(ROWS):
        k, ts = _key(i, keys), _ts(i)
        current = best.get(k)
        if k not in best or (ts is not None and (current is None or ts > current)):
            best[k] = ts

    rows = spark.sql(query).collect()
    assert len(rows) == len(best)
    assert len({row.k for row in rows}) == len(best)
    for row in rows:
        assert row.k == _key(row.id, keys)
        assert row.ts == _ts(row.id)
        assert row.ts == best[row.k]
        assert row.v == f"v{row.id}"
        assert row.rn == 1


def test_row_number_equal_to_one_with_two_keys_and_two_order_columns(spark):
    query = f"""
        SELECT id, k1, k2, rn FROM (
          SELECT *, row_number() OVER (PARTITION BY k1, k2 ORDER BY ts ASC NULLS FIRST, id DESC) AS rn
          FROM (
            SELECT id, concat('k', CAST(id % 37 AS STRING)) AS k1, id % 11 AS k2,
              CASE WHEN id % 7 = 0 THEN NULL ELSE id % 5 END AS ts
            FROM range(0, {ROWS}, 1, 8)
          )
        ) WHERE rn <= 1
    """  # noqa: S608
    assert "FirstRowPerKeyExec" in spark.sql(query)._explain_string()  # noqa: SLF001

    expected: dict[tuple[str, int], tuple[tuple[int, int], int]] = {}
    for i in range(ROWS):
        key = (f"k{i % 37}", i % 11)
        ts = None if i % 7 == 0 else i % 5
        # `ts ASC NULLS FIRST, id DESC`, as a tuple that sorts the same way
        rank = (-1 if ts is None else ts, -i)
        if key not in expected or rank < expected[key][0]:
            expected[key] = (rank, i)

    rows = spark.sql(query).collect()
    assert sorted((row.k1, row.k2, row.id, row.rn) for row in rows) == sorted(
        (k1, k2, i, 1) for (k1, k2), (_, i) in expected.items()
    )


def test_row_number_equal_to_one_over_lambda_functions(spark):
    query = f"""
        SELECT k, ts, doubled, rn FROM (
          SELECT *, row_number() OVER (PARTITION BY k ORDER BY ts DESC) AS rn
          FROM (
            SELECT id % 100 AS k, id AS ts, transform(array(id, id + 1), x -> x * 2) AS doubled
            FROM range(0, {ROWS}, 1, 8)
            WHERE exists(array(id, id + 3), x -> x % 5 = 0)
          )
        ) WHERE rn = 1
    """  # noqa: S608
    latest: dict[int, int] = {}
    for i in range(ROWS):
        if i % 5 == 0 or (i + 3) % 5 == 0:
            latest[i % 100] = i

    rows = spark.sql(query).collect()
    assert sorted((row.k, row.ts, list(row.doubled), row.rn) for row in rows) == sorted(
        (k, i, [2 * i, 2 * i + 2], 1) for k, i in latest.items()
    )
