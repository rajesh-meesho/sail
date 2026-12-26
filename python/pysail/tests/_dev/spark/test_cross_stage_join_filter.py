# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S608

import collections
import os
import re
from contextlib import contextmanager
from decimal import Decimal

import pytest

# The facts and the dimension have NULL keys. The dimension rows with `k % 61 = 7` have few
# keys, those with `k BETWEEN 1000 AND 1600` have many, and those with `k < 0` have none.
# `t` is the key as text, except for the rows with `id % 7 = 0`, where it is not a number.
FACTS = """
SELECT id, fk, id % 5 AS fk2, id % 1000 AS amt, concat('s', fk) AS s, CAST(fk AS DECIMAL(10, 2)) AS dk,
  CASE WHEN id % 7 = 0 THEN 'x' ELSE CAST(fk AS STRING) END AS t
FROM (SELECT id, CASE WHEN id % 101 = 0 THEN NULL ELSE (id * 7) % 3000 END AS fk FROM range(100000))
"""

DIMENSION = """
SELECT CASE WHEN id % 997 = 0 THEN NULL ELSE id END AS k, id % 5 AS k2
FROM range(3000)
"""

# Every join is partitioned, so that its inputs are shuffled in stages of their own.
JOIN_THRESHOLDS = [
    "datafusion.optimizer.hash_join_single_partition_threshold",
    "datafusion.optimizer.hash_join_single_partition_threshold_rows",
]

FEW = "d.k % 61 = 7"
MANY = "d.k BETWEEN 1000 AND 1600"
NONE = "d.k < 0"


def facts():
    for i in range(100000):
        fk = None if i % 101 == 0 else (i * 7) % 3000
        yield i, fk, i % 5, i % 1000


def dimension(predicate):
    return [(k, i % 5) for i in range(3000) for k in [None if i % 997 == 0 else i] if predicate(k)]


def few(k):
    return k is not None and k % 61 == 7


def many(k):
    return k is not None and 1000 <= k <= 1600  # noqa: PLR2004


def none(k):
    return k is not None and k < 0


def inner(predicate, two_keys=False):  # noqa: FBT002
    keys = {}
    for k, k2 in dimension(predicate):
        key = (k, k2) if two_keys else k
        keys[key] = keys.get(key, 0) + 1
    count, total = 0, 0
    for _, fk, fk2, amt in facts():
        matches = keys.get((fk, fk2) if two_keys else fk, 0)
        count += matches
        total += matches * amt
    return count, total


def keys_of(predicate):
    return {k for k, _ in dimension(predicate)}


def count_matches(rows, predicate, key=lambda row: row[1]):
    keys = keys_of(predicate)
    return sum(1 for row in rows if key(row) in keys), sum(row[3] for row in rows if key(row) in keys)


def matched_facts(predicate):
    keys = {k for k, _ in dimension(predicate)}
    return [row for row in facts() if row[1] in keys]


def matches_per_key():
    counts = {}
    for _, fk, _, _ in facts():
        counts[fk] = counts.get(fk, 0) + 1
    return counts


@pytest.fixture(scope="module", autouse=True)
def tables(spark, tmp_path_factory):
    root = tmp_path_factory.mktemp("cross_stage_join_filter")
    for name, query in [("jf_facts", FACTS), ("jf_dimension", DIMENSION)]:
        path = str(root / name)
        spark.sql(query).repartition(4).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView(name)
    # One file in the order of `id`, so that a limit keeps the first rows.
    path = str(root / "jf_ordered_facts")
    spark.sql(FACTS).repartition(1).sortWithinPartitions("id").write.parquet(path)
    spark.read.parquet(path).createOrReplaceTempView("jf_ordered_facts")
    try:
        for key in JOIN_THRESHOLDS:
            spark.sql(f"SET {key} = 0").collect()
        yield
    finally:
        for key in JOIN_THRESHOLDS:
            spark.sql(f"RESET {key}").collect()
        for name in ["jf_facts", "jf_dimension", "jf_ordered_facts"]:
            spark.catalog.dropTempView(name)


def rows(spark, query):
    return [tuple(row) for row in spark.sql(query).collect()]


def join_filters(spark, query):
    """The longest wait for the summary, in milliseconds, of each join filter in the job graph."""
    plan = spark.sql(f"EXPLAIN CODEGEN {query}").first()[0]
    plan = plan[plan.index("== Distributed Plan ==") :]
    return [int(wait) for wait in re.findall(r"JoinFilterExec: .*max_wait=(\d+)ms", plan)]


def projections(spark, query):
    """The columns that each summary of a join filter reads of its build input, when not all."""
    plan = spark.sql(f"EXPLAIN CODEGEN {query}").first()[0]
    plan = plan[plan.index("== Distributed Plan ==") :]
    return [[int(x) for x in p.split(",")] for p in re.findall(r"mode=Merge, projection=\[([\d, ]+)\]", plan)]


def check(spark, query, expected, filters, waits=None):
    """Checks the rows of the query, and the number of its join filters in a cluster, the only
    mode whose job graph has them, with their waits for the summary when given."""
    assert rows(spark, query) == [expected]
    if os.environ.get("SAIL_MODE") == "local-cluster":
        found = join_filters(spark, query)
        assert len(found) == filters
        if waits is not None:
            assert found == waits


@contextmanager
def settings(spark, **values):
    for key, value in values.items():
        spark.sql(f"SET {key.replace('__', '.')} = {value}").collect()
    try:
        yield
    finally:
        for key in values:
            spark.sql(f"RESET {key.replace('__', '.')}").collect()


@pytest.mark.parametrize(
    ("predicate", "where"), [(few, FEW), (many, MANY), (none, NONE)], ids=["few-keys", "many-keys", "no-keys"]
)
def test_inner_join(spark, predicate, where):
    count, total = inner(predicate)
    query = f"SELECT count(*), sum(f.amt) FROM jf_facts f JOIN jf_dimension d ON f.fk = d.k WHERE {where}"
    # The filter reaches the scan of the facts, whose tasks wait for the summary.
    check(spark, query, (count, total if count else None), filters=1, waits=[1000])


def test_inner_join_on_two_keys(spark):
    count, total = inner(few, two_keys=True)
    query = (
        f"SELECT count(*), sum(f.amt) FROM jf_facts f JOIN jf_dimension d ON f.fk = d.k AND f.fk2 = d.k2 WHERE {FEW}"
    )
    check(spark, query, (count, total), filters=1)


def test_inner_join_on_strings(spark):
    count, total = inner(few)
    query = f"SELECT count(*), sum(f.amt) FROM jf_facts f JOIN jf_dimension d ON f.s = concat('s', d.k) WHERE {FEW}"
    check(spark, query, (count, total), filters=1)


def test_inner_join_on_decimals(spark):
    count, total = inner(few)
    query = f"SELECT count(*), sum(f.amt) FROM jf_facts f JOIN jf_dimension d ON f.dk = CAST(d.k AS DECIMAL(10, 2)) WHERE {FEW}"
    check(spark, query, (count, total), filters=1)


def test_semi_and_anti_joins(spark):
    matched = matched_facts(few)
    keys = keys_of(few)
    semi = f"SELECT count(*), sum(amt) FROM jf_facts WHERE fk IN (SELECT k FROM jf_dimension d WHERE {FEW})"
    check(spark, semi, (len(matched), sum(row[3] for row in matched)), filters=1)
    # The anti joins keep the facts without a match.
    anti = f"SELECT count(*) FROM jf_facts f WHERE NOT EXISTS (SELECT 1 FROM jf_dimension d WHERE d.k = f.fk AND {FEW})"
    check(spark, anti, (100000 - len(matched),), filters=0)
    not_in = f"SELECT count(*) FROM jf_facts WHERE fk NOT IN (SELECT k FROM jf_dimension d WHERE {FEW})"
    expected = sum(1 for row in facts() if row[1] is not None and row[1] not in keys)
    check(spark, not_in, (expected,), filters=0)


def test_semi_and_anti_joins_that_keep_the_dimension(spark):
    found = {row[1] for row in facts()}
    keys = [k for k, _ in dimension(few)]
    exists = f"SELECT count(*) FROM jf_dimension d WHERE {FEW} AND EXISTS (SELECT 1 FROM jf_facts f WHERE f.fk = d.k)"
    check(spark, exists, (sum(1 for k in keys if k in found),), filters=1)
    missing = (
        f"SELECT count(*) FROM jf_dimension d WHERE {FEW} AND NOT EXISTS (SELECT 1 FROM jf_facts f WHERE f.fk = d.k)"
    )
    check(spark, missing, (sum(1 for k in keys if k not in found),), filters=1)


def test_outer_joins(spark):
    counts = matches_per_key()
    keys = [k for k, _ in dimension(few)]
    matched = sum(counts.get(k, 0) for k in keys)
    unmatched_keys = sum(1 for k in keys if counts.get(k, 0) == 0)
    dimension_rows = f"(SELECT * FROM jf_dimension d WHERE {FEW})"
    left = f"SELECT count(*), count(f.id) FROM {dimension_rows} d LEFT JOIN jf_facts f ON f.fk = d.k"
    check(spark, left, (matched + unmatched_keys, matched), filters=1)
    right = f"SELECT count(*), count(d.k) FROM {dimension_rows} d RIGHT JOIN jf_facts f ON f.fk = d.k"
    check(spark, right, (100000 - len(matched_facts(few)) + matched, matched), filters=0)
    full = f"SELECT count(*), count(d.k), count(f.id) FROM {dimension_rows} d FULL JOIN jf_facts f ON f.fk = d.k"
    expected = (100000 - len(matched_facts(few)) + matched + unmatched_keys, matched, 100000)
    check(spark, full, expected, filters=0)


def test_null_safe_join(spark):
    keys = [k for k, _ in dimension(lambda k: k is None or few(k))]
    counts = matches_per_key()
    expected = sum(counts.get(k, 0) for k in keys)
    query = f"SELECT count(*) FROM jf_facts f JOIN jf_dimension d ON f.fk <=> d.k WHERE {FEW} OR d.k IS NULL"
    check(spark, query, (expected,), filters=0)


def test_decimal_keys_keep_their_scale(spark):
    query = f"SELECT min(f.dk), max(f.dk) FROM jf_facts f JOIN jf_dimension d ON f.dk = CAST(d.k AS DECIMAL(10, 2)) WHERE {FEW}"
    keys = sorted({row[1] for row in matched_facts(few) if row[1] is not None})
    assert rows(spark, query) == [
        (Decimal(keys[0]).quantize(Decimal("0.01")), Decimal(keys[-1]).quantize(Decimal("0.01")))
    ]


def test_null_build_keys(spark):
    count, total = inner(few)
    query = f"SELECT count(*), sum(f.amt) FROM jf_facts f JOIN jf_dimension d ON f.fk = d.k WHERE {FEW} OR d.k IS NULL"
    check(spark, query, (count, total), filters=1)
    query = "SELECT count(*) FROM jf_facts f JOIN jf_dimension d ON f.fk = d.k WHERE d.k IS NULL"
    check(spark, query, (0,), filters=1)
    nulls = "(SELECT * FROM jf_dimension WHERE k IS NULL) d"
    query = f"SELECT count(*), count(f.id) FROM {nulls} LEFT JOIN jf_facts f ON f.fk = d.k"
    check(spark, query, (4, 0), filters=1)


@pytest.mark.parametrize(("predicate", "where"), [(few, FEW), (none, NONE)], ids=["few-keys", "no-keys"])
def test_probe_input_of_another_stage(spark, predicate, where):
    groups = {(row[1], row[2]) for row in facts()}
    keys = keys_of(predicate)
    expected = (sum(1 for fk, _ in groups if fk in keys), len(matched_facts(predicate)) or None)
    query = f"""
        SELECT count(*), sum(f.c) FROM (SELECT fk, fk2, count(*) AS c FROM jf_facts GROUP BY fk, fk2) f
        JOIN jf_dimension d ON f.fk = d.k WHERE {where}"""
    # The filter stays above the aggregate, so its tasks read their input at once. With no
    # matching keys the aggregate is estimated smaller than the dimension, which becomes the
    # probe input.
    check(spark, query, expected, filters=1, waits=[0] if keys else [1000])


def test_probe_input_with_a_filter_and_a_computed_key(spark):
    filtered = [row for row in facts() if row[3] > 100]  # noqa: PLR2004
    query = f"SELECT count(*), sum(f.amt) FROM (SELECT * FROM jf_facts WHERE amt > 100) f JOIN jf_dimension d ON f.fk = d.k WHERE {FEW}"
    check(spark, query, count_matches(filtered, few), filters=1)
    rows_with_keys = [row for row in facts() if row[1] is not None]
    expected = count_matches(rows_with_keys, few, key=lambda row: row[1] + 1)
    query = f"SELECT count(*), sum(f.amt) FROM jf_facts f JOIN jf_dimension d ON f.fk + 1 = d.k WHERE {FEW}"
    check(spark, query, expected, filters=1)


@pytest.mark.parametrize("pushdown", ["false", "true"])
def test_computed_key_of_rows_that_a_filter_drops(spark, pushdown):
    # The key raises an error for the rows that the filter drops.
    kept = [row for row in facts() if row[0] % 7 != 0]
    query = f"""
        SELECT count(*), sum(f.amt) FROM (SELECT * FROM jf_facts WHERE id % 7 <> 0) f
        JOIN jf_dimension d ON CAST(f.t AS BIGINT) = d.k WHERE {FEW}"""
    with settings(spark, spark__sql__ansi__enabled="true", datafusion__execution__parquet__pushdown_filters=pushdown):
        check(spark, query, count_matches(kept, few), filters=1)


def test_probe_input_with_a_limit(spark):
    # A join filter below the limit would let other rows through it. The build predicate is
    # on another column than the key, so that the probe does not get it too.
    keys = {i for i in range(3000) if i % 5 == 2 and i % 997 != 0}  # noqa: PLR2004

    def expected(rows):
        matched = [row for row in rows if row[1] in keys]
        return len(matched), sum(row[3] for row in matched)

    build = "(d.k2 * 7) % 11 = 3"
    query = f"""
        SELECT count(*), sum(f.amt) FROM (SELECT * FROM jf_ordered_facts WHERE amt > 0 LIMIT 5000) f
        JOIN jf_dimension d ON f.fk = d.k WHERE {build}"""
    with settings(spark, datafusion__optimizer__default_filter_selectivity=1):
        check(spark, query, expected([row for row in facts() if row[3] > 0][:5000]), filters=1)
        query = f"""
            SELECT count(*), sum(f.amt) FROM (SELECT * FROM jf_ordered_facts LIMIT 5000) f
            JOIN jf_dimension d ON f.fk = d.k WHERE {build}"""
        check(spark, query, expected(list(facts())[:5000]), filters=1)


def test_build_input_with_a_filtered_join(spark):
    # The outer join is on another key than the inner one, so that its build input is shuffled.
    count, total = inner(few)
    query = f"""
        SELECT count(*), sum(f.amt) FROM jf_facts f
        JOIN (SELECT f2.id AS k FROM jf_facts f2 JOIN jf_dimension d ON f2.fk = d.k WHERE {FEW}) b
        ON f.id = b.k"""
    with settings(spark, datafusion__optimizer__default_filter_selectivity=1):
        check(spark, query, (count, total), filters=2)
        # The build input of the outer join is a final aggregate over its shuffle.
        check(spark, query.replace("SELECT f2.id", "SELECT DISTINCT f2.id"), (count, total), filters=2)


def test_build_input_grouped_by_two_columns(spark):
    # The key is the second grouping column, and the projection moves it. The HAVING filter
    # drops keys that the summary still reads.
    maxima = {}
    for row in facts():
        if row[3] < 3:  # noqa: PLR2004
            maxima[row[2], row[1]] = max(maxima.get((row[2], row[1]), 0), row[3])
    keys = collections.Counter(k for (_, k), m in maxima.items() if m > 0 and k is not None)
    matched = [row for row in facts() if row[1] in keys]
    expected = (sum(keys[row[1]] for row in matched), sum(keys[row[1]] * row[3] for row in matched))
    query = """
        SELECT count(*), sum(f.amt) FROM jf_facts f
        JOIN (SELECT max(amt) AS x, fk AS k FROM jf_facts WHERE amt < 3 GROUP BY fk2, fk HAVING max(amt) > 0) b
        ON f.fk = b.k"""
    check(spark, query, expected, filters=1)


def test_build_input_with_many_keys(spark):
    # 333,334 build keys, each in 4 probe rows: the Bloom filter of the keys filters the rows.
    query = """
        SELECT count(*) FROM (SELECT id % 1000000 AS fk FROM range(4000000)) f
        JOIN (SELECT id AS k FROM range(1000000) WHERE id % 3 = 0) d ON f.fk = d.k"""
    check(spark, query, (1333336,), filters=1)


def test_build_input_with_a_column_before_the_key(spark):
    # The summary reads the key alone. The column before it has the same type and no value
    # that a fact has, so a summary of that column would drop every fact. This guards the
    # read on the same worker, where no column count is checked.
    matched = matched_facts(few)
    expected = (len(matched), sum(row[3] for row in matched), sum(-1 - row[1] for row in matched))
    query = f"""
        SELECT count(*), sum(f.amt), sum(b.p) FROM jf_facts f
        JOIN (SELECT -1 - d.k AS p, d.k FROM jf_dimension d WHERE {FEW}) b ON f.fk = b.k"""
    check(spark, query, expected, filters=1)
    if os.environ.get("SAIL_MODE") == "local-cluster":
        assert projections(spark, query) == [[1]]


def test_build_input_with_string_and_nested_columns(spark):
    matched = matched_facts(few)
    expected = (
        len(matched),
        sum(row[3] for row in matched),
        sum(len(f"payload-{row[1]}") for row in matched),
        2 * len(matched),
        sum(row[1] % 5 for row in matched),
    )
    query = f"""
        SELECT count(*), sum(f.amt), sum(length(b.s)), sum(size(b.a)), sum(b.st.x) FROM jf_facts f
        JOIN (
            SELECT concat('payload-', d.k) AS s, array(d.k, d.k2) AS a, named_struct('x', d.k2) AS st, d.k
            FROM jf_dimension d WHERE {FEW}
        ) b ON f.fk = b.k"""
    check(spark, query, expected, filters=1)
    if os.environ.get("SAIL_MODE") == "local-cluster":
        assert projections(spark, query) == [[3]]


def test_build_key_computed_above_the_shuffle(spark):
    # The build rows are grouped by (p, k) below the shuffle and the key is computed from k
    # above it, so the summary computes the key from k alone.
    matched = matched_facts(few)
    expected = (len(matched), sum(row[3] for row in matched), sum(-1 - row[1] for row in matched))
    query = f"""
        SELECT count(*), sum(f.amt), sum(b.p) FROM jf_facts f
        JOIN (SELECT p, k + 1 AS k1 FROM (SELECT DISTINCT -1 - d.k AS p, d.k FROM jf_dimension d WHERE {FEW})) b
        ON f.fk + 1 = b.k1"""
    check(spark, query, expected, filters=1)
    if os.environ.get("SAIL_MODE") == "local-cluster":
        assert projections(spark, query) == [[1]]


def test_build_input_with_a_string_key_after_a_wide_payload(spark):
    matched = matched_facts(few)
    expected = (len(matched), sum(row[3] for row in matched), sum(200 + len(str(row[1])) for row in matched))
    query = f"""
        SELECT count(*), sum(f.amt), sum(length(b.w)) FROM jf_facts f
        JOIN (SELECT concat(repeat('w', 200), d.k) AS w, concat('s', d.k) AS s FROM jf_dimension d WHERE {FEW}) b
        ON f.s = b.s"""
    check(spark, query, expected, filters=1)
    if os.environ.get("SAIL_MODE") == "local-cluster":
        assert projections(spark, query) == [[1]]


def test_build_input_over_the_row_limit(spark):
    # The predicate keeps every row, but it is estimated to keep 1% of them, so the build input
    # is estimated far below the row limit of the join filter, and its summary stops reading at
    # the limit, while the build stage still writes, and filters nothing.
    query = """
        SELECT count(*) FROM (SELECT id AS fk FROM range(4200000)) f
        JOIN (SELECT id AS k FROM range(4200000) WHERE abs(id) >= 0) d ON f.fk = d.k"""
    with settings(spark, datafusion__optimizer__default_filter_selectivity=1):
        check(spark, query, (4200000,), filters=1)
