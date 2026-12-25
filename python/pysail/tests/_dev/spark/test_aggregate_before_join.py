# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S608

from decimal import Decimal

import pytest

# The dimension has duplicate and NULL keys. The facts have NULL keys and keys from 15000 that
# match no dimension row, and only those unmatched rows hold values whose sum overflows `big`.
DIMENSION = """
SELECT CASE WHEN id % 1009 = 0 THEN NULL ELSE id % 15000 END AS dk,
       concat('n', id % 50) AS name,
       CAST(id % 5 AS INT) AS seg
FROM range(20000)
"""

FACTS = """
SELECT fk, yr, amt, qty, word,
       CASE WHEN fk >= 15000
         THEN CAST('99999999999999999999999999999999999999' AS DECIMAL(38, 0))
         ELSE CAST(id % 7 AS DECIMAL(38, 0))
       END AS big,
       CAST('99999999999999999999999999999999999999' AS DECIMAL(38, 0)) AS wide
FROM (
  SELECT id,
         CASE WHEN id % 97 = 0 THEN NULL ELSE (id * 7) % 20000 END AS fk,
         CAST(2000 + id % 3 AS INT) AS yr,
         CAST((id * 31) % 100000 AS DECIMAL(12, 2)) AS amt,
         CAST(CASE WHEN id % 11 = 0 THEN NULL ELSE id % 1000 END AS INT) AS qty,
         concat('w', id % 503) AS word
  FROM range(60000)
)
"""

JOIN = "abj_facts JOIN abj_dimension ON fk = dk"

# The checksums weigh each group by its keys, so a state merged into another group changes them.
BY_DIMENSION_AND_FACT_KEYS = f"""
SELECT count(*) AS groups, sum(c * g) AS wc, sum(q * g) AS wq, sum(s * g) AS ws,
       sum(CAST(substr(mn, 2) AS INT) * g) AS wmn, sum(CAST(substr(mx, 2) AS INT) * g) AS wmx
FROM (
  SELECT sum(amt) AS s, count(*) AS c, count(qty) AS q, min(word) AS mn, max(word) AS mx,
         (CAST(substr(name, 2) AS INT) + 1) * 10 + (yr - 1999) AS g
  FROM {JOIN}
  GROUP BY name, yr
)
"""

BY_DIMENSION_KEY = f"""
SELECT seg, sum(amt) AS s, count(*) AS c, sum(qty) AS q, avg(qty) AS a, max(word) AS mx
FROM {JOIN}
GROUP BY seg ORDER BY seg
"""

PROBE_ROWS = "datafusion.execution.skip_partial_aggregation_probe_rows_threshold"
PROBE_RATIO = "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold"

# The rule applies to partitioned joins, so no input is small enough to collect.
JOIN_THRESHOLDS = [
    "datafusion.optimizer.hash_join_single_partition_threshold",
    "datafusion.optimizer.hash_join_single_partition_threshold_rows",
]


@pytest.fixture(scope="module", autouse=True)
def tables(spark, tmp_path_factory):
    root = tmp_path_factory.mktemp("aggregate_before_join")
    for name, query in [("abj_dimension", DIMENSION), ("abj_facts", FACTS)]:
        path = str(root / name)
        spark.sql(query).write.parquet(path)
        spark.read.parquet(path).createOrReplaceTempView(name)
    try:
        for key in JOIN_THRESHOLDS:
            spark.sql(f"SET {key} = 0").collect()
        yield
    finally:
        for key in JOIN_THRESHOLDS:
            spark.sql(f"RESET {key}").collect()
        for name in ["abj_dimension", "abj_facts"]:
            spark.catalog.dropTempView(name)


def rows(spark, query):
    return [tuple(row) for row in spark.sql(query).collect()]


def plan(spark, query):
    return spark.sql(f"EXPLAIN {query}").collect()[0][0]


@pytest.mark.parametrize(
    "probe",
    [
        pytest.param(None, id="default"),
        pytest.param(("1", "0.0"), id="every-partition-skips"),
        # The rule does not run with a ratio of 1.0 or more.
        pytest.param(("1", "0.99"), id="every-partition-merges"),
    ],
)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        pytest.param(
            BY_DIMENSION_AND_FACT_KEYS,
            [(150, 15245371, 13861114, Decimal("746457305371.00"), 503415, 3646110)],
            id="dimension-and-fact-keys",
        ),
        pytest.param(
            BY_DIMENSION_KEY,
            [
                (0, Decimal("580841350.00"), 11863, 5365735, 497.42606841568556, "w99"),
                (1, Decimal("581484656.00"), 11867, 5403900, 500.8248378127896, "w99"),
                (2, Decimal("581304485.00"), 11865, 5376669, 498.57835682492583, "w99"),
                (3, Decimal("581113761.00"), 11864, 5405817, 501.3277381062784, "w99"),
                (4, Decimal("581044297.00"), 11861, 5385743, 499.41978857566767, "w99"),
            ],
            id="dimension-key",
        ),
    ],
)
def test_aggregates_over_a_partitioned_join(spark, probe, query, expected):
    if probe is not None:
        spark.sql(f"SET {PROBE_ROWS} = {probe[0]}").collect()
        spark.sql(f"SET {PROBE_RATIO} = {probe[1]}").collect()
    try:
        assert rows(spark, query) == expected
    finally:
        if probe is not None:
            spark.sql(f"RESET {PROBE_ROWS}").collect()
            spark.sql(f"RESET {PROBE_RATIO}").collect()


def test_distinct_keys_of_a_join(spark):
    assert rows(spark, f"SELECT count(*) FROM (SELECT DISTINCT name, yr FROM {JOIN})") == [(150,)]


def test_facts_without_rows(spark):
    query = """
    SELECT name, sum(amt), count(*)
    FROM (SELECT * FROM abj_facts WHERE fk < 0) JOIN abj_dimension ON fk = dk
    GROUP BY name
    """
    assert rows(spark, query) == []


def test_a_volatile_group_key_is_evaluated_once_per_joined_row(spark):
    query = f"""
    SELECT count(*), max(c)
    FROM (SELECT u, count(*) AS c FROM (SELECT uuid() AS u FROM {JOIN}) GROUP BY u)
    """
    [(groups, largest)] = rows(spark, query)
    assert (groups, largest) == (rows(spark, f"SELECT count(*) FROM {JOIN}")[0][0], 1)


def test_unmatched_rows_do_not_overflow_with_ansi_mode(spark):
    query = f"SELECT seg, sum(big), count(big) FROM {JOIN} GROUP BY seg ORDER BY seg"
    assert rows(spark, query) == [
        (0, Decimal(35578), 11863),
        (1, Decimal(35600), 11867),
        (2, Decimal(35594), 11865),
        (3, Decimal(35597), 11864),
        (4, Decimal(35582), 11861),
    ]


@pytest.mark.spark(skip_if_jvm=True, reason="Sail physical plan")
def test_unmatched_rows_are_summed_before_the_join(spark):
    query = f"SELECT seg, sum(big), count(big) FROM {JOIN} GROUP BY seg"
    assert "SkippableReduceExec" in plan(spark, query)


def test_overflowing_sums_are_null_without_ansi_mode(spark):
    ansi = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        query = f"SELECT seg, sum(wide), count(wide) FROM {JOIN} GROUP BY seg ORDER BY seg"
        assert rows(spark, query) == [
            (0, None, 11863),
            (1, None, 11867),
            (2, None, 11865),
            (3, None, 11864),
            (4, None, 11861),
        ]
    finally:
        spark.conf.set("spark.sql.ansi.enabled", ansi)


@pytest.mark.spark(skip_if_jvm=True, reason="Sail physical plan")
@pytest.mark.parametrize(
    "query", [BY_DIMENSION_AND_FACT_KEYS, BY_DIMENSION_KEY], ids=["dimension-and-fact-keys", "dimension-key"]
)
def test_facts_are_aggregated_before_the_join(spark, query):
    text = plan(spark, query)
    assert "SkippableReduceExec" in text
    assert "__sail_join_aggregate_key_0" in text


@pytest.mark.spark(skip_if_jvm=True, reason="Sail physical plan")
@pytest.mark.parametrize(
    "query",
    [
        pytest.param(
            "SELECT name, count(*) FROM abj_facts JOIN abj_dimension "
            "ON CAST(fk AS DOUBLE) = CAST(dk AS DOUBLE) GROUP BY name",
            id="floating-point-join-key",
        ),
        pytest.param(
            "SELECT name, count(*) FROM abj_facts JOIN abj_dimension ON fk = dk AND yr = seg GROUP BY name",
            id="two-join-keys",
        ),
        pytest.param(
            "SELECT name, sum(amt) FROM abj_facts JOIN (SELECT * FROM abj_dimension WHERE seg = 1) ON fk = dk "
            "GROUP BY name",
            id="filtered-dimension",
        ),
        pytest.param(f"SELECT name, sum(amt) FILTER (WHERE qty > 5) FROM {JOIN} GROUP BY name", id="filter"),
        pytest.param(f"SELECT name, sum(CAST(amt AS DOUBLE)) FROM {JOIN} GROUP BY name", id="floating-point-sum"),
        pytest.param(
            f"SELECT name, sum(r) FROM (SELECT name, CAST(rand() * 10 AS INT) AS r FROM {JOIN}) GROUP BY name",
            id="volatile-argument",
        ),
        pytest.param(f"SELECT name, rand() > 0.5 AS r, count(*) FROM {JOIN} GROUP BY name, r", id="volatile-key"),
        pytest.param(
            f"SELECT name, CAST(yr AS DOUBLE) AS y, sum(qty) FROM {JOIN} GROUP BY name, y",
            id="floating-point-fact-key",
        ),
    ],
)
def test_facts_are_not_aggregated_before_the_join(spark, query):
    assert "SkippableReduceExec" not in plan(spark, query)
