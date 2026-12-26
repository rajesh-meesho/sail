# SPDX-License-Identifier: Apache-2.0

import os

import pytest


@pytest.mark.xfail(
    os.environ.get("SAIL_MODE", "local") == "local",
    reason="DataFusion cannot take the minimum of a list of structs for a join dynamic filter",
    strict=True,
)
def test_collected_join_on_a_list_of_structs(spark, tmp_path):
    # The scan of each file is a task in a cluster, which fills the dynamic filters of its
    # collected joins only for build keys that are not nested.
    path = str(tmp_path / "lists")
    spark.sql("""
        SELECT id, array(named_struct('x', id, 'y', concat('y', id)), named_struct('x', id + 10, 'y', 'z')) AS a
        FROM range(20)
    """).repartition(2).write.parquet(path)
    spark.read.parquet(path).createOrReplaceTempView("lists")
    try:
        # The sort below the join gives the probe input a node that takes the join filter.
        query = "SELECT id, a FROM lists INTERSECT SELECT id, a FROM lists WHERE id > 2 ORDER BY id"
        assert [row.id for row in spark.sql(query).collect()] == list(range(3, 20))
    finally:
        spark.catalog.dropTempView("lists")
