# SPDX-License-Identifier: Apache-2.0

import base64
import re
from datetime import date, timedelta
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyspark.sql import types


def test_parquet_spark_footer_intervals(spark, tmp_path):
    # JVM Spark writes intervals as ordinary INT64 microseconds and INT32 months.
    hour = types.DayTimeIntervalType.HOUR
    logical = (
        types.StructType()
        .add("elapsed", types.DayTimeIntervalType(hour, hour))
        .add("period", types.YearMonthIntervalType())
    )
    physical = pa.table({"elapsed": pa.array([7_200_000_000], pa.int64()), "period": pa.array([14], pa.int32())})
    metadata = {b"org.apache.spark.sql.parquet.row.metadata": logical.json().encode()}
    with pq.ParquetWriter(tmp_path / "a.parquet", physical.schema, store_schema=False) as writer:
        writer.add_key_value_metadata(metadata)
        writer.write_table(physical)

    reader = spark.read.option("mergeSchema", True)
    df = reader.parquet(str(tmp_path))
    assert df.schema == logical
    assert df.selectExpr("elapsed", "EXTRACT(YEAR FROM period)", "EXTRACT(MONTH FROM period)").collect() == [
        (timedelta(hours=2), 1, 2)
    ]

    pq.write_table(physical, tmp_path / "b.parquet")
    with pytest.raises(Exception, match=r"CANNOT_MERGE|Cannot merge"):
        _ = reader.parquet(str(tmp_path)).schema


def _assert_spark_version_footers(path, compression=None):
    files = [f for f in path.rglob("*.parquet") if "_delta_log" not in f.parts]
    assert files
    for file in files:
        footer = pq.read_metadata(file)
        assert footer.metadata[b"org.apache.spark.version"] == b"3.1.0"
        assert not any(key.startswith(b"org.apache.spark.legacy") for key in footer.metadata)
        if compression is not None:
            assert footer.row_group(0).column(0).compression == compression.upper()
    return files


@pytest.mark.parametrize("compression", ["snappy", "zstd"])
@pytest.mark.parametrize("fmt", ["parquet", "delta"])
def test_parquet_footer_names_a_spark_version_for_ancient_values(spark, tmp_path, fmt, compression):
    # A Spark reader takes a file without a Spark version to be in the legacy hybrid calendar,
    # and in its default read mode fails on dates before 1582-10-15 and timestamps before 1900.
    path = tmp_path / "t"
    days = (date(1000, 1, 1) - date(1970, 1, 1)).days
    micros = days * 86_400_000_000
    spark.sql(f"SELECT date_from_unix_date({days}) AS d, timestamp_micros({micros}) AS t").write.format(fmt).option(
        "compression", compression
    ).save(str(path))
    _assert_spark_version_footers(path, compression)
    df = spark.read.format(fmt).load(str(path))
    assert df.selectExpr("unix_date(d)", "unix_micros(t)").collect() == [(days, micros)]


def test_parquet_footer_of_delta_files_rewritten_by_dml_and_optimize(spark, tmp_path):
    path = tmp_path / "t"
    table = f"delta.`{path}`"
    days = (date(1000, 1, 1) - date(1970, 1, 1)).days
    query = f"SELECT id, date_from_unix_date({days} + CAST(id AS INT)) AS d FROM range(10)"  # noqa: S608
    spark.sql(query).repartition(4).write.format("delta").save(str(path))
    written = set(_assert_spark_version_footers(path))
    spark.sql(f"UPDATE {table} SET d = date_add(d, 100) WHERE id < 3").collect()  # noqa: S608
    spark.sql(f"DELETE FROM {table} WHERE id = 9").collect()  # noqa: S608
    spark.sql(
        f"SELECT 4 AS id, date_from_unix_date({days}) AS d UNION ALL SELECT 20, date_from_unix_date({days})"
    ).createOrReplaceTempView("footer_src")
    spark.sql(
        f"MERGE INTO {table} AS t USING footer_src AS s ON t.id = s.id "
        "WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *"
    ).collect()
    spark.sql(f"OPTIMIZE {table}").collect()
    assert set(_assert_spark_version_footers(path)) - written
    rows = spark.read.format("delta").load(str(path)).selectExpr("id", "unix_date(d) - " + str(days)).collect()
    assert sorted(tuple(row) for row in rows) == sorted(
        [(0, 100), (1, 101), (2, 102), (3, 3), (4, 0), (5, 5), (6, 6), (7, 7), (8, 8), (20, 0)]
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("other", ["same", "storage", "mllib"])
def test_parquet_merge_vector_udt(spark, tmp_path, nested, other):
    from pyspark.ml.linalg import VectorUDT
    from pyspark.mllib.linalg import VectorUDT as MllibVectorUDT
    from pyspark.sql.pandas.types import to_arrow_schema

    def schema(data_type, marker):
        if nested:
            data_type = types.StructType().add("vector", data_type)
        return types.StructType().add("v", data_type).add(marker, types.IntegerType())

    vector = VectorUDT()
    storage = vector.sqlType()
    right = {"same": vector, "storage": storage, "mllib": MllibVectorUDT()}[other]
    for name, value_type in [("a", vector), ("b", right)]:
        physical = to_arrow_schema(schema(storage, name))
        with pq.ParquetWriter(tmp_path / f"{name}.parquet", physical, store_schema=False) as writer:
            writer.add_key_value_metadata(
                {"org.apache.spark.sql.parquet.row.metadata": schema(value_type, name).json()}
            )
            writer.write_table(pa.Table.from_batches([], schema=physical))

    reader = spark.read.option("mergeSchema", True)
    if other == "same":
        assert reader.parquet(str(tmp_path)).schema == schema(vector, "a").add("b", types.IntegerType())
    else:
        with pytest.raises(Exception, match=r"CANNOT_MERGE|Cannot merge"):
            _ = reader.parquet(str(tmp_path)).schema


@pytest.mark.parametrize("binary_as_string", [False, True])
def test_parquet_annotated_byte_arrays(spark, tmp_path, binary_as_string):
    # parquet-mr ExampleParquetWriter. ENUM and BSON have distinct logical types
    # even though both use BYTE_ARRAY storage, like the unannotated raw column.
    path = tmp_path / "annotations.parquet"
    path.write_bytes(
        base64.b64decode(
            "UEFSMRUAFRoVGhXbscWTChwVAhUAFQYVCAAAAgAAAAMBAwAAAHJlZBUAFSAVIBXS+rKPDRwVAhUAFQYVCAAAAwAAAAMCAAUAAAAFAAAAABUA"
            "FRwVHBXXyM3GDRwVAhUAFQYVCAAAAwAAAAMCAAMAAABhYmMZHBYIFUgWAAAZFgYAGRwWUBVOFgAAGRYKABkcFp4BFUoWAAAZFgYAFQIZXEgB"
            "bRUEABUMJQIYCGNhdGVnb3J5JQhMTAAAADUCGAFzFQQAFQwlAhgDZG9jJShM3AAAABUMJQIYA3JhdwAWAhkcGTwmABwVDBk1AAYIGRgIY2F0"
            "ZWdvcnkVABYCFkgWSCYISRwVABUAFQIAPBYGAAAW6AEVGgAmABwVDBk1AAYIGSgBcwNkb2MVABYCFk4WTiZQSRwVABUAFQIAPBYKKTYAAAIA"
            "ABaCAhUaACYAHBUMGTUABggZKAFzA3JhdxUAFgIWShZKJp4BSRwVABUAFQIAPBYGKTYAAAIAABacAhUcABbgARYCJggW4AEUAAAZHBgRd3Jp"
            "dGVyLm1vZGVsLm5hbWUYB2V4YW1wbGUAGEpwYXJxdWV0LW1yIHZlcnNpb24gMS4xNy4wIChidWlsZCBmYWMwYzc0NjUzMmUxMzNiZWI5Mjhh"
            "N2Y2YTdlNTdiNTEwYjQ3N2ExKRk8HAAAHAAAHAAAAGkBAABQQVIx"
        )
    )
    key = "spark.sql.parquet.binaryAsString"
    previous = spark.conf.get(key)
    try:
        spark.conf.set(key, str(binary_as_string).lower())
        df = spark.read.parquet(str(path))
        raw_type = "string" if binary_as_string else "binary"
        assert df.schema.simpleString() == f"struct<category:string,s:struct<doc:binary,raw:{raw_type}>>"
        assert df.select("category", "s.doc", "s.raw").collect() == [
            ("red", b"\x05\x00\x00\x00\x00", "abc" if binary_as_string else b"abc")
        ]
    finally:
        spark.conf.set(key, previous)


@pytest.mark.parametrize("large", [False, True])
def test_parquet_list_view_with_following_decimal(spark, tmp_path, large):
    path = tmp_path / "values.parquet"
    element = pa.struct([("a", pa.int32()), ("b", pa.int32())])
    decimal = pa.decimal128(6, 2)
    table = pa.table(
        {"items": pa.array([[{"a": 1, "b": 2}]], pa.list_(element)), "amount": pa.array([Decimal("12.34")], decimal)}
    )
    # The file stores a Parquet LIST. Arrow metadata chooses its in-memory list layout.
    view = pa.large_list_view(element) if large else pa.list_view(element)
    hint = pa.schema([("items", view), ("amount", decimal)])
    with pq.ParquetWriter(path, table.schema, store_schema=False, store_decimal_as_integer=True) as writer:
        writer.add_key_value_metadata({"ARROW:schema": base64.b64encode(hint.serialize().to_pybytes())})
        writer.write_table(table)

    inferred = spark.read.parquet(str(path))
    assert inferred.schema.simpleString() == "struct<items:array<struct<a:int,b:int>>,amount:decimal(6,2)>"
    assert inferred.selectExpr("items[0].b", "amount").collect() == [(2, Decimal("12.34"))]
    raw = spark.read.schema("amount INT").parquet(str(path))
    assert raw.collect() == [(1234,)]


@pytest.fixture
def variable_length_decimals(tmp_path):
    # parquet-mr ExampleParquetWriter with two BYTE_ARRAY DECIMAL(6,2) columns.
    # Both contain numerically equal pairs with different sign-extension lengths.
    # The second column uses only UTF-8 bytes so it also supports a string projection.
    path = tmp_path / "decimal.parquet"
    path.write_bytes(
        base64.b64decode(
            "UEFSMRUAFTgVOBWUsbuuDBwVChUAFQYVCAAAAgAAAAMPAgAAAABBAQAAAEECAAAA//8BAAAA/xUAFTgVOBWAt7H0BRwVChUAFQYVCAAA"
            "AgAAAAMPAQAAAEECAAAAAEECAAAAAEIBAAAAQhkRAhkYAv//GRgCAEEVAhkWAgAZEQIZGAFBGRgCAEIVAhkWAgAZHBYIFWYWAAAZFgwA"
            "GRwWbhVmFgAAGRYMABUCGTxIBnNjaGVtYRUEABUMJQIYAXYlChUEFQwsXBUEFQwAAAAVDCUCGAFzJQoVBBUMLFwVBBUMAAAAFgoZHBks"
            "JgAcFQwZNQgABhkYAXYVABYKFmYWZiYIPDYCKAIAQRgC//8AGRwVABUAFQIAPBYMAAAWngIVGhbUARUmACYAHBUMGTUIAAYZGAFzFQAW"
            "ChZmFmYmbjw2AigCAEIYAUEAGRwVABUAFQIAPBYMAAAWuAIVGhb6ARUkABbMARYKJggWzAEUAAAZHBgRd3JpdGVyLm1vZGVsLm5hbWUY"
            "B2V4YW1wbGUAGEpwYXJxdWV0LW1yIHZlcnNpb24gMS4xNy4wIChidWlsZCBmYWMwYzc0NjUzMmUxMzNiZWI5MjhhN2Y2YTdlNTdiNTEw"
            "YjQ3N2ExKRksHAAAHAAAADsBAABQQVIx"
        )
    )
    return path


def test_parquet_binary_from_variable_length_decimal(spark, variable_length_decimals):
    assert pq.ParquetFile(variable_length_decimals).schema.column(0).physical_type == "BYTE_ARRAY"
    df = spark.read.schema("v BINARY").parquet(str(variable_length_decimals))
    assert df.selectExpr("hex(v)").collect() == [("0041",), ("41",), ("FFFF",), ("FF",), (None,)]
    assert df.selectExpr("hex(min(v))", "hex(max(v))", "count(v)").collect() == [("0041", "FFFF", 4)]
    assert df.where("v > unhex('FF')").selectExpr("hex(v)").collect() == [("FFFF",)]


def test_parquet_string_from_variable_length_decimal(spark, variable_length_decimals):
    df = spark.read.schema("s STRING").parquet(str(variable_length_decimals))
    assert df.collect() == [("A",), ("\x00A",), ("\x00B",), ("B",), (None,)]
    assert df.selectExpr("min(s)", "max(s)", "count(s)").collect() == [("\x00A", "B", 4)]
    assert df.where("s < 'A'").collect() == [("\x00A",), ("\x00B",)]


def _scan_statistics(spark, view):
    text = spark.sql(f"EXPLAIN COST SELECT * FROM {view}").first()[0]  # noqa: S608
    _, marker, plan = text.partition("== Physical Plan ==")
    assert marker, text
    return next(line for line in plan.splitlines() if "DataSourceExec" in line)


@pytest.mark.parametrize(
    ("text", "binary"),
    [
        (pa.string_view(), pa.binary_view()),
        (pa.large_string(), pa.large_binary()),
        (pa.dictionary(pa.int32(), pa.large_string()), pa.dictionary(pa.int32(), pa.large_binary())),
    ],
)
def test_parquet_footer_statistics_of_other_string_layouts(spark, tmp_path, text, binary):
    # Arrow writers record these layouts in the footer, and the table reads them as STRING and BINARY.
    first = {"s": pa.array(["b", None, "a"]).cast(text), "b": pa.array([b"y", b"x", None]).cast(binary)}
    second = {"s": pa.array(["c"], pa.string()), "b": pa.array([b"z"], pa.binary())}
    pq.write_table(pa.table(first), tmp_path / "a.parquet")
    pq.write_table(pa.table(second), tmp_path / "b.parquet")
    df = spark.read.parquet(str(tmp_path))
    df.createOrReplaceTempView("string_layouts")
    try:
        scan = _scan_statistics(spark, "string_layouts")
        assert re.search(r'\(Col\[0\]: Min=\w+\(Utf8\("a"\)\) Max=\w+\(Utf8\("c"\)\) Null=\w+\(1\) ScanBytes=', scan), (
            scan
        )
        assert re.search(
            r'\(Col\[1\]: Min=\w+\(Binary\("120"\)\) Max=\w+\(Binary\("122"\)\) Null=\w+\(1\) ScanBytes=', scan
        ), scan
        assert df.selectExpr("min(s)", "max(s)", "count(s)", "min(b)", "max(b)", "count(b)").collect() == [
            ("a", "c", 3, bytearray(b"x"), bytearray(b"z"), 3)
        ]
        assert df.where("s >= 'b'").count() == 2
        assert df.where("b < X'79'").count() == 1
    finally:
        spark.catalog.dropTempView("string_layouts")


def test_parquet_footer_statistics_of_a_renamed_string_layout(spark, tmp_path):
    pq.write_table(pa.table({"S": pa.array(["b", "a"], pa.string_view())}), tmp_path / "a.parquet")
    spark.read.schema("s STRING").parquet(str(tmp_path)).createOrReplaceTempView("renamed_layout")
    try:
        scan = _scan_statistics(spark, "renamed_layout")
        assert re.search(r'\(Col\[0\]: Min=\w+\(Utf8\("a"\)\) Max=\w+\(Utf8\("b"\)\) Null=\w+\(0\)', scan), scan
    finally:
        spark.catalog.dropTempView("renamed_layout")


def test_parquet_footer_statistics_of_fixed_size_binary(spark, tmp_path):
    pq.write_table(pa.table({"b": pa.array([b"abce", None, b"abcd"], pa.binary(4))}), tmp_path / "a.parquet")
    df = spark.read.parquet(str(tmp_path))
    df.createOrReplaceTempView("fixed_binary")
    try:
        scan = _scan_statistics(spark, "fixed_binary")
        assert re.search(
            r'\(Col\[0\]: Min=\w+\(Binary\("97,98,99,100"\)\) Max=\w+\(Binary\("97,98,99,101"\)\)', scan
        ), (
            df.schema,
            scan,
        )
        assert df.where("b > X'61626364'").collect() == [(bytearray(b"abce"),)]
    finally:
        spark.catalog.dropTempView("fixed_binary")
