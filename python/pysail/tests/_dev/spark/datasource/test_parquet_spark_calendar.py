# SPDX-License-Identifier: Apache-2.0

"""Reading Parquet files that Spark wrote in its legacy hybrid calendar.

The stored values, and the values that Spark 3.5.4 reads back, come from a file that Spark 3.5.4
wrote with spark.sql.parquet.datetimeRebaseModeInWrite and spark.sql.parquet.int96RebaseModeInWrite
set to LEGACY, in the session time zone Asia/Kolkata.
"""

import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# (stored days, stored microseconds, date and timestamp that Spark reads)
ROWS = [
    (-719164, -62135789400000000, "0001-01-01", "0001-01-01 00:00:00"),
    (-354280, -30609811800000000, "1000-01-01", "1000-01-01 00:00:00"),
    (-354114, -30595424104000000, "1000-06-15", "1000-06-15 12:34:56"),
    (-141428, -12219399000000000, "1582-10-04", "1582-10-04 00:00:00"),
    (-141427, -2209008601000000, "1582-10-15", "1899-12-31 23:59:59"),
    (-25567, -2209008600000000, "1900-01-01", "1900-01-01 00:00:00"),
    (19782, 1709188200000000, "2024-02-29", "2024-02-29 12:00:00"),
]

DAYS = [days for days, _, _, _ in ROWS]
MICROS = [micros for _, micros, _, _ in ROWS]
DATES = [d for _, _, d, _ in ROWS]
TIMES = [t for _, _, _, t in ROWS]
EXPECTED = list(zip(DATES, TIMES, strict=True))

# The same dates and timestamps in the proleptic Gregorian calendar, which Sail writes.
PROLEPTIC_DAYS = [(date.fromisoformat(d) - date(1970, 1, 1)).days for d in DATES]
PROLEPTIC_MICROS = [
    (datetime.fromisoformat(t).replace(tzinfo=ZoneInfo("Asia/Kolkata")) - datetime(1970, 1, 1, tzinfo=timezone.utc))
    // timedelta(microseconds=1)
    for t in TIMES
]
# The local date-times of the timestamps, as a timestamp without time zone stores them.
LOCAL_MICROS = [
    (datetime.fromisoformat(t) - datetime(1970, 1, 1))  # noqa: DTZ001
    // timedelta(microseconds=1)
    for t in TIMES
]

LEGACY_FOOTER = {
    "org.apache.spark.version": "3.5.4",
    "org.apache.spark.legacyDateTime": "",
    "org.apache.spark.legacyINT96": "",
    "org.apache.spark.timeZone": "Asia/Kolkata",
}

# The footer of the files that Sail writes.
SAIL_FOOTER = {"org.apache.spark.version": "3.1.0"}

# The statistics that Spark 3.5.4 writes to the Delta log for the rows above.
SPARK_DELTA_STATS = {
    "numRecords": 7,
    "minValues": {"i": 0, "d": "0001-01-01", "t": "0001-01-01T00:00:00.000+05:53"},
    "maxValues": {"i": 6, "d": "2024-02-29", "t": "2024-02-29T12:00:00.000+05:30"},
    "nullCount": {"i": 0, "d": 0, "t": 0},
}


def _table(days=DAYS, micros=MICROS, start=0):
    return pa.table(
        {
            "i": pa.array(range(start, start + len(days)), pa.int32()),
            "d": pa.array(days, pa.int32()).cast(pa.date32()),
            "t": pa.array(micros, pa.timestamp("us", tz="UTC")),
        }
    )


def _nested_table():
    d = pa.array(DAYS, pa.int32()).cast(pa.date32())
    t = pa.array(MICROS, pa.timestamp("us", tz="UTC"))
    offsets = pa.array(range(len(ROWS) + 1), pa.int32())
    return pa.table(
        {
            "i": pa.array(range(len(ROWS)), pa.int32()),
            "s": pa.StructArray.from_arrays([d, t], names=["d", "t"]),
            "a": pa.ListArray.from_arrays(offsets, d),
            "m": pa.MapArray.from_arrays(offsets, pa.array(["k"] * len(ROWS)), t),
        }
    )


def _write(path, footer, table=None, *, int96=True, row_group_size=None):
    table = _table() if table is None else table
    with pq.ParquetWriter(
        path, table.schema, store_schema=False, use_deprecated_int96_timestamps=int96, write_page_index=True
    ) as writer:
        writer.add_key_value_metadata(footer)
        writer.write_table(table, row_group_size=row_group_size)


def _delta_type(data_type):
    if pa.types.is_struct(data_type):
        fields = [data_type.field(i) for i in range(data_type.num_fields)]
        return {"type": "struct", "fields": [_delta_field(f.name, f.type) for f in fields]}
    if pa.types.is_map(data_type):
        value_type = _delta_type(data_type.item_type)
        return {"type": "map", "keyType": "string", "valueType": value_type, "valueContainsNull": True}
    if pa.types.is_list(data_type):
        return {"type": "array", "elementType": _delta_type(data_type.value_type), "containsNull": True}
    return {
        pa.int32(): "integer",
        pa.date32(): "date",
        pa.timestamp("us", tz="UTC"): "timestamp",
        pa.timestamp("us"): "timestamp_ntz",
    }[data_type]


def _delta_field(name, data_type):
    return {"name": name, "type": _delta_type(data_type), "nullable": True, "metadata": {}}


def _write_delta_table(path, files, *, protocol=None):
    """Writes a Delta table of the given (file name, footer, table, INT96, statistics) files."""
    path.mkdir()
    adds = []
    for name, footer, table, int96, stats in files:
        _write(path / name, footer, table, int96=int96)
        add = {
            "path": name,
            "partitionValues": {},
            "size": (path / name).stat().st_size,
            "modificationTime": 0,
            "dataChange": True,
        }
        if stats is not None:
            add["stats"] = json.dumps(stats)
        adds.append({"add": add})
    schema = {"type": "struct", "fields": [_delta_field(f.name, f.type) for f in files[0][2].schema]}
    actions = [
        {"protocol": protocol or {"minReaderVersion": 1, "minWriterVersion": 2}},
        {
            "metaData": {
                "id": "6f1c2a4e-0000-4000-8000-000000000000",
                "format": {"provider": "parquet", "options": {}},
                "schemaString": json.dumps(schema),
                "partitionColumns": [],
                "configuration": {},
                "createdTime": 0,
            }
        },
        *adds,
    ]
    log = path / "_delta_log"
    log.mkdir()
    (log / "00000000000000000000.json").write_text("".join(json.dumps(action) + "\n" for action in actions))


def _legacy_delta_table(path, *, stats=None, table=None):
    _write_delta_table(path, [("part-00000.parquet", LEGACY_FOOTER, table or _table(), True, stats)])


def _two_file_legacy_delta_table(path):
    _write_delta_table(
        path,
        [
            ("part-00000.parquet", LEGACY_FOOTER, _table(), True, None),
            ("part-00001.parquet", LEGACY_FOOTER, _table(start=10), True, None),
        ],
    )


def _new_files(path, old):
    files = [p for p in path.glob("*.parquet") if p.name not in old]
    assert files
    return files


@pytest.fixture
def kolkata(spark):
    previous = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
    yield
    spark.conf.set("spark.sql.session.timeZone", previous)


def _strings(df, *columns):
    exprs = [f"CAST({column} AS STRING)" for column in columns]
    return [tuple(row) for row in df.orderBy("i").selectExpr(*exprs).collect()]


def _micros(df):
    return [row[0] for row in df.orderBy("i").selectExpr("unix_micros(t)").collect()]


def _stored(paths):
    table = pa.concat_tables([pq.read_table(path) for path in paths]).sort_by("i")
    return (
        table.column("i").to_pylist(),
        table.column("d").cast(pa.int32()).to_pylist(),
        table.column("t").cast(pa.int64()).to_pylist(),
    )


def _assert_rebased(df):
    assert _strings(df, "d", "t") == EXPECTED
    assert _micros(df) == PROLEPTIC_MICROS
    assert df.where("i = 1").select("d").first().d == date(1000, 1, 1)
    assert df.where("d = DATE'1000-01-01'").count() == 1
    assert df.where("d < DATE'1582-10-15'").count() == 4
    assert df.where("t < TIMESTAMP'1900-01-01 00:00:00'").count() == 5
    assert df.where("t = TIMESTAMP'1000-06-15 12:34:56'").count() == 1


@pytest.mark.usefixtures("kolkata")
@pytest.mark.parametrize("time_zone", ["Asia/Kolkata", "IST"])
@pytest.mark.parametrize("int96", [True, False], ids=["int96", "int64"])
def test_parquet_values_in_the_hybrid_calendar_read_as_in_spark(spark, tmp_path, time_zone, int96):
    _write(tmp_path / "part-0.parquet", {**LEGACY_FOOTER, "org.apache.spark.timeZone": time_zone}, int96=int96)
    _assert_rebased(spark.read.parquet(str(tmp_path)))


@pytest.mark.usefixtures("kolkata")
@pytest.mark.parametrize("stats", [None, SPARK_DELTA_STATS], ids=["without-stats", "spark-stats"])
def test_delta_values_in_the_hybrid_calendar_read_as_in_spark(spark, tmp_path, stats):
    path = tmp_path / "table"
    _legacy_delta_table(path, stats=stats)
    _assert_rebased(spark.read.format("delta").load(str(path)))


@pytest.mark.usefixtures("kolkata")
@pytest.mark.parametrize("fmt", ["parquet", "delta"])
def test_nested_values_in_the_hybrid_calendar_read_as_in_spark(spark, tmp_path, fmt):
    path = tmp_path / "table"
    if fmt == "delta":
        _legacy_delta_table(path, table=_nested_table())
    else:
        path.mkdir()
        _write(path / "part-0.parquet", LEGACY_FOOTER, _nested_table())
    df = spark.read.format(fmt).load(str(path))
    assert _strings(df, "s.d", "s.t", "a[0]", "m['k']") == [(d, t, d, t) for d, t in EXPECTED]
    assert _strings(df, "s.t") == [(t,) for t in TIMES]
    assert df.where("s.d = DATE'1000-01-01'").count() == 1


@pytest.mark.usefixtures("kolkata")
def test_row_groups_are_not_pruned_by_bounds_in_the_hybrid_calendar(spark, tmp_path):
    # One row per row group, so the bounds of each group are its single stored value.
    _write(tmp_path / "part-0.parquet", LEGACY_FOOTER, int96=False, row_group_size=1)
    df = spark.read.parquet(str(tmp_path))
    assert df.where("d = DATE'1000-01-01'").count() == 1
    assert df.where("t = TIMESTAMP'1000-01-01 00:00:00'").count() == 1
    assert df.where("d BETWEEN DATE'1000-01-01' AND DATE'1000-06-15'").count() == 2
    assert df.where("t >= TIMESTAMP'1582-10-04 00:00:00' AND t < TIMESTAMP'1900-01-01 00:00:00'").count() == 2


@pytest.mark.usefixtures("kolkata")
def test_dictionary_encoded_dates_are_rebased(spark, tmp_path):
    repeat = 100
    _write(tmp_path / "part-0.parquet", LEGACY_FOOTER, _table(DAYS * repeat, MICROS * repeat))
    df = spark.read.parquet(str(tmp_path))
    assert df.where("d = DATE'1000-01-01'").count() == repeat
    assert sorted({row[0] for row in df.selectExpr("CAST(d AS STRING)").collect()}) == sorted(DATES)


@pytest.mark.usefixtures("kolkata")
@pytest.mark.parametrize("ancient", ["dates", "timestamps"])
def test_files_with_one_kind_of_ancient_value_are_read_as_in_spark(spark, tmp_path, ancient):
    if ancient == "dates":
        table = _table(DAYS, [MICROS[-1]] * len(ROWS))
        expected = [(d, TIMES[-1]) for d in DATES]
    else:
        table = _table([DAYS[-1]] * len(ROWS), MICROS)
        expected = [(DATES[-1], t) for t in TIMES]
    _write(tmp_path / "part-0.parquet", LEGACY_FOOTER, table, int96=False)
    assert _strings(spark.read.parquet(str(tmp_path)), "d", "t") == expected


@pytest.mark.usefixtures("kolkata")
def test_delta_files_of_both_calendars_and_timestamp_types_are_read_together(spark, tmp_path):
    path = tmp_path / "table"
    _write_delta_table(
        path,
        [
            ("part-00000.parquet", LEGACY_FOOTER, _table(), True, None),
            ("part-00001.parquet", SAIL_FOOTER, _table(PROLEPTIC_DAYS, PROLEPTIC_MICROS, start=10), False, None),
        ],
    )
    df = spark.read.format("delta").load(str(path))
    assert _strings(df, "d", "t") == EXPECTED * 2
    assert _micros(df) == PROLEPTIC_MICROS * 2


@pytest.mark.usefixtures("kolkata")
def test_delta_timestamps_without_time_zone_are_not_rebased(spark, tmp_path):
    path = tmp_path / "table"
    table = _table().append_column("n", pa.array(LOCAL_MICROS, pa.timestamp("us")))
    _write_delta_table(
        path,
        [("part-00000.parquet", LEGACY_FOOTER, table, False, None)],
        protocol={
            "minReaderVersion": 3,
            "minWriterVersion": 7,
            "readerFeatures": ["timestampNtz"],
            "writerFeatures": ["timestampNtz"],
        },
    )
    df = spark.read.format("delta").load(str(path))
    assert _strings(df, "d", "t", "n") == [(d, t, t) for d, t in EXPECTED]


@pytest.mark.usefixtures("kolkata")
def test_parquet_files_written_from_rebased_values_are_proleptic(spark, tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    _write(source / "part-0.parquet", LEGACY_FOOTER)
    spark.read.parquet(str(source)).write.parquet(str(target))

    assert _stored(target.glob("*.parquet")) == (list(range(len(ROWS))), PROLEPTIC_DAYS, PROLEPTIC_MICROS)
    assert _strings(spark.read.parquet(str(target)), "d", "t") == EXPECTED


@pytest.mark.usefixtures("kolkata")
def test_delta_delete_rewrites_files_in_the_proleptic_calendar(spark, tmp_path):
    path = tmp_path / "table"
    _legacy_delta_table(path)
    spark.sql(f"DELETE FROM delta.`{path}` WHERE i = 6")  # noqa: S608

    rewritten = _new_files(path, {"part-00000.parquet"})
    assert _stored(rewritten) == (list(range(6)), PROLEPTIC_DAYS[:-1], PROLEPTIC_MICROS[:-1])
    assert _strings(spark.read.format("delta").load(str(path)), "d", "t") == EXPECTED[:-1]


@pytest.mark.usefixtures("kolkata")
def test_delta_merge_rewrites_matched_files_in_the_proleptic_calendar(spark, tmp_path):
    path = tmp_path / "table"
    _two_file_legacy_delta_table(path)
    spark.createDataFrame([(16,)], "i int").createOrReplaceTempView("spark_calendar_merge_source")
    spark.sql(
        f"MERGE INTO delta.`{path}` AS target USING spark_calendar_merge_source AS source "
        "ON target.i = source.i WHEN MATCHED THEN UPDATE SET target.i = target.i + 100"
    )

    rewritten = _new_files(path, {"part-00000.parquet", "part-00001.parquet"})
    assert _stored(rewritten) == ([10, 11, 12, 13, 14, 15, 116], PROLEPTIC_DAYS, PROLEPTIC_MICROS)
    # The untouched legacy file is read next to the rewritten one.
    df = spark.read.format("delta").load(str(path))
    assert _strings(df, "d", "t") == EXPECTED * 2
    assert _micros(df) == PROLEPTIC_MICROS * 2


@pytest.mark.usefixtures("kolkata")
def test_delta_optimize_rewrites_files_in_the_proleptic_calendar(spark, tmp_path):
    path = tmp_path / "table"
    _two_file_legacy_delta_table(path)
    spark.sql(f"OPTIMIZE delta.`{path}`")

    rewritten = _new_files(path, {"part-00000.parquet", "part-00001.parquet"})
    ids = list(range(7)) + list(range(10, 17))
    assert _stored(rewritten) == (ids, PROLEPTIC_DAYS * 2, PROLEPTIC_MICROS * 2)
    assert _strings(spark.read.format("delta").load(str(path)), "d", "t") == EXPECTED * 2


def test_dates_of_spark_2_files_are_rebased(spark, tmp_path):
    _write(tmp_path / "part-0.parquet", {"org.apache.spark.version": "2.4.8"})
    assert [d for d, _ in _strings(spark.read.parquet(str(tmp_path)), "d", "t")] == DATES


@pytest.mark.usefixtures("kolkata")
@pytest.mark.parametrize(
    "footer",
    [{}, {"org.apache.spark.version": "3.5.4", "org.apache.spark.timeZone": "Asia/Kolkata"}],
    ids=["without-spark-version", "proleptic"],
)
def test_values_in_the_proleptic_calendar_are_kept(spark, tmp_path, footer):
    _write(tmp_path / "part-0.parquet", footer)
    # The first stored day is 0000-12-30 in the proleptic calendar, which Python dates cannot hold.
    df = spark.read.parquet(str(tmp_path)).where("i > 0").orderBy("i")
    assert [row.d for row in df.select("d").collect()] == [date(1970, 1, 1) + timedelta(days=days) for days in DAYS[1:]]
    assert [row[0] for row in df.selectExpr("unix_micros(t)").collect()] == MICROS[1:]
