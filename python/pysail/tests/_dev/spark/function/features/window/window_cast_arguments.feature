# SPDX-License-Identifier: Apache-2.0

Feature: Window functions that differ only by a cast are evaluated separately

  Rule: A cast in the argument or the partitioning keeps two window functions apart

    Scenario: casts in arguments and in PARTITION BY
      When query
        """
        SELECT * FROM (
          SELECT
            id,
            max(CAST(ts AS DATE)) OVER w AS max_date,
            max(ts) OVER w AS max_ts,
            min(CAST(id AS STRING)) OVER w AS min_string,
            min(id) OVER w AS min_id,
            avg(CAST(x AS FLOAT)) OVER w AS avg_float,
            avg(x) OVER w AS avg_double,
            sum(TRY_CAST(x AS INT)) OVER w AS sum_int,
            sum(x) OVER w AS sum_double,
            count(*) OVER (PARTITION BY CAST(ts AS DATE)) AS per_date,
            count(*) OVER (PARTITION BY ts) AS per_ts
          FROM (
            SELECT id, id % 3 AS k, id / 7.0D AS x, timestamp_seconds(id * 40000 + 1767225600) AS ts
            FROM range(0, 24, 1, 4)
          )
          WINDOW w AS (PARTITION BY k ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)
        )
        WHERE id = 12
        """
      Then query result
        | id | max_date   | max_ts              | min_string | min_id | avg_float          | avg_double         | sum_int | sum_double        | per_date | per_ts |
        | 12 | 2026-01-06 | 2026-01-06 13:20:00 | 12         | 3      | 1.0714285746216774 | 1.0714285714285714 | 2       | 4.285714285714286 | 2        | 1      |

    Scenario: the same functions in the other order
      When query
        """
        SELECT
          typeof(max(ts) OVER w) AS a,
          typeof(max(CAST(ts AS DATE)) OVER w) AS b,
          typeof(lead(ts) OVER (ORDER BY id)) AS c,
          typeof(lead(CAST(ts AS DATE)) OVER (ORDER BY id)) AS d
        FROM (SELECT id, timestamp_seconds(id * 40000 + 1767225600) AS ts FROM range(3))
        WINDOW w AS (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)
        LIMIT 1
        """
      Then query result
        | a         | b    | c         | d    |
        | timestamp | date | timestamp | date |
