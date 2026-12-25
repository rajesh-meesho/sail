# SPDX-License-Identifier: Apache-2.0

Feature: Aggregate and window functions over strings with ANSI mode off

  Rule: A string argument is cast to DOUBLE as CAST does, which gives NULL for text that is not a number

    Background:
      Given config spark.sql.ansi.enabled = false
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW string_numbers AS SELECT * FROM VALUES
          (1, ' 12 '), (2, '12d'), (3, '1e2'), (4, 'abc'), (5, NULL), (6, '1.5F'), (7, '  -3.25  ')
          AS t(i, s)
        """

    Scenario: aggregates
      When query
        """
        SELECT sum(s) AS s, avg(s) AS a, mean(s) AS m FROM string_numbers
        """
      Then query result
        | s      | a     | m     |
        | 122.25 | 24.45 | 24.45 |

    Scenario: percentiles
      When query
        """
        SELECT
          percentile(s, 0.5) AS p,
          median(s) AS m,
          percentile_approx(s, 0.5) AS a,
          percentile_cont(0.5) WITHIN GROUP (ORDER BY s) AS c
        FROM string_numbers
        """
      Then query result
        | p    | m    | a    | c    |
        | 12.0 | 12.0 | 12.0 | 12.0 |

    Scenario: percentiles over a window
      When query
        """
        SELECT DISTINCT
          percentile(s, 0.5) OVER () AS p,
          median(s) OVER () AS m,
          percentile_approx(s, 0.5) OVER () AS a
        FROM string_numbers
        """
      Then query result
        | p    | m    | a    |
        | 12.0 | 12.0 | 12.0 |

    Scenario: window functions
      When query
        """
        SELECT
          i,
          sum(s) OVER () AS total,
          sum(s) OVER (ORDER BY i) AS running,
          avg(s) OVER () AS average,
          mean(s) OVER (ORDER BY i ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS moving
        FROM string_numbers
        ORDER BY i
        """
      Then query result ordered
        | i | total  | running | average | moving |
        | 1 | 122.25 | 12.0    | 24.45   | 12.0   |
        | 2 | 122.25 | 24.0    | 24.45   | 12.0   |
        | 3 | 122.25 | 124.0   | 24.45   | 56.0   |
        | 4 | 122.25 | 124.0   | 24.45   | 100.0  |
        | 5 | 122.25 | 124.0   | 24.45   | NULL   |
        | 6 | 122.25 | 125.5   | 24.45   | 1.5    |
        | 7 | 122.25 | 122.25  | 24.45   | -0.875 |
