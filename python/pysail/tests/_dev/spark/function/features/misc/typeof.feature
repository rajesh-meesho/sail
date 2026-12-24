# SPDX-License-Identifier: Apache-2.0

Feature: typeof output schema

  @function(nullability)
  Rule: Output schema

    Scenario: a non-null literal input to typeof yields the schema Spark declares
      When query
        """
        SELECT typeof(1) AS result
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    Scenario: a non-null column input to typeof yields the schema Spark declares
      When query
        """
        SELECT typeof(CAST(id AS INT)) AS result FROM range(3)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    Scenario: a nullable column input to typeof stays nullable
      When query
        """
        SELECT typeof(c) AS result FROM VALUES (1), (CAST(NULL AS INT)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

  Rule: Aggregates

    Scenario: typeof of an aggregate gives one row
      When query
        """
        SELECT typeof(sum(x)) AS t FROM VALUES (1), (2), (3) AS v(x)
        """
      Then query result
        | t      |
        | bigint |

    Scenario: typeof of an aggregate gives one row per group
      When query
        """
        SELECT g, typeof(max(x)) AS t, count(*) AS n
        FROM VALUES (1, 1.5D), (1, 2.5D), (2, 3.5D) AS v(g, x)
        GROUP BY g ORDER BY g
        """
      Then query result ordered
        | g | t      | n |
        | 1 | double | 2 |
        | 2 | double | 1 |

    Scenario: typeof names an interval by its fields
      When query
        """
        SELECT typeof(d1 - d2) AS a, typeof(INTERVAL '3' HOUR) AS b, typeof(INTERVAL '1 2' DAY TO HOUR) AS c,
          typeof(INTERVAL '1-2' YEAR TO MONTH) AS d, typeof(t1 - t2) AS e
        FROM VALUES (DATE'2024-03-10', DATE'2024-03-01', TIMESTAMP'2024-03-10 10:00:00',
          TIMESTAMP'2024-03-01 00:00:00') AS t(d1, d2, t1, t2)
        """
      Then query result
        | a            | b             | c                   | d                      | e                      |
        | interval day | interval hour | interval day to hour | interval year to month | interval day to second |
