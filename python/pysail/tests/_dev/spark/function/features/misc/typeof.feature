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
