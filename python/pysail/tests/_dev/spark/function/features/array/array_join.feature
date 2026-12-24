# SPDX-License-Identifier: Apache-2.0

Feature: array_join output schema

  @function(nullability)
  Rule: Output schema

    @sail-bug
    Scenario: a non-null literal input to array_join yields the schema Spark declares
      When query
        """
        SELECT array_join(array('hello', 'world'), ' ') AS result
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    Scenario: a nullable column input to array_join stays nullable
      When query
        """
        SELECT array_join(c, ' ') AS result FROM VALUES (array('hello', 'world')), (CAST(NULL AS ARRAY<STRING>)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = true)
        """

  Rule: Elements that are not strings

    Scenario: array_join casts elements to strings as CAST does
      When query
        """
        SELECT
          array_join(array(1.0E10D, -0.0D, 1.0E-5D), ',') AS d,
          array_join(array(CAST(1.5 AS FLOAT), NULL), ',', 'x') AS f,
          array_join(array(TIMESTAMP '2024-01-05 10:20:30'), ',') AS ts,
          array_join(array(1, NULL, 3), '-') AS i
        """
      Then query result
        | d                  | f     | ts                  | i   |
        | 1.0E10,-0.0,1.0E-5 | 1.5,x | 2024-01-05 10:20:30 | 1-3 |

    Scenario: array_join casts collected DOUBLE values to strings
      When query
        """
        SELECT array_join(sort_array(collect_list(x)), ',') AS r FROM VALUES (1.0E10D), (0.5D) AS t(x)
        """
      Then query result
        | r          |
        | 0.5,1.0E10 |
