# SPDX-License-Identifier: Apache-2.0

Feature: array_contains output schema

  @function(nullability)
  Rule: Output schema

    @sail-bug
    Scenario: a non-null literal input to array_contains yields the schema Spark declares
      When query
        """
        SELECT array_contains(array(1, 2, 3), 2) AS result
        """
      Then query schema
        """
        root
         |-- result: boolean (nullable = false)
        """

    Scenario: a nullable column input to array_contains stays nullable
      When query
        """
        SELECT array_contains(c, 2) AS result FROM VALUES (array(1, 2, 3)), (CAST(NULL AS ARRAY<INT>)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: boolean (nullable = true)
        """

  Rule: Values

    Scenario: array_contains is NULL for a NULL value and for a missing value in an array with a NULL
      When query
        """
        SELECT array_contains(a, v) AS r
        FROM VALUES (1, array(1, 2), CAST(NULL AS INT)), (2, array(1, NULL), 3), (3, array(1, NULL), 1),
          (4, CAST(NULL AS ARRAY<INT>), 1), (5, array(1, 2), 3) AS t(i, a, v)
        ORDER BY i
        """
      Then query result ordered
        | r     |
        | NULL  |
        | NULL  |
        | true  |
        | NULL  |
        | false |

    Scenario: array_contains compares numbers of different types in their wider type
      When query
        """
        SELECT array_contains(array(1.5BD, 2.5BD), 1.5D) AS a, array_contains(array(1.1D, 2.2D), 1.1BD) AS b,
          array_contains(array(1, 2), 2.0D) AS c, array_contains(array(1L, 2L), 2.0BD) AS d
        """
      Then query result
        | a    | b    | c    | d    |
        | true | true | true | true |
