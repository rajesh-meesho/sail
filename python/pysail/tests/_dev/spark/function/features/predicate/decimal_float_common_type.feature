# SPDX-License-Identifier: Apache-2.0

Feature: DECIMAL with FLOAT or DOUBLE values has the type DOUBLE as in Spark

  # A DECIMAL cannot hold NaN, infinity or a DOUBLE beyond its range, and it rounds a DOUBLE to
  # its scale, so a DECIMAL common type fails or changes which values are equal.

  Rule: Inline tables

    Scenario: A column of DECIMAL and DOUBLE values is DOUBLE
      When query
        """
        SELECT * FROM VALUES (1.25), (2.5E0), (1E300), (CAST('NaN' AS DOUBLE)), (NULL) AS t(v)
        """
      Then query schema
        """
        root
         |-- v: double (nullable = true)
        """
      And query result
        | v       |
        | 1.25    |
        | 2.5     |
        | 1.0E300 |
        | NaN     |
        | NULL    |

    Scenario: A column of DECIMAL and FLOAT values is DOUBLE
      When query
        """
        SELECT * FROM VALUES (1.5, 'a'), (CAST('Infinity' AS FLOAT), 'b') AS t(v, s)
        """
      Then query schema
        """
        root
         |-- v: double (nullable = true)
         |-- s: string (nullable = false)
        """
      And query result
        | v        | s |
        | 1.5      | a |
        | Infinity | b |

  Rule: IN

    Background:
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW decimal_float_values AS
        SELECT CAST(x AS DECIMAL(10, 2)) AS dc, y AS db, CAST(y AS FLOAT) AS fl
        FROM VALUES (0.00BD, 1E20), (2.50BD, 1.234567890123456789E-18), (1.25BD, 0E0) AS t(x, y)
        """

    Scenario Outline: IN compares DECIMAL and DOUBLE values as DOUBLE with ANSI mode <ansi>
      Given config spark.sql.ansi.enabled = <ansi>
      When query
        """
        SELECT
          count_if(db IN (0.0, 7.5)) AS a,
          count_if(db NOT IN (0.0)) AS b,
          count_if(fl IN (0.0, 1.5)) AS c,
          count_if(dc IN (CAST(1.25 AS DOUBLE), 9E0)) AS d,
          count_if(db IN (SELECT dc FROM decimal_float_values)) AS e,
          count_if(dc IN (SELECT db FROM decimal_float_values)) AS f
        FROM decimal_float_values
        """
      Then query result
        | a | b | c | d | e | f |
        | 1 | 2 | 1 | 1 | 1 | 1 |

      Examples:
        | ansi  |
        | false |
        | true  |
