# SPDX-License-Identifier: Apache-2.0

Feature: CAST to an integer type with ANSI mode off

  # With ANSI mode off, Spark follows Java's primitive conversions: an integer keeps its
  # low-order bits, and a FLOAT or DOUBLE is rounded toward zero, saturates at the range of
  # INT (or BIGINT for a BIGINT target) and is 0 for NaN. A TINYINT or SMALLINT target then
  # keeps the low-order bits of that INT.
  Rule: Out-of-range values

    Scenario Outline: CAST(<value> AS <type>) with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT CAST(<value> AS <type>) AS result
        """
      Then query result
        | result   |
        | <result> |

      Examples:
        | value                       | type     | result               |
        | CAST('NaN' AS DOUBLE)       | INT      | 0                    |
        | CAST('NaN' AS FLOAT)        | SMALLINT | 0                    |
        | CAST('NaN' AS DOUBLE)       | BIGINT   | 0                    |
        | CAST('Infinity' AS DOUBLE)  | INT      | 2147483647           |
        | CAST('-Infinity' AS DOUBLE) | BIGINT   | -9223372036854775808 |
        | CAST('Infinity' AS DOUBLE)  | TINYINT  | -1                   |
        | CAST(1e10 AS DOUBLE)        | INT      | 2147483647           |
        | CAST(1e10 AS DOUBLE)        | BIGINT   | 10000000000          |
        | CAST(1e19 AS DOUBLE)        | BIGINT   | 9223372036854775807  |
        | CAST(70000.7 AS DOUBLE)     | SMALLINT | 4464                 |
        | CAST(-129.9 AS DOUBLE)      | TINYINT  | 127                  |
        | CAST(-2.9 AS FLOAT)         | INT      | -2                   |
        | CAST(3e9 AS FLOAT)          | INT      | 2147483647           |
        | 300                         | TINYINT  | 44                   |
        | -129                        | TINYINT  | 127                  |
        | 3000000000L                 | INT      | -1294967296          |
        | CAST(70000 AS INT)          | SMALLINT | 4464                 |
        | CAST('NaN' AS FLOAT)        | BIGINT   | 0                    |
        | CAST(1e20 AS FLOAT)         | BIGINT   | 9223372036854775807  |
        | 100000L                     | SMALLINT | -31072               |

    Scenario: Integer conversion functions wrap and saturate as CAST does with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT
          int(CAST('NaN' AS DOUBLE)) AS int_nan,
          bigint(CAST(1e19 AS DOUBLE)) AS bigint_large,
          smallint(70000) AS smallint_narrow,
          tinyint(CAST(-129.9 AS DOUBLE)) AS tinyint_negative
        """
      Then query result
        | int_nan | bigint_large        | smallint_narrow | tinyint_negative |
        | 0       | 9223372036854775807 | 4464            | 127              |

    Scenario: CAST of column values to integer types with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT
          id,
          CAST(d AS INT) AS d_int,
          CAST(d AS TINYINT) AS d_tinyint,
          CAST(b AS INT) AS b_int,
          CAST(b AS SMALLINT) AS b_smallint
        FROM VALUES
          (1, CAST('NaN' AS DOUBLE), 3000000000L),
          (2, CAST(1e10 AS DOUBLE), -129L),
          (3, CAST(-2.5 AS DOUBLE), 100000L),
          (4, CAST(NULL AS DOUBLE), CAST(NULL AS BIGINT))
          AS t(id, d, b)
        ORDER BY id
        """
      Then query result ordered
        | id | d_int      | d_tinyint | b_int       | b_smallint |
        | 1  | 0          | 0         | -1294967296 | 24064      |
        | 2  | 2147483647 | -1        | -129        | -129       |
        | 3  | -2         | -2        | 100000      | -31072     |
        | 4  | NULL       | NULL      | NULL        | NULL       |

    Scenario: A narrowing CAST of a correlated subquery key wraps with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT o.id, (SELECT count(*) FROM VALUES (4294967301L), (5L), (6L) AS i(k) WHERE CAST(i.k AS INT) = o.id) AS n
        FROM VALUES (5), (6), (7) AS o(id)
        ORDER BY o.id
        """
      Then query result ordered
        | id | n |
        | 5  | 2 |
        | 6  | 1 |
        | 7  | 0 |

    Scenario: CAST of NaN to INT fails with ANSI mode on
      Given config spark.sql.ansi.enabled = true
      When query
        """
        SELECT CAST(CAST('NaN' AS DOUBLE) AS INT) AS result
        """
      Then query error .*

    Scenario: TRY_CAST of out-of-range values to an integer type is NULL with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT
          TRY_CAST(CAST('NaN' AS DOUBLE) AS INT) AS nan,
          TRY_CAST(CAST(1e10 AS DOUBLE) AS INT) AS large,
          TRY_CAST(300 AS TINYINT) AS narrow
        """
      Then query result
        | nan  | large | narrow |
        | NULL | NULL  | NULL   |
