# SPDX-License-Identifier: Apache-2.0

Feature: AND and OR guard the expressions on their other side

  # Spark evaluates the right side of `a AND b` only on the rows where `a` is not false, and the
  # right side of `a OR b` only on the rows where `a` is not true. With ANSI mode on, a guard
  # keeps a division by zero or a cast error from being raised on the rows that it rules out.
  # One row of ten is ruled out, so most of the rows reach the guarded expression.

  Rule: Guards with ANSI mode on

    Background:
      Given config spark.sql.ansi.enabled = true
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW guarded_values AS SELECT * FROM VALUES
          (1, 1, '5'), (2, 2, '6'), (3, 3, '7'), (4, 4, '8'), (5, 5, '9'),
          (6, 6, '10'), (7, 7, '11'), (8, 8, '12'), (9, 9, '13'), (10, 0, 'x') AS t(i, b, s)
        """

    Scenario Outline: a guard over values: <case>
      When query
        """
        SELECT <expr> AS n FROM guarded_values <where>
        """
      Then query result
        | n   |
        | <n> |

      Examples:
        | case                                      | expr                                                   | where                                                                       | n  |
        | a filter guards a division with AND       | count(*)                                               | WHERE b <> 0 AND 10 / b > 1                                                 | 9  |
        | a filter guards a division with OR        | count(*)                                               | WHERE b = 0 OR 10 / b > 1                                                   | 10 |
        | a CASE condition guards a division        | sum(CASE WHEN b <> 0 AND 10 / b > 1 THEN 1 ELSE 0 END) |                                                                             | 9  |
        | an aggregate argument guards a division   | count_if(b <> 0 AND 10 / b > 1)                        |                                                                             | 9  |
        | a regular expression guards a cast        | count(*)                                               | WHERE s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6                             | 7  |
        | a LIKE guards a cast                      | count(*)                                               | WHERE s NOT LIKE 'x%' AND CAST(s AS INT) > 6                                | 7  |
        | a regular expression guards a double cast | count(*)                                               | WHERE s RLIKE '^[0-9]+$' AND CAST(s AS DOUBLE) > 6                          | 7  |
        | a negated guard with OR                   | count(*)                                               | WHERE NOT s RLIKE '^[0-9]+$' OR CAST(s AS INT) > 6                          | 8  |
        | guards in a chain                         | count(*)                                               | WHERE i > 0 AND s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6 AND 10 / b > 0    | 7  |
        | a filter guards a decimal division        | count(*)                                               | WHERE b <> 0 AND CAST(10 AS DECIMAL(10, 2)) / CAST(b AS DECIMAL(10, 2)) > 1 | 9  |

    Scenario: a guarded filter in a derived table
      When query
        """
        SELECT count(*) AS n FROM (SELECT * FROM guarded_values WHERE s RLIKE '^[0-9]+$') AS t WHERE CAST(s AS INT) > 6
        """
      Then query result
        | n |
        | 7 |

    Scenario: guarded grouping keys of grouping sets
      When query
        """
        SELECT count(*) AS n, sum(c) AS r FROM (
          SELECT count(*) AS c FROM guarded_values GROUP BY ROLLUP(i % 2, b = 0 OR 10 / b > 1)
        ) AS t
        """
      Then query result
        | n | r  |
        | 5 | 30 |

    Scenario: guarded arguments and filters of aggregates over grouping sets
      When query
        """
        SELECT count(*) AS n, sum(c) AS r, sum(f) AS q FROM (
          SELECT sum(CASE WHEN b <> 0 AND 10 / b > 2 THEN 1 ELSE 0 END) AS c,
            sum(CAST(s AS INT)) FILTER (WHERE s <> 'x') AS f
          FROM guarded_values GROUP BY ROLLUP(i % 2)
        ) AS t
        """
      Then query result
        | n | r | q   |
        | 3 | 8 | 162 |

    Scenario: guarded values of distinct aggregates
      When query
        """
        SELECT count(DISTINCT CASE WHEN b <> 0 AND 10 / b > 2 THEN i END) AS x,
          count(DISTINCT CASE WHEN b = 0 OR 10 / b > 4 THEN s END) AS y
        FROM guarded_values
        """
      Then query result
        | x | y |
        | 4 | 3 |

    Scenario: an error on a row that no guard rules out is raised
      When query
        """
        SELECT count(*) AS n FROM guarded_values WHERE i > 0 AND 10 / b > 0
        """
      Then query error (?i)(DIVIDE_BY_ZERO|division by zero|divide by zero)

  Rule: Decimal arithmetic with ANSI mode off

    # Decimal arithmetic gives NULL on overflow and division by zero, so there is nothing for a
    # guard to rule out.

    Background:
      Given config spark.sql.ansi.enabled = false
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW guarded_decimals AS SELECT * FROM VALUES
          (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 0) AS t(i, b)
        """

    Scenario Outline: decimal arithmetic beside AND and OR: <case>
      When query
        """
        SELECT <expr> AS n FROM guarded_decimals <where>
        """
      Then query result
        | n   |
        | <n> |

      Examples:
        | case                               | expr                                                                                                           | where                                                                       | n  |
        | a decimal division by zero is NULL | count_if(CAST(10 AS DECIMAL(10, 2)) / CAST(b AS DECIMAL(10, 2)) IS NULL)                                       |                                                                             | 1  |
        | a decimal division after AND       | count(*)                                                                                                       | WHERE b <> 0 AND CAST(10 AS DECIMAL(10, 2)) / CAST(b AS DECIMAL(10, 2)) > 1 | 9  |
        | a decimal division after OR        | count(*)                                                                                                       | WHERE b = 0 OR CAST(10 AS DECIMAL(10, 2)) / CAST(b AS DECIMAL(10, 2)) > 1   | 10 |
        | an overflowing decimal product     | count_if(CAST(i AS DECIMAL(38, 0)) * CAST('99999999999999999999999999999999999999' AS DECIMAL(38, 0)) IS NULL) |                                                                             | 9  |

  Rule: Guards over a Parquet table with ANSI mode on

    Background:
      Given config spark.sql.ansi.enabled = true
      Given variable location for temporary directory guarded_parquet_values
      Given final statement
        """
        DROP TABLE IF EXISTS guarded_parquet_values
        """
      Given statement template
        """
        CREATE TABLE guarded_parquet_values (i INT, s STRING) USING parquet LOCATION {{ location.sql }}
        """
      Given statement
        """
        INSERT INTO guarded_parquet_values VALUES
          (1, '5'), (2, '6'), (3, '7'), (4, '8'), (5, '9'),
          (6, '10'), (7, '11'), (8, '12'), (9, '13'), (10, 'x')
        """

    Scenario Outline: a guard over a Parquet table: <case>
      When query
        """
        SELECT <expr> AS n FROM guarded_parquet_values <where>
        """
      Then query result
        | n   |
        | <n> |

      Examples:
        | case                                  | expr                                                                                                                      | where                                                                   | n  |
        | a guard before a cast used twice      | count(*)                                                                                                                  | WHERE s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6 AND CAST(s AS INT) < 12 | 5  |
        | a guard before a cast in BETWEEN      | count(*)                                                                                                                  | WHERE s RLIKE '^[0-9]+$' AND CAST(s AS INT) BETWEEN 7 AND 11            | 5  |
        | a guarded predicate in two aggregates | count_if(s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6) + sum(CASE WHEN s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6 THEN 1 END) |                                                                         | 14 |

    Scenario: a guarded column read from the table
      When query
        """
        SELECT count_if(x) AS n FROM (SELECT s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6 AS x FROM guarded_parquet_values)
        """
      Then query result
        | n |
        | 7 |
