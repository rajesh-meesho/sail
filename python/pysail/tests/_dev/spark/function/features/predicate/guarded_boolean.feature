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

    Scenario Outline: <case>
      When query
        """
        SELECT <expr> AS n FROM guarded_values <where>
        """
      Then query result
        | n   |
        | <n> |

      Examples:
        | case                                       | expr                                                   | where                                                                                  | n  |
        | a filter guards a division with AND        | count(*)                                               | WHERE b <> 0 AND 10 / b > 1                                                            | 9  |
        | a filter guards a division with OR         | count(*)                                               | WHERE b = 0 OR 10 / b > 1                                                              | 10 |
        | a CASE condition guards a division         | sum(CASE WHEN b <> 0 AND 10 / b > 1 THEN 1 ELSE 0 END) |                                                                                        | 9  |
        | an aggregate argument guards a division    | count_if(b <> 0 AND 10 / b > 1)                        |                                                                                        | 9  |
        | a regular expression guards a cast         | count(*)                                               | WHERE s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6                                        | 7  |
        | a LIKE guards a cast                       | count(*)                                               | WHERE s NOT LIKE 'x%' AND CAST(s AS INT) > 6                                           | 7  |
        | a regular expression guards a double cast  | count(*)                                               | WHERE s RLIKE '^[0-9]+$' AND CAST(s AS DOUBLE) > 6                                     | 7  |
        | a negated guard with OR                    | count(*)                                               | WHERE NOT s RLIKE '^[0-9]+$' OR CAST(s AS INT) > 6                                     | 8  |
        | guards in a chain                          | count(*)                                               | WHERE i > 0 AND s RLIKE '^[0-9]+$' AND CAST(s AS INT) > 6 AND 10 / b > 0               | 7  |

    Scenario: a guarded filter in a derived table
      When query
        """
        SELECT count(*) AS n FROM (SELECT * FROM guarded_values WHERE s RLIKE '^[0-9]+$') AS t WHERE CAST(s AS INT) > 6
        """
      Then query result
        | n |
        | 7 |

    Scenario: an error on a row that no guard rules out is raised
      When query
        """
        SELECT count(*) AS n FROM guarded_values WHERE i > 0 AND 10 / b > 0
        """
      Then query error (?i)(DIVIDE_BY_ZERO|division by zero|divide by zero)
