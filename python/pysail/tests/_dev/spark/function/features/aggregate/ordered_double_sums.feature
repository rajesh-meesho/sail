# SPDX-License-Identifier: Apache-2.0

Feature: Sums and averages of doubles

  # A sort keeps the rows in one partition in Spark, so these sums add the rows in the
  # order of i. Without it, Spark splits even a short VALUES list over its tasks.

  Rule: The values are added one at a time in the order of the rows

    Scenario: sum and average of a large value followed by small ones
      When query
        """
        SELECT sum(d) AS s, avg(d) AS a, count(d) AS n
        FROM (
          SELECT d
          FROM VALUES (0, 1e16D), (1, 1D), (2, 1D), (3, 1D), (4, 1D), (5, 1D), (6, 1D),
            (7, 1D), (8, 1D), (9, 1D), (10, 1D), (11, 1D), (12, 1D), (13, 1D), (14, 1D),
            (15, 1D), (16, 1D), (17, NULL) AS t(i, d)
          ORDER BY i
        )
        """
      Then query result
        | s      | a                   | n  |
        | 1.0E16 | 5.88235294117647E14 | 17 |

    Scenario: small values before a large one
      When query
        """
        SELECT sum(d) AS s, avg(d) AS a
        FROM (
          SELECT d
          FROM VALUES (1e16D), (1D), (1D), (1D), (1D), (1D), (1D), (1D), (1D),
            (1D), (1D), (1D), (1D), (1D), (1D), (1D), (1D) AS t(d)
          ORDER BY d
        )
        """
      Then query result
        | s                     | a                   |
        | 1.0000000000000016E16 | 5.88235294117648E14 |

  Rule: Sums of a double plus a literal add the value of each row

    Scenario: sums of one column plus different literals
      When query
        """
        SELECT sum(d + 1.5D) AS a, sum(d + 2.5D) AS b
        FROM (SELECT d FROM VALUES (0, 1e16D), (1, 1D), (2, 1D) AS t(i, d) ORDER BY i)
        """
      Then query result
        | a                     | b                    |
        | 1.0000000000000006E16 | 1.000000000000001E16 |

    Scenario: sums of one column plus different literals by group
      When query
        """
        SELECT k, sum(d + 1.5D) AS a, sum(d + 2.5D) AS b
        FROM (
          SELECT k, d FROM VALUES (1, 0, 1e16D), (1, 1, 1D), (1, 2, 1D) AS t(k, i, d) ORDER BY i
        )
        GROUP BY k
        """
      Then query result
        | k | a                     | b                    |
        | 1 | 1.0000000000000006E16 | 1.000000000000001E16 |
