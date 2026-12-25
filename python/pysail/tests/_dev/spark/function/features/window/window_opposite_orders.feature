# SPDX-License-Identifier: Apache-2.0

Feature: Windows of opposite orders over the same rows

  Rule: Each window adds the rows of a frame in its own order

    Scenario: sums and averages of doubles
      When query
        """
        SELECT
          k,
          t,
          sum(d) OVER (PARTITION BY k ORDER BY t) AS a,
          sum(d) OVER (PARTITION BY k ORDER BY t DESC) AS b,
          avg(d) OVER (PARTITION BY k ORDER BY t DESC) AS c,
          sum(d) OVER (PARTITION BY k ORDER BY t DESC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS e
        FROM VALUES (1, 1, 1e16D), (1, 2, 0.1D), (1, 3, 0.1D), (1, 4, -1e16D), (1, 5, 0.3D),
          (2, 1, 0.1D), (2, 2, 0.2D), (2, 3, 0.3D) AS v(k, t, d)
        ORDER BY k, t
        """
      Then query result ordered
        | k | t | a                   | b       | c                    | e   |
        | 1 | 1 | 1.0E16              | 0.0     | 0.0                  | 0.0 |
        | 1 | 2 | 1.0E16              | -1.0E16 | -2.5E15              | 0.0 |
        | 1 | 3 | 1.0E16              | -1.0E16 | -3.3333333333333335E15 | 0.0 |
        | 1 | 4 | 0.0                 | -1.0E16 | -5.0E15              | 0.0 |
        | 1 | 5 | 0.3                 | 0.3     | 0.3                  | 0.0 |
        | 2 | 1 | 0.1                 | 0.6     | 0.19999999999999998  | 0.6 |
        | 2 | 2 | 0.30000000000000004 | 0.5     | 0.25                 | 0.6 |
        | 2 | 3 | 0.6000000000000001  | 0.3     | 0.3                  | 0.6 |

    Scenario: lists
      When query
        """
        SELECT
          k,
          t,
          count(*) OVER (PARTITION BY k ORDER BY t) AS n,
          collect_list(s) OVER (PARTITION BY k ORDER BY t DESC ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS a,
          collect_list(s) OVER (PARTITION BY k ORDER BY t DESC) AS b,
          listagg(s, '') OVER (PARTITION BY k ORDER BY t DESC) AS c
        FROM VALUES (1, 1, 'a'), (1, 2, 'b'), (1, 3, 'c'), (2, 1, 'x'), (2, 2, 'y') AS v(k, t, s)
        ORDER BY k, t
        """
      Then query result ordered
        | k | t | n | a          | b               | c   |
        | 1 | 1 | 1 | [b, a]     | [c, b, a]       | cba |
        | 1 | 2 | 2 | [c, b]     | [c, b]          | cb  |
        | 1 | 3 | 3 | [c]        | [c]             | c   |
        | 2 | 1 | 1 | [y, x]     | [y, x]          | yx  |
        | 2 | 2 | 2 | [y]        | [y]             | y   |
