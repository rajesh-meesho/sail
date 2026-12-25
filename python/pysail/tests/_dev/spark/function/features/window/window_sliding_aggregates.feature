# SPDX-License-Identifier: Apache-2.0

Feature: Aggregates that cannot retract values over sliding window frames

  Rule: The aggregate is evaluated over the rows of each frame

    Scenario: Aggregates with ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING
      When query
        """
        SELECT
          id,
          percentile_approx(v, 0.5) OVER w AS p50,
          max_by(name, v) OVER w AS top,
          min_by(name, v) OVER w AS bottom,
          approx_count_distinct(v) OVER w AS acd,
          percentile(v, 0.25) OVER w AS q1,
          try_sum(v) OVER w AS total,
          CAST(kurtosis(v) OVER w AS DECIMAL(10, 2)) AS kurt,
          CAST(skewness(v) OVER w AS DECIMAL(10, 2)) AS skew,
          collect_list(v) OVER w AS list
        FROM VALUES (1, 'a', 5), (2, 'b', 1), (3, 'c', 4), (4, 'd', 2), (5, 'e', 3) AS t(id, name, v)
        WINDOW w AS (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)
        ORDER BY id
        """
      Then query result ordered
        | id | p50 | top | bottom | acd | q1   | total | kurt  | skew  | list      |
        | 1  | 1   | a   | b      | 2   | 2.0  | 6     | -2.00 | 0.00  | [5, 1]    |
        | 2  | 4   | a   | b      | 3   | 2.5  | 10    | -1.50 | -0.53 | [5, 1, 4] |
        | 3  | 2   | c   | b      | 3   | 1.5  | 7     | -1.50 | 0.38  | [1, 4, 2] |
        | 4  | 3   | c   | d      | 3   | 2.5  | 9     | -1.50 | 0.00  | [4, 2, 3] |
        | 5  | 2   | e   | d      | 2   | 2.25 | 5     | -2.00 | 0.00  | [2, 3]    |

    Scenario: percentile_approx over RANGE frames, empty frames and partitions
      When query
        """
        SELECT
          g,
          id,
          percentile_approx(v, 0.5) OVER (
            PARTITION BY g ORDER BY id RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) AS by_range,
          percentile_approx(v, array(0.0, 1.0)) OVER (
            PARTITION BY g ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING) AS before
        FROM VALUES
          ('x', 1, 5), ('x', 2, 1), ('x', 3, 4), ('x', 5, 2),
          ('y', 1, 7), ('y', 2, CAST(NULL AS INT)), ('y', 3, 6) AS t(g, id, v)
        ORDER BY g, id
        """
      Then query result ordered
        | g | id | by_range | before |
        | x | 1  | 5        | NULL   |
        | x | 2  | 1        | [5, 5] |
        | x | 3  | 1        | [1, 5] |
        | x | 5  | 2        | [1, 4] |
        | y | 1  | 7        | NULL   |
        | y | 2  | 7        | [7, 7] |
        | y | 3  | 6        | [7, 7] |
