# SPDX-License-Identifier: Apache-2.0

Feature: Aggregates with FILTER over a window

  Rule: The aggregate reads only the rows of its frame where the condition is true

    Scenario: FILTER on aggregates over a sliding frame and a partition
      When query
        """
        SELECT
          id,
          sum(v) FILTER (WHERE v > 2) OVER w AS s,
          count(*) FILTER (WHERE v > 2) OVER w AS c,
          count(v) FILTER (WHERE name <> 'b') OVER w AS cv,
          max_by(name, v) FILTER (WHERE v < 5) OVER w AS top,
          collect_list(v) FILTER (WHERE id % 2 = 1) OVER w AS odd,
          avg(v) FILTER (WHERE v IS NULL) OVER w AS none,
          percentile_approx(v, 0.5) FILTER (WHERE v > 1) OVER w AS p,
          sum(v) FILTER (WHERE v > 2) OVER (PARTITION BY g) AS total
        FROM VALUES (1, 'a', 5, 'x'), (2, 'b', 1, 'x'), (3, 'c', 4, 'x'), (4, 'd', 2, 'y'),
                    (5, 'e', 3, 'y') AS t(id, name, v, g)
        WINDOW w AS (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)
        ORDER BY id
        """
      Then query result ordered
        | id | s | c | cv | top | odd    | none | p | total |
        | 1  | 5 | 1 | 1  | b   | [5]    | NULL | 5 | 9     |
        | 2  | 9 | 2 | 2  | c   | [5, 4] | NULL | 4 | 9     |
        | 3  | 4 | 1 | 2  | c   | [4]    | NULL | 2 | 9     |
        | 4  | 7 | 2 | 3  | c   | [4, 3] | NULL | 3 | 3     |
        | 5  | 3 | 1 | 2  | e   | [3]    | NULL | 2 | 3     |

    Scenario: FILTER with a NULL condition, on rows with NULL values, and on first and last
      When query
        """
        SELECT
          id,
          sum(v) FILTER (WHERE CAST(NULL AS BOOLEAN)) OVER () AS n,
          count(*) FILTER (WHERE v IS NULL) OVER (ORDER BY id) AS c,
          first(v, true) FILTER (WHERE id > 1) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS f,
          first_value(v) FILTER (WHERE id > 1) IGNORE NULLS OVER (ORDER BY id RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS fv,
          last(v, true) FILTER (WHERE id < 3) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS l
        FROM VALUES (1, 5), (2, CAST(NULL AS INT)), (3, 4) AS t(id, v)
        ORDER BY id
        """
      Then query result ordered
        | id | n    | c | f    | fv   | l |
        | 1  | NULL | 0 | NULL | NULL | 5 |
        | 2  | NULL | 1 | 4    | NULL | 5 |
        | 3  | NULL | 1 | 4    | 4    | 5 |

  Rule: FILTER is rejected where Spark rejects it

    Scenario Outline: FILTER on a ranking or offset function
      When query
        """
        SELECT <function> FILTER (WHERE id > 1) OVER (ORDER BY id) FROM VALUES (1), (2) AS t(id)
        """
      Then query error does not support FILTER CLAUSE

      Examples:
        | function     |
        | rank()       |
        | row_number() |
        | lag(id)      |
        | lead(id)     |

    Scenario: A FILTER condition that is not BOOLEAN
      When query
        """
        SELECT sum(id) FILTER (WHERE NULL) OVER () FROM VALUES (1), (2) AS t(id)
        """
      Then query error BOOLEAN type

    Scenario: A FILTER condition that is not deterministic
      When query
        """
        SELECT max_by(id, id) FILTER (WHERE rand() < 0.5) OVER (PARTITION BY id % 2) FROM range(4)
        """
      Then query error deterministic FILTER expression

  Rule: FILTER on first over a ROWS frame from the start of the partition is not supported

    # Spark evaluates first over such a frame as nth_value(x, 1), which does not apply FILTER.
    @sail-only
    Scenario: FILTER on first over a ROWS frame that starts at UNBOUNDED PRECEDING
      When query
        """
        SELECT first(v, true) FILTER (WHERE id > 1)
          OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        FROM VALUES (1, 5), (2, 4) AS t(id, v)
        """
      Then query error FILTER in first over a ROWS frame
