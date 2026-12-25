# SPDX-License-Identifier: Apache-2.0

Feature: Subqueries in window functions, aggregate arguments and grouping keys

  Rule: A subquery in a window function is evaluated for each row of the window input

    Scenario: IN and EXISTS in the arguments and FILTER of window aggregates
      When query
        """
        WITH t AS (SELECT id, IF(id = 4, NULL, id) AS v FROM range(5)),
             s AS (SELECT IF(id = 2, NULL, id) AS n FROM range(3))
        SELECT
          id,
          sum(IF(v IN (SELECT n FROM s), 1, 0)) OVER (ORDER BY id) AS i,
          count(*) FILTER (WHERE v IN (SELECT n FROM s)) OVER (ORDER BY id) AS f,
          sum(IF(EXISTS (SELECT 1 FROM s WHERE n = v), 1, 0)) OVER (ORDER BY id) AS e,
          max(v IN (SELECT n FROM s)) OVER () AS m
        FROM t
        ORDER BY id
        """
      Then query result ordered
        | id | i | f | e | m    |
        | 0  | 1 | 1 | 1 | true |
        | 1  | 2 | 2 | 2 | true |
        | 2  | 2 | 2 | 2 | true |
        | 3  | 2 | 2 | 2 | true |
        | 4  | 2 | 2 | 2 | true |

    Scenario: NOT IN in a FILTER, IN in a counted argument and IN in PARTITION BY
      When query
        """
        WITH t AS (SELECT id, IF(id = 4, NULL, id) AS v, id % 2 AS g FROM range(5)),
             s AS (SELECT IF(id = 2, NULL, id) AS n FROM range(3))
        SELECT
          id,
          sum(id) FILTER (WHERE v NOT IN (SELECT n FROM s WHERE n IS NOT NULL)) OVER (PARTITION BY g) AS a,
          count(v IN (SELECT n FROM s)) OVER () AS b,
          sum(id) OVER (PARTITION BY id IN (SELECT id FROM range(3))) AS p
        FROM t
        ORDER BY id
        """
      Then query result ordered
        | id | a | b | p |
        | 0  | 2 | 5 | 3 |
        | 1  | 3 | 5 | 3 |
        | 2  | 2 | 5 | 3 |
        | 3  | 3 | 5 | 7 |
        | 4  | 2 | 5 | 7 |

    Scenario: Correlated scalar subqueries in window aggregates
      When query
        """
        WITH t AS (SELECT id, IF(id = 4, NULL, id) AS v, id % 2 AS g FROM range(5)),
             s AS (SELECT IF(id = 2, NULL, id) AS n FROM range(3))
        SELECT
          id,
          sum((SELECT max(n) FROM s WHERE n <= v))
            OVER (PARTITION BY g ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS a,
          sum((SELECT max(r.id) FROM range(3) r WHERE r.id = t.id)) OVER (ORDER BY id) AS b
        FROM t
        ORDER BY id
        """
      Then query result ordered
        | id | a | b |
        | 0  | 0 | 0 |
        | 1  | 1 | 1 |
        | 2  | 1 | 3 |
        | 3  | 2 | 3 |
        | 4  | 1 | 3 |

  Rule: A correlated scalar subquery in an aggregate argument is evaluated for each input row

    Scenario: Correlated scalar subquery in the argument of a grouped aggregate
      When query
        """
        WITH t AS (SELECT id, IF(id = 4, NULL, id) AS v, id % 2 AS g FROM range(5)),
             s AS (SELECT IF(id = 2, NULL, id) AS n FROM range(3))
        SELECT g, max((SELECT max(n) FROM s WHERE n <= v)) AS m
        FROM t
        GROUP BY g
        ORDER BY g
        """
      Then query result ordered
        | g | m |
        | 0 | 1 |
        | 1 | 1 |

  Rule: An IN subquery in a grouping key is evaluated for each input row

    Scenario: IN subquery as a grouping key, also under ROLLUP
      When query
        """
        WITH t AS (SELECT id, IF(id = 4, NULL, id) AS v, id % 2 AS g FROM range(5)),
             s AS (SELECT IF(id = 2, NULL, id) AS n FROM range(3))
        SELECT v IN (SELECT n FROM s) AS k, g, count(*) AS c
        FROM t
        GROUP BY ROLLUP(k, g)
        ORDER BY 1, 2
        """
      Then query result ordered
        | k     | g    | c |
        | NULL  | NULL | 5 |
        | false | NULL | 3 |
        | false | 0    | 2 |
        | false | 1    | 1 |
        | true  | NULL | 2 |
        | true  | 0    | 1 |
        | true  | 1    | 1 |

  Rule: A correlated scalar subquery in a grouping key is evaluated for each input row

    Scenario: correlated scalar subquery as a grouping key by ordinal and by alias
      When query
        """
        WITH t AS (SELECT id, IF(id = 4, NULL, id) AS v, id % 2 AS g FROM range(5)),
             s AS (SELECT IF(id = 2, NULL, id) AS n FROM range(3))
        SELECT (SELECT max(n) FROM s WHERE s.n <= t.v) AS k, count(*) AS c, sum(g) AS sg
        FROM t
        GROUP BY 1
        ORDER BY 1
        """
      Then query result ordered
        | k    | c | sg |
        | NULL | 1 | 0  |
        | 0    | 1 | 0  |
        | 1    | 3 | 2  |

    Scenario: IN subquery over a correlated scalar subquery as a grouping key
      When query
        """
        WITH t AS (SELECT * FROM VALUES (1, 10), (1, 20), (2, 30), (3, NULL) AS t(a, b)),
             u AS (SELECT * FROM VALUES (1, 5), (2, 7) AS u(a, c)),
             w AS (SELECT * FROM VALUES (5), (9) AS w(c))
        SELECT ((SELECT max(c) FROM u WHERE u.a = t.a) IN (SELECT c FROM w)) AS k, count(*) AS n
        FROM t
        GROUP BY 1
        ORDER BY 1
        """
      Then query result ordered
        | k     | n |
        | false | 2 |
        | true  | 2 |
