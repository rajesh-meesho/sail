# SPDX-License-Identifier: Apache-2.0

Feature: Distinct aggregates of different arguments

  Scenario: Distinct aggregates of different arguments group rows by grouping sets
    When query
      """
      SELECT g, count(DISTINCT a) AS na, count(DISTINCT b) AS nb, sum(a) AS s, count(*) AS n
      FROM VALUES (1, 10, 'x'), (1, 10, 'y'), (1, NULL, 'x'), (2, 20, NULL), (2, 20, NULL), (2, 30, 'z') t(g, a, b)
      GROUP BY g
      ORDER BY g
      """
    Then query schema
      """
      root
       |-- g: integer (nullable = false)
       |-- na: long (nullable = false)
       |-- nb: long (nullable = false)
       |-- s: long (nullable = true)
       |-- n: long (nullable = false)
      """
    Then query result
      | g | na | nb | s  | n |
      | 1 | 1  | 2  | 20 | 3 |
      | 2 | 2  | 1  | 70 | 3 |
    When query
      """
      EXPLAIN SELECT g, count(DISTINCT a) AS na, count(DISTINCT b) AS nb, sum(a) AS s, count(*) AS n
      FROM VALUES (1, 10, 'x'), (1, 10, 'y'), (1, NULL, 'x'), (2, 20, NULL), (2, 20, NULL), (2, 30, 'z') t(g, a, b)
      GROUP BY g
      """
    Then query plan matches snapshot

  Scenario: Counts over no rows are zero
    When query
      """
      SELECT count(DISTINCT a) AS na, count(DISTINCT b) AS nb, count(*) AS n, sum(a) AS s
      FROM VALUES (1, 'x') t(a, b)
      WHERE a > 1
      """
    Then query schema
      """
      root
       |-- na: long (nullable = false)
       |-- nb: long (nullable = false)
       |-- n: long (nullable = false)
       |-- s: long (nullable = true)
      """
    Then query result
      | na | nb | n | s    |
      | 0  | 0  | 0 | NULL |

  Scenario: Signed zeros and NaN values count once
    When query
      """
      SELECT count(DISTINCT f) AS nf, count(DISTINCT b) AS nb
      FROM VALUES (CAST(-0.0 AS DOUBLE), 'x'), (CAST(0.0 AS DOUBLE), 'y'), (CAST('NaN' AS DOUBLE), 'x'), (CAST('NaN' AS DOUBLE), NULL) t(f, b)
      """
    Then query result
      | nf | nb |
      | 2  | 2  |

  Scenario: A distinct argument can be a grouping key
    When query
      """
      SELECT a, count(DISTINCT a) AS na, count(DISTINCT b) AS nb, count(*) FILTER (WHERE b IS NOT NULL) AS n
      FROM VALUES (1, 'x'), (1, 'y'), (NULL, 'x'), (NULL, NULL) t(a, b)
      GROUP BY a
      ORDER BY a
      """
    Then query result
      | a    | na | nb | n |
      | NULL | 0  | 1  | 1 |
      | 1    | 1  | 2  | 2 |

  Scenario: Distinct arguments under conditions on one value share its grouping key
    When query
      """
      SELECT g, count(DISTINCT CASE WHEN c > 1 THEN a END) AS n1, count(DISTINCT IF(c > 2, a, NULL)) AS n2,
        max(DISTINCT CASE WHEN c IS NULL THEN a END) AS m3
      FROM VALUES (1, 10, 2), (1, 10, 3), (1, 11, 1), (1, NULL, 3), (2, 20, NULL), (2, 21, 1), (3, 30, 0) t(g, a, c)
      GROUP BY g
      ORDER BY g
      """
    Then query schema
      """
      root
       |-- g: integer (nullable = false)
       |-- n1: long (nullable = false)
       |-- n2: long (nullable = false)
       |-- m3: integer (nullable = true)
      """
    Then query result
      | g | n1 | n2 | m3   |
      | 1 | 1  | 1  | NULL |
      | 2 | 0  | 0  | 20   |
      | 3 | 0  | 0  | NULL |
    When query
      """
      EXPLAIN SELECT g, count(DISTINCT CASE WHEN c > 1 THEN a END) AS n1, count(DISTINCT IF(c > 2, a, NULL)) AS n2,
        max(DISTINCT CASE WHEN c IS NULL THEN a END) AS m3
      FROM VALUES (1, 10, 2), (1, 10, 3), (1, 11, 1), (1, NULL, 3), (2, 20, NULL), (2, 21, 1), (3, 30, 0) t(g, a, c)
      GROUP BY g
      """
    Then query plan matches snapshot

  Scenario: Distinct arguments under conditions mix with other values and aggregates
    When query
      """
      SELECT g, count(DISTINCT CASE WHEN c > 1 THEN a END) AS n1, count(DISTINCT a) AS na,
        count(DISTINCT CASE WHEN c > 0 THEN b END) AS nb, sum(c) AS s, count(*) AS n
      FROM VALUES (1, 10, 'x', 2), (1, 10, 'y', 3), (1, 11, 'x', 1), (1, NULL, 'z', 3), (2, 20, NULL, NULL), (2, 21, 'w', 0) t(g, a, b, c)
      GROUP BY g
      ORDER BY g
      """
    Then query result
      | g | n1 | na | nb | s | n |
      | 1 | 1  | 2  | 3  | 9 | 4 |
      | 2 | 0  | 2  | 0  | 0 | 2 |

  Scenario: Distinct arguments that simplify to one expression keep the other aggregates
    When query
      """
      SELECT g, count(DISTINCT a > 1) AS x, count(DISTINCT NOT (a <= 1)) AS y, count(*) AS n, sum(a) AS s
      FROM VALUES (1, 1), (1, 2), (2, 3) t(g, a)
      GROUP BY g
      ORDER BY g
      """
    Then query result
      | g | x | y | n | s |
      | 1 | 2 | 2 | 2 | 3 |
      | 2 | 1 | 1 | 1 | 3 |
    When query
      """
      SELECT count(DISTINCT CASE WHEN s = 'a' THEN a END) AS x, count(DISTINCT CASE WHEN 'a' = s THEN a END) AS y,
        count(*) AS n, max(a) AS m
      FROM VALUES (1, 'a'), (2, 'b'), (3, 'a') t(a, s)
      """
    Then query result
      | x | y | n | m |
      | 2 | 2 | 3 | 3 |
