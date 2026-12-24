# SPDX-License-Identifier: Apache-2.0

Feature: Join predicates are kept when inner and cross joins are reordered

  Scenario: Equality whose one side reads two cross joined relations
    When query
      """
      SELECT k.k, b.id
      FROM (SELECT 1 AS t, 17 AS x, 18 AS y) a
      CROSS JOIN (SELECT 0 AS k UNION ALL SELECT 1) k
      JOIN (SELECT 1 AS t, CAST(id AS INT) AS id FROM range(0, 21)) b
        ON b.t = a.t AND b.id = CASE k.k WHEN 0 THEN a.x ELSE a.y END
      ORDER BY k.k, b.id
      """
    Then query result ordered
      | k | id |
      | 0 | 17 |
      | 1 | 18 |

  Scenario: Null-safe equality next to an ordinary equality of a later join
    When query
      """
      SELECT a.t, c.n
      FROM (SELECT 1 AS t, CAST(NULL AS INT) AS n UNION ALL SELECT 2, 5) a
      JOIN (SELECT 1 AS t, CAST(NULL AS INT) AS n UNION ALL SELECT 2, 5) c
        ON a.n <=> c.n
      JOIN (SELECT 1 AS t UNION ALL SELECT 2) b
        ON b.t = a.t AND b.t = c.t
      ORDER BY a.t
      """
    Then query result ordered
      | t | n    |
      | 1 | NULL |
      | 2 | 5    |

  Scenario: Range condition that reads a cross joined relation
    When query
      """
      SELECT count(*) AS n
      FROM (SELECT DATE'2024-03-15' AS d) p
      CROSS JOIN (SELECT 1 AS m) w
      JOIN (SELECT date_add(DATE'2024-01-01', CAST(id AS INT)) AS d FROM range(0, 120)) c
        ON c.d < p.d AND c.d >= add_months(date_trunc('MONTH', p.d), -w.m)
      """
    Then query result
      | n  |
      | 43 |
