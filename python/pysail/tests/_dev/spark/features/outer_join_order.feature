# SPDX-License-Identifier: Apache-2.0

Feature: Outer joins give the same rows when inner joins move below them

  # The unions keep a, b and d from counting as filtered tables; c reads a list of values.

  Background:
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW oj_a AS
      SELECT * FROM VALUES (1, 10), (2, 20), (3, 30) AS t(ak, av)
      UNION ALL SELECT * FROM VALUES (CAST(NULL AS INT), 40), (4, CAST(NULL AS INT)) AS t(ak, av)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS oj_a
      """
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW oj_b AS
      SELECT * FROM VALUES (1, 100), (1, 101), (2, CAST(NULL AS INT)) AS t(bk, bw)
      UNION ALL SELECT * FROM VALUES (CAST(NULL AS INT), 300), (5, 500) AS t(bk, bw)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS oj_b
      """
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW oj_c AS
      SELECT * FROM VALUES (10, 'x'), (10, 'y'), (20, 'z'), (40, 'q'), (40, 'r') AS t(ck, cf)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS oj_c
      """
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW oj_d AS
      SELECT * FROM VALUES (1, 'one'), (2, 'two') AS t(dk, dg)
      UNION ALL SELECT * FROM VALUES (3, 'three'), (4, 'four') AS t(dk, dg)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS oj_d
      """

  Rule: A filter on a NULL join key keeps the rows without a match

    Scenario: Left join with a NULL key and a join filter
      When query
        """
        SELECT a.ak, a.av, b.bw
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk AND b.bw > 100
        WHERE b.bk IS NULL
        ORDER BY a.av
        """
      Then query result ordered
        | ak   | av   | bw   |
        | 4    | NULL | NULL |
        | 2    | 20   | NULL |
        | 3    | 30   | NULL |
        | NULL | 40   | NULL |

    Scenario: Left join with a NULL in a column that is not a key
      When query
        """
        SELECT a.ak, b.bk
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk
        WHERE b.bw IS NULL
        ORDER BY a.av
        """
      Then query result ordered
        | ak   | bk   |
        | 4    | NULL |
        | 2    | 2    |
        | 3    | NULL |
        | NULL | NULL |

    Scenario: Left join on null-safe equality
      When query
        """
        SELECT a.av, b.bw
        FROM oj_a a LEFT JOIN oj_b b ON a.ak <=> b.bk
        WHERE b.bk IS NULL
        ORDER BY a.av
        """
      Then query result ordered
        | av   | bw   |
        | NULL | NULL |
        | 30   | NULL |
        | 40   | 300  |

    Scenario: Right join with a NULL key
      When query
        """
        SELECT b.bk, b.bw
        FROM oj_a a RIGHT JOIN oj_b b ON a.ak = b.bk
        WHERE a.ak IS NULL
        ORDER BY b.bw
        """
      Then query result ordered
        | bk   | bw  |
        | NULL | 300 |
        | 5    | 500 |

    Scenario: Rows without a match joined with a filtered table
      When query
        """
        SELECT a.ak, c.cf
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk JOIN oj_c c ON a.av = c.ck
        WHERE b.bk IS NULL AND c.cf <> 'z'
        ORDER BY c.cf
        """
      Then query result ordered
        | ak   | cf |
        | NULL | q  |
        | NULL | r  |

    Scenario: Rows without a match joined on a column that is NULL for them
      When query
        """
        SELECT count(*) AS n
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk
        JOIN (SELECT * FROM VALUES (CAST(NULL AS INT), 'n'), (100, 'h') AS t(ck, cf)) c ON b.bw = c.ck
        WHERE b.bk IS NULL
        """
      Then query result
        | n |
        | 0 |

    Scenario: Rows without a match joined with null-safe equality on a column that is NULL for them
      When query
        """
        SELECT a.ak, c.cf
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk
        JOIN (SELECT * FROM VALUES (CAST(NULL AS INT), 'n'), (100, 'h') AS t(ck, cf)) c ON b.bw <=> c.ck
        WHERE b.bk IS NULL
        ORDER BY a.av
        """
      Then query result ordered
        | ak   | cf |
        | 4    | n  |
        | 3    | n  |
        | NULL | n  |

  Rule: Inner joins with a filtered table can join before the outer join

    Scenario: All columns after a run of inner joins
      When query
        """
        SELECT *
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk
        JOIN oj_d d ON a.ak = d.dk
        JOIN oj_c c ON a.av = c.ck
        WHERE c.cf <> 'z'
        ORDER BY b.bw, c.cf
        """
      Then query result ordered
        | ak | av | bk | bw  | dk | dg  | ck | cf |
        | 1  | 10 | 1  | 100 | 1  | one | 10 | x  |
        | 1  | 10 | 1  | 100 | 1  | one | 10 | y  |
        | 1  | 10 | 1  | 101 | 1  | one | 10 | x  |
        | 1  | 10 | 1  | 101 | 1  | one | 10 | y  |

    Scenario: Right join below an inner join
      When query
        """
        SELECT a.ak, b.bw, c.cf
        FROM oj_b b RIGHT JOIN oj_a a ON b.bk = a.ak
        JOIN oj_c c ON a.av = c.ck
        WHERE c.cf <> 'z'
        ORDER BY a.ak, b.bw, c.cf
        """
      Then query result ordered
        | ak   | bw   | cf |
        | NULL | NULL | q  |
        | NULL | NULL | r  |
        | 1    | 100  | x  |
        | 1    | 100  | y  |
        | 1    | 101  | x  |
        | 1    | 101  | y  |

    Scenario: Columns of the outer join in an aggregate
      When query
        """
        SELECT c.cf, count(*) AS n, sum(coalesce(b.bw, 0)) AS s, count(b.bk) AS matched
        FROM oj_a a LEFT JOIN oj_b b ON a.ak = b.bk
        JOIN oj_c c ON a.av = c.ck
        WHERE c.cf <> 'z'
        GROUP BY c.cf
        ORDER BY c.cf
        """
      Then query result ordered
        | cf | n | s   | matched |
        | q  | 1 | 0   | 0       |
        | r  | 1 | 0   | 0       |
        | x  | 2 | 201 | 2       |
        | y  | 2 | 201 | 2       |
