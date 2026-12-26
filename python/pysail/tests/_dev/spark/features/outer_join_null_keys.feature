# SPDX-License-Identifier: Apache-2.0

Feature: Outer joins below joins on the keys of their NULL-filled rows

  Background:
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW nk_a AS
      SELECT * FROM VALUES (1, 10), (2, 20), (3, 30), (CAST(NULL AS INT), 40), (5, CAST(NULL AS INT)), (4, 50) AS t(ak, av)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS nk_a
      """
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW nk_b AS
      SELECT * FROM VALUES (1, 100), (1, 0), (2, CAST(NULL AS INT)), (CAST(NULL AS INT), 200), (4, 400) AS t(bk, bv)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS nk_b
      """
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW nk_c AS
      SELECT * FROM VALUES (100, 'x'), (0, 'zero'), (CAST(NULL AS INT), 'null'), (400, 'y'), (10, 'ten'), (30, 'thirty'), (600, 'z') AS t(ck, cw)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS nk_c
      """
    Given statement
      """
      CREATE OR REPLACE TEMPORARY VIEW nk_d AS
      SELECT * FROM VALUES (1, 'one'), (3, 'three'), (5, 'five'), (6, 'six') AS t(dk, dg)
      """
    Given final statement
      """
      DROP VIEW IF EXISTS nk_d
      """

  Rule: A join on a key of the filled input removes the filled rows

    Scenario: Left join below an inner join
      When query
        """
        SELECT a.ak, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        JOIN nk_c c ON b.bv = c.ck
        """
      Then query result
        | ak | bv  | cw   |
        | 1  | 0   | zero |
        | 1  | 100 | x    |
        | 4  | 400 | y    |

    Scenario: Right join below an inner join on a key of the filled input
      When query
        """
        SELECT a.av, b.bk, c.cw
        FROM nk_a a
        RIGHT JOIN nk_b b ON a.ak = b.bk
        JOIN nk_c c ON a.av = c.ck
        """
      Then query result
        | av | bk | cw  |
        | 10 | 1  | ten |
        | 10 | 1  | ten |

    Scenario: Full join below an inner join on a key of one input
      When query
        """
        SELECT a.ak, b.bk, b.bv, c.cw
        FROM nk_a a
        FULL JOIN nk_b b ON a.ak = b.bk
        JOIN nk_c c ON b.bv = c.ck
        """
      Then query result
        | ak | bk | bv  | cw   |
        | 1  | 1  | 0   | zero |
        | 1  | 1  | 100 | x    |
        | 4  | 4  | 400 | y    |

    Scenario: Left join in a derived table with a filter
      When query
        """
        SELECT t.ak, t.bv, c.cw
        FROM (SELECT a.ak, b.bv
          FROM nk_a a
          LEFT JOIN nk_b b ON a.ak = b.bk
          WHERE a.av > 0) t
        JOIN nk_c c ON t.bv = c.ck
        """
      Then query result
        | ak | bv  | cw   |
        | 1  | 0   | zero |
        | 1  | 100 | x    |
        | 4  | 400 | y    |

    Scenario: Left join below an inner join on another key
      When query
        """
        SELECT a.ak, d.dg, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        JOIN nk_d d ON a.ak = d.dk
        JOIN nk_c c ON b.bv = c.ck
        """
      Then query result
        | ak | dg  | bv  | cw   |
        | 1  | one | 0   | zero |
        | 1  | one | 100 | x    |

    Scenario: Left join below a left join on another key
      When query
        """
        SELECT a.ak, d.dg, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        LEFT JOIN nk_d d ON a.ak = d.dk
        JOIN nk_c c ON b.bv = c.ck
        """
      Then query result
        | ak | dg   | bv  | cw   |
        | 1  | one  | 0   | zero |
        | 1  | one  | 100 | x    |
        | 4  | NULL | 400 | y    |

    Scenario: Left join in the filled input of a left join
      When query
        """
        SELECT d.dk, t.ak, t.bv, c.cw
        FROM nk_d d
        LEFT JOIN (SELECT a.ak, b.bv
          FROM nk_a a
          LEFT JOIN nk_b b ON a.ak = b.bk) t ON d.dk = t.ak
        JOIN nk_c c ON t.bv = c.ck
        """
      Then query result
        | dk | ak | bv  | cw   |
        | 1  | 1  | 0   | zero |
        | 1  | 1  | 100 | x    |

    Scenario: Left join in the filled input of a full join on a key of that input
      When query
        """
        SELECT d.dk, t.ak, t.bv, c.cw
        FROM nk_d d
        FULL JOIN (SELECT a.ak, b.bv
          FROM nk_a a
          LEFT JOIN nk_b b ON a.ak = b.bk) t ON d.dk = t.ak
        JOIN nk_c c ON t.bv = c.ck
        """
      Then query result
        | dk   | ak | bv  | cw   |
        | 1    | 1  | 0   | zero |
        | 1    | 1  | 100 | x    |
        | NULL | 4  | 400 | y    |

    Scenario: Left join in the filled input of a full join on a key of the other input
      When query
        """
        SELECT d.dk, d.dg, t.ak, t.bv, c.cw
        FROM nk_d d
        FULL JOIN (SELECT a.ak, b.bv
          FROM nk_a a
          LEFT JOIN nk_b b ON a.ak = b.bk) t ON d.dk = t.ak
        JOIN nk_c c ON d.dk * 100 = c.ck
        """
      Then query result
        | dk | dg  | ak   | bv   | cw |
        | 1  | one | 1    | 0    | x  |
        | 1  | one | 1    | 100  | x  |
        | 6  | six | NULL | NULL | z  |

  Rule: Semi and anti joins on a key of the filled input

    Scenario: EXISTS on a key of the filled input of a left join
      When query
        """
        SELECT a.ak, b.bv
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        WHERE EXISTS (SELECT 1
          FROM nk_c c
          WHERE c.ck = b.bv)
        """
      Then query result
        | ak | bv  |
        | 1  | 0   |
        | 1  | 100 |
        | 4  | 400 |

    Scenario: IN on a key of the filled input of a left join
      When query
        """
        SELECT a.ak, b.bv
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        WHERE b.bv IN (SELECT ck
          FROM nk_c)
        """
      Then query result
        | ak | bv  |
        | 1  | 0   |
        | 1  | 100 |
        | 4  | 400 |

    Scenario: NOT EXISTS on a key of the filled input keeps the filled rows
      When query
        """
        SELECT a.ak, b.bv
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        WHERE NOT EXISTS (SELECT 1
          FROM nk_c c
          WHERE c.ck = b.bv)
        """
      Then query result
        | ak   | bv   |
        | 2    | NULL |
        | 3    | NULL |
        | 5    | NULL |
        | NULL | NULL |

    Scenario: NOT IN on a key of the filled input of a left join
      When query
        """
        SELECT a.ak, b.bv
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        WHERE b.bv NOT IN (SELECT ck
          FROM nk_c
          WHERE ck IS NOT NULL)
        """
      Then query result
        | ak | bv |

  Rule: Keys that do not reject the filled rows keep them

    Scenario: Inner join on a key of the kept input
      When query
        """
        SELECT a.ak, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        JOIN nk_c c ON a.av = c.ck
        """
      Then query result
        | ak | bv   | cw     |
        | 1  | 0    | ten    |
        | 1  | 100  | ten    |
        | 3  | NULL | thirty |

    Scenario: Inner join on a coalesced key
      When query
        """
        SELECT a.ak, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        JOIN nk_c c ON coalesce(b.bv, 0) = c.ck
        """
      Then query result
        | ak   | bv   | cw   |
        | 1    | 0    | zero |
        | 1    | 100  | x    |
        | 2    | NULL | zero |
        | 3    | NULL | zero |
        | 4    | 400  | y    |
        | 5    | NULL | zero |
        | NULL | NULL | zero |

    Scenario: Coalesced key over the filled input of a left join
      When query
        """
        SELECT d.dk, t.ak, t.bv, c.cw
        FROM nk_d d
        LEFT JOIN (SELECT a.ak, b.bv
          FROM nk_a a
          LEFT JOIN nk_b b ON a.ak = b.bk) t ON d.dk = t.ak
        JOIN nk_c c ON coalesce(t.bv, 0) = c.ck
        """
      Then query result
        | dk | ak   | bv   | cw   |
        | 1  | 1    | 0    | zero |
        | 1  | 1    | 100  | x    |
        | 3  | 3    | NULL | zero |
        | 5  | 5    | NULL | zero |
        | 6  | NULL | NULL | zero |

    Scenario: Inner join on a null-safe key
      When query
        """
        SELECT a.ak, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        JOIN nk_c c ON b.bv <=> c.ck
        """
      Then query result
        | ak   | bv   | cw   |
        | 1    | 0    | zero |
        | 1    | 100  | x    |
        | 2    | NULL | null |
        | 3    | NULL | null |
        | 4    | 400  | y    |
        | 5    | NULL | null |
        | NULL | NULL | null |

    Scenario: Left join on a key of the filled input
      When query
        """
        SELECT a.ak, b.bv, c.cw
        FROM nk_a a
        LEFT JOIN nk_b b ON a.ak = b.bk
        LEFT JOIN nk_c c ON b.bv = c.ck
        """
      Then query result
        | ak   | bv   | cw   |
        | 1    | 0    | zero |
        | 1    | 100  | x    |
        | 2    | NULL | NULL |
        | 3    | NULL | NULL |
        | 4    | 400  | y    |
        | 5    | NULL | NULL |
        | NULL | NULL | NULL |
