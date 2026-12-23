# SPDX-License-Identifier: Apache-2.0

Feature: Semi join support

  Rule: LEFT SEMI JOIN with ON condition

    Scenario: basic left semi join filters matching rows
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW orders AS
        SELECT * FROM VALUES ('Alice', 100), ('Bob', 200), ('Alice', 150), ('Carol', 300) AS t(name, amount)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW vip AS
        SELECT * FROM VALUES ('Alice'), ('Carol') AS t(name)
        """
      When query
        """
        SELECT name, amount FROM orders
        LEFT SEMI JOIN vip ON orders.name = vip.name
        ORDER BY name, amount
        """
      Then query result ordered
        | name  | amount |
        | Alice | 100    |
        | Alice | 150    |
        | Carol | 300    |

    Scenario: left semi join with subquery and aggregation
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW sales AS
        SELECT * FROM VALUES ('A', 10), ('B', 20), ('A', 30), ('C', 5), ('B', 15), ('C', 25) AS t(product, qty)
        """
      When query
        """
        SELECT s.product, s.qty FROM sales s
        LEFT SEMI JOIN (
          SELECT product, SUM(qty) AS total
          FROM sales GROUP BY product
          ORDER BY total DESC LIMIT 2
        ) AS topk ON s.product = topk.product
        ORDER BY s.product, s.qty
        """
      Then query result ordered
        | product | qty |
        | A       | 10  |
        | A       | 30  |
        | B       | 15  |
        | B       | 20  |

  Rule: LEFT ANTI JOIN with ON condition

    Scenario: left anti join excludes matching rows
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW orders AS
        SELECT * FROM VALUES ('Alice', 100), ('Bob', 200), ('Carol', 300) AS t(name, amount)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW vip AS
        SELECT * FROM VALUES ('Alice'), ('Carol') AS t(name)
        """
      When query
        """
        SELECT name, amount FROM orders
        LEFT ANTI JOIN vip ON orders.name = vip.name
        ORDER BY name
        """
      Then query result ordered
        | name | amount |
        | Bob  | 200    |

    Scenario: correlated NOT IN subquery over a sorted input keeps the order of the input
      When query
        """
        SELECT collect_list(k) AS ks FROM (
          SELECT * FROM (
            SELECT * FROM VALUES (1, 10), (2, 20), (3, NULL), (4, 30) AS t(k, d) ORDER BY k DESC
          ) o
          WHERE o.d NOT IN (
            SELECT s.d FROM VALUES (1, 10), (2, CAST(NULL AS INT)) AS s(k, d) WHERE s.k = o.k
          )
        )
        """
      Then query result ordered
        | ks     |
        | [4, 3] |

  Rule: Semi and anti joins over joins

    Background:
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW f AS
        SELECT * FROM VALUES (1, 10, 'a'), (2, 20, 'b'), (3, NULL, 'c'), (4, 30, 'd') AS t(k, d, v)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW g AS
        SELECT * FROM VALUES (1, 'x'), (2, 'y'), (2, 'z'), (3, 'r'), (5, 'q') AS t(k, w)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW dates AS
        SELECT * FROM VALUES (10), (30), (CAST(NULL AS INT)) AS t(d)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW h AS
        SELECT * FROM VALUES ('x') AS t(w)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW scoped AS
        SELECT * FROM VALUES (1, 10), (2, CAST(NULL AS INT)) AS t(k, d)
        """

    Scenario: IN subquery on a column of the left input of an inner join
      When query
        """
        SELECT f.k, g.w FROM f JOIN g ON f.k = g.k
        WHERE f.d IN (SELECT d FROM dates)
        ORDER BY f.k, g.w
        """
      Then query result ordered
        | k | w |
        | 1 | x |

    Scenario: NOT IN subquery on the preserved input of a left join
      When query
        """
        SELECT f.k, g.w FROM f LEFT JOIN g ON f.k = g.k
        WHERE f.d NOT IN (SELECT d FROM dates WHERE d IS NOT NULL)
        ORDER BY f.k, g.w
        """
      Then query result ordered
        | k | w |
        | 2 | y |
        | 2 | z |

    Scenario: NOT IN subquery with a null value over an inner join returns no rows
      When query
        """
        SELECT COUNT(*) AS n FROM f JOIN g ON f.k = g.k
        WHERE f.d NOT IN (SELECT d FROM dates)
        """
      Then query result ordered
        | n |
        | 0 |

    Scenario: EXISTS subquery on the null-supplying input of a left join
      When query
        """
        SELECT f.k, g.w FROM f LEFT JOIN g ON f.k = g.k
        WHERE EXISTS (SELECT 1 FROM h WHERE h.w = g.w)
        ORDER BY f.k, g.w
        """
      Then query result ordered
        | k | w |
        | 1 | x |

    Scenario: NOT EXISTS subquery on the null-supplying input of a left join
      When query
        """
        SELECT f.k, g.w FROM f LEFT JOIN g ON f.k = g.k
        WHERE NOT EXISTS (SELECT 1 FROM h WHERE h.w = g.w)
        ORDER BY f.k, g.w
        """
      Then query result ordered
        | k | w |
        | 2 | y |
        | 2 | z |
        | 3 | r |
        | 4 | NULL |

    Scenario: IN subquery on the null-supplying input of a right join
      When query
        """
        SELECT g.k, g.w, f.v FROM f RIGHT JOIN g ON f.k = g.k
        WHERE f.v IN (SELECT v FROM VALUES ('a') AS t(v))
        ORDER BY g.k, g.w
        """
      Then query result ordered
        | k | w | v |
        | 1 | x | a |

    Scenario: correlated NOT IN subquery on a column of an inner join input
      When query
        """
        SELECT f.k, g.w FROM f JOIN g ON f.k = g.k
        WHERE f.d NOT IN (SELECT s.d FROM scoped s WHERE s.k = f.k)
        ORDER BY f.k, g.w
        """
      Then query result ordered
        | k | w |
        | 3 | r |

    Scenario: IN and NOT IN subqueries on both inputs of an inner join
      When query
        """
        SELECT f.k, g.w FROM f JOIN g ON f.k = g.k
        WHERE f.k IN (SELECT k FROM scoped) AND g.w NOT IN (SELECT w FROM h)
        ORDER BY f.k, g.w
        """
      Then query result ordered
        | k | w |
        | 2 | y |
        | 2 | z |

  # RIGHT SEMI/ANTI JOIN is not valid Spark SQL syntax; only available via the DataFrame API.
  # See https://spark.apache.org/docs/latest/sql-ref-syntax-qry-select-join.html
  Rule: RIGHT SEMI JOIN with ON condition

    @sail-only
    Scenario: right semi join keeps matching rows from the right side
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW products AS
        SELECT * FROM VALUES ('Widget', 10.0), ('Gadget', 25.0), ('Doohickey', 5.0) AS t(name, price)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW sold AS
        SELECT * FROM VALUES ('Widget', 3), ('Gadget', 7) AS t(product, qty)
        """
      When query
        """
        SELECT name, price FROM sold
        RIGHT SEMI JOIN products ON sold.product = products.name
        ORDER BY name
        """
      Then query result ordered
        | name   | price |
        | Gadget | 25.0  |
        | Widget | 10.0  |

  Rule: RIGHT ANTI JOIN with ON condition

    @sail-only
    Scenario: right anti join keeps non-matching rows from the right side
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW products AS
        SELECT * FROM VALUES ('Widget', 10.0), ('Gadget', 25.0), ('Doohickey', 5.0) AS t(name, price)
        """
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW sold AS
        SELECT * FROM VALUES ('Widget', 3), ('Gadget', 7) AS t(product, qty)
        """
      When query
        """
        SELECT name, price FROM sold
        RIGHT ANTI JOIN products ON sold.product = products.name
        ORDER BY name
        """
      Then query result ordered
        | name      | price |
        | Doohickey | 5.0   |
