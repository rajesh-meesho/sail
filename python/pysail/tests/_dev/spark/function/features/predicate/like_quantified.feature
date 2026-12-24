# SPDX-License-Identifier: Apache-2.0

Feature: LIKE and ILIKE with ANY, SOME and ALL

  Rule: Results

    Scenario: LIKE ANY, LIKE ALL and their NOT forms
      When query
        """
        SELECT s LIKE ANY ('a%', '%c') AS l_any, s LIKE ALL ('a%', '%c') AS l_all,
          s NOT LIKE ANY ('a%', '%c') AS n_any, s NOT LIKE ALL ('a%', '%c') AS n_all,
          s LIKE SOME ('%b%') AS l_some
        FROM VALUES (1, 'abc'), (2, 'axe'), (3, 'xyz'), (4, NULL) AS t(i, s)
        ORDER BY i
        """
      Then query result ordered
        | l_any | l_all | n_any | n_all | l_some |
        | true  | true  | false | false | true   |
        | true  | false | true  | false | false  |
        | false | false | true  | true  | false  |
        | NULL  | NULL  | NULL  | NULL  | NULL   |

    Scenario: a NULL pattern decides only when no other pattern does
      When query
        """
        SELECT s LIKE ANY ('a%', NULL) AS l_any, s LIKE ALL ('a%', NULL) AS l_all
        FROM VALUES (1, 'abc'), (2, 'xyz') AS t(i, s)
        ORDER BY i
        """
      Then query result ordered
        | l_any | l_all |
        | true  | NULL  |
        | NULL  | false |

    Scenario: ILIKE ANY and ILIKE ALL ignore case
      When query
        """
        SELECT s ILIKE ANY ('A%', '%Q') AS i_any, s ILIKE ALL ('A%', '%E') AS i_all
        FROM VALUES (1, 'abc'), (2, 'Axe'), (3, 'xyz') AS t(i, s)
        ORDER BY i
        """
      Then query result ordered
        | i_any | i_all |
        | true  | false |
        | true  | true  |
        | false | false |

    Scenario: a number is matched as its string
      When query
        """
        SELECT x LIKE ANY ('1%', '%E10') AS l_any, x LIKE ALL ('1%', '%E10') AS l_all
        FROM VALUES (1.0E10D) AS t(x)
        """
      Then query result
        | l_any | l_all |
        | true  | true  |

  Rule: Column names

    Scenario: a quantified LIKE is named after its value
      When query
        """
        SELECT s LIKE ANY ('a%'), s NOT LIKE ALL ('a%', 'b%'), s ILIKE ANY ('A%')
        FROM VALUES ('abc'), (CAST(NULL AS STRING)) AS t(s)
        """
      Then query schema
        """
        root
         |-- likeany(s): boolean (nullable = true)
         |-- notlikeall(s): boolean (nullable = true)
         |-- likeany(lower(s)): boolean (nullable = true)
        """

    Scenario: a quantified LIKE with a pattern that is not a string literal is named after its single matches
      When query
        """
        SELECT s LIKE ANY ('a%', NULL), s NOT LIKE ALL (p, 'x%'), s ILIKE ANY (p)
        FROM VALUES ('abc', 'a%'), ('xyz', CAST(NULL AS STRING)) AS t(s, p)
        """
      Then query schema
        """
        root
         |-- (s LIKE a% OR s LIKE NULL): boolean (nullable = true)
         |-- ((NOT s LIKE p) AND (NOT s LIKE x%)): boolean (nullable = true)
         |-- ilike(s, p): boolean (nullable = true)
        """
