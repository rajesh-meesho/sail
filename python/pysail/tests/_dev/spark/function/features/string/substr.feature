# SPDX-License-Identifier: Apache-2.0

Feature: substr output schema

  @function(nullability)
  Rule: Output schema

    @sail-bug
    Scenario: a non-null literal input to substr yields the schema Spark declares
      When query
        """
        SELECT substr('Spark SQL', 5) AS result
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    @sail-bug
    Scenario: a non-null column input to substr yields the schema Spark declares
      When query
        """
        SELECT substr(CAST(id AS STRING), 5) AS result FROM range(3)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    Scenario: a nullable column input to substr stays nullable
      When query
        """
        SELECT substr(c, 5) AS result FROM VALUES ('Spark SQL'), (CAST(NULL AS STRING)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = true)
        """

  Rule: Positions and lengths

    Scenario: substr clamps a range that starts before the string or has a negative length
      When query
        """
        SELECT
          concat('[', substr('abc', -5, 3), ']') AS a,
          concat('[', substr('abc', -5, 2), ']') AS b,
          substr('abc', -5) AS c,
          substr('abcdefg', -3, 2) AS d,
          substr('abc', 0, 2) AS e,
          concat('[', substr('abc', 5, 2), ']') AS f,
          concat('[', substr('abc', 2, -1), ']') AS g,
          concat('[', substr('abc', -1, -1), ']') AS h
        """
      Then query result
        | a   | b  | c   | d  | e  | f  | g  | h  |
        | [a] | [] | abc | ef | ab | [] | [] | [] |

    Scenario: substr with a negative length from a column
      When query
        """
        SELECT length(s) AS n, concat('[', substr(s, -length(s) / 2, length(s) / 2 - 1), ']') AS r
        FROM VALUES (''), ('a'), ('ab'), ('abcd') AS t(s)
        ORDER BY s
        """
      Then query result ordered
        | n | r   |
        | 0 | []  |
        | 1 | []  |
        | 2 | []  |
        | 4 | [c] |

    Scenario: substr with a NULL position or length is NULL
      When query
        """
        SELECT substr('abc', NULL) AS a, substr('abc', 1, NULL) AS b, substr('abc', NULL, 2) AS c
        """
      Then query result
        | a    | b    | c    |
        | NULL | NULL | NULL |

    Scenario: left and right with a negative, zero or NULL length
      When query
        """
        SELECT
          concat('[', left('abc', -1), ']') AS a,
          concat('[', right('abc', -1), ']') AS b,
          concat('[', left('abc', 0), ']') AS c,
          concat('[', right('abc', 0), ']') AS d,
          right('abc', 5) AS e,
          left(CAST(NULL AS STRING), -1) AS f,
          right(CAST(NULL AS STRING), -1) AS g,
          right('abc', NULL) AS h
        """
      Then query result
        | a  | b  | c  | d  | e   | f    | g    | h    |
        | [] | [] | [] | [] | abc | NULL | NULL | NULL |
