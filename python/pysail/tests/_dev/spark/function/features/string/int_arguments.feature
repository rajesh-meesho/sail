# SPDX-License-Identifier: Apache-2.0

Feature: Position, length and count arguments of string functions and add_months

  # Spark takes the position, length and count arguments of string functions, and the month
  # count of add_months, as INT, and casts other numbers and strings to INT as CAST does. A
  # FLOAT, DOUBLE or DECIMAL value is rounded toward zero. With ANSI mode off, NaN is 0 and a
  # value out of the range of INT saturates.

  Rule: ANSI mode off

    Background:
      Given config spark.sql.ansi.enabled = false

    Scenario: substr with DOUBLE and DECIMAL positions and lengths
      When query
        """
        SELECT
          substr(s, 1, length(s) / 2) AS a,
          substr(s, -length(s) / 2, length(s) / 2 - 1) AS b,
          substr(s, 2.7D) AS c,
          substr(s, 1, 1.5) AS d,
          substring(s FROM 7 / 2) AS e,
          substr(s, '2', '3') AS f
        FROM VALUES ('abcdefg') AS t(s)
        """
      Then query result
        | a   | b  | c      | d | e     | f   |
        | abc | ef | bcdefg | a | cdefg | bcd |

    Scenario: string functions with DOUBLE counts and lengths
      When query
        """
        SELECT
          left(s, 2.9D) AS a,
          right(s, 2.9D) AS b,
          lpad(s, 9.5D, '*') AS c,
          rpad(s, 9.5D, '*') AS d,
          repeat('ab', 2.5D) AS e,
          concat('[', space(2.5D), ']') AS f,
          substring_index('a.b.c', '.', 2.5D) AS g,
          split_part('a,b,c', ',', 2.5D) AS h,
          repeat('a', '2') AS i
        FROM VALUES ('abcdefg') AS t(s)
        """
      Then query result
        | a  | b  | c         | d         | e    | f    | g   | h | i  |
        | ab | fg | **abcdefg | abcdefg** | abab | [  ] | a.b | b | aa |

    Scenario: negative, NULL, NaN and out of range DOUBLE arguments
      When query
        """
        SELECT
          concat('[', substr('abcdefg', 1, -1.5D), ']') AS a,
          substr('abcdefg', -2.5D) AS b,
          left('abc', CAST(NULL AS DOUBLE)) AS c,
          concat('[', substr('abc', 1, CAST('NaN' AS DOUBLE)), ']') AS d,
          substr('abcdefg', 1, 3.0E10D) AS e,
          substr('abcdefg', 'x') AS f,
          substr('abcdefg', '1.5') AS g
        """
      Then query result
        | a  | b  | c    | d  | e       | f    | g       |
        | [] | fg | NULL | [] | abcdefg | NULL | abcdefg |

    Scenario: add_months with DOUBLE, DECIMAL and string month counts
      When query
        """
        SELECT
          add_months(DATE '2024-01-31', 5 / 2) AS a,
          add_months(DATE '2024-01-31', 1.9) AS b,
          add_months(DATE '2024-01-31', '1.5') AS c
        """
      Then query result
        | a          | b          | c          |
        | 2024-03-31 | 2024-02-29 | 2024-02-29 |

  Rule: ANSI mode on

    Background:
      Given config spark.sql.ansi.enabled = true

    Scenario: substr with DOUBLE and DECIMAL positions and lengths with ANSI mode on
      When query
        """
        SELECT
          substr(s, 1, length(s) / 2) AS a,
          substr(s, -length(s) / 2, length(s) / 2 - 1) AS b,
          substr(s, 1, 1.5) AS d,
          substr(s, '2', '3') AS f,
          left(s, 2.9D) AS g
        FROM VALUES ('abcdefg') AS t(s)
        """
      Then query result
        | a   | b  | d | f   | g  |
        | abc | ef | a | bcd | ab |

    Scenario: a DOUBLE length out of the range of INT raises an error with ANSI mode on
      When query
        """
        SELECT substr('abcdefg', 1, 3.0E10D) AS a
        """
      Then query error .*

    Scenario: a string length that is not an integer raises an error with ANSI mode on
      When query
        """
        SELECT substr('abcdefg', 'x') AS a
        """
      Then query error .*
