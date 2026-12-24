# SPDX-License-Identifier: Apache-2.0

Feature: Strings compared with DECIMAL values

  # With ANSI mode on, Spark compares a string with a DECIMAL as DOUBLE, and a string that is
  # not a number raises an error.

  Rule: ANSI mode on

    Background:
      Given config spark.sql.ansi.enabled = true

    Scenario: a string with more scale than a DECIMAL is compared as DOUBLE with ANSI mode on
      When query
        """
        SELECT d = '2.4' AS eq, d < '2.4' AS lt, d IN ('2.4', '3') AS in_list, d = s AS col,
          d BETWEEN '1.5' AND '2.4' AS btw
        FROM VALUES (CAST(2 AS DECIMAL(18,0)), '2.4') AS t(d, s)
        """
      Then query result
        | eq    | lt   | in_list | col   | btw  |
        | false | true | false   | false | true |

    Scenario: digits beyond DOUBLE precision compare equal with ANSI mode on
      When query
        """
        SELECT CAST(2.5 AS DECIMAL(10,2)) = '2.50000000000000000001' AS r
        """
      Then query result
        | r    |
        | true |

    Scenario: a string that is not a number raises an error in a comparison with a DECIMAL
      When query
        """
        SELECT d = s AS r FROM VALUES (CAST(2 AS DECIMAL(18,0)), 'x') AS t(d, s)
        """
      Then query error CAST_INVALID_INPUT

  Rule: ANSI mode off

    # Spark 3.5 compares a string with a DECIMAL as DOUBLE with ANSI mode off, and Spark 4 as
    # DECIMAL. The results below are the same in both.

    Background:
      Given config spark.sql.ansi.enabled = false

    Scenario: a string compared with a DECIMAL with ANSI mode off
      When query
        """
        SELECT d IN ('2.4', '3') AS in_list, d BETWEEN '1.5' AND '2.4' AS btw, d = 'x' AS bad
        FROM VALUES (CAST(2 AS DECIMAL(18,0))) AS t(d)
        """
      Then query result
        | in_list | btw  | bad  |
        | false   | true | NULL |
