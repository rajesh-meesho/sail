# SPDX-License-Identifier: Apache-2.0

Feature: Strings cast to FLOAT and DOUBLE as in Spark

  # Spark parses the trimmed string as Java does, which accepts a d, D, f or F suffix, in every
  # mode. A string that does not parse is NULL with ANSI mode off and with TRY_CAST, or an error.

  Rule: Strings with a Java suffix

    Scenario Outline: <cast> with ANSI mode <ansi>
      Given config spark.sql.ansi.enabled = <ansi>
      When query
        """
        SELECT <cast>(' 1d ' AS DOUBLE) AS d, <cast>('2F' AS FLOAT) AS f, <cast>('-3.5e1D' AS DOUBLE) AS e
        """
      Then query result
        | d   | f   | e     |
        | 1.0 | 2.0 | -35.0 |

      Examples:
        | cast     | ansi  |
        | CAST     | false |
        | CAST     | true  |
        | TRY_CAST | false |
        | TRY_CAST | true  |

  Rule: Strings that are not numbers

    Scenario Outline: <cast> gives NULL with ANSI mode <ansi>
      Given config spark.sql.ansi.enabled = <ansi>
      When query
        """
        SELECT <cast>('1x' AS DOUBLE) AS d, <cast>('0x1A' AS FLOAT) AS f
        """
      Then query result
        | d    | f    |
        | NULL | NULL |

      Examples:
        | cast     | ansi  |
        | CAST     | false |
        | TRY_CAST | false |
        | TRY_CAST | true  |

    Scenario Outline: CAST to <type> raises with ANSI mode on
      Given config spark.sql.ansi.enabled = true
      When query
        """
        SELECT CAST(s AS <type>) AS v FROM VALUES ('1.5'), ('1x') AS t(s)
        """
      Then query error CAST_INVALID_INPUT

      Examples:
        | type   |
        | DOUBLE |
        | FLOAT  |
