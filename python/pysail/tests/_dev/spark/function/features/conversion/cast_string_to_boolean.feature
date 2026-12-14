# SPDX-License-Identifier: Apache-2.0

Feature: Strings cast to BOOLEAN and compared with BOOLEAN as in Spark

  # Spark trims the string and compares it without case: t, true, y, yes and 1 are true, and
  # f, false, n, no and 0 are false. Any other string is NULL with ANSI mode off, or an error.
  Rule: CAST of a string to BOOLEAN

    Scenario Outline: CAST(<value> AS BOOLEAN) with ANSI mode <ansi>
      Given config spark.sql.ansi.enabled = <ansi>
      When query
        """
        SELECT CAST(<value> AS BOOLEAN) AS result
        """
      Then query result
        | result   |
        | <result> |

      Examples:
        | value      | ansi  | result |
        | 'true'     | false | true   |
        | ' TRUE '   | true  | true   |
        | 't'        | false | true   |
        | 'Yes'      | true  | true   |
        | 'y'        | false | true   |
        | '1'        | true  | true   |
        | 'false'    | false | false  |
        | 'F'        | true  | false  |
        | 'no'       | false | false  |
        | 'n'        | true  | false  |
        | '0'        | false | false  |
        | 'on'       | false | NULL   |
        | 'off'      | false | NULL   |
        | 'x'        | false | NULL   |
        | ''         | false | NULL   |

    Scenario Outline: CAST(<value> AS BOOLEAN) fails with ANSI mode on
      Given config spark.sql.ansi.enabled = true
      When query
        """
        SELECT CAST(<value> AS BOOLEAN) AS result
        """
      Then query error CAST_INVALID_INPUT

      Examples:
        | value |
        | 'on'  |
        | 'off' |
        | 'x'   |

    Scenario: TRY_CAST of an invalid string to BOOLEAN is NULL with ANSI mode on
      Given config spark.sql.ansi.enabled = true
      When query
        """
        SELECT TRY_CAST('on' AS BOOLEAN) AS on_value, TRY_CAST('yes' AS BOOLEAN) AS yes_value
        """
      Then query result
        | on_value | yes_value |
        | NULL     | true      |

  Rule: Comparison of a BOOLEAN with a string

    Scenario Outline: Comparisons of a BOOLEAN with <value> with ANSI mode <ansi>
      Given config spark.sql.ansi.enabled = <ansi>
      When query
        """
        SELECT true = <value> AS eq, <value> = false AS reversed, true <=> <value> AS null_safe, <value> > false AS gt
        """
      Then query result
        | eq   | reversed   | null_safe   | gt   |
        | <eq> | <reversed> | <null_safe> | <gt> |

      Examples:
        | value  | ansi  | eq    | reversed | null_safe | gt    |
        | 'true' | true  | true  | false    | true      | true  |
        | 'yes'  | false | true  | false    | true      | true  |
        | 'f'    | true  | false | true     | false     | false |
        | 'on'   | false | NULL  | NULL     | false     | NULL  |
        | 'x'    | false | NULL  | NULL     | false     | NULL  |

    Scenario: Comparing a BOOLEAN with an invalid string fails with ANSI mode on
      Given config spark.sql.ansi.enabled = true
      When query
        """
        SELECT true = 'x' AS result
        """
      Then query error CAST_INVALID_INPUT

    Scenario: Comparisons of BOOLEAN and string columns with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT id, b = s AS eq, s = b AS reversed, b <=> s AS null_safe
        FROM VALUES (1, true, 'yes'), (2, false, ' 0 '), (3, true, 'on'), (4, NULL, 'true'), (5, true, NULL)
          AS t(id, b, s)
        ORDER BY id
        """
      Then query result ordered
        | id | eq    | reversed | null_safe |
        | 1  | true  | true     | true      |
        | 2  | true  | true     | true      |
        | 3  | NULL  | NULL     | false     |
        | 4  | NULL  | NULL     | false     |
        | 5  | NULL  | NULL     | false     |

    Scenario: BETWEEN with a BOOLEAN and string bounds
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT true BETWEEN 'false' AND 'yes' AS inside, true BETWEEN 'n' AND 'no' AS outside
        """
      Then query result
        | inside | outside |
        | true   | false   |

  Rule: The boolean function

    Scenario: boolean() of strings follows the CAST rule with ANSI mode off
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT boolean(' true ') AS padded, boolean('on') AS on_value, boolean('N') AS n_value
        """
      Then query result
        | padded | on_value | n_value |
        | true   | NULL     | false   |

    Scenario: boolean() of an invalid string fails with ANSI mode on
      Given config spark.sql.ansi.enabled = true
      When query
        """
        SELECT boolean('on') AS result
        """
      Then query error CAST_INVALID_INPUT
