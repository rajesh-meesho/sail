# SPDX-License-Identifier: Apache-2.0

Feature: String functions over decimals

  Rule: With ANSI mode off, a decimal is written as Java's BigDecimal.toString, as CAST writes it

    Background:
      Given config spark.sql.ansi.enabled = false

    Scenario Outline: a decimal argument of <function>
      When query
        """
        SELECT <expr> AS s
        """
      Then query result
        | s   |
        | <s> |

      Examples:
        | function        | expr                                                        | s       |
        | upper           | upper(CAST(0.00000001 AS DECIMAL(20, 10)))                  | 1.00E-8 |
        | trim            | trim(CAST(0.000000123 AS DECIMAL(12, 9)))                   | 1.23E-7 |
        | replace         | replace(CAST(0.0000001 AS DECIMAL(10, 8)), 'E', 'e')        | 1.0e-7  |
        | a larger number | upper(CAST(123.45 AS DECIMAL(10, 2)))                       | 123.45  |
        | length          | CAST(length(CAST(0.00000001 AS DECIMAL(20, 10))) AS STRING) | 7       |

  Rule: With ANSI mode on, a decimal is written without an exponent

    Background:
      Given config spark.sql.ansi.enabled = true

    Scenario Outline: a decimal argument of <function>
      When query
        """
        SELECT <expr> AS s
        """
      Then query result
        | s   |
        | <s> |

      Examples:
        | function | expr                                                        | s            |
        | upper    | upper(CAST(0.00000001 AS DECIMAL(20, 10)))                  | 0.0000000100 |
        | trim     | trim(CAST(0.000000123 AS DECIMAL(12, 9)))                   | 0.000000123  |
        | replace  | replace(CAST(0.0000001 AS DECIMAL(10, 8)), 'E', 'e')        | 0.00000010   |
        | length   | CAST(length(CAST(0.00000001 AS DECIMAL(20, 10))) AS STRING) | 12           |
