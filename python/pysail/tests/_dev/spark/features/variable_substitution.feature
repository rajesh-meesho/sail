# SPDX-License-Identifier: Apache-2.0

Feature: Variable substitution in SQL text

  Rule: A ${...} reference is replaced by a configuration value before the text is parsed

    Scenario: References to set and unset keys and with prefixes
      Given config custom.substitution.n = 41
      Given config custom.substitution.ref = ${custom.substitution.n}
      When query
        """
        SELECT
          ${custom.substitution.n} + 1 AS a,
          '${hiveconf:custom.substitution.n}' AS b,
          '${hivevar:custom.substitution.ref}' AS c,
          '[${custom.substitution.unset}]' AS d,
          '${other:custom.substitution.n}' AS e
        """
      Then query result
        | a  | b  | c  | d  | e                               |
        | 42 | 41 | 41 | [] | ${other:custom.substitution.n} |

    Scenario: A reference that refers back to itself
      Given config custom.substitution.loop = ${custom.substitution.loop}
      When query
        """
        SELECT '${custom.substitution.loop}' AS a
        """
      Then query error Circular reference

    Scenario: SET with the hivevar prefix sets the name after it
      Given statement
        """
        SET hivevar:custom.substitution.hv = 7
        """
      When query
        """
        SELECT '${custom.substitution.hv}' AS a, '${hivevar:custom.substitution.hv}' AS b
        """
      Then query result
        | a | b |
        | 7 | 7 |

  Rule: Substitution can be turned off

    Scenario: spark.sql.variable.substitute is false
      Given config custom.substitution.n = 41
      Given config spark.sql.variable.substitute = false
      When query
        """
        SELECT '${custom.substitution.n}' AS a
        """
      Then query result
        | a                         |
        | ${custom.substitution.n} |
