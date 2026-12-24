# SPDX-License-Identifier: Apache-2.0

Feature: format_string and printf

  Rule: Fixed-point conversions

    Scenario: a negative value that rounds to zero keeps its sign, as in Java's formatter
      When query
        """
        SELECT format_string('%.1f', x) AS a, format_string('%.0f', x) AS b, format_string('%.2f', x) AS c,
          printf('[%5.1f]', x) AS d
        FROM VALUES (1, -0.0D), (2, -0.04D), (3, -0.4D), (4, 0.04D), (5, -0.05D), (6, -1.25D),
          (7, CAST(-0.004 AS FLOAT)) AS t(i, x)
        ORDER BY i
        """
      Then query result ordered
        | a    | b  | c     | d       |
        | -0.0 | -0 | -0.00 | [ -0.0] |
        | -0.0 | -0 | -0.04 | [ -0.0] |
        | -0.4 | -0 | -0.40 | [ -0.4] |
        | 0.0  | 0  | 0.04  | [  0.0] |
        | -0.1 | -0 | -0.05 | [ -0.1] |
        | -1.3 | -1 | -1.25 | [ -1.3] |
        | -0.0 | -0 | -0.00 | [ -0.0] |
