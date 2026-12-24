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

  Rule: Scientific and general conversions

    Scenario: a DOUBLE is written with Java's digits, rounding and exponent
      When query
        """
        SELECT format_string('%e', x) AS e, format_string('%.2E', x) AS e2, format_string('%g', x) AS g,
          format_string('%.3g', x) AS g3, format_string('[%12.4g]', x) AS w
        FROM VALUES (1, 0.0D), (2, -0.0D), (3, 1.0D), (4, 0.125D), (5, 9.995D), (6, 0.0001D), (7, 0.00001D),
          (8, 123456789.0D), (9, double('NaN')), (10, double('-Infinity')) AS t(i, x)
        ORDER BY i
        """
      Then query result ordered
        | e             | e2        | g           | g3        | w              |
        | 0.000000e+00  | 0.00E+00  | 0.00000     | 0.00      | [       0.000] |
        | -0.000000e+00 | -0.00E+00 | -0.00000    | -0.00     | [      -0.000] |
        | 1.000000e+00  | 1.00E+00  | 1.00000     | 1.00      | [       1.000] |
        | 1.250000e-01  | 1.25E-01  | 0.125000    | 0.125     | [      0.1250] |
        | 9.995000e+00  | 1.00E+01  | 9.99500     | 10.0      | [       9.995] |
        | 1.000000e-04  | 1.00E-04  | 0.000100000 | 0.000100  | [   0.0001000] |
        | 1.000000e-05  | 1.00E-05  | 1.00000e-05 | 1.00e-05  | [   1.000e-05] |
        | 1.234568e+08  | 1.23E+08  | 1.23457e+08 | 1.23e+08  | [   1.235e+08] |
        | NaN           | NAN       | NaN         | NaN       | [         NaN] |
        | -Infinity     | -INFINITY | -Infinity   | -Infinity | [   -Infinity] |

    Scenario: flags apply to the digits as in Java's formatter
      When query
        """
        SELECT format_string('%,.2f', x) AS a, format_string('%(e', x) AS b, format_string('%+08.2f', x) AS c,
          format_string('%e', CAST(x AS FLOAT)) AS d
        FROM VALUES (1, 1234567.891D), (2, -0.1D) AS t(i, x)
        ORDER BY i
        """
      Then query result ordered
        | a            | b              | c           | d             |
        | 1,234,567.89 | 1.234568e+06   | +1234567.89 | 1.234568e+06  |
        | -0.10        | (1.000000e-01) | -0000.10    | -1.000000e-01 |

  Rule: Arguments used by several conversions

    Scenario: each conversion writes the argument its own way, and NULL is cut to the precision
      When query
        """
        SELECT format_string('%1$s %1$.1f', x) AS a, format_string('%.3e#%<s', x) AS b,
          format_string('[%.2e][%-6G][%8.1f]', x, x, x) AS c
        FROM VALUES (1, 1.25D), (2, CAST(NULL AS DOUBLE)), (3, 1e10D) AS t(i, x)
        ORDER BY i
        """
      Then query result ordered
        | a                     | b                | c                                    |
        | 1.25 1.3              | 1.250e+00#1.25   | [1.25e+00][1.25000][     1.3]        |
        | null n                | nul#null         | [nu][NULL  ][       n]               |
        | 1.0E10 10000000000.0  | 1.000e+10#1.0E10 | [1.00e+10][1.00000E+10][10000000000.0] |

    Scenario Outline: a conversion without an argument raises
      When query
        """
        SELECT format_string('<format>', x) FROM VALUES (1.5D) AS t(x)
        """
      Then query error (?i)format specifier|out of bounds

      Examples:
        | format       |
        | %s %s        |
        | %.1f %s      |
        | %1$s %2$s    |
