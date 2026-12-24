# SPDX-License-Identifier: Apache-2.0

Feature: Casting intervals to numeric types

  Rule: Numeric casts discard interval type metadata

    Scenario Outline: <cast> converts month interval literals and columns to BIGINT
      When query
        """
        SELECT <cast>(INTERVAL '13' MONTH AS BIGINT) AS months
        """
      Then query result
        | months |
        | 13     |
      When query
        """
        SELECT <cast>(m AS BIGINT) AS months,
               CAST(<cast>(m AS BIGINT) AS STRING) AS month_text
        FROM VALUES (INTERVAL '13' MONTH), (INTERVAL '-1' MONTH), (NULL) AS t(m)
        """
      Then query result
        | months | month_text |
        | 13     | 13         |
        | -1     | -1         |
        | NULL   | NULL       |
      And query schema
        """
        root
         |-- months: long (nullable = true)
         |-- month_text: string (nullable = true)
        """

      Examples:
        | cast     |
        | CAST     |
        | TRY_CAST |

    Scenario Outline: <cast> preserves parsed years inside an integer cast
      When query
        """
        SELECT CAST(<cast>(CONCAT('INTERVAL ', CHR(39), id, CHR(39), ' YEAR')
                          AS INTERVAL YEAR) AS BIGINT) AS years
        FROM range(1, 3)
        """
      Then query result
        | years |
        | 1     |
        | 2     |

      Examples:
        | cast     |
        | CAST     |
        | TRY_CAST |

    Scenario: Integer casts use the trailing interval field
      When query
        """
        SELECT CAST(INTERVAL '2' YEAR AS BIGINT) AS years,
               CAST(INTERVAL '-1-1' YEAR TO MONTH AS BIGINT) AS months,
               CAST(INTERVAL '2147483647' MONTH AS INT) AS max_months,
               CAST(INTERVAL '-2147483647' MONTH - INTERVAL '1' MONTH AS INT) AS min_months,
               TRY_CAST(INTERVAL '128' MONTH AS TINYINT) AS overflow
        """
      Then query result
        | years | months | max_months | min_months  | overflow |
        | 2     | -13    | 2147483647 | -2147483648 | NULL     |

  Rule: Day-time intervals count their trailing field

    Scenario: the difference of two dates is cast to a number of days
      When query
        """
        SELECT CAST(d1 - d2 AS INT) AS a, CAST(d2 - d1 AS BIGINT) AS b, TRY_CAST(d1 - d2 AS TINYINT) AS c
        FROM VALUES (DATE'2024-03-10', DATE'2023-01-01') AS t(d1, d2)
        """
      Then query result
        | a   | b    | c    |
        | 434 | -434 | NULL |

    Scenario: interval literals are cast to a count of their trailing field
      When query
        """
        SELECT CAST(INTERVAL '90' MINUTE AS INT) AS a, CAST(INTERVAL '3' HOUR AS BIGINT) AS b,
          CAST(INTERVAL '1 2' DAY TO HOUR AS INT) AS c, CAST(INTERVAL '-1 02:03:04.5' DAY TO SECOND AS BIGINT) AS d,
          CAST(INTERVAL '59.999' SECOND AS INT) AS e
        """
      Then query result
        | a  | b | c  | d      | e  |
        | 90 | 3 | 26 | -93784 | 59 |
