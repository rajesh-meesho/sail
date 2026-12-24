# SPDX-License-Identifier: Apache-2.0

Feature: String functions with arguments that are not strings

  # Spark casts a number, BOOLEAN, date or timestamp argument of a string function to a string
  # as CAST does, so the DOUBLE 1.0E10 is the string 1.0E10.

  Rule: DOUBLE, FLOAT and other values as string arguments

    Scenario: case, substring and padding functions with DOUBLE arguments
      When query
        """
        SELECT upper(d) AS up, lower(d) AS lo, substr(d, 1, 4) AS sb, left(d, 3) AS le,
          right(d, 3) AS ri, lpad(d, 12, '*') AS lp, rpad(d, 12, '*') AS rp
        FROM VALUES (1, 1.0E10D), (2, -0.0D), (3, 1.0E-5D), (4, CAST('-Infinity' AS DOUBLE)), (5, NULL)
          AS t(i, d)
        ORDER BY i
        """
      Then query result ordered
        | up        | lo        | sb   | le   | ri   | lp           | rp           |
        | 1.0E10    | 1.0e10    | 1.0E | 1.0  | E10  | ******1.0E10 | 1.0E10****** |
        | -0.0      | -0.0      | -0.0 | -0.  | 0.0  | ********-0.0 | -0.0******** |
        | 1.0E-5    | 1.0e-5    | 1.0E | 1.0  | E-5  | ******1.0E-5 | 1.0E-5****** |
        | -INFINITY | -infinity | -Inf | -In  | ity  | ***-Infinity | -Infinity*** |
        | NULL      | NULL      | NULL | NULL | NULL | NULL         | NULL         |

    Scenario: replacing and searching functions with DOUBLE arguments
      When query
        """
        SELECT regexp_replace(d, 'E', 'e') AS rr, translate(d, 'E', 'e') AS tr,
          overlay(d PLACING 'x' FROM 1 FOR 1) AS ov, elt(1, d) AS el, substring_index(d, '.', 1) AS si,
          locate('E', d) AS lc, contains(d, 'E') AS ct, startswith(d, '1') AS sw, endswith(d, '0') AS ew
        FROM VALUES (1, 1.0E10D), (2, -0.0D), (3, 1.0E-5D), (4, NULL) AS t(i, d)
        ORDER BY i
        """
      Then query result ordered
        | rr     | tr     | ov     | el     | si   | lc   | ct    | sw    | ew    |
        | 1.0e10 | 1.0e10 | x.0E10 | 1.0E10 | 1    | 4    | true  | true  | true  |
        | -0.0   | -0.0   | x0.0   | -0.0   | -0   | 0    | false | false | true  |
        | 1.0e-5 | 1.0e-5 | x.0E-5 | 1.0E-5 | 1    | 4    | true  | true  | false |
        | NULL   | NULL   | NULL   | NULL   | NULL | NULL | NULL  | NULL  | NULL  |

    Scenario: regular expression, split and other functions with DOUBLE arguments
      When query
        """
        SELECT ascii(d) AS a, regexp_extract(d, '([0-9]+)E', 1) AS rx, CAST(split(d, 'E') AS STRING) AS sp,
          split_part(d, 'E', 1) AS spp, instr(d, 'E') AS ins, repeat(d, 2) AS rep, initcap(d) AS ic,
          CAST(regexp_extract_all(d, '[0-9]+', 0) AS STRING) AS rxa
        FROM VALUES (1, 1.0E10D), (2, 1.0E-5D), (3, NULL) AS t(i, d)
        ORDER BY i
        """
      Then query result ordered
        | a    | rx   | sp        | spp  | ins  | rep          | ic     | rxa        |
        | 49   | 0    | [1.0, 10] | 1.0  | 4    | 1.0E101.0E10 | 1.0e10 | [1, 0, 10] |
        | 49   | 0    | [1.0, -5] | 1.0  | 4    | 1.0E-51.0E-5 | 1.0e-5 | [1, 0, 5]  |
        | NULL | NULL | NULL      | NULL | NULL | NULL         | NULL   | NULL       |

    Scenario: string functions with FLOAT, TIMESTAMP, INT, BOOLEAN, DATE and DECIMAL arguments
      When query
        """
        SELECT upper(CAST(1.5 AS FLOAT)) AS f, upper(TIMESTAMP '2024-01-05 10:20:30') AS ts,
          CAST(split(123, '2') AS STRING) AS sp, upper(true) AS b, initcap(DATE '2024-01-05') AS dt,
          lpad(12, 5, 0) AS lpi, substr(CAST(12.5 AS DECIMAL(5,2)), 1, 4) AS dec, instr(12345, 34) AS ii
        """
      Then query result
        | f   | ts                  | sp     | b    | dt         | lpi   | dec  | ii |
        | 1.5 | 2024-01-05 10:20:30 | [1, 3] | TRUE | 2024-01-05 | 00012 | 12.5 | 3  |

  Rule: format_string

    Scenario: format_string writes a DOUBLE or FLOAT for %s as CAST does
      When query
        """
        SELECT format_string('%s', d) AS a, format_string('%s|%S', d, d) AS b,
          format_string('%2$s-%1$s', d, CAST(1.5 AS FLOAT)) AS e
        FROM VALUES (1, 1.0E10D), (2, 100.0D), (3, 1.0E-5D), (4, NULL) AS t(i, d)
        ORDER BY i
        """
      Then query result ordered
        | a      | b             | e          |
        | 1.0E10 | 1.0E10\|1.0E10 | 1.5-1.0E10 |
        | 100.0  | 100.0\|100.0   | 1.5-100.0  |
        | 1.0E-5 | 1.0E-5\|1.0E-5 | 1.5-1.0E-5 |
        | null   | null\|NULL     | 1.5-null   |

    Scenario: a DOUBLE used by both %s and %f
      When query
        """
        SELECT printf('%s and %.1f', d, d) AS c FROM VALUES (1, 1.0E10D), (2, 1.0E-5D) AS t(i, d) ORDER BY i
        """
      Then query result ordered
        | c                        |
        | 1.0E10 and 10000000000.0 |
        | 1.0E-5 and 0.0           |

  Rule: lpad and rpad lengths

    Scenario: lpad and rpad with a negative or zero length from a column give an empty string
      When query
        """
        SELECT concat('[', lpad('abc', l, 'xy'), ']') AS a, concat('[', rpad('abc', l, 'xy'), ']') AS b,
          concat('[', lpad('abc', l), ']') AS c
        FROM VALUES (1, 5), (2, -1), (3, 0), (4, NULL) AS t(i, l)
        ORDER BY i
        """
      Then query result ordered
        | a       | b       | c       |
        | [xyabc] | [abcxy] | [  abc] |
        | []      | []      | []      |
        | []      | []      | []      |
        | NULL    | NULL    | NULL    |
