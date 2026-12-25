# SPDX-License-Identifier: Apache-2.0

Feature: percentile() aggregate function computes percentiles

  Rule: Basic percentile calculation

    # The column alias varies per case, so it drives both the query and the
    # expected header and the auto-derived name stays asserted.
    Scenario Outline: percentile <p> <case>
      When query
        """
        SELECT percentile(x, <p>) AS <alias> FROM (VALUES <values>) AS t(x)
        """
      Then query result
        | <alias>  |
        | <result> |

      Examples:
        | p   | case                       | alias   | values                  | result |
        | 0.3 | with two values            | p30     | (0), (10)               | 3.0    |
        | 0.5 | with even number of values | median  | (0), (1), (2), (3)      | 1.5    |
        | 0.5 | with odd number of values  | median  | (0), (1), (2), (3), (4) | 2.0    |
        | 0.0 | returns minimum            | min_val | (5), (10), (15)         | 5.0    |
        | 1.0 | returns maximum            | max_val | (5), (10), (15)         | 15.0   |

  Rule: Quartile calculations

    Scenario Outline: percentile <p> (<case> quartile)
      When query
        """
        SELECT percentile(x, <p>) AS <alias> FROM (VALUES (0), (1), (2), (3), (4), (5), (6), (7)) AS t(x)
        """
      Then query result
        | <alias>  |
        | <result> |

      Examples:
        | p    | case  | alias | result |
        | 0.25 | first | q1    | 1.75   |
        | 0.75 | third | q3    | 5.25   |

    Scenario: multiple percentiles
      When query
        """
        SELECT
          percentile(x, 0.25) AS q1,
          percentile(x, 0.50) AS q2,
          percentile(x, 0.75) AS q3
        FROM (SELECT id AS x FROM range(100)) AS t
        """
      Then query result
        | q1    | q2   | q3    |
        | 24.75 | 49.5 | 74.25 |

  Rule: NULL handling

    Scenario Outline: percentile <case>
      When query
        """
        SELECT percentile(x, 0.5) AS median FROM (VALUES <values>) AS t(x)
        """
      Then query result
        | median   |
        | <median> |

      Examples:
        | case                        | values                              | median |
        | ignores NULLs               | (NULL), (1), (2), (3), (NULL)       | 2.0    |
        | with all NULLs returns NULL | (CAST(NULL AS INT)), (NULL), (NULL) | NULL   |

    Scenario: percentile on empty dataset returns NULL
      When query
        """
        SELECT percentile(x, 0.5) AS median FROM (SELECT 1 AS x WHERE false) AS t
        """
      Then query result
        | median |
        | NULL   |

  Rule: Different numeric types

    Scenario Outline: percentile with <case>
      When query
        """
        SELECT percentile(x, 0.5) AS median FROM (VALUES <values>) AS t(x)
        """
      Then query result
        | median   |
        | <median> |

      Examples:
        | case            | values                                                 | median |
        | negative values | (-10), (-5), (0), (5), (10)                            | 0.0    |
        | single value    | (42)                                                   | 42.0   |
        | float values    | (0.0), (1.0), (2.5), (3.5), (5.0), (6.0), (7.5), (8.5) | 4.25   |
        | duplicates      | (1), (2), (2), (2), (3)                                | 2.0    |

  Rule: Group by support

    Scenario: percentile with group by
      When query
        """
        SELECT grp, percentile(value, 0.5) AS median
        FROM (VALUES ('A', 1), ('A', 2), ('A', 3), ('B', 10), ('B', 20), ('B', 30)) AS t(grp, value)
        GROUP BY grp
        ORDER BY grp
        """
      Then query result ordered
        | grp | median |
        | A   | 2.0    |
        | B   | 20.0   |

  Rule: Comparison with min/max

    Scenario: percentile 0 and 1 match min and max
      When query
        """
        SELECT
          min(x) AS min_value,
          percentile(x, 0.0) AS p_0,
          percentile(x, 0.5) AS p_50,
          percentile(x, 1.0) AS p_100,
          max(x) AS max_value
        FROM (VALUES (0), (1), (2), (3)) AS t(x)
        """
      Then query result
        | min_value | p_0 | p_50 | p_100 | max_value |
        | 0         | 0.0 | 1.5  | 3.0   | 3         |

  Rule: Array of percentiles

    Scenario: percentile with array of percentile values
      When query
        """
        SELECT percentile(col, array(0.25, 0.5, 0.75)) AS percentiles FROM (VALUES (0), (1), (2), (3), (4)) AS t(col)
        """
      Then query result
        | percentiles     |
        | [1.0, 2.0, 3.0] |

    Scenario: percentile with full array of percentile values
      When query
        """
        SELECT percentile(x, array(0.0, 0.25, 0.5, 0.75, 1.0)) AS percentiles FROM (VALUES (0), (10)) AS tab(x)
        """
      Then query result
        | percentiles                |
        | [0.0, 2.5, 5.0, 7.5, 10.0] |

  Rule: Grouping sets

    Scenario: percentile, median and mode of computed values under ROLLUP
      When query
        """
        SELECT k, percentile(x + 1, 0.5) AS p, median(x * 2) AS m, mode(x + 10) AS o
        FROM VALUES (1, 1), (1, 1), (1, 3), (2, 5), (2, 5), (2, 5), (2, 9) AS t(k, x)
        GROUP BY ROLLUP (k) ORDER BY k
        """
      Then query result ordered
        | k    | p   | m    | o  |
        | NULL | 6.0 | 10.0 | 15 |
        | 1    | 2.0 | 2.0  | 11 |
        | 2    | 6.0 | 10.0 | 15 |

  Rule: A frequency counts each row that many times

    Scenario: percentile with a frequency, alone and with DISTINCT, grouped and over a window
      When query
        """
        SELECT
          percentile(x, 0.5, f) AS a,
          percentile(DISTINCT x, 0.5, f) AS b,
          percentile(x, array(0.25, 1.0), f) AS c
        FROM VALUES (1, 3), (1, 0), (1, CAST(NULL AS INT)), (2, 2), (10, 1), (CAST(NULL AS INT), 4) AS t(x, f)
        """
      Then query result
        | a   | b   | c           |
        | 1.5 | 1.5 | [1.0, 10.0] |

    Scenario: percentile with a frequency over a sliding window
      When query
        """
        SELECT x, percentile(x, 0.5, f) OVER (ORDER BY x ROWS 1 PRECEDING) AS p
        FROM VALUES (1, 2), (3, 1), (5, 0), (7, 4) AS t(x, f)
        """
      Then query result ordered
        | x | p   |
        | 1 | 1.0 |
        | 3 | 1.0 |
        | 5 | 3.0 |
        | 7 | 7.0 |

    Scenario: a large frequency is counted without a row per count
      When query
        """
        SELECT percentile(x, 0.5, f) AS p
        FROM VALUES (1, 3000000000L), (2, 1L), (5, 3000000000L) AS t(x, f)
        """
      Then query result
        | p   |
        | 2.0 |

    Scenario: a negative frequency fails
      When query
        """
        SELECT percentile(x, 0.5, f) FROM VALUES (1, -1), (2, 1) AS t(x, f)
        """
      Then query error (?i)negative value

    Scenario: a frequency that is not integral fails
      When query
        """
        SELECT percentile(x, 0.5, f) FROM VALUES (1, 1.5D), (2, 1D) AS t(x, f)
        """
      Then query error (?i)INTEGRAL

  Rule: DISTINCT counts each value once

    Scenario: percentile and median with DISTINCT under ROLLUP and with FILTER
      When query
        """
        SELECT
          k,
          percentile(DISTINCT x, 0.5) AS a,
          median(DISTINCT x) AS b,
          percentile(x, 0.5) AS c,
          percentile(DISTINCT x, 0.5) FILTER (WHERE x < 5) AS d
        FROM VALUES (1, 1), (1, 1), (1, 1), (1, 2), (1, 10), (2, 3), (2, 3) AS t(k, x)
        GROUP BY ROLLUP (k)
        ORDER BY k
        """
      Then query result ordered
        | k    | a   | b   | c   | d   |
        | NULL | 2.5 | 2.5 | 2.0 | 2.0 |
        | 1    | 2.0 | 2.0 | 1.0 | 1.5 |
        | 2    | 3.0 | 3.0 | 3.0 | 3.0 |

    Scenario: DISTINCT counts signed zeros and NaN once each
      When query
        """
        SELECT CAST(percentile(DISTINCT d, array(0.0, 0.5, 1.0)) AS STRING) AS p
        FROM VALUES (-0.0D), (0.0D), (CAST('NaN' AS DOUBLE)), (CAST('NaN' AS DOUBLE)), (1.0D) AS t(d)
        """
      Then query result
        | p               |
        | [0.0, 1.0, NaN] |

  Rule: Strings are read as DOUBLE values and intervals keep their type

    Scenario: percentile of strings
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT
          percentile(s, 0.5) AS a,
          typeof(percentile(s, 0.5)) AS b,
          percentile(s, array(0.25, 0.75)) AS c
        FROM VALUES ('1'), ('10'), ('9'), ('x') AS t(s)
        """
      Then query result
        | a   | b      | c          |
        | 9.0 | double | [5.0, 9.5] |

    Scenario: percentile of a day-time interval with a frequency
      When query
        """
        SELECT
          percentile(i, 0.25, f) = INTERVAL '60' HOUR AS a,
          typeof(percentile(i, 0.25, f)) AS b
        FROM VALUES (INTERVAL '1' DAY, 1), (INTERVAL '3' DAY, 2), (INTERVAL '10' DAY, 1) AS t(i, f)
        """
      Then query result
        | a    | b                      |
        | true | interval day to second |

  Rule: Between two values the result is lower + fraction * (higher - lower), as in Spark 4

    Scenario: percentile, median and percentile_cont in both orders
      When query
        """
        SELECT
          percentile(x, 0.3) AS a,
          percentile_cont(0.3) WITHIN GROUP (ORDER BY x) AS b,
          percentile_cont(0.3) WITHIN GROUP (ORDER BY y DESC) AS c,
          percentile(y, 0.7) AS d,
          median(x) AS e,
          typeof(percentile_cont(0.5) WITHIN GROUP (ORDER BY x)) AS f
        FROM VALUES (1, 0.1D), (6, 0.2D), (7, 0.7D) AS t(x, y)
        """
      Then query result
        | a   | b   | c   | d                  | e   | f      |
        | 4.0 | 4.0 | 0.4 | 0.3999999999999999 | 6.0 | double |

  Rule: The arguments follow Spark

    Scenario: an empty array of percentages gives NULL
      When query
        """
        SELECT percentile(x, array()) AS a, percentile(x, array(0.5)) AS b
        FROM VALUES (1), (6), (7) AS t(x)
        """
      Then query result
        | a    | b     |
        | NULL | [6.0] |

    Scenario: a BOOLEAN value is not accepted
      When query
        """
        SELECT percentile(b, 0.5) FROM VALUES (true), (false) AS t(b)
        """
      Then query error BOOLEAN
