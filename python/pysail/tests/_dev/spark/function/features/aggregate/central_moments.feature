# SPDX-License-Identifier: Apache-2.0

Feature: Moment aggregates round as Spark does

  Rule: A window adds rows in order with Spark's update formulas

    Scenario: variance, skewness and kurtosis over a whole partition
      When query
        """
        SELECT DISTINCT
          g,
          var_samp(x) OVER w AS var_samp,
          stddev_pop(x) OVER w AS stddev_pop,
          skewness(x) OVER w AS skewness,
          kurtosis(x) OVER w AS kurtosis
        FROM VALUES (1, 1, 5.7D), (1, 2, 5.6D), (1, 3, 6.8D), (2, 1, 1D), (2, 2, 1D), (2, 3, 2D) AS t(g, i, x)
        WINDOW w AS (PARTITION BY g ORDER BY i ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
        ORDER BY g
        """
      Then query result ordered
        | g | var_samp            | stddev_pop         | skewness           | kurtosis            |
        | 1 | 0.44333333333333297 | 0.5436502143433362 | 0.6892054981428745 | -1.4999999999999996 |
        | 2 | 0.33333333333333337 | 0.4714045207910317 | 0.7071067811865469 | -1.499999999999999  |

    Scenario: correlation and covariance over a whole partition
      When query
        """
        SELECT DISTINCT
          corr(x, y) OVER w AS corr_xy,
          corr(y, x) OVER w AS corr_yx,
          covar_samp(x, y) OVER w AS covar_samp
        FROM VALUES (1, 5.7D, 0.3D), (2, 5.6D, 0.1D), (3, 6.8D, 0.7D) AS t(i, x, y)
        WINDOW w AS (ORDER BY i ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
        """
      Then query result
        | corr_xy            | corr_yx            | covar_samp          |
        | 0.9668234498830817 | 0.9668234498830822 | 0.19666666666666657 |

  Rule: Division by zero gives NULL

    Scenario: one value, a constant column and no values
      When query
        """
        SELECT
          var_samp(x) FILTER (WHERE i = 1) AS one_var_samp,
          var_pop(x) FILTER (WHERE i = 1) AS one_var_pop,
          covar_samp(x, y) FILTER (WHERE i = 1) AS one_covar_samp,
          skewness(c) AS constant_skewness,
          kurtosis(c) AS constant_kurtosis,
          corr(c, x) AS constant_corr,
          stddev(x) FILTER (WHERE i > 9) AS empty_stddev
        FROM VALUES (1, 1D, 2D, 4D), (2, 2D, 3D, 4D), (3, 4D, 1D, 4D) AS t(i, x, y, c)
        """
      Then query result
        | one_var_samp | one_var_pop | one_covar_samp | constant_skewness | constant_kurtosis | constant_corr | empty_stddev |
        | NULL         | 0.0         | NULL           | NULL              | NULL              | NULL          | NULL         |

  Rule: DISTINCT counts each value once

    Scenario: variance of distinct values
      When query
        """
        SELECT var_pop(DISTINCT x) AS var_pop, var_pop(x) AS var_pop_all
        FROM VALUES (1D), (1D), (4D), (NULL) AS t(x)
        """
      Then query result
        | var_pop | var_pop_all |
        | 2.25    | 2.0         |

  Rule: regr_avgx and regr_avgy have the type of avg

    Scenario: decimal and integer arguments
      When query
        """
        SELECT
          regr_avgx(y, x) AS avgx,
          regr_avgy(y, x) AS avgy,
          typeof(regr_avgx(y, x)) AS avgx_type,
          typeof(regr_avgx(b, a)) AS int_type
        FROM VALUES (1.50BD, 2.25BD, 1, 2L), (NULL, 3.00BD, 2, 3L), (2.10BD, 4.75BD, NULL, 5L) AS t(x, y, a, b)
        """
      Then query result
        | avgx     | avgy     | avgx_type    | int_type |
        | 1.800000 | 3.500000 | decimal(7,6) | double   |

  Rule: The correlation is NULL when its divisor underflows to zero

    Scenario: correlation of tiny values
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT corr(x, y) AS corr, covar_samp(x, y) AS covar_samp
        FROM VALUES (1e-100D, 1e-100D), (2e-100D, 3e-100D), (3e-100D, 2e-100D) AS t(x, y)
        """
      Then query result
        | corr | covar_samp |
        | NULL | 5.0E-201   |

  Rule: Window functions cast string arguments to DOUBLE

    Scenario: moments of strings over windows
      Given config spark.sql.ansi.enabled = false
      When query
        """
        SELECT
          s,
          stddev(s) OVER (ORDER BY s ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS a,
          corr(s, s) OVER () AS b,
          regr_avgx(s, s) OVER () AS c,
          var_samp(s) OVER () AS d,
          skewness(s) OVER () AS e
        FROM VALUES ('1'), ('2'), ('4'), ('x') AS t(s)
        """
      Then query result ordered
        | s | a                  | b   | c                  | d                 | e                  |
        | 1 | NULL               | 1.0 | 2.3333333333333335 | 2.333333333333333 | 0.3818017741606068 |
        | 2 | 0.7071067811865476 | 1.0 | 2.3333333333333335 | 2.333333333333333 | 0.3818017741606068 |
        | 4 | 1.4142135623730951 | 1.0 | 2.3333333333333335 | 2.333333333333333 | 0.3818017741606068 |
        | x | NULL               | 1.0 | 2.3333333333333335 | 2.333333333333333 | 0.3818017741606068 |
