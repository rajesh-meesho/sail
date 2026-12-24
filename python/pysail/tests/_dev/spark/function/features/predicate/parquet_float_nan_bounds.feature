# SPDX-License-Identifier: Apache-2.0

Feature: Parquet float statistics account for NaN
  Spark orders NaN above all other floating-point values. Parquet files written by Sail leave NaN out of the
  column bounds, so neither the maximum of a column nor a filter answered from the bounds may skip NaN.

  Background:
    Given variable location for temporary directory parquet_float_nan_bounds
    Given final statement
      """
      DROP TABLE IF EXISTS parquet_float_nan_bounds
      """
    Given statement template
      """
      CREATE TABLE parquet_float_nan_bounds (d DOUBLE, f FLOAT) USING parquet LOCATION {{ location.sql }}
      """
    Given statement
      """
      INSERT INTO parquet_float_nan_bounds VALUES (1.0, 1.0), (1.25, 1.25), (CAST('NaN' AS DOUBLE), CAST('NaN' AS FLOAT))
      """
    Given statement
      """
      INSERT INTO parquet_float_nan_bounds VALUES (2.0, 2.0), (3.0, 3.0)
      """

  Scenario: The maximum of a float column with NaN is NaN
    When query
      """
      SELECT max(d) AS max_d, max(f) AS max_f, min(d) AS min_d FROM parquet_float_nan_bounds
      """
    Then query result
      | max_d | max_f | min_d |
      | NaN   | NaN   | 1.0   |

  Scenario: Filters above the maximum keep NaN
    When query
      """
      SELECT 'd > 100' AS filter, count(*) AS rows FROM parquet_float_nan_bounds WHERE d > 100
      UNION ALL
      SELECT 'f >= 100', count(*) FROM parquet_float_nan_bounds WHERE f >= 100
      UNION ALL
      SELECT 'd = NaN', count(*) FROM parquet_float_nan_bounds WHERE d = CAST('NaN' AS DOUBLE)
      UNION ALL
      SELECT 'd < 1.5', count(*) FROM parquet_float_nan_bounds WHERE d < 1.5
      """
    Then query result
      | filter   | rows |
      | d > 100  | 1    |
      | f >= 100 | 1    |
      | d = NaN  | 1    |
      | d < 1.5  | 2    |

  Scenario: Filtered scans keep NaN
    When query
      """
      SELECT d FROM parquet_float_nan_bounds WHERE d > 2.5 ORDER BY d
      """
    Then query result ordered
      | d   |
      | 3.0 |
      | NaN |
