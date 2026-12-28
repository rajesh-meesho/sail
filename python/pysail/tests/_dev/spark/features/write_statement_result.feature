# SPDX-License-Identifier: Apache-2.0

Feature: Result of a statement that writes a query result

  Spark returns no columns and no rows for a statement that writes a query result.
  Each write runs once: the rows written are read back afterwards.

  Background:
    Given variable location for temporary directory write_statement_result
    Given final statement
      """
      DROP TABLE IF EXISTS write_result_target
      """

  Scenario Outline: Inserting into a <format> table gives an empty result
    Given statement template
      """
      CREATE TABLE write_result_target (x INT) USING <format> LOCATION {{ location.sql }}
      """
    When query
      """
      INSERT INTO write_result_target VALUES (1), (2)
      """
    Then query result is empty
    When query
      """
      SELECT x FROM write_result_target
      """
    Then query result ordered
      | x |
      | 1 |
      | 2 |

    Examples:
      | format  |
      | parquet |
      | csv     |
      | json    |
      | delta   |

  Scenario Outline: Overwriting a <format> table gives an empty result
    Given statement template
      """
      CREATE TABLE write_result_target (x INT) USING <format> LOCATION {{ location.sql }}
      """
    Given statement
      """
      INSERT INTO write_result_target VALUES (1)
      """
    When query
      """
      INSERT OVERWRITE write_result_target VALUES (2)
      """
    Then query result is empty
    When query
      """
      SELECT x FROM write_result_target
      """
    Then query result
      | x |
      | 2 |

    Examples:
      | format  |
      | parquet |
      | delta   |

  Scenario Outline: Creating a <format> table from a query gives an empty result
    When query template
      """
      CREATE TABLE write_result_target USING <format> LOCATION {{ location.sql }} AS SELECT 1 AS x
      """
    Then query result is empty
    When query
      """
      SELECT x FROM write_result_target
      """
    Then query result
      | x |
      | 1 |

    Examples:
      | format  |
      | parquet |
      | delta   |

  Scenario: Inserting the result of a query with a common table expression gives an empty result
    Given statement template
      """
      CREATE TABLE write_result_target (x INT) USING parquet LOCATION {{ location.sql }}
      """
    When query
      """
      WITH s AS (SELECT 3 AS x) INSERT INTO write_result_target SELECT x FROM s
      """
    Then query result is empty
    When query
      """
      SELECT x FROM write_result_target
      """
    Then query result
      | x |
      | 3 |
