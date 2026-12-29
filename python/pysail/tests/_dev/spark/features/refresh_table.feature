# SPDX-License-Identifier: Apache-2.0

Feature: Refreshing a table and registering it again

  Spark returns no columns and no rows for REFRESH TABLE.

  Background:
    Given variable location for temporary directory refresh_table
    Given final statement
      """
      DROP TABLE IF EXISTS refresh_target
      """

  Rule: REFRESH TABLE

    Scenario Outline: Refreshing a <format> table gives an empty result
      Given statement template
        """
        CREATE TABLE refresh_target USING <format> LOCATION {{ location.sql }} AS SELECT 1 AS x
        """
      When query
        """
        REFRESH TABLE refresh_target
        """
      Then query result is empty
      When query
        """
        SELECT x FROM refresh_target
        """
      Then query result
        | x |
        | 1 |

      Examples:
        | format  |
        | parquet |
        | delta   |

    Scenario: A Delta table refreshed after a write to its path reads the new rows
      Given statement template
        """
        CREATE TABLE refresh_target USING delta LOCATION {{ location.sql }} AS SELECT 1 AS x
        """
      Given statement template
        """
        INSERT INTO delta.`{{ location.string }}` VALUES (2)
        """
      When query
        """
        REFRESH TABLE refresh_target
        """
      Then query result is empty
      When query
        """
        SELECT x FROM refresh_target ORDER BY x
        """
      Then query result ordered
        | x |
        | 1 |
        | 2 |

    Scenario: Refreshing a temporary view gives an empty result
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW refresh_view AS SELECT 1 AS x
        """
      Given final statement
        """
        DROP VIEW IF EXISTS refresh_view
        """
      When query
        """
        REFRESH TABLE refresh_view
        """
      Then query result is empty

    Scenario: Refreshing a missing table fails
      When query
        """
        REFRESH TABLE refresh_missing
        """
      Then query error (?i)(not found|cannot be found)

  Rule: A Delta table registered again at its location

    Scenario: A Delta table dropped and created again at its location keeps its rows
      Given statement template
        """
        CREATE TABLE refresh_target USING delta LOCATION {{ location.sql }} AS SELECT 1 AS x
        """
      Given statement
        """
        DROP TABLE refresh_target
        """
      Given statement template
        """
        CREATE TABLE IF NOT EXISTS refresh_target USING delta LOCATION {{ location.sql }}
        """
      Given statement
        """
        ALTER TABLE refresh_target SET TBLPROPERTIES (
          'delta.randomizeFilePrefixes' = 'false',
          'delta.autoOptimize.optimizeWrite' = 'true',
          'delta.dataSkippingNumIndexedCols' = '32',
          'delta.autoOptimize.autoCompact' = 'true'
        )
        """
      Given statement
        """
        OPTIMIZE refresh_target
        """
      When query
        """
        SELECT x FROM refresh_target
        """
      Then query result
        | x |
        | 1 |
