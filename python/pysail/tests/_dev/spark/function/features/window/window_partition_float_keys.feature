# SPDX-License-Identifier: Apache-2.0

Feature: Window partitions over floating-point keys

  Rule: Both zeros are one partition and all NaNs are one partition

    Background:
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW float_keys AS
        SELECT * FROM VALUES
          (1, 0.0D),
          (2, -0.0D),
          (3, CAST('NaN' AS DOUBLE)),
          (4, -CAST('NaN' AS DOUBLE)),
          (5, 1.5D),
          (6, CAST('-0.0' AS DOUBLE))
        AS float_keys(i, x)
        """

    Scenario: counting rows per DOUBLE partition
      When query
        """
        SELECT i, count(*) OVER (PARTITION BY x) AS n
        FROM float_keys
        ORDER BY i
        """
      Then query result ordered
        | i | n |
        | 1 | 3 |
        | 2 | 3 |
        | 3 | 2 |
        | 4 | 2 |
        | 5 | 1 |
        | 6 | 3 |

    Scenario: counting rows per FLOAT partition
      When query
        """
        SELECT i, count(*) OVER (PARTITION BY CAST(x AS FLOAT)) AS n
        FROM float_keys
        ORDER BY i
        """
      Then query result ordered
        | i | n |
        | 1 | 3 |
        | 2 | 3 |
        | 3 | 2 |
        | 4 | 2 |
        | 5 | 1 |
        | 6 | 3 |

    Scenario: the partition key keeps its value in the output
      When query
        """
        SELECT i, CAST(x AS STRING) AS s, row_number() OVER (PARTITION BY x ORDER BY i) AS r
        FROM float_keys
        WHERE i IN (1, 2, 6)
        ORDER BY i
        """
      Then query result ordered
        | i | s    | r |
        | 1 | 0.0  | 1 |
        | 2 | -0.0 | 2 |
        | 6 | -0.0 | 3 |
