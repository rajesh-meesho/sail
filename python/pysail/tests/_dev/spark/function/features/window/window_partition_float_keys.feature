# SPDX-License-Identifier: Apache-2.0

Feature: Window partitions and orderings over floating-point keys

  Rule: Both zeros are one partition and peers in an ordering

    Background:
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW float_keys AS
        SELECT * FROM VALUES
          (1, 0.0D),
          (2, -0.0D),
          (3, CAST('NaN' AS DOUBLE)),
          (4, CAST('NaN' AS DOUBLE)),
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

    Scenario: ranking rows by a DOUBLE ordering
      When query
        """
        SELECT i,
          rank() OVER (ORDER BY x) AS r,
          dense_rank() OVER (ORDER BY x) AS d,
          count(*) OVER (ORDER BY x RANGE BETWEEN CURRENT ROW AND CURRENT ROW) AS c
        FROM float_keys
        ORDER BY i
        """
      Then query result ordered
        | i | r | d | c |
        | 1 | 1 | 1 | 3 |
        | 2 | 1 | 1 | 3 |
        | 3 | 5 | 3 | 2 |
        | 4 | 5 | 3 | 2 |
        | 5 | 4 | 2 | 1 |
        | 6 | 1 | 1 | 3 |

    Scenario: ranking rows by a FLOAT ordering within partitions
      When query
        """
        SELECT i, rank() OVER (PARTITION BY i <= 3 ORDER BY CAST(x AS FLOAT) DESC) AS r
        FROM float_keys
        ORDER BY i
        """
      Then query result ordered
        | i | r |
        | 1 | 2 |
        | 2 | 2 |
        | 3 | 1 |
        | 4 | 1 |
        | 5 | 2 |
        | 6 | 3 |
