# SPDX-License-Identifier: Apache-2.0

Feature: Strings with dates and timestamps

  # Spark compares a string with a DATE as a DATE, and an IN list of strings and dates as
  # strings when ANSI mode is off. Functions that take a TIMESTAMP cast a string argument to
  # TIMESTAMP. With ANSI mode off, a string that is not a date or a timestamp becomes NULL.

  Rule: ANSI mode off

    Background:
      Given config spark.sql.ansi.enabled = false
      Given statement
        """
        CREATE OR REPLACE TEMPORARY VIEW date_strings AS SELECT * FROM VALUES
          (1, '2024-01-05'), (2, '2024-01-05 10:20:30'), (3, '2024-1-5'),
          (4, 'bad'), (5, '2023-02-29'), (6, CAST(NULL AS STRING)) AS t(i, s)
        """

    Scenario: a string compared with a DATE is cast to DATE
      When query
        """
        SELECT i,
          s = DATE '2024-01-05' AS eq,
          s < DATE '2024-01-06' AS lt,
          s BETWEEN DATE '2024-01-01' AND DATE '2024-12-31' AS btw
        FROM date_strings ORDER BY i
        """
      Then query result ordered
        | i | eq   | lt   | btw  |
        | 1 | true | true | true |
        | 2 | true | true | true |
        | 3 | true | true | true |
        | 4 | NULL | NULL | NULL |
        | 5 | NULL | NULL | NULL |
        | 6 | NULL | NULL | NULL |

    Scenario: an IN list of a string and a DATE compares strings
      When query
        """
        SELECT i, s IN (DATE '2024-01-05') AS r FROM date_strings ORDER BY i
        """
      Then query result ordered
        | i | r     |
        | 1 | true  |
        | 2 | false |
        | 3 | false |
        | 4 | false |
        | 5 | false |
        | 6 | NULL  |

    Scenario: an IN list of a DATE and strings compares strings
      When query
        """
        SELECT i,
          d IN ('2024-01-05') AS written,
          d IN ('2024-1-5') AS short,
          d IN ('2024-01-04', 'bad', '2024-01-05') AS mixed
        FROM (SELECT i, CAST(s AS DATE) AS d FROM date_strings WHERE i IN (1, 4))
        ORDER BY i
        """
      Then query result ordered
        | i | written | short | mixed |
        | 1 | true    | false | true  |
        | 4 | NULL    | NULL  | NULL  |

    Scenario: functions that take a TIMESTAMP cast a string argument with ANSI mode off
      When query
        """
        SELECT i,
          timestampdiff(HOUR, s, TIMESTAMP '2024-01-06 00:00:00') AS hours,
          date_diff(DAY, s, DATE '2024-01-06') AS days,
          CAST(dateadd(DAY, 1, s) AS STRING) AS next
        FROM date_strings WHERE i <= 4 ORDER BY i
        """
      Then query result ordered
        | i | hours | days | next                |
        | 1 | 24    | 1    | 2024-01-06 00:00:00 |
        | 2 | 13    | 0    | 2024-01-06 10:20:30 |
        | 3 | 24    | 1    | 2024-01-06 00:00:00 |
        | 4 | NULL  | NULL | NULL                |

    Scenario: a DATE subtracted from a string with ANSI mode off
      When query
        """
        SELECT i, CAST(s - DATE '2023-12-31' AS STRING) AS d
        FROM date_strings WHERE i <= 4 ORDER BY i
        """
      Then query result ordered
        | i | d                |
        | 1 | INTERVAL '5' DAY |
        | 2 | INTERVAL '5' DAY |
        | 3 | INTERVAL '5' DAY |
        | 4 | NULL             |

    Scenario: a string subtracted from a DATE with ANSI mode off
      When query
        """
        SELECT DATE '2024-02-01' - s AS d FROM date_strings
        """
      Then query error .*

    Scenario: a day-time interval subtracted from a string with ANSI mode off
      When query
        """
        SELECT s - INTERVAL '1' DAY AS a, s + INTERVAL '1' DAY AS b
        FROM VALUES ('2024-01-05'), ('bad') AS t(s)
        """
      Then query result
        | a                   | b                   |
        | 2024-01-04 00:00:00 | 2024-01-06 00:00:00 |
        | NULL                | NULL                |

  Rule: ANSI mode on

    Background:
      Given config spark.sql.ansi.enabled = true

    Scenario: functions that take a TIMESTAMP cast a string argument with ANSI mode on
      When query
        """
        SELECT timestampdiff(HOUR, s, TIMESTAMP '2024-01-06 00:00:00') AS hours
        FROM VALUES ('2024-1-5'), ('2024-01-05 10:20:30') AS t(s)
        """
      Then query result
        | hours |
        | 24    |
        | 13    |

    Scenario: a string that is not a date raises an error in a comparison with a DATE
      When query
        """
        SELECT s = DATE '2024-01-05' AS r FROM VALUES ('bad') AS t(s)
        """
      Then query error CAST_INVALID_INPUT

    Scenario: a string subtracted from a DATE with ANSI mode on
      When query
        """
        SELECT CAST(DATE '2024-02-01' - s AS STRING) AS d, CAST(s - DATE '2023-12-31' AS STRING) AS e
        FROM VALUES ('2024-01-05 10:20:30') AS t(s)
        """
      Then query result
        | d                 | e                |
        | INTERVAL '27' DAY | INTERVAL '5' DAY |

    Scenario: a string that is not a date raises an error in a subtraction with a DATE
      When query
        """
        SELECT DATE '2024-02-01' - s AS d FROM VALUES ('bad') AS t(s)
        """
      Then query error CAST_INVALID_INPUT

    Scenario: a day-time interval subtracted from a string with ANSI mode on
      When query
        """
        SELECT s - INTERVAL '1' DAY AS a FROM VALUES ('2024-01-05 10:20:30') AS t(s)
        """
      Then query result
        | a                   |
        | 2024-01-04 10:20:30 |

    Scenario: a string subtracted from a TIMESTAMP with ANSI mode on
      When query
        """
        SELECT
          CAST(TIMESTAMP '2024-01-05 10:00:00' - s AS STRING) AS a,
          CAST(s - TIMESTAMP '2024-01-04 00:00:00' AS STRING) AS b
        FROM VALUES ('2024-01-04 09:00:00') AS t(s)
        """
      Then query result
        | a                                   | b                                   |
        | INTERVAL '1 01:00:00' DAY TO SECOND | INTERVAL '0 09:00:00' DAY TO SECOND |

    Scenario: a string that is not a timestamp raises an error in a subtraction with a TIMESTAMP
      When query
        """
        SELECT TIMESTAMP '2024-01-05 10:00:00' - s AS d FROM VALUES ('bad') AS t(s)
        """
      Then query error CAST_INVALID_INPUT
