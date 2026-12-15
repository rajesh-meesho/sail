# SPDX-License-Identifier: Apache-2.0

Feature: date_part / extract output schema

  @function(nullability)
  Rule: Output schema

    Scenario: date_part second of a non-null timestamp yields a non-nullable decimal
      When query
        """
        SELECT date_part('second', TIMESTAMP '2024-01-01 00:00:05') AS result
        """
      Then query schema
        """
        root
         |-- result: decimal(8,6) (nullable = false)
        """

    Scenario: extract second of a non-null timestamp yields a non-nullable decimal
      When query
        """
        SELECT extract(SECOND FROM TIMESTAMP '2024-01-01 00:00:05') AS result
        """
      Then query schema
        """
        root
         |-- result: decimal(8,6) (nullable = false)
        """

    Scenario: date_part second of a nullable timestamp stays nullable
      When query
        """
        SELECT date_part('second', c) AS result FROM VALUES (TIMESTAMP '2024-01-01 00:00:05'), (CAST(NULL AS TIMESTAMP)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: decimal(8,6) (nullable = true)
        """

  Rule: Day of week

    Scenario: Sunday starts the week for datepart and extract
      When query
        """
        SELECT datepart('DOW', d) AS dow, extract(DAYOFWEEK FROM d) AS day_of_week,
               date_part('dow_iso', d) AS iso_dow, extract(DAYOFWEEK_ISO FROM d) AS iso_day_of_week
        FROM VALUES (DATE '2024-03-10'), (DATE '2024-03-16') AS t(d) ORDER BY d
        """
      Then query result collected
        | dow | day_of_week | iso_dow | iso_day_of_week |
        | 1   | 1           | 7       | 7               |
        | 7   | 7           | 6       | 6               |

  Rule: Intervals

    # HOUR, MINUTE and MONTH are the field within the next larger unit, keeping the sign.
    Scenario Outline: Interval field: <case>
      When query
        """
        SELECT typeof(r) AS type, r AS result FROM (SELECT date_part('<part>', <value>) AS r)
        """
      Then query result
        | type   | result   |
        | <type> | <result> |

      Examples:
        | case                      | part    | value                                                        | type         | result     |
        | minutes below an hour     | minutes | interval 5 hours 30 seconds 1 milliseconds 1 microseconds    | tinyint      | 0          |
        | hours of a day interval   | hour    | INTERVAL '100 23:59:58.999999' DAY TO SECOND                 | tinyint      | 23         |
        | minutes of a day interval | minute  | INTERVAL '100 23:59:58.999999' DAY TO SECOND                 | tinyint      | 59         |
        | days of a day interval    | day     | INTERVAL '100 23:59:58.999999' DAY TO SECOND                 | int          | 100        |
        | seconds of a day interval | second  | INTERVAL '100 23:59:58.999999' DAY TO SECOND                 | decimal(8,6) | 58.999999  |
        | negative hours            | h       | -INTERVAL '1 02:03:04.5' DAY TO SECOND                       | tinyint      | -2         |
        | negative minutes          | mins    | -INTERVAL '1 02:03:04.5' DAY TO SECOND                       | tinyint      | -3         |
        | normalized hours          | hours   | make_dt_interval(3, 50, 70, 1.5)                             | tinyint      | 3          |
        | hour to minute            | minute  | INTERVAL '2:45' HOUR TO MINUTE                               | tinyint      | 45         |
        | largest day interval      | hour    | INTERVAL '106751991 04:00:54.775807' DAY TO SECOND           | tinyint      | 4          |
        | largest day interval days | day     | INTERVAL '106751991 04:00:54.775807' DAY TO SECOND           | int          | 106751991  |
        | years                     | year    | INTERVAL '3-7' YEAR TO MONTH                                 | int          | 3          |
        | months                    | month   | INTERVAL '3-7' YEAR TO MONTH                                 | tinyint      | 7          |
        | negative months           | mon     | INTERVAL '-3-7' YEAR TO MONTH                                | tinyint      | -7         |
        | calendar years            | year    | make_interval(1, 14, 3, 4, 25, 61, 7.5)                      | int          | 2          |
        | calendar months           | month   | make_interval(1, 14, 3, 4, 25, 61, 7.5)                      | tinyint      | 2          |
        | calendar days             | day     | make_interval(1, 14, 3, 4, 25, 61, 7.5)                      | int          | 26         |
        | calendar hours            | hour    | make_interval(1, 14, 3, 4, 25, 61, 7.5)                      | tinyint      | 2          |
        | calendar minutes          | minute  | make_interval(1, 14, 3, 4, 25, 61, 7.5)                      | tinyint      | 1          |
        | calendar seconds          | second  | make_interval(1, 14, 3, 4, 25, 61, 7.5)                      | decimal(8,6) | 7.500000   |
        | negative calendar hours   | hour    | make_interval(0, -14, 0, -4, -5, -6, -7.5)                   | tinyint      | -5         |
        | mixed sign calendar days  | day     | make_interval(0, 0, 0, 1, -25, 0, 0)                         | int          | 0          |
        | mixed sign calendar hours | hour    | make_interval(0, 0, 0, 1, -25, 0, 0)                         | tinyint      | -1         |
        | largest calendar days     | day     | make_interval(0, 0, 0, 2147483647, 23, 0, 0)                 | int          | 2147483647 |

    Scenario: Interval fields of rows
      When query
        """
        SELECT extract(DAY FROM v) AS d, extract(HOUR FROM v) AS h, extract(MINUTE FROM v) AS m, extract(SECOND FROM v) AS s
        FROM VALUES (1, INTERVAL '1 02:03:04.5' DAY TO SECOND), (2, INTERVAL '-0 23:59:59' DAY TO SECOND), (3, NULL) AS t(k, v)
        ORDER BY k
        """
      Then query result ordered
        | d    | h    | m    | s          |
        | 1    | 2    | 3    | 4.500000   |
        | 0    | -23  | -59  | -59.000000 |
        | NULL | NULL | NULL | NULL       |

    Scenario: Calendar interval fields of rows
      When query
        """
        SELECT date_part('day', v) AS d, date_part('minute', v) AS m, date_part('second', v) AS s
        FROM VALUES (1, make_interval(0, 0, 0, 1, 0, 3, 75.25)), (2, make_interval(0, 0, 0, 0, 0, 0, -61.5)) AS t(k, v)
        ORDER BY k
        """
      Then query result ordered
        | d | m  | s         |
        | 1 | 4  | 15.250000 |
        | 0 | -1 | -1.500000 |

    Scenario: Calendar days that overflow an integer
      When query
        """
        SELECT date_part('day', make_interval(0, 0, 0, 2147483647, 24, 0, 0)) AS result
        """
      Then query error (?i)overflow|cast value

    Scenario Outline: Fields an interval does not have: <case>
      When query
        """
        SELECT date_part('<part>', <value>) AS result
        """
      Then query error INVALID_EXTRACT_FIELD

      Examples:
        | case                  | part    | value                               |
        | week of a day         | week    | INTERVAL '1 02:03:04' DAY TO SECOND |
        | epoch of a day        | epoch   | INTERVAL '1 02:03:04' DAY TO SECOND |
        | year of a day         | year    | INTERVAL '1 02:03:04' DAY TO SECOND |
        | day of a year         | day     | INTERVAL '3-7' YEAR TO MONTH        |
        | quarter of a calendar | quarter | make_interval(1, 2, 0, 3, 0, 0, 0)  |
