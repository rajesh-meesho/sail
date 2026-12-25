# SPDX-License-Identifier: Apache-2.0

Feature: Backslash escapes in string literals

  Rule: An octal escape has three digits up to \177, and other escaped characters stand for themselves

    Scenario: Octal escapes and characters that are not escapes
      When query
        """
        SELECT
          '\5' AS a,
          '\12' AS b,
          '\777' AS c,
          '\101\102' AS d,
          '\0' = char(0) AS e,
          '\x41' AS f,
          '\a\q' AS g,
          'A\u004' AS h
        """
      Then query result
        | a | b  | c   | d  | e    | f   | g  | h     |
        | 5 | 12 | 777 | AB | true | x41 | aq | Au004 |
