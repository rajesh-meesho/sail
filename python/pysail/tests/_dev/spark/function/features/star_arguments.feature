# SPDX-License-Identifier: Apache-2.0

Feature: A star among function arguments

  Rule: Expansion

    Scenario: a star stands for the visible columns in any function but count
      When query
        """
        SELECT hash(*), coalesce(*), array(*) FROM VALUES (1, 2) AS t(a, b)
        """
      Then query result
        | hash(a, b) | coalesce(a, b) | array(a, b) |
        | -222940379 | 1              | [1, 2]      |

    Scenario: a qualified star and a star over a join
      When query
        """
        SELECT hash(t.*) AS h, md5(concat_ws('#', t.*)) AS m, count(*) AS n
        FROM VALUES (1, 2) AS t(a, b) JOIN VALUES (1, 3) AS u(a, c) USING (a)
        GROUP BY t.a, t.b
        """
      Then query result
        | h          | m                                | n |
        | -222940379 | 525d4dd4407702e9f10a4f50a55cdc91 | 1 |
