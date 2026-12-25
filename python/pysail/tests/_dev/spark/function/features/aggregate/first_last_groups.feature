# SPDX-License-Identifier: Apache-2.0

Feature: first and last by group without an ordering

  # Each group k holds the rows id = k and id = k + 600000. At most one of them is a
  # multiple of 7, so first ignoring nulls is k in every group. Both rows share the
  # remainders of k modulo 2 and 5, so last of the filtered rows is 2 * k where k is a
  # multiple of 10 and NULL elsewhere. Many groups per row let the partial aggregate
  # pass rows through as states.

  Rule: Groups keep the first or last qualifying value with FILTER and IGNORE NULLS

    Scenario: first and last over many groups
      When query
        """
        SELECT count(*) AS n, sum(f) AS sf, count(f) AS cf, sum(l) AS sl, count(l) AS cl
        FROM (
          SELECT
            first(CASE WHEN id % 7 = 0 THEN NULL ELSE id % 600000 END, true) AS f,
            last(CASE WHEN id % 5 = 0 THEN id % 600000 * 2 END, true) FILTER (WHERE id % 2 = 0) AS l
          FROM range(1200000)
          GROUP BY id % 600000
        )
        """
      Then query result
        | n      | sf           | cf     | sl          | cl    |
        | 600000 | 179999700000 | 600000 | 35999400000 | 60000 |
