# SPDX-License-Identifier: Apache-2.0

Feature: chr output schema

  @function(nullability)
  Rule: Output schema

    @sail-bug
    Scenario: a non-null literal input to chr yields the schema Spark declares
      When query
        """
        SELECT chr(65) AS result
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    @sail-bug
    Scenario: a non-null column input to chr yields the schema Spark declares
      When query
        """
        SELECT chr(CAST(id AS INT)) AS result FROM range(3)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = false)
        """

    Scenario: a nullable column input to chr stays nullable
      When query
        """
        SELECT chr(c) AS result FROM VALUES (65), (CAST(NULL AS INT)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: string (nullable = true)
        """

  Rule: Values

    Scenario: chr takes the low 8 bits of the code and gives an empty string for a negative code
      When query
        """
        SELECT chr(321) AS a, chr(-1) AS b, length(chr(0)) AS c, ascii(char(8217)) AS d, chr(65.7D) AS e,
          chr('66') AS f, chr(CAST(67 AS DECIMAL(5,1))) AS g, chr(CAST(NULL AS BIGINT)) AS h
        """
      Then query result
        | a | b | c | d  | e | f | g | h    |
        | A |   | 1 | 25 | A | B | C | NULL |
