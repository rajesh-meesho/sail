# SPDX-License-Identifier: Apache-2.0

Feature: like output schema

  @function(nullability)
  Rule: Output schema

    Scenario: a non-null literal input to like yields the schema Spark declares
      When query
        """
        SELECT like('Spark', '_park') AS result
        """
      Then query schema
        """
        root
         |-- result: boolean (nullable = false)
        """

    Scenario: a non-null column input to like yields the schema Spark declares
      When query
        """
        SELECT like(CAST(id AS STRING), '_park') AS result FROM range(3)
        """
      Then query schema
        """
        root
         |-- result: boolean (nullable = false)
        """

    Scenario: a nullable column input to like stays nullable
      When query
        """
        SELECT like(c, '_park') AS result FROM VALUES ('Spark'), (CAST(NULL AS STRING)) AS t(c)
        """
      Then query schema
        """
        root
         |-- result: boolean (nullable = true)
        """

  Rule: Column names

    Scenario: like is named after its operator
      When query
        """
        SELECT s LIKE 'a%', s NOT LIKE 'b%', s LIKE 'a!%' ESCAPE '!'
        FROM VALUES ('a%c'), (CAST(NULL AS STRING)) AS t(s)
        """
      Then query schema
        """
        root
         |-- s LIKE a%: boolean (nullable = true)
         |-- (NOT s LIKE b%): boolean (nullable = true)
         |-- s LIKE a!% ESCAPE '!': boolean (nullable = true)
        """
