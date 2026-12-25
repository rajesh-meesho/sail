# SPDX-License-Identifier: Apache-2.0

Feature: Regular expressions follow java.util.regex

  Rule: Dot and dollar treat every Java line terminator as a line end

    Scenario Outline: Line terminators for '<pattern>' on <input>
      When query
        """
        SELECT <input> RLIKE r'<pattern>' AS result
        """
      Then query result
        | result   |
        | <result> |

      Examples:
        | input                             | pattern  | result |
        | concat('a', char(13), 'b')        | a.b      | false  |
        | concat('a', ' ', 'b')        | a.b      | false  |
        | concat('a', '\u0085', 'b')        | a.b      | false  |
        | concat('a', char(13), 'b')        | (?s)a.b  | true   |
        | concat('a', char(13), char(10))   | a..      | false  |
        | concat('abc', char(10))           | abc$     | true   |
        | concat('abc', char(13), char(10)) | abc$     | true   |
        | concat('abc', char(13))           | abc$     | true   |
        | concat('abc', '\u0085')           | abc$     | true   |
        | concat('abc', char(10), char(10)) | abc$     | false  |
        | concat('abc', char(10))           | abc\\z   | false  |
        | concat('abc', char(10))           | abc\\Z   | true   |
        | concat('a', char(13), char(10))   | (?m)a$   | true   |
        | concat('a', char(13), 'b')        | (?m)a$   | true   |
        | concat('a', char(10), 'b')        | ^b$      | false  |
        | concat('a', char(10), 'b')        | (?m)^b$  | true   |

    Scenario: A dollar before a final line terminator is a match position
      When query
        """
        SELECT
          hex(regexp_replace(concat('abc', char(10)), 'c$', 'X')) AS a,
          hex(regexp_replace(concat('a', char(10)), '$', '!')) AS b,
          hex(regexp_replace(concat('a', char(10), 'b', char(10)), '(?m)$', '!')) AS c,
          regexp_extract(concat('123', char(13), char(10)), '^([0-9]+)$', 1) AS d,
          size(split(concat('a', char(10)), '$')) AS e
        """
      Then query result
        | a        | b        | c              | d   | e |
        | 6162580A | 61210A21 | 61210A62210A21 | 123 | 3 |

  Rule: Predefined and POSIX classes are ASCII unless UNICODE_CHARACTER_CLASS is set

    Scenario Outline: The class '<pattern>' on '<input>'
      When query
        """
        SELECT '<input>' RLIKE r'<pattern>' AS result
        """
      Then query result
        | result   |
        | <result> |

      Examples:
        | input | pattern      | result |
        | ५     | \\d          | false  |
        | ५     | \\D          | true   |
        | क     | \\w          | false  |
        | é     | \\w          | false  |
        | é     | (?U)\\w      | true   |
        | _     | \\w          | true   |
        | क     | \\p{Alpha}   | false  |
        | ५     | \\p{Digit}   | false  |
        | क     | \\p{L}       | true   |
        | क     | \\p{IsDevanagari} | true   |
        | क     | \\p{InDevanagari} | true   |
        | a     | \\p{InDevanagari} | false  |
        | a     | \\p{IsLatin} | true   |
        | é     | \\p{ASCII}   | false  |
        | 5     | [[:digit:]]  | false  |
        | d     | [[:digit:]]  | true   |
        | ~     | [a~~z]       | true   |

    Scenario: Whitespace classes match ASCII whitespace only
      When query
        """
        SELECT
          hex(regexp_replace(concat('a', ' ', ' ', ' ', 'b'), r'\s+', '_')) AS a,
          hex(regexp_replace(concat('a', char(11), 'b', char(28), 'c'), r'\s', '_')) AS b,
          regexp_replace('Rs. ४२.५० only', r'[^\d.]', '') AS c,
          regexp_replace('saree साड़ी 100% cotton', r'\W+', '_') AS d
        """
      Then query result
        | a                | b          | c  | d                |
        | 61C2A05FE2808362 | 615F621C63 | .. | saree_100_cotton |

  Rule: Case-insensitive matching folds ASCII letters unless UNICODE_CASE is set

    Scenario Outline: Case folding of '<pattern>' on '<input>'
      When query
        """
        SELECT '<input>' RLIKE '<pattern>' AS result
        """
      Then query result
        | result   |
        | <result> |

      Examples:
        | input | pattern  | result |
        | ABC   | (?i)abc  | true   |
        | É     | (?i)é    | false  |
        | É     | (?iu)é   | true   |
        | ſ     | (?i)s    | false  |
        | Ab    | (?i:a)b  | true   |
        | AB    | (?i:a)b  | false  |
        | a     | (?-i)A   | false  |

  Rule: A word boundary follows Java's word characters

    Scenario: Spacing combining marks are not word characters
      When query
        """
        SELECT
          regexp_replace('नमस्ते दुनिया', r'\b', '/') = '/नमस्ते/ /दुन/ि/य/ा' AS a,
          regexp_replace('नमस्ते दुनिया', r'\B', '/') = 'न/म/स/्/त/े द/ु/निया/' AS b,
          regexp_replace('é ab_c d1', r'\b', '/') AS c,
          regexp_replace('cat कcat cats', r'\bcat\b', 'X') AS d
        """
      Then query result
        | a    | b    | c                | d           |
        | true | true | /é/ /ab_c/ /d1/ | X कcat cats |

  Rule: A pattern that ends with a dot star and a dollar matches as in Java

    Scenario: The match ends before a final line terminator
      When query
        """
        SELECT
          regexp_replace('https://www.a.com/x', r'^https?://(?:www\.)?([^/]+)/.*$', '$1') AS a,
          hex(regexp_replace(concat('http://c.net/p', char(10)), r'^https?://(?:www\.)?([^/]+)/.*$', '$1')) AS b,
          hex(regexp_replace(concat('http://c.net/p', char(13)), r'^https?://(?:www\.)?([^/]+)/.*$', '<$1>')) AS c,
          hex(regexp_replace(concat('http://b.org/p', char(10), 'q'), r'^https?://(?:www\.)?([^/]+)/.*$', '$1')) AS d,
          regexp_extract('http://e.in/ü€', r'^https?://(?:www\.)?([^/]+)/.*$', 1) AS e,
          'ftp://x/' RLIKE r'^https?://([^/]+)/.*$' AS f,
          concat('http://x/', char(13), char(10)) RLIKE r'^https?://([^/]+)/.*$' AS g,
          concat('http://x/', char(10), char(10)) RLIKE r'^https?://([^/]+)/.*$' AS h
        """
      Then query result
        | a     | b            | c                | d                              | e    | f     | g    | h     |
        | a.com | 632E6E65740A | 3C632E6E65743E0D | 687474703A2F2F622E6F72672F700A71 | e.in | false | true | false |

  Rule: A word boundary is found on rows that contain the rest of the pattern

    Scenario: Rows with and without the word around non-ASCII letters
      When query
        """
        SELECT id, regexp_replace(s, r'\bsaree\b', 'X') = r AS replaced, s RLIKE r'\bsaree\b' AS m
        FROM VALUES (1, 'साड़ी saree', 'साड़ी X'), (2, 'साड़ीsaree', 'साड़ीX'), (3, 'करsaree', 'करsaree'),
                    (4, 'sarees saree', 'sarees X'), (5, 'no match', 'no match') AS t(id, s, r)
        ORDER BY id
        """
      Then query result ordered
        | id | replaced | m     |
        | 1  | true     | true  |
        | 2  | true     | true  |
        | 3  | true     | false |
        | 4  | true     | true  |
        | 5  | true     | false |

  Rule: An empty match may follow a nonempty match

    Scenario: Functions see the empty matches that Matcher.find returns
      When query
        """
        SELECT
          regexp_replace('abc', 'b*', '-') AS a,
          regexp_replace('aaa', 'a*', '-') AS b,
          regexp_replace('a b', r'\s*', '_') AS c,
          regexp_count('abc', 'b*') AS d,
          to_json(regexp_extract_all('abc', 'b*', 0)) AS e,
          to_json(split('abc', 'b*')) AS f,
          to_json(split('a|b|c', '|')) AS g,
          to_json(split('a1b', r'(?=\d)')) AS h
        """
      Then query result
        | a      | b  | c      | d | e              | f                | g                          | h           |
        | -a--c- | -- | _a__b_ | 4 | ["","b","",""] | ["a","","c",""] | ["a","\|","b","\|","c",""] | ["a","1b"] |

  Rule: Replacement strings follow Matcher.appendReplacement

    Scenario Outline: regexp_replace('<input>', '<pattern>', '<replacement>')
      When query
        """
        SELECT regexp_replace('<input>', r'<pattern>', r'<replacement>') AS result
        """
      Then query result
        | result   |
        | <result> |

      Examples:
        | input        | pattern               | replacement | result |
        | abc          | (b)                   | $1x         | abxc   |
        | abc          | (b)                   | $10         | ab0c   |
        | abc          | (b)                   | \\$1        | a$1c   |
        | abc          | b                     | x\\y        | axyc   |
        | abc          | (a)(b)(c)             | $3$2$1      | cba    |
        | hello  world | (.)\\1                | $1          | helo world |
        | a1b2         | (?<=a)1               | X           | aXb2   |
        | a1b2         | (?<!a)\\d             | X           | a1bX   |
        | aaab         | a*+                   | x           | xxbx   |

    Scenario: A named group is referenced by name
      When query
        """
        SELECT regexp_replace('ab12', '(?<letters>[a-z]+)', concat('$', '{letters}!')) AS result
        """
      Then query result
        | result |
        | ab!12  |

    Scenario Outline: An invalid replacement raises an error when a match is replaced
      When query
        """
        SELECT regexp_replace('abc', '<pattern>', '<replacement>') AS result
        """
      Then query error .*

      Examples:
        | pattern | replacement |
        | (b)     | $2          |
        | b       | $           |
        | b       | $$          |

    Scenario: An invalid replacement is not read when nothing matches
      When query
        """
        SELECT regexp_replace('xyz', '(b)', '$2') AS result
        """
      Then query result
        | result |
        | xyz    |

  Rule: A pattern is compiled only for rows whose other arguments are not null

    Scenario: An invalid literal pattern with a null input gives null
      When query
        """
        SELECT
          regexp_replace(NULL, '(', 'x') AS a,
          regexp_extract(CAST(NULL AS STRING), '(', 1) AS b,
          regexp_extract_all(CAST(NULL AS STRING), '(', 1) AS c,
          split(CAST(NULL AS STRING), '(') AS d,
          regexp_count(CAST(NULL AS STRING), '(') AS e
        """
      Then query result
        | a    | b    | c    | d    | e    |
        | NULL | NULL | NULL | NULL | NULL |

    Scenario: str_to_map with a null delimiter gives null
      When query
        """
        SELECT str_to_map(s, ',', CAST(NULL AS STRING)) AS m
        FROM VALUES ('a:1'), ('b:2') AS t(s)
        """
      Then query result
        | m    |
        | NULL |
        | NULL |

  Rule: Counted repeats and back-references compile as in Java

    Scenario: A repeat after a repeat and a reference to a missing group
      When query
        """
        SELECT
          'aaaaaa' RLIKE '^a{2}{3}$' AS a,
          'aa' RLIKE '^a{2}{3}$' AS b,
          'a' RLIKE r'(a)\2' AS c,
          'A' RLIKE r'\101' AS d,
          'aa01' RLIKE r'(a)\101' AS e
        """
      Then query result
        | a     | b    | c     | d     | e    |
        | false | true | false | false | true |

  Rule: Matching starts at the position counted in characters

    Scenario: regexp_replace replaces matches from the position
      When query
        """
        SELECT
          regexp_replace('abcabc', 'b', 'X', 3) AS a,
          regexp_replace('abcabc', 'b', 'X', 7) AS b,
          regexp_replace('😀abab', 'b', 'X', 4) AS c,
          regexp_replace('😀ab', 'b', 'X', 4) AS d,
          regexp_replace('abcabc', '^a', 'X', 4) AS e,
          regexp_instr('😀ab', 'b') AS f
        """
      Then query result
        | a      | b      | c      | d    | e      | f |
        | abcaXc | abcabc | 😀abaX | 😀ab | abcXbc | 3 |

  Rule: Patterns that Java rejects raise errors

    Scenario Outline: RLIKE '<pattern>' raises an error
      When query
        """
        SELECT 'a' RLIKE r'<pattern>' AS result
        """
      Then query error .*

      Examples:
        | pattern    |
        | \\p{Latin} |
        | \\p{InNoSuchBlock} |
        | [a--z]     |
        | a{b        |
        | a{,2}      |
        | [[]        |
        | (?P<n>a)   |
        | a{2,1}     |
        | a{2}*      |
        | \\p{IsEmoji} |
