// SPDX-License-Identifier: Apache-2.0

//! Translation of Java regular expressions (`java.util.regex.Pattern`) to the syntax that the
//! regex crate and fancy-regex share.
//!
//! The translation spells out every construct whose meaning differs between Java and the regex
//! crate: `.`, `\d`, `\w`, `\s` and the POSIX classes are ASCII as in Java, case-insensitive
//! matching folds ASCII letters only unless UNICODE_CASE is set, and literal punctuation is
//! written as hexadecimal escapes. Anchors that Java matches next to line terminators, and word
//! boundaries, are written twice: once for haystacks where they behave as in the regex crate,
//! and once with look-around for fancy-regex.

use super::blocks::block_class;

/// Anchors whose matches depend on the characters of the haystack.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Anchors {
    /// `$` or `\Z` without MULTILINE: also matches before a line terminator that ends the input.
    pub end: bool,
    /// `$` with MULTILINE: matches before `\r`, `\u{85}`, `\u{2028}` and `\u{2029}` too.
    pub line_end: bool,
    /// `^` with MULTILINE: matches after any line terminator, but never at the end of input.
    pub line_start: bool,
    /// `\b` or `\B` without UNICODE_CHARACTER_CLASS: word characters are letters, digits, `_`
    /// and nonspacing marks that follow a letter or digit, which differs from the regex crate
    /// on non-ASCII text only.
    pub word: bool,
}

#[derive(Debug)]
pub(super) struct Translation {
    /// The pattern for haystacks in which the anchors match as in the regex crate.
    pub plain: String,
    /// The pattern with anchors spelled out with look-around, when it differs from `plain`.
    pub exact: Option<String>,
    /// The pattern without the anchors of `exact`, which matches wherever `exact` matches,
    /// when `exact` is set and `plain` needs no fancy-regex.
    pub loose: Option<String>,
    /// For a pattern `^P.*$` without MULTILINE, DOTALL or UNIX_LINES and with no other
    /// anchor that depends on the haystack: `P` as `plain` writes it. Where `P` matches and no
    /// line terminator follows its match, the whole pattern matches the whole input with the
    /// groups of `P`.
    pub prefix: Option<String>,
    /// Whether `plain` uses constructs that only fancy-regex supports.
    pub fancy: bool,
    pub anchors: Anchors,
    /// The number of capturing groups.
    pub groups: usize,
    /// The named capturing groups and their numbers.
    pub names: Vec<(String, usize)>,
}

pub(super) fn translate(pattern: &str) -> Result<Translation, String> {
    let mut translator = Translator {
        chars: unquote(pattern),
        pos: 0,
        flags: Flags::default(),
        plain: String::new(),
        exact: String::new(),
        fancy: false,
        anchors: Anchors::default(),
        groups: 0,
        names: vec![],
        references: vec![],
        loose: String::new(),
        top_atoms: 0,
        top_alternation: false,
        anchored_start: false,
        tail: Tail::Other,
    };
    translator.alternation(0)?;
    if translator.pos < translator.chars.len() {
        return Err("Unmatched closing ')'".to_string());
    }
    let Translator {
        mut plain,
        mut exact,
        mut loose,
        fancy,
        anchors,
        groups,
        names,
        references,
        top_alternation,
        anchored_start,
        tail,
        ..
    } = translator;
    let mut prefix = match tail {
        Tail::DotStarEnd(start)
            if anchored_start
                && !top_alternation
                && !fancy
                && !anchors.word
                && !anchors.line_start
                && !anchors.line_end =>
        {
            Some(plain[..start].to_string())
        }
        _ => None,
    };
    // Java reads a back-reference to a group the pattern does not have as one that never
    // matches; the engines reject it.
    for reference in references.iter().filter(|r| r.group > groups) {
        for text in [&mut plain, &mut exact, &mut loose]
            .into_iter()
            .chain(prefix.as_mut())
        {
            *text = text.replace(&reference.text, NOTHING);
        }
    }
    let exact = (exact != plain).then_some(exact);
    let loose = (exact.is_some() && !fancy).then_some(loose);
    Ok(Translation {
        plain,
        exact,
        loose,
        prefix,
        fancy,
        anchors,
        groups,
        names,
    })
}

/// The pattern as characters, each marked if it was quoted by `\Q` and `\E`.
fn unquote(pattern: &str) -> Vec<(char, bool)> {
    let chars = pattern.chars().collect::<Vec<_>>();
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        match (chars[i], chars.get(i + 1)) {
            ('\\', Some('Q')) => {
                i += 2;
                while i < chars.len() {
                    if chars[i] == '\\' && chars.get(i + 1) == Some(&'E') {
                        i += 2;
                        break;
                    }
                    out.push((chars[i], true));
                    i += 1;
                }
            }
            ('\\', Some(next)) => {
                out.push(('\\', false));
                out.push((*next, false));
                i += 2;
            }
            (c, _) => {
                out.push((c, false));
                i += 1;
            }
        }
    }
    out
}

#[derive(Debug, Default, Clone, Copy)]
struct Flags {
    case_insensitive: bool,
    unix_lines: bool,
    multiline: bool,
    dotall: bool,
    unicode_case: bool,
    comments: bool,
    unicode_class: bool,
}

const LINE_TERMINATORS: &str = r"\n\r\x{85}\x{2028}\x{2029}";
const ASCII_SPACE: &str = r"\t\n\x{0B}\x{0C}\r\x{20}";
const ASCII_WORD: &str = "a-zA-Z_0-9";
const HORIZONTAL_SPACE: &str =
    r"\x{20}\t\x{A0}\x{1680}\x{180E}\x{2000}-\x{200A}\x{202F}\x{205F}\x{3000}";
const VERTICAL_SPACE: &str = r"\n\x{0B}\x{0C}\r\x{85}\x{2028}\x{2029}";
const UNICODE_WORD: &str = r"\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control}";
/// Java's `\b`: the three cases are a letter or digit before the position, possibly followed by
/// nonspacing marks; an underscore before it; and neither.
const WORD_BOUNDARY: &str = concat!(
    r"(?:(?<=[\p{L}\p{Nd}]\p{Mn}*)(?![\p{L}\p{Nd}_\p{Mn}])",
    r"|(?<=_)(?![\p{L}\p{Nd}_])",
    r"|(?<![\p{L}\p{Nd}]\p{Mn}*)(?<!_)(?=[\p{L}\p{Nd}_]))",
);
const NOT_WORD_BOUNDARY: &str = concat!(
    r"(?:(?<=[\p{L}\p{Nd}]\p{Mn}*)(?=[\p{L}\p{Nd}_\p{Mn}])",
    r"|(?<=_)(?=[\p{L}\p{Nd}_])",
    r"|(?<![\p{L}\p{Nd}]\p{Mn}*)(?<!_)(?![\p{L}\p{Nd}_]))",
);

struct Translator {
    chars: Vec<(char, bool)>,
    pos: usize,
    flags: Flags,
    plain: String,
    exact: String,
    fancy: bool,
    anchors: Anchors,
    groups: usize,
    names: Vec<(String, usize)>,
    references: Vec<Reference>,
    loose: String,
    /// The number of atoms read at the top level of the pattern.
    top_atoms: usize,
    top_alternation: bool,
    /// Whether the pattern starts with `^` without MULTILINE.
    anchored_start: bool,
    tail: Tail,
}

/// What the top-level atoms read so far end with.
enum Tail {
    /// A greedy `.` repeated with `*`, without DOTALL or UNIX_LINES, written to `plain` from
    /// this position.
    DotStar(usize),
    /// Such a `.*` followed by `$` without MULTILINE, the only end anchor of the pattern.
    DotStarEnd(usize),
    Other,
}

/// A numbered back-reference and the text it was translated to.
struct Reference {
    group: usize,
    text: String,
}

/// A class that matches no character.
const NOTHING: &str = r"[^\x{0}-\x{10FFFF}]";

impl Translator {
    fn emit(&mut self, text: &str) {
        self.plain.push_str(text);
        self.exact.push_str(text);
        self.loose.push_str(text);
    }

    /// Writes an anchor whose matches depend on the haystack. `loose` gets an empty group,
    /// which matches everywhere and keeps a quantifier that follows applied to nothing.
    fn emit_anchor(&mut self, plain: &str, exact: &str) {
        self.plain.push_str(plain);
        self.exact.push_str(exact);
        self.loose.push_str("(?:)");
    }

    fn peek(&self) -> Option<(char, bool)> {
        self.chars.get(self.pos).copied()
    }

    fn peek_is(&self, c: char) -> bool {
        self.peek() == Some((c, false))
    }

    fn next(&mut self) -> Option<(char, bool)> {
        let next = self.peek();
        if next.is_some() {
            self.pos += 1;
        }
        next
    }

    /// Skips whitespace and comments in COMMENTS mode.
    fn skip_comments(&mut self) {
        if !self.flags.comments {
            return;
        }
        while let Some((c, false)) = self.peek() {
            if matches!(c, ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r') {
                self.pos += 1;
            } else if c == '#' {
                while let Some((c, _)) = self.next() {
                    if self.is_line_terminator(c) {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn is_line_terminator(&self, c: char) -> bool {
        if self.flags.unix_lines {
            c == '\n'
        } else {
            matches!(c, '\n' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}')
        }
    }

    fn alternation(&mut self, depth: usize) -> Result<(), String> {
        self.sequence(depth)?;
        while self.peek_is('|') {
            self.top_alternation |= depth == 0;
            self.pos += 1;
            self.emit("|");
            self.sequence(depth)?;
        }
        Ok(())
    }

    fn sequence(&mut self, depth: usize) -> Result<(), String> {
        loop {
            self.skip_comments();
            match self.peek() {
                None | Some(('|', false)) => return Ok(()),
                Some((')', false)) if depth > 0 => return Ok(()),
                Some((')', false)) => return Err("Unmatched closing ')'".to_string()),
                _ => {}
            }
            let atom = self.peek();
            let start = self.plain.len();
            let had_end = self.anchors.end;
            let quantifiable = self.atom(depth)?;
            let quantifier = self.plain.len();
            self.quantifier(quantifiable)?;
            if depth == 0 {
                self.track_tail(atom, start, quantifier, had_end);
            }
        }
    }

    /// Follows whether the top-level atoms start with `^` and end with `.*$`.
    fn track_tail(
        &mut self,
        atom: Option<(char, bool)>,
        start: usize,
        quantifier: usize,
        had_end: bool,
    ) {
        let first = self.top_atoms == 0;
        self.top_atoms += 1;
        let quantifier = &self.plain[quantifier..];
        let Flags {
            multiline,
            dotall,
            unix_lines,
            ..
        } = self.flags;
        self.tail = match atom {
            Some(('^', false)) if first && !multiline && quantifier.is_empty() => {
                self.anchored_start = true;
                Tail::Other
            }
            Some(('.', false)) if !dotall && !unix_lines && quantifier == "*" => {
                Tail::DotStar(start)
            }
            Some(('$', false))
                if !multiline && !unix_lines && !had_end && quantifier.is_empty() =>
            {
                match self.tail {
                    Tail::DotStar(start) => Tail::DotStarEnd(start),
                    _ => Tail::Other,
                }
            }
            _ => Tail::Other,
        };
    }

    /// Translates one atom and returns whether a quantifier may follow it.
    fn atom(&mut self, depth: usize) -> Result<bool, String> {
        let Some((c, quoted)) = self.next() else {
            return Err("Unexpected end of pattern".to_string());
        };
        if quoted {
            self.literal(c);
            return Ok(true);
        }
        match c {
            '(' => self.group(depth),
            '[' => {
                let class = self.class()?;
                self.emit_class(&class);
                Ok(true)
            }
            '.' => {
                if self.flags.dotall {
                    self.emit("(?s:.)");
                } else if self.flags.unix_lines {
                    self.emit(r"[^\n]");
                } else {
                    self.emit(&format!("[^{LINE_TERMINATORS}]"));
                }
                Ok(true)
            }
            '^' => {
                self.caret();
                Ok(true)
            }
            '$' => {
                if self.flags.multiline {
                    self.line_end();
                } else {
                    self.end();
                }
                Ok(true)
            }
            '\\' => self.escape(),
            '*' | '+' | '?' => Err(format!("Dangling meta character '{c}'")),
            '{' => {
                // Java repeats an empty atom here, as in `{2}a` or the second bound of `a{2}{3}`,
                // which matches the empty string.
                self.bounds()?;
                self.skip_comments();
                if self.peek_is('?') || self.peek_is('+') {
                    self.pos += 1;
                }
                Ok(false)
            }
            _ => {
                self.literal(c);
                Ok(true)
            }
        }
    }

    fn caret(&mut self) {
        if !self.flags.multiline {
            self.emit("^");
            return;
        }
        self.anchors.line_start = true;
        if self.flags.unix_lines {
            self.emit_anchor("(?m:^)", r"(?:(?!\z)(?:\A|(?<=\n)))");
        } else {
            self.emit_anchor(
                "(?m:^)",
                r"(?:(?!\z)(?:\A|(?<=[\n\x{85}\x{2028}\x{2029}])|(?<=\r)(?!\n)))",
            );
        }
    }

    /// `$` without MULTILINE, and `\Z`.
    fn end(&mut self) {
        self.anchors.end = true;
        if self.flags.unix_lines {
            self.emit_anchor(r"\z", r"(?:\z|(?=\n\z))");
        } else {
            self.emit_anchor(
                r"\z",
                r"(?:\z|(?=\r\n\z)|(?<!\r)(?=\n\z)|(?=[\r\x{85}\x{2028}\x{2029}]\z))",
            );
        }
    }

    /// `$` with MULTILINE.
    fn line_end(&mut self) {
        if self.flags.unix_lines {
            self.emit("(?m:$)");
        } else {
            self.anchors.line_end = true;
            self.emit_anchor(
                "(?m:$)",
                r"(?:\z|(?<!\r)(?=\n)|(?=[\r\x{85}\x{2028}\x{2029}]))",
            );
        }
    }

    /// Translates the quantifier after an atom. After an atom that takes none, the next atom
    /// reads what follows.
    fn quantifier(&mut self, quantifiable: bool) -> Result<(), String> {
        if !quantifiable {
            return Ok(());
        }
        self.skip_comments();
        let quantifier = match self.peek() {
            Some((c @ ('?' | '*' | '+'), false)) => {
                self.pos += 1;
                c.to_string()
            }
            Some(('{', false)) => {
                self.pos += 1;
                self.bounds()?
            }
            _ => return Ok(()),
        };
        self.emit(&quantifier);
        self.skip_comments();
        if self.peek_is('?') {
            self.pos += 1;
            self.emit("?");
        } else if self.peek_is('+') {
            self.pos += 1;
            self.fancy = true;
            self.emit("+");
        }
        Ok(())
    }

    /// Reads the bounds of a `{n}`, `{n,}` or `{n,m}` quantifier after its `{`.
    fn bounds(&mut self) -> Result<String, String> {
        let minimum = self
            .number()
            .ok_or_else(|| "Illegal repetition".to_string())?;
        let maximum = if self.peek_is(',') {
            self.pos += 1;
            if self.peek_is('}') {
                None
            } else {
                Some(
                    self.number()
                        .ok_or_else(|| "Unclosed counted closure".to_string())?,
                )
            }
        } else {
            Some(minimum)
        };
        if !self.peek_is('}') {
            return Err("Unclosed counted closure".to_string());
        }
        self.pos += 1;
        match maximum {
            Some(maximum) if maximum < minimum => Err("Illegal repetition range".to_string()),
            Some(maximum) if maximum == minimum => Ok(format!("{{{minimum}}}")),
            Some(maximum) => Ok(format!("{{{minimum},{maximum}}}")),
            None => Ok(format!("{{{minimum},}}")),
        }
    }

    fn number(&mut self) -> Option<u32> {
        let start = self.pos;
        let mut value = 0u32;
        while let Some((c, false)) = self.peek() {
            let Some(digit) = c.to_digit(10) else {
                break;
            };
            value = value.checked_mul(10)?.checked_add(digit)?;
            self.pos += 1;
        }
        (self.pos > start).then_some(value)
    }

    /// Translates a group after its `(` and returns whether a quantifier may follow it.
    fn group(&mut self, depth: usize) -> Result<bool, String> {
        let saved = self.flags;
        if self.peek_is('?') {
            self.pos += 1;
            match self.next() {
                Some((':', false)) => self.emit("(?:"),
                Some(('=', false)) => {
                    self.fancy = true;
                    self.emit("(?=");
                }
                Some(('!', false)) => {
                    self.fancy = true;
                    self.emit("(?!");
                }
                Some(('>', false)) => {
                    self.fancy = true;
                    self.emit("(?>");
                }
                Some(('<', false)) if self.peek_is('=') || self.peek_is('!') => {
                    let (c, _) = self.next().unwrap_or(('=', false));
                    self.fancy = true;
                    self.emit(&format!("(?<{c}"));
                }
                Some(('<', false)) => {
                    let name = self.group_name()?;
                    if self.names.iter().any(|(n, _)| *n == name) {
                        return Err(format!("Named capturing group <{name}> is already defined"));
                    }
                    self.groups += 1;
                    self.names.push((name.clone(), self.groups));
                    self.emit(&format!("(?<{name}>"));
                }
                Some((c, false)) if is_flag(c) || c == '-' => {
                    self.pos -= 1;
                    self.inline_flags()?;
                    match self.next() {
                        Some((')', false)) => return Ok(false),
                        Some((':', false)) => self.emit("(?:"),
                        _ => return Err("Unknown inline modifier".to_string()),
                    }
                }
                _ => return Err("Unknown inline modifier".to_string()),
            }
        } else {
            self.groups += 1;
            self.emit("(");
        }
        self.alternation(depth + 1)?;
        if !self.peek_is(')') {
            return Err("Unclosed group".to_string());
        }
        self.pos += 1;
        self.emit(")");
        self.flags = saved;
        Ok(true)
    }

    fn group_name(&mut self) -> Result<String, String> {
        let mut name = String::new();
        while let Some((c, false)) = self.next() {
            if c == '>' {
                break;
            }
            if !(c.is_ascii_alphabetic() || (!name.is_empty() && c.is_ascii_digit())) {
                return Err(
                    "named capturing group is missing trailing '>' or has an invalid name"
                        .to_string(),
                );
            }
            name.push(c);
        }
        if name.is_empty() {
            return Err("capturing group name does not start with a Latin letter".to_string());
        }
        Ok(name)
    }

    fn inline_flags(&mut self) -> Result<(), String> {
        let mut on = true;
        while let Some((c, false)) = self.peek() {
            if c == '-' {
                on = false;
            } else if is_flag(c) {
                let flags = &mut self.flags;
                match c {
                    'i' => flags.case_insensitive = on,
                    'd' => flags.unix_lines = on,
                    'm' => flags.multiline = on,
                    's' => flags.dotall = on,
                    'u' => flags.unicode_case = on,
                    'x' => flags.comments = on,
                    _ => {
                        flags.unicode_class = on;
                        flags.unicode_case = on;
                    }
                }
            } else {
                break;
            }
            self.pos += 1;
        }
        Ok(())
    }

    fn escape(&mut self) -> Result<bool, String> {
        let Some((c, _)) = self.next() else {
            return Err("Unexpected internal error".to_string());
        };
        match c {
            '1'..='9' => {
                self.back_reference(c);
                Ok(true)
            }
            'A' => {
                self.emit(r"\A");
                Ok(true)
            }
            'z' => {
                self.emit(r"\z");
                Ok(true)
            }
            'Z' => {
                self.end();
                Ok(true)
            }
            'b' if self.peek_is('{') => Err("\\b{g} is not supported".to_string()),
            'b' | 'B' => {
                let (plain, exact) = if c == 'b' {
                    (r"\b", WORD_BOUNDARY)
                } else {
                    (r"\B", NOT_WORD_BOUNDARY)
                };
                if self.flags.unicode_class {
                    self.emit(plain);
                } else {
                    self.anchors.word = true;
                    self.emit_anchor(plain, exact);
                }
                Ok(true)
            }
            'R' => {
                self.emit(&format!(r"(?:\r\n|[{VERTICAL_SPACE}])"));
                Ok(true)
            }
            'k' => {
                if !self.peek_is('<') {
                    return Err("\\k is not followed by '<' for named capturing group".to_string());
                }
                self.pos += 1;
                let name = self.group_name()?;
                if !self.names.iter().any(|(n, _)| *n == name) {
                    return Err(format!("named capturing group <{name}> does not exist"));
                }
                self.fancy = true;
                if self.flags.case_insensitive {
                    self.emit(&format!(r"(?i:\k<{name}>)"));
                } else {
                    self.emit(&format!(r"(?:\k<{name}>)"));
                }
                Ok(true)
            }
            'G' | 'X' | 'N' => Err(format!("\\{c} is not supported")),
            _ => {
                match self.escaped(c)? {
                    Escaped::Char(c) => self.literal(c),
                    Escaped::Class(class) => self.emit_class(&class),
                }
                Ok(true)
            }
        }
    }

    fn back_reference(&mut self, first: char) {
        let mut group = first.to_digit(10).unwrap_or(0) as usize;
        while let Some((c, false)) = self.peek() {
            let Some(digit) = c.to_digit(10) else {
                break;
            };
            let next = group * 10 + digit as usize;
            if next > self.groups {
                break;
            }
            group = next;
            self.pos += 1;
        }
        self.fancy = true;
        let text = if self.flags.case_insensitive {
            format!(r"(?i:\{group})")
        } else {
            format!(r"(?:\{group})")
        };
        self.emit(&text);
        self.references.push(Reference { group, text });
    }

    /// Translates an escape that stands for a character or a class, after its backslash.
    fn escaped(&mut self, c: char) -> Result<Escaped, String> {
        let unicode = self.flags.unicode_class;
        let class = |positive: &str, negated: bool| {
            Escaped::Class(if negated {
                format!("[^{positive}]")
            } else {
                format!("[{positive}]")
            })
        };
        Ok(match c {
            '0' => Escaped::Char(self.octal()?),
            'd' | 'D' if unicode => class(r"\p{Nd}", c == 'D'),
            'd' | 'D' => class("0-9", c == 'D'),
            'w' | 'W' if unicode => class(UNICODE_WORD, c == 'W'),
            'w' | 'W' => class(ASCII_WORD, c == 'W'),
            's' | 'S' if unicode => class(r"\p{White_Space}", c == 'S'),
            's' | 'S' => class(ASCII_SPACE, c == 'S'),
            'h' | 'H' => class(HORIZONTAL_SPACE, c == 'H'),
            'v' | 'V' => class(VERTICAL_SPACE, c == 'V'),
            'p' | 'P' => {
                let class = self.property()?;
                Escaped::Class(if c == 'P' {
                    format!("[^{class}]")
                } else {
                    class
                })
            }
            'a' => Escaped::Char('\x07'),
            'e' => Escaped::Char('\x1B'),
            'f' => Escaped::Char('\x0C'),
            'n' => Escaped::Char('\n'),
            'r' => Escaped::Char('\r'),
            't' => Escaped::Char('\t'),
            'c' => {
                let Some((c, _)) = self.next() else {
                    return Err("Illegal control escape sequence".to_string());
                };
                Escaped::Char(
                    char::from_u32(c as u32 ^ 64)
                        .ok_or_else(|| "Illegal control escape sequence".to_string())?,
                )
            }
            'x' => Escaped::Char(self.hexadecimal()?),
            'u' => Escaped::Char(self.unicode_escape()?),
            c if c.is_ascii_alphanumeric() => {
                return Err("Illegal/unsupported escape sequence".to_string());
            }
            c => Escaped::Char(c),
        })
    }

    fn octal(&mut self) -> Result<char, String> {
        let digit = |t: &Self| match t.peek() {
            Some((c @ '0'..='7', false)) => c.to_digit(8),
            _ => None,
        };
        let Some(first) = digit(self) else {
            return Err("Illegal octal escape sequence".to_string());
        };
        self.pos += 1;
        let mut value = first;
        if let Some(second) = digit(self) {
            self.pos += 1;
            value = value * 8 + second;
            if first <= 3
                && let Some(third) = digit(self)
            {
                self.pos += 1;
                value = value * 8 + third;
            }
        }
        char::from_u32(value).ok_or_else(|| "Illegal octal escape sequence".to_string())
    }

    fn hex_digits(&mut self, count: usize) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            let (c, false) = self.peek()? else {
                return None;
            };
            value = value * 16 + c.to_digit(16)?;
            self.pos += 1;
        }
        Some(value)
    }

    fn hexadecimal(&mut self) -> Result<char, String> {
        let error = || "Illegal hexadecimal escape sequence".to_string();
        if self.peek_is('{') {
            self.pos += 1;
            let mut value = 0u32;
            let mut digits = 0;
            while let Some((c, false)) = self.peek() {
                if c == '}' {
                    break;
                }
                value = value
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(c.to_digit(16)?))
                    .ok_or_else(error)?;
                digits += 1;
                self.pos += 1;
            }
            if digits == 0 || !self.peek_is('}') {
                return Err(error());
            }
            self.pos += 1;
            return char::from_u32(value)
                .ok_or_else(|| "Hexadecimal codepoint is too big".to_string());
        }
        self.hex_digits(2)
            .and_then(char::from_u32)
            .ok_or_else(error)
    }

    fn unicode_escape(&mut self) -> Result<char, String> {
        let error = || "Illegal Unicode escape sequence".to_string();
        let high = self.hex_digits(4).ok_or_else(error)?;
        if (0xD800..0xDC00).contains(&high)
            && self.chars.get(self.pos) == Some(&('\\', false))
            && self.chars.get(self.pos + 1) == Some(&('u', false))
        {
            let saved = self.pos;
            self.pos += 2;
            if let Some(low @ 0xDC00..0xE000) = self.hex_digits(4) {
                let code = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00);
                return char::from_u32(code).ok_or_else(error);
            }
            self.pos = saved;
        }
        char::from_u32(high).ok_or_else(error)
    }

    /// Reads the name of a `\p` or `\P` property and returns its class.
    fn property(&mut self) -> Result<String, String> {
        let name = if self.peek_is('{') {
            self.pos += 1;
            let mut name = String::new();
            loop {
                match self.next() {
                    Some(('}', false)) => break,
                    Some((c, _)) => name.push(c),
                    None => return Err("Unclosed character family".to_string()),
                }
            }
            name
        } else {
            match self.next() {
                Some((c, _)) => c.to_string(),
                None => return Err("Illegal character family escape".to_string()),
            }
        };
        if name.is_empty() {
            return Err("Empty character family".to_string());
        }
        property_class(&name, self.flags)
    }

    fn literal(&mut self, c: char) {
        let text = if self.flags.case_insensitive && self.flags.unicode_case && has_case(c) {
            format!("(?i:{})", escape_char(c))
        } else if self.flags.case_insensitive && c.is_ascii_alphabetic() {
            format!("[{}{}]", c.to_ascii_lowercase(), c.to_ascii_uppercase())
        } else {
            escape_char(c)
        };
        self.emit(&text);
    }

    fn emit_class(&mut self, class: &str) {
        if self.flags.case_insensitive && self.flags.unicode_case {
            self.emit(&format!("(?i:{class})"));
        } else {
            self.emit(class);
        }
    }

    /// Translates a character class after its `[`.
    fn class(&mut self) -> Result<String, String> {
        let mut out = String::from("[");
        if self.peek_is('^') {
            self.pos += 1;
            out.push('^');
        }
        let mut first = true;
        loop {
            self.skip_comments();
            let Some((c, quoted)) = self.next() else {
                return Err("Unclosed character class".to_string());
            };
            if !quoted {
                match c {
                    ']' if !first => {
                        if out.ends_with("&&") {
                            out.truncate(out.len() - 2);
                        }
                        break;
                    }
                    '[' => {
                        let nested = self.class()?;
                        out.push_str(&nested);
                        first = false;
                        continue;
                    }
                    '&' if self.peek_is('&') => {
                        self.pos += 1;
                        if !first && !out.ends_with("&&") {
                            out.push_str("&&");
                        }
                        continue;
                    }
                    '\\' => {
                        let Some((e, _)) = self.next() else {
                            return Err("Unclosed character class".to_string());
                        };
                        if matches!(
                            e,
                            '1'..='9' | 'A' | 'b' | 'B' | 'z' | 'Z' | 'G' | 'R' | 'X' | 'k' | 'N'
                        ) {
                            return Err("Illegal/unsupported escape sequence".to_string());
                        }
                        match self.escaped(e)? {
                            Escaped::Char(c) => self.class_char(c, &mut out)?,
                            Escaped::Class(class) => out.push_str(&class),
                        }
                        first = false;
                        continue;
                    }
                    _ => {}
                }
            }
            self.class_char(c, &mut out)?;
            first = false;
        }
        out.push(']');
        Ok(out)
    }

    /// Adds a character, or a range that starts with it, to a class.
    fn class_char(&mut self, low: char, out: &mut String) -> Result<(), String> {
        let is_range = self.peek_is('-')
            && !matches!(
                self.chars.get(self.pos + 1),
                Some((']' | '[', false)) | None
            );
        if !is_range {
            self.class_range(low, low, out);
            return Ok(());
        }
        self.pos += 1;
        let high = match self.next() {
            Some(('\\', false)) => {
                let Some((e, _)) = self.next() else {
                    return Err("Unclosed character class".to_string());
                };
                match self.escaped(e)? {
                    Escaped::Char(c) => c,
                    Escaped::Class(_) => return Err("Illegal character range".to_string()),
                }
            }
            Some((c, _)) => c,
            None => return Err("Unclosed character class".to_string()),
        };
        if high < low {
            return Err("Illegal character range".to_string());
        }
        self.class_range(low, high, out);
        Ok(())
    }

    fn class_range(&self, low: char, high: char, out: &mut String) {
        push_range(low, high, out);
        if self.flags.case_insensitive && !self.flags.unicode_case {
            for (from, to, shift) in [('a', 'z', -32i32), ('A', 'Z', 32)] {
                let start = low.max(from);
                let end = high.min(to);
                if start <= end {
                    let shifted = |c: char| char::from_u32((c as i32 + shift) as u32).unwrap_or(c);
                    push_range(shifted(start), shifted(end), out);
                }
            }
        }
    }
}

enum Escaped {
    Char(char),
    Class(String),
}

fn is_flag(c: char) -> bool {
    matches!(c, 'i' | 'd' | 'm' | 's' | 'u' | 'x' | 'U')
}

fn has_case(c: char) -> bool {
    c.to_lowercase().ne(std::iter::once(c)) || c.to_uppercase().ne(std::iter::once(c))
}

/// A character as a literal in both engines: ASCII punctuation, whitespace and control
/// characters are written as hexadecimal escapes.
fn escape_char(c: char) -> String {
    if c.is_ascii_alphanumeric() || !c.is_ascii() {
        c.to_string()
    } else {
        format!(r"\x{{{:X}}}", c as u32)
    }
}

fn push_range(low: char, high: char, out: &mut String) {
    out.push_str(&escape_char(low));
    if high != low {
        out.push('-');
        out.push_str(&escape_char(high));
    }
}

/// The class for a `\p` property name, looked up in the order `Pattern` uses.
fn property_class(name: &str, flags: Flags) -> Result<String, String> {
    let folds = flags.case_insensitive;
    let unknown = || format!("Unknown character property name {{{name}}}");
    if let Some((key, value)) = name.split_once('=') {
        return match key.to_ascii_lowercase().as_str() {
            "gc" | "general_category" => property(value, folds),
            "sc" | "script" => script(value),
            "blk" | "block" => block_class(value),
            _ => None,
        }
        .ok_or_else(unknown);
    }
    let class = if let Some(rest) = name.strip_prefix("In") {
        block_class(rest)
    } else if let Some(rest) = name.strip_prefix("Is") {
        unicode_property(&rest.to_ascii_uppercase(), folds)
            .or_else(|| property(rest, folds))
            .or_else(|| script(rest))
    } else {
        flags
            .unicode_class
            .then(|| unicode_posix_class(&name.to_ascii_uppercase(), folds))
            .flatten()
            .or_else(|| property(name, folds))
    };
    class.ok_or_else(unknown)
}

fn script(name: &str) -> Option<String> {
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then(|| format!(r"\p{{sc={name}}}"))
}

const CASED: &str = r"[\p{Lowercase}\p{Uppercase}\p{Lt}]";

/// General categories, the ASCII POSIX classes and the `java.lang.Character` classes.
fn property(name: &str, folds: bool) -> Option<String> {
    const CATEGORIES: [&str; 34] = [
        "Cn", "Lm", "Lo", "Mn", "Me", "Mc", "Nd", "Nl", "No", "Zs", "Zl", "Zp", "Cc", "Cf", "Co",
        "Cs", "Pd", "Ps", "Pe", "Pc", "Po", "Sm", "Sc", "Sk", "So", "Pi", "Pf", "L", "M", "N", "Z",
        "C", "P", "S",
    ];
    let class = match name {
        "Lu" | "Ll" | "Lt" if folds => r"[\p{Lu}\p{Ll}\p{Lt}]",
        "Lu" | "Ll" | "Lt" | "LC" => return Some(format!(r"\p{{{name}}}")),
        _ if CATEGORIES.contains(&name) => return Some(format!(r"\p{{{name}}}")),
        "LD" => r"[\p{L}\p{Nd}]",
        "L1" => r"[\x{0}-\x{FF}]",
        "all" => r"[\x{0}-\x{10FFFF}]",
        "ASCII" => r"[\x{0}-\x{7F}]",
        "Alnum" => "[a-zA-Z0-9]",
        "Alpha" => "[a-zA-Z]",
        "Blank" => r"[\x{20}\t]",
        "Cntrl" => r"[\x{0}-\x{1F}\x{7F}]",
        "Digit" => "[0-9]",
        "Graph" => r"[\x{21}-\x{7E}]",
        "Lower" | "Upper" if folds => "[a-zA-Z]",
        "Lower" => "[a-z]",
        "Upper" => "[A-Z]",
        "Print" => r"[\x{20}-\x{7E}]",
        "Punct" => r"[\x{21}-\x{2F}\x{3A}-\x{40}\x{5B}-\x{60}\x{7B}-\x{7E}]",
        "Space" => r"[\t\n\x{0B}\x{0C}\r\x{20}]",
        "XDigit" => "[0-9a-fA-F]",
        "javaLowerCase" | "javaUpperCase" | "javaTitleCase" if folds => CASED,
        "javaLowerCase" => r"\p{Lowercase}",
        "javaUpperCase" => r"\p{Uppercase}",
        "javaTitleCase" => r"\p{Lt}",
        "javaDigit" => r"\p{Nd}",
        "javaDefined" => r"[^\p{Cn}]",
        "javaLetter" => r"\p{L}",
        "javaLetterOrDigit" => r"[\p{L}\p{Nd}]",
        "javaAlphabetic" => r"\p{Alphabetic}",
        "javaIdeographic" => r"\p{Ideographic}",
        "javaSpaceChar" => r"\p{Z}",
        "javaWhitespace" => r"[\t\n\x{0B}\x{0C}\r\x{1C}-\x{1F}[\p{Z}&&[^\x{A0}\x{2007}\x{202F}]]]",
        "javaISOControl" => r"[\x{0}-\x{1F}\x{7F}-\x{9F}]",
        "javaMirrored" => r"\p{Bidi_Mirrored}",
        "javaIdentifierIgnorable" => r"[\x{0}-\x{8}\x{E}-\x{1B}\x{7F}-\x{9F}\p{Cf}]",
        "javaJavaIdentifierStart" => r"[\p{L}\p{Nl}\p{Sc}\p{Pc}]",
        "javaJavaIdentifierPart" => {
            r"[\p{L}\p{Nl}\p{Sc}\p{Pc}\p{Nd}\p{Mn}\p{Mc}\x{0}-\x{8}\x{E}-\x{1B}\x{7F}-\x{9F}\p{Cf}]"
        }
        "javaUnicodeIdentifierStart" => r"\p{ID_Start}",
        "javaUnicodeIdentifierPart" => {
            r"[\p{ID_Continue}\x{0}-\x{8}\x{E}-\x{1B}\x{7F}-\x{9F}\p{Cf}]"
        }
        _ => return None,
    };
    Some(class.to_string())
}

/// The POSIX classes as UNICODE_CHARACTER_CLASS defines them, by upper-case name.
fn unicode_posix_class(name: &str, folds: bool) -> Option<String> {
    let class = match name {
        "LOWER" | "UPPER" if folds => CASED,
        "ALPHA" => r"\p{Alphabetic}",
        "LOWER" => r"\p{Lowercase}",
        "UPPER" => r"\p{Uppercase}",
        "SPACE" => r"\p{White_Space}",
        "PUNCT" => r"\p{P}",
        "XDIGIT" => r"[\p{Nd}\p{Hex_Digit}]",
        "ALNUM" => r"[\p{Alphabetic}\p{Nd}]",
        "CNTRL" => r"\p{Cc}",
        "DIGIT" => r"\p{Nd}",
        "BLANK" => r"[\p{Zs}\t]",
        "GRAPH" => r"[^\p{Z}\p{Cc}\p{Cs}\p{Cn}]",
        "PRINT" => r"[[^\p{Z}\p{Cc}\p{Cs}\p{Cn}]\p{Zs}]",
        _ => return None,
    };
    Some(class.to_string())
}

/// The binary properties and POSIX classes that Java names with an `Is` prefix, by upper-case
/// name.
fn unicode_property(name: &str, folds: bool) -> Option<String> {
    let class = match name {
        "LOWERCASE" | "UPPERCASE" | "TITLECASE" if folds => CASED,
        "ALPHABETIC" => r"\p{Alphabetic}",
        "ASSIGNED" => r"[^\p{Cn}]",
        "CONTROL" => r"\p{Cc}",
        "HEX_DIGIT" | "HEXDIGIT" => r"[\p{Nd}\p{Hex_Digit}]",
        "IDEOGRAPHIC" => r"\p{Ideographic}",
        "JOIN_CONTROL" | "JOINCONTROL" => r"\p{Join_Control}",
        "LETTER" => r"\p{L}",
        "LOWERCASE" => r"\p{Lowercase}",
        "NONCHARACTER_CODE_POINT" | "NONCHARACTERCODEPOINT" => r"\p{Noncharacter_Code_Point}",
        "TITLECASE" => r"\p{Lt}",
        "PUNCTUATION" => r"\p{P}",
        "UPPERCASE" => r"\p{Uppercase}",
        "WHITE_SPACE" | "WHITESPACE" => r"\p{White_Space}",
        "WORD" => return Some(format!("[{UNICODE_WORD}]")),
        _ => return unicode_posix_class(name, folds),
    };
    Some(class.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(pattern: &str) -> String {
        match translate(pattern) {
            Ok(translation) => translation.plain,
            Err(e) => format!("error: {e}"),
        }
    }

    #[test]
    fn translates_java_classes_and_literals() {
        assert_eq!(plain(r"\d+"), "[0-9]+");
        assert_eq!(plain(r"[^\d.]"), r"[^[0-9]\x{2E}]");
        assert_eq!(plain("a.b"), r"a[^\n\r\x{85}\x{2028}\x{2029}]b");
        assert_eq!(plain("(?s)a.b"), "a(?s:.)b");
        assert_eq!(plain("(?i)ab"), "[aA][bB]");
        assert_eq!(plain("(?i)é"), "é");
        assert_eq!(plain("(?iu)é"), "(?i:é)");
        assert_eq!(plain("(?i)[a-c]"), "[a-cA-C]");
        assert_eq!(plain(r"\Qa.b\E."), r"a\x{2E}b[^\n\r\x{85}\x{2028}\x{2029}]");
        assert_eq!(plain("[[:digit:]]"), r"[[\x{3A}digit\x{3A}]]");
        assert_eq!(plain(r"a\<b"), r"a\x{3C}b");
        assert_eq!(plain("[a~~z]"), r"[a\x{7E}\x{7E}z]");
        assert_eq!(plain(r"\p{Alpha}"), "[a-zA-Z]");
        assert_eq!(plain(r"\P{L}"), r"[^\p{L}]");
        assert_eq!(plain(r"\x41\u0042\0103"), "ABC");
        assert_eq!(plain(r"\uD83D\uDE00"), "😀");
        assert_eq!(plain("(?x) a b # c\n d"), "abd");
    }

    #[test]
    fn spells_out_anchors_for_line_terminators() -> Result<(), String> {
        let translation = translate("^a$")?;
        assert_eq!(translation.plain, r"^a\z");
        assert!(translation.anchors.end);
        assert!(translation.exact.is_some());
        assert!(!translation.fancy);
        let translation = translate("(?m)^a$")?;
        assert_eq!(translation.plain, "(?m:^)a(?m:$)");
        assert!(translation.anchors.line_start && translation.anchors.line_end);
        Ok(())
    }

    #[test]
    fn marks_constructs_that_need_backtracking() -> Result<(), String> {
        for pattern in [
            "a(?=b)",
            "(?<!a)b",
            r"(a)\1",
            "(?>a)b",
            "a*+",
            r"(?<n>a)\k<n>",
        ] {
            assert!(translate(pattern)?.fancy, "{pattern}");
        }
        assert_eq!(translate(r"(a)(b)\12")?.plain, r"(a)(b)(?:\1)2");
        Ok(())
    }

    #[test]
    fn rejects_what_java_rejects() {
        for pattern in [
            "a{",
            "*a",
            "(?P<n>a)",
            r"\y",
            "[a",
            "(a",
            "a)",
            r"\p{Latin}",
            "[b-a]",
        ] {
            assert!(translate(pattern).is_err(), "{pattern}");
        }
    }
}
