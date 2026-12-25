// SPDX-License-Identifier: Apache-2.0

//! Regular expressions with the syntax and matching rules of `java.util.regex`, which Spark
//! uses for RLIKE, the `regexp_*` functions, `split` and `str_to_map`.

mod blocks;
mod columns;
mod translate;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

pub(crate) use columns::{Patterns, Strings, coerce_arguments, finish, rows};
use datafusion_common::{DataFusionError, Result, exec_datafusion_err};
use translate::{Anchors, translate};

/// The most patterns that [`JavaRegex::shared`] keeps compiled.
const SHARED_CAPACITY: usize = 256;

/// Compiled expressions by pattern, with the time each was last used.
#[derive(Default)]
struct SharedExpressions {
    expressions: HashMap<String, (Arc<JavaRegex>, u64)>,
    clock: u64,
}

static SHARED: LazyLock<Mutex<SharedExpressions>> = LazyLock::new(Mutex::default);

/// The most patterns that [`JavaRegex::owned`] keeps for each thread.
const OWNED_CAPACITY: usize = 8;

thread_local! {
    /// The expressions this thread used last, with match caches of their own, the most recent
    /// last.
    static OWNED: RefCell<Vec<(String, Arc<JavaRegex>)>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone)]
enum Engine {
    Plain(regex::Regex),
    Fancy(fancy_regex::Regex),
}

impl Engine {
    fn new(pattern: &str, fancy: bool) -> std::result::Result<Self, String> {
        if fancy {
            fancy_regex::Regex::new(pattern)
                .map(Engine::Fancy)
                .map_err(|e| e.to_string())
        } else {
            regex::Regex::new(pattern)
                .map(Engine::Plain)
                .map_err(|e| e.to_string())
        }
    }

    /// A copy with match caches of its own. A clone of a fancy expression shares its compiled
    /// program and the caches in it, so the copy compiles the pattern again.
    fn separate(&self) -> Self {
        match self {
            Engine::Plain(regex) => Engine::Plain(regex.clone()),
            Engine::Fancy(regex) => fancy_regex::Regex::new(regex.as_str())
                .map(Engine::Fancy)
                .unwrap_or_else(|_| Engine::Fancy(regex.clone())),
        }
    }
}

/// A compiled Java regular expression.
#[derive(Debug, Clone)]
pub struct JavaRegex {
    pattern: String,
    plain: Engine,
    /// The pattern with exact anchors, used for haystacks whose line terminators or non-ASCII
    /// characters change what the anchors match.
    exact: Option<Engine>,
    /// The pattern without those anchors. A haystack it does not match from a position has no
    /// exact match from there, so it skips the slower exact search.
    loose: Option<regex::Regex>,
    /// The part before a final `.*$`; see [`translate::Translation::prefix`].
    prefix: Option<regex::Regex>,
    anchors: Anchors,
    groups: usize,
    names: Vec<(String, usize)>,
}

/// The spans of the groups of a match, as byte ranges of the haystack.
#[derive(Debug, Default)]
pub struct Groups {
    spans: Vec<Option<(usize, usize)>>,
    locations: Option<regex::CaptureLocations>,
    prefix_locations: Option<regex::CaptureLocations>,
}

impl Groups {
    /// The span of group `index`, if the group took part in the match.
    pub fn get(&self, index: usize) -> Option<(usize, usize)> {
        self.spans.get(index).copied().flatten()
    }

    fn whole(&self) -> (usize, usize) {
        self.get(0).unwrap_or((0, 0))
    }
}

fn is_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn has_line_terminator(haystack: &str) -> bool {
    let bytes = haystack.as_bytes();
    memchr::memchr2(b'\n', b'\r', bytes).is_some()
        || (memchr::memchr2(0xC2, 0xE2, bytes).is_some()
            && haystack.chars().any(is_line_terminator))
}

fn has_line_terminator_other_than_newline(haystack: &str) -> bool {
    haystack
        .bytes()
        .any(|b| b == b'\r' || b == 0xC2 || b == 0xE2)
        && haystack
            .chars()
            .any(|c| matches!(c, '\r' | '\u{85}' | '\u{2028}' | '\u{2029}'))
}

impl JavaRegex {
    pub fn new(pattern: &str) -> Result<Self> {
        let error = |reason: String| {
            exec_datafusion_err!("Regular expression did not compile: {pattern}: {reason}")
        };
        let translation = translate(pattern).map_err(error)?;
        // A pattern that needs fancy-regex anyway uses the exact anchors for every haystack.
        let (plain, exact) = match (&translation.exact, translation.fancy) {
            (Some(exact), true) => (Engine::new(exact, true).map_err(error)?, None),
            (exact, fancy) => (
                Engine::new(&translation.plain, fancy).map_err(error)?,
                exact
                    .as_deref()
                    .map(|exact| Engine::new(exact, true))
                    .transpose()
                    .map_err(error)?,
            ),
        };
        // The engines can reject what the translation writes, in which case the shortcuts
        // are left out.
        let shortcut = |pattern: &Option<String>| {
            pattern
                .as_deref()
                .and_then(|pattern| regex::Regex::new(pattern).ok())
        };
        // A loose expression that matches an empty string finds a start at almost every
        // position, so it would add a search without skipping one.
        let loose = exact
            .as_ref()
            .and(shortcut(&translation.loose))
            .filter(|loose| !loose.is_match(""));
        Ok(Self {
            pattern: pattern.to_string(),
            plain,
            loose,
            exact,
            prefix: shortcut(&translation.prefix),
            anchors: translation.anchors,
            groups: translation.groups,
            names: translation.names,
        })
    }

    /// The compiled expression for a pattern, from a cache that all queries share, so that a
    /// pattern compiles once rather than once per batch. Threads that use the expression at
    /// once share its match caches.
    pub fn shared(pattern: &str) -> Result<Arc<Self>> {
        let lock = || SHARED.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut shared = lock();
            shared.clock += 1;
            let clock = shared.clock;
            if let Some((regex, used)) = shared.expressions.get_mut(pattern) {
                *used = clock;
                return Ok(Arc::clone(regex));
            }
        }
        let regex = Arc::new(Self::new(pattern)?);
        let mut shared = lock();
        if shared.expressions.len() >= SHARED_CAPACITY {
            let oldest = shared
                .expressions
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(pattern, _)| pattern.clone());
            if let Some(oldest) = oldest {
                shared.expressions.remove(&oldest);
            }
        }
        let clock = shared.clock;
        shared
            .expressions
            .insert(pattern.to_string(), (Arc::clone(&regex), clock));
        Ok(regex)
    }

    /// The compiled expression for a pattern, with match caches of its own, for the calling
    /// thread to match against many values. A thread keeps the expressions it used last, so their
    /// caches stay warm from one batch to the next.
    pub fn owned(pattern: &str) -> Result<Arc<Self>> {
        let kept = OWNED.with_borrow_mut(|owned| {
            let index = owned.iter().position(|(p, _)| p == pattern)?;
            let entry = owned.remove(index);
            let regex = Arc::clone(&entry.1);
            owned.push(entry);
            Some(regex)
        });
        if let Some(regex) = kept {
            return Ok(regex);
        }
        let regex = Arc::new(Self::shared(pattern)?.separate());
        OWNED.with_borrow_mut(|owned| {
            if owned.len() >= OWNED_CAPACITY {
                owned.remove(0);
            }
            owned.push((pattern.to_string(), Arc::clone(&regex)));
        });
        Ok(regex)
    }

    /// A copy with match caches of its own.
    fn separate(&self) -> Self {
        let mut copy = self.clone();
        copy.plain = self.plain.separate();
        copy.exact = self.exact.as_ref().map(Engine::separate);
        copy
    }

    /// The Java pattern.
    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    /// The number of capturing groups.
    pub fn group_count(&self) -> usize {
        self.groups
    }

    fn group_number(&self, name: &str) -> Option<usize> {
        self.names
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, number)| *number)
    }

    /// Empty spans for the groups of this expression.
    pub fn groups(&self) -> Groups {
        Groups {
            spans: vec![None; self.groups + 1],
            locations: match &self.plain {
                Engine::Plain(regex) => Some(regex.capture_locations()),
                Engine::Fancy(_) => None,
            },
            prefix_locations: self.prefix.as_ref().map(|p| p.capture_locations()),
        }
    }

    /// The engine for a haystack, and the loose expression that filters its searches when it
    /// is the exact one.
    fn engine(&self, haystack: &str) -> (&Engine, Option<&regex::Regex>) {
        let Some(exact) = &self.exact else {
            return (&self.plain, None);
        };
        let Anchors {
            end,
            line_end,
            line_start,
            word,
        } = self.anchors;
        let ends_with_terminator = haystack.chars().next_back().is_some_and(is_line_terminator);
        let needs_exact = (end && ends_with_terminator)
            || (line_start && (haystack.is_empty() || ends_with_terminator))
            || ((line_end || line_start) && has_line_terminator_other_than_newline(haystack))
            || (word && !haystack.is_ascii());
        if needs_exact {
            (exact, self.loose.as_ref())
        } else {
            (&self.plain, None)
        }
    }

    /// The first position from `start` where the loose expression matches, which is where an
    /// exact search can start, or `None` if it does not match.
    fn filtered_start(
        filter: Option<&regex::Regex>,
        haystack: &str,
        start: usize,
    ) -> Option<usize> {
        match filter {
            Some(filter) => filter.find_at(haystack, start).map(|m| m.start()),
            None => Some(start),
        }
    }

    /// The groups of the whole haystack as a match of a `^P.*$` pattern, from a match of `P`,
    /// or `None` if the full expression must decide.
    fn prefix_captures(&self, haystack: &str, groups: &mut Groups) -> Option<bool> {
        let prefix = self.prefix.as_ref()?;
        let locations = groups
            .prefix_locations
            .get_or_insert_with(|| prefix.capture_locations());
        // Where `P` does not match, neither does the pattern.
        let Some(found) = prefix.captures_read(locations, haystack) else {
            return Some(false);
        };
        if has_line_terminator(&haystack[found.end()..]) {
            return None;
        }
        groups.spans.clear();
        groups.spans.push(Some((0, haystack.len())));
        groups
            .spans
            .extend((1..locations.len()).map(|i| locations.get(i)));
        Some(true)
    }

    /// The span of the whole haystack as a match of a `^P.*$` pattern, from a match of `P`, or
    /// `None` if the full expression must decide.
    fn prefix_match(&self, haystack: &str) -> Option<Option<(usize, usize)>> {
        let found = self.prefix.as_ref()?.find(haystack);
        match found {
            None => Some(None),
            Some(found) if !has_line_terminator(&haystack[found.end()..]) => {
                Some(Some((0, haystack.len())))
            }
            Some(_) => None,
        }
    }

    /// Whether the expression matches anywhere in the haystack.
    pub fn is_match(&self, haystack: &str) -> Result<bool> {
        if let Some(found) = self.prefix_match(haystack) {
            return Ok(found.is_some());
        }
        let (engine, filter) = self.engine(haystack);
        if filter.is_some() {
            return Ok(Self::find_at((engine, filter), haystack, 0)?.is_some());
        }
        match engine {
            Engine::Plain(regex) => Ok(regex.is_match(haystack)),
            Engine::Fancy(regex) => regex.is_match(haystack).map_err(runtime_error),
        }
    }

    fn find_at(
        (engine, filter): (&Engine, Option<&regex::Regex>),
        haystack: &str,
        start: usize,
    ) -> Result<Option<(usize, usize)>> {
        let Some(start) = Self::filtered_start(filter, haystack, start) else {
            return Ok(None);
        };
        match engine {
            Engine::Plain(regex) => {
                Ok(regex.find_at(haystack, start).map(|m| (m.start(), m.end())))
            }
            Engine::Fancy(regex) => regex
                .find_from_pos(haystack, start)
                .map(|m| m.map(|m| (m.start(), m.end())))
                .map_err(runtime_error),
        }
    }

    fn captures_at(
        (engine, filter): (&Engine, Option<&regex::Regex>),
        haystack: &str,
        start: usize,
        groups: &mut Groups,
    ) -> Result<bool> {
        let Some(start) = Self::filtered_start(filter, haystack, start) else {
            return Ok(false);
        };
        match engine {
            Engine::Plain(regex) => {
                let locations = groups
                    .locations
                    .get_or_insert_with(|| regex.capture_locations());
                if regex.captures_read_at(locations, haystack, start).is_none() {
                    return Ok(false);
                }
                groups.spans.clear();
                groups
                    .spans
                    .extend((0..locations.len()).map(|i| locations.get(i)));
                Ok(true)
            }
            Engine::Fancy(regex) => {
                let Some(captures) = regex
                    .captures_from_pos(haystack, start)
                    .map_err(runtime_error)?
                else {
                    return Ok(false);
                };
                groups.spans.clear();
                groups.spans.extend(
                    (0..captures.len()).map(|i| captures.get(i).map(|m| (m.start(), m.end()))),
                );
                Ok(true)
            }
        }
    }

    /// The span of the first match, as `Matcher.find` gives it.
    pub fn find(&self, haystack: &str) -> Result<Option<(usize, usize)>> {
        if let Some(found) = self.prefix_match(haystack) {
            return Ok(found);
        }
        Self::find_at(self.engine(haystack), haystack, 0)
    }

    /// The first match, with its groups, as `Matcher.find` gives it.
    pub fn captures(&self, haystack: &str, groups: &mut Groups) -> Result<bool> {
        if let Some(found) = self.prefix_captures(haystack, groups) {
            return Ok(found);
        }
        Self::captures_at(self.engine(haystack), haystack, 0, groups)
    }

    /// The position after a match where `Matcher.find` looks for the next one: an empty match
    /// may follow a nonempty one, and the search moves one character past an empty match.
    fn next_start(haystack: &str, (start, end): (usize, usize)) -> Option<usize> {
        if start < end {
            Some(end)
        } else {
            haystack[end..].chars().next().map(|c| end + c.len_utf8())
        }
    }

    /// Calls `f` with the span of each match, in the order of repeated `Matcher.find` calls.
    pub fn for_each_match(
        &self,
        haystack: &str,
        mut f: impl FnMut((usize, usize)) -> Result<()>,
    ) -> Result<()> {
        if let Some(found) = self.prefix_match(haystack) {
            return match found {
                Some(span) => f(span),
                None => Ok(()),
            };
        }
        let engine = self.engine(haystack);
        let mut start = 0;
        while let Some(span) = Self::find_at(engine, haystack, start)? {
            f(span)?;
            match Self::next_start(haystack, span) {
                Some(next) => start = next,
                None => break,
            }
        }
        Ok(())
    }

    /// Calls `f` with the groups of each match, in the order of repeated `Matcher.find` calls.
    pub fn for_each_captures(
        &self,
        haystack: &str,
        groups: &mut Groups,
        mut f: impl FnMut(&Groups) -> Result<()>,
    ) -> Result<()> {
        // A pattern that starts with `^` matches at most once.
        if let Some(found) = self.prefix_captures(haystack, groups) {
            return if found { f(groups) } else { Ok(()) };
        }
        let engine = self.engine(haystack);
        let mut start = 0;
        while Self::captures_at(engine, haystack, start, groups)? {
            f(groups)?;
            match Self::next_start(haystack, groups.whole()) {
                Some(next) => start = next,
                None => break,
            }
        }
        Ok(())
    }

    /// The number of matches, as repeated `Matcher.find` calls count them.
    pub fn count_matches(&self, haystack: &str) -> Result<usize> {
        let mut count = 0;
        self.for_each_match(haystack, |_| {
            count += 1;
            Ok(())
        })?;
        Ok(count)
    }

    /// Splits the haystack as `Pattern.split` does with a negative limit, or with a positive
    /// limit on the number of parts.
    pub fn split<'a>(&self, haystack: &'a str, limit: i32) -> Result<Vec<&'a str>> {
        let limit = usize::try_from(limit).ok().filter(|limit| *limit > 0);
        let mut parts = vec![];
        let mut index = 0;
        let mut matched = false;
        let mut done = false;
        self.for_each_match(haystack, |(start, end)| {
            if done {
                return Ok(());
            }
            if limit.is_some_and(|limit| parts.len() + 1 >= limit) {
                done = true;
                return Ok(());
            }
            // A zero-width match at the beginning never produces an empty leading part.
            if index == 0 && start == 0 && start == end {
                return Ok(());
            }
            parts.push(&haystack[index..start]);
            index = end;
            matched = true;
            Ok(())
        })?;
        if !matched {
            return Ok(vec![haystack]);
        }
        parts.push(&haystack[index..]);
        Ok(parts)
    }

    /// Parses a replacement string as `Matcher.appendReplacement` reads it. An invalid
    /// replacement is reported when it is first applied to a match, as in Java.
    pub fn replacement(&self, replacement: &str) -> Replacement {
        Replacement(self.parse_replacement(replacement))
    }

    fn parse_replacement(&self, replacement: &str) -> std::result::Result<Vec<Piece>, String> {
        let mut pieces = vec![];
        let mut literal = String::new();
        let mut chars = replacement.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '\\' => match chars.next() {
                    Some(c) => literal.push(c),
                    None => return Err("character to be escaped is missing".to_string()),
                },
                '$' => {
                    let group = match chars.next() {
                        None => {
                            return Err(
                                "Illegal group reference: group index is missing".to_string()
                            );
                        }
                        Some('{') => {
                            let mut name = String::new();
                            while let Some(c) = chars.peek().copied() {
                                if !c.is_ascii_alphanumeric() {
                                    break;
                                }
                                name.push(c);
                                chars.next();
                            }
                            if name.is_empty() {
                                return Err("named capturing group has 0 length name".to_string());
                            }
                            if chars.next() != Some('}') {
                                return Err(
                                    "named capturing group is missing trailing '}'".to_string()
                                );
                            }
                            if name.starts_with(|c: char| c.is_ascii_digit()) {
                                return Err(format!(
                                    "capturing group name {{{name}}} starts with digit character"
                                ));
                            }
                            self.group_number(&name)
                                .ok_or_else(|| format!("No group with name {{{name}}}"))?
                        }
                        Some(c) => {
                            let Some(mut group) = c.to_digit(10).map(|d| d as usize) else {
                                return Err("Illegal group reference".to_string());
                            };
                            while let Some(digit) = chars.peek().and_then(|c| c.to_digit(10)) {
                                let next = group * 10 + digit as usize;
                                if next > self.groups {
                                    break;
                                }
                                group = next;
                                chars.next();
                            }
                            if group > self.groups {
                                return Err(format!("No group {group}"));
                            }
                            group
                        }
                    };
                    if !literal.is_empty() {
                        pieces.push(Piece::Literal(std::mem::take(&mut literal)));
                    }
                    pieces.push(Piece::Group(group));
                }
                c => literal.push(c),
            }
        }
        if !literal.is_empty() {
            pieces.push(Piece::Literal(literal));
        }
        Ok(pieces)
    }

    /// Replaces every match in `haystack[from..]` as repeated `Matcher.find` and
    /// `Matcher.appendReplacement` calls do on a region that starts at `from`, and appends the
    /// result, with `haystack[..from]` unchanged, to `out`.
    pub fn replace_all(
        &self,
        haystack: &str,
        from: usize,
        replacement: &Replacement,
        groups: &mut Groups,
        out: &mut String,
    ) -> Result<()> {
        out.push_str(&haystack[..from]);
        let region = &haystack[from..];
        let mut last = 0;
        let uses_groups = replacement
            .0
            .as_ref()
            .is_ok_and(|pieces| pieces.iter().any(|p| matches!(p, Piece::Group(_))));
        let mut replace = |groups: Option<&Groups>, (start, end): (usize, usize)| {
            let pieces = replacement
                .0
                .as_ref()
                .map_err(|e| DataFusionError::Execution(e.clone()))?;
            out.push_str(&region[last..start]);
            for piece in pieces {
                match piece {
                    Piece::Literal(text) => out.push_str(text),
                    Piece::Group(group) => {
                        if let Some((s, e)) = groups.and_then(|groups| groups.get(*group)) {
                            out.push_str(&region[s..e]);
                        }
                    }
                }
            }
            last = end;
            Ok(())
        };
        // Spans are enough for a replacement without group references, and cheaper to find.
        if uses_groups {
            self.for_each_captures(region, groups, |groups| {
                replace(Some(groups), groups.whole())
            })?;
        } else {
            self.for_each_match(region, |span| replace(None, span))?;
        }
        out.push_str(&region[last..]);
        Ok(())
    }
}

/// A parsed replacement string.
#[derive(Debug)]
pub struct Replacement(std::result::Result<Vec<Piece>, String>);

#[derive(Debug)]
enum Piece {
    Literal(String),
    Group(usize),
}

fn runtime_error(error: fancy_regex::Error) -> DataFusionError {
    exec_datafusion_err!("Regular expression failed to match: {error}")
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn matches(pattern: &str, haystack: &str) -> bool {
        JavaRegex::new(pattern).unwrap().is_match(haystack).unwrap()
    }

    fn replace(pattern: &str, haystack: &str, replacement: &str) -> Result<String> {
        let regex = JavaRegex::new(pattern)?;
        let replacement = regex.replacement(replacement);
        let mut out = String::new();
        regex.replace_all(haystack, 0, &replacement, &mut regex.groups(), &mut out)?;
        Ok(out)
    }

    fn split(pattern: &str, haystack: &str, limit: i32) -> Vec<String> {
        JavaRegex::new(pattern)
            .unwrap()
            .split(haystack, limit)
            .unwrap()
            .into_iter()
            .map(String::from)
            .collect()
    }

    #[test]
    fn dot_and_end_follow_java_line_terminators() {
        assert!(!matches("a.b", "a\rb"));
        assert!(!matches("a.b", "a\u{2028}b"));
        assert!(matches("a.b", "axb"));
        assert!(matches("abc$", "abc\n"));
        assert!(matches("abc$", "abc\r\n"));
        assert!(matches("abc$", "abc\u{85}"));
        assert!(!matches("abc$", "abc\n\n"));
        assert!(matches("^[0-9]+$", "123\n"));
        assert!(!matches("^[0-9]+$", "12a"));
        assert!(matches("(?m)a$", "a\r\nb"));
        assert!(!matches("(?m)^", ""));
        assert_eq!(replace("$", "a\n", "!").unwrap(), "a!\n!");
        assert_eq!(replace("c$", "abc\n", "X").unwrap(), "abX\n");
    }

    #[test]
    fn classes_are_ascii() {
        assert!(!matches(r"\d", "५"));
        assert!(!matches(r"\w", "é"));
        assert!(!matches(r"\s", "\u{A0}"));
        assert!(matches(r"\s", "\u{0B}"));
        assert!(!matches("(?i)é", "É"));
        assert!(matches("(?iu)é", "É"));
        assert!(!matches(r"\p{Alpha}", "क"));
        assert!(matches(r"\p{L}", "क"));
        assert!(matches("(?U)\\w", "é"));
        assert!(matches(r"\p{InDevanagari}", "क"));
        assert!(!matches(r"\p{InDevanagari}", "a"));
        assert!(matches(r"\p{blk=BasicLatin}", "a"));
        assert!(!matches(r"\p{InHighSurrogates}", "a😀"));
        assert!(JavaRegex::new(r"\p{InNoSuchBlock}").is_err());
    }

    #[test]
    fn empty_matches_follow_java() -> Result<()> {
        assert_eq!(replace("a*", "aaa", "-")?, "--");
        assert_eq!(replace("b*", "abc", "-")?, "-a--c-");
        assert_eq!(JavaRegex::new("b*")?.count_matches("abc")?, 4);
        Ok(())
    }

    #[test]
    fn replacements_follow_java() -> Result<()> {
        assert_eq!(replace("(b)", "abc", "$1x")?, "abxc");
        assert_eq!(replace("(b)", "abc", "$10")?, "ab0c");
        assert_eq!(replace("(b)", "abc", r"\$1")?, "a$1c");
        assert_eq!(replace("b", "abc", r"\\")?, r"a\c");
        assert_eq!(replace("(?<x>b)", "abc", "[${x}]")?, "a[b]c");
        assert!(replace("(b)", "abc", "$2").is_err());
        assert!(replace("b", "abc", "$").is_err());
        assert_eq!(replace("(b)", "xyz", "$2")?, "xyz");
        Ok(())
    }

    #[test]
    fn split_follows_java() {
        assert_eq!(split("|", "a|b", -1), ["a", "|", "b", ""]);
        assert_eq!(split("x*", "abc", -1), ["a", "b", "c", ""]);
        assert_eq!(split("b*", "abc", -1), ["a", "", "c", ""]);
        assert_eq!(split("^", "abc", -1), ["abc"]);
        assert_eq!(split(",", ",a,,b,", -1), ["", "a", "", "b", ""]);
        assert_eq!(split(",", "a,b,c", 2), ["a", "b,c"]);
        assert_eq!(split(",", "", -1), [""]);
        assert_eq!(split(",", "abc", -1), ["abc"]);
    }

    #[test]
    fn word_boundaries_follow_java() -> Result<()> {
        assert_eq!(replace(r"\b", "नमस्ते दुनिया", "|")?, "|नमस्ते| |दुन|ि|य|ा");
        assert_eq!(replace(r"\B", "नमस्ते दुनिया", "|")?, "न|म|स|्|त|े द|ु|निया|");
        assert_eq!(replace(r"\b", "é ab_c d1", "|")?, "|é| |ab_c| |d1|");
        assert_eq!(replace(r"\bcat\b", "cat कcat cats", "X")?, "X कcat cats");
        assert!(!matches(r"x\b", "x\u{301}"));
        assert!(!matches(r"x\b", "x५"));
        assert!(matches(r"x\B", "x_"));
        assert!(!matches(r"\b(\d+)\b", "id: 42५"));
        Ok(())
    }

    /// Results of Spark 4.3 on JDK 17 for each function, pattern and input.
    #[test]
    fn results_match_spark() -> Result<()> {
        const URL: &str = "^https?://(?:www\\.)?([^/]+)/.*$";
        let replacements = [
            ("aaab", "a*+", "x", "xxbx"),
            ("aaab", "a?+", "x", "xxxxbx"),
            (
                "abcdefghijkl",
                "(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)",
                "$11$1",
                "kal",
            ),
            ("abc", "(b)", "$11", "ab1c"),
            ("abc", "b", "x\\y", "axyc"),
            ("a,b", ",*", "|", "|a||b|"),
            ("a b", "\\s*", "_", "_a__b_"),
            ("abc", "^|$", "!", "!abc!"),
            ("abc", "(?:)", ".", ".a.b.c."),
            ("hello  world", "(.)\\1", "$1", "helo world"),
            ("a1b2", "(?<=a)1", "X", "aXb2"),
            ("a1b2", "(?<!a)\\d", "X", "a1bX"),
            ("ab12", "(?<letters>[a-z]+)", "${letters}!", "ab!12"),
            ("Rs. ४२.५० only", "[^\\d.]", "", ".."),
            ("फ़ोन: 98765-43210", "\\D", "", "9876543210"),
            ("saree साड़ी 100% cotton", "\\W+", "_", "saree_100_cotton"),
            (
                "a\tb\u{0B}c\u{0C}d\re\nf\u{1C}g",
                "\\s",
                "_",
                "a_b_c_d_e_f\u{1C}g",
            ),
            ("a b\u{3000}c", "[\\s]+", "_", "a_b\u{3000}c"),
            ("a.b+c", "\\Q.b+\\E", "-", "a-c"),
            ("https://www.a.com/x", URL, "$1", "a.com"),
            ("http://b.org/p\nq", URL, "$1", "http://b.org/p\nq"),
            ("http://c.net/p\n", URL, "$1", "c.net\n"),
            ("http://d.io/p\u{2028}", URL, "$1", "d.io\u{2028}"),
            ("http://e.in/ü€", URL, "<$1>", "<e.in>"),
            ("ftp://x/", URL, "$1", "ftp://x/"),
            ("साड़ी saree", "\\bsaree\\b", "X", "साड़ी X"),
            ("करsaree", "\\bsaree\\b", "X", "करsaree"),
            ("साड़ीsaree", "\\bsaree\\b", "X", "साड़ीX"),
            ("a\r\nb", ".", "x", "x\r\nx"),
            ("a\nb\n", "(?m)$", "!", "a!\nb!\n!"),
        ];
        for (input, pattern, replacement, expected) in replacements {
            assert_eq!(replace(pattern, input, replacement)?, expected, "{pattern}");
        }
        let matches_spark = [
            ("abc\r", "abc$", true),
            ("abc\u{2028}", "^[0-9a-z]+$", true),
            ("abc\n\n", "abc$", false),
            ("abc\n", "abc\\z", false),
            ("abc\n", "abc\\Z", true),
            ("a\r\nb", "(?m)a$", true),
            ("a\rb", "(?m)a$", true),
            ("a\r\nb", "a..b", false),
            ("a\r\nb", "a\\Rb", true),
            ("abc \n", "^[a-z]+$", false),
            ("ſ", "(?i)s", false),
            ("Δ", "(?i)δ", false),
            ("AB", "(?i:a)b", false),
            ("a b", "(?x)a\\ b", true),
            ("ab", "(?x) a b  # two letters", true),
            ("क", "\\p{IsDevanagari}", true),
            ("a", "\\p{script=Latin}", true),
            ("é", "\\p{ASCII}", false),
            ("d", "[[:digit:]]", true),
            ("5", "[[:digit:]]", false),
            ("a", "[a-z&&[^aeiou]]", false),
            ("~", "[a~~z]", true),
            ("x", "[]x]", true),
            ("a", "[^]]", true),
            ("-", "[a\\-z]", true),
            ("a<b", "a\\<b", true),
            ("a}b", "a}b", true),
            ("\u{1B}", "\\e", true),
            ("a", "\\0141", true),
            ("aa", "^a{2}+$", true),
            ("aab", "a++b", true),
            ("aaa", "a++a", false),
            ("aaaaaa", "^a{2}{3}$", false),
            ("aa", "^a{2}{3}$", true),
            ("a", "a{1,2}{3}", true),
            ("ab", "{2}ab", true),
            ("a", "(a)\\2", false),
            ("A", "\\101", false),
            ("aa01", "(a)\\101", true),
            ("a01", "(a)\\101", false),
        ];
        for (input, pattern, expected) in matches_spark {
            assert_eq!(matches(pattern, input), expected, "{pattern} on {input:?}");
        }
        for pattern in [
            "\\p{Latin}",
            "[a--z]",
            "a{b",
            "a{,2}",
            "[[]",
            "(?P<n>a)",
            "a{2,1}",
            "(",
            "a{2}{x}",
            "a{2}*",
            "\\p{IsEmoji}",
        ] {
            assert!(JavaRegex::new(pattern).is_err(), "{pattern}");
        }
        let splits: [(&str, &str, i32, &[&str]); 6] = [
            ("a.b.c", ".", -1, &["", "", "", "", "", ""]),
            ("a|b|c", "|", -1, &["a", "|", "b", "|", "c", ""]),
            ("a,b", ",*", -1, &["a", "", "b", ""]),
            ("a1b2", "[0-9]*", -1, &["a", "", "b", "", ""]),
            ("a|b", "|", 2, &["a", "|b"]),
            ("a1b", "(?=\\d)", -1, &["a", "1b"]),
        ];
        for (input, pattern, limit, expected) in splits {
            assert_eq!(split(pattern, input, limit), expected, "{pattern}");
        }
        let regex = JavaRegex::new("b*")?;
        let mut all = vec![];
        regex.for_each_match("abc", |(start, end)| {
            all.push(&"abc"[start..end]);
            Ok(())
        })?;
        assert_eq!(all, ["", "b", "", ""]);
        Ok(())
    }

    #[test]
    fn shared_expressions_are_reused() -> Result<()> {
        let a = JavaRegex::shared("shared-test-[0-9]+")?;
        let b = JavaRegex::shared("shared-test-[0-9]+")?;
        assert!(Arc::ptr_eq(&a, &b));
        assert!(JavaRegex::shared("shared-test-(").is_err());
        assert!(!Arc::ptr_eq(&a, &JavaRegex::owned("shared-test-[0-9]+")?));
        Ok(())
    }

    #[test]
    fn loose_and_prefix_forms_agree_with_the_full_expression() -> Result<()> {
        let regex = JavaRegex::new(r"\bsaree\b")?;
        assert!(regex.loose.is_some());
        let haystack = "साड़ी saree";
        assert_eq!(
            regex.find(haystack)?,
            Some((haystack.len() - 5, haystack.len()))
        );
        assert_eq!(regex.find("करsaree sarees")?, None);
        let regex = JavaRegex::new(r"\b")?;
        assert!(regex.loose.is_none());
        let mut spans = vec![];
        regex.for_each_match("साड़ी a", |span| {
            spans.push(span);
            Ok(())
        })?;
        // The vowel signs are spacing marks, which are not word characters; the nukta is a
        // nonspacing mark after a letter, which is.
        assert_eq!(
            spans,
            [(0, 0), (3, 3), (6, 6), (12, 12), (16, 16), (17, 17)]
        );
        let regex = JavaRegex::new(r"^https?://(?:www\.)?([^/]+)/.*$")?;
        assert!(regex.prefix.is_some());
        let mut groups = regex.groups();
        assert!(regex.captures("http://a.b/c\r", &mut groups)?);
        assert_eq!(groups.get(1), Some((7, 10)));
        assert_eq!(groups.whole(), (0, 12));
        assert!(regex.captures("http://a.b/c", &mut groups)?);
        assert_eq!(groups.whole(), (0, 12));
        assert!(!regex.captures("http://a.b/c\nd", &mut groups)?);
        for pattern in [
            "^a|b.*$",
            "(?m)^a.*$",
            "(?s)^a.*$",
            "^a.*\\b$",
            "^a.*$b",
            "^a.*?$",
        ] {
            assert!(JavaRegex::new(pattern)?.prefix.is_none(), "{pattern}");
        }
        Ok(())
    }

    #[test]
    fn backtracking_constructs_compile() {
        assert!(matches("foo(?=bar)", "foobar"));
        assert!(!matches("foo(?!bar)", "foobar"));
        assert!(matches(r"(\w)\1", "aa"));
        assert!(!matches("a*+a", "aaa"));
        assert!(matches(r"\Qa.b\E", "a.b"));
        assert!(!matches(r"\Qa.b\E", "axb"));
    }
}
