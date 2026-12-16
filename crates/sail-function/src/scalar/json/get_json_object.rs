// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, StringBuilder};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use sail_common_datafusion::display::spark_f64_to_string;

use crate::error::invalid_arg_count_exec_err;

/// Extracts a JSON value by a JSON path the way Spark's `get_json_object` does.
///
/// The JSON text is parsed as Spark's Jackson parser reads it: single quotes and unescaped
/// control characters are allowed, and text after the first value is ignored. Any syntax error
/// within the first value gives NULL. A string matched at the top level is returned without
/// quotes. Other values are written compactly, with floating-point numbers in Java notation
/// such as `1.5` or `1.0E20`. The path syntax and the handling of `[*]` follow Spark's
/// `JsonPathParser` and `GetJsonObject.evaluatePath`.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct GetJsonObject {
    signature: Signature,
}

impl Default for GetJsonObject {
    fn default() -> Self {
        Self::new()
    }
}

impl GetJsonObject {
    pub const NAME: &'static str = "spark_get_json_object";

    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }

    fn evaluate(&self, args: &[ArrayRef]) -> Result<ArrayRef> {
        let [json, path] = args else {
            return Err(invalid_arg_count_exec_err(Self::NAME, (2, 2), args.len()));
        };
        let json = json.as_string::<i32>();
        let path = path.as_string::<i32>();
        let mut builder = StringBuilder::with_capacity(json.len(), 0);
        let mut cached: Option<(String, Option<Vec<PathInstruction>>)> = None;
        for i in 0..json.len() {
            if json.is_null(i) || path.is_null(i) {
                builder.append_null();
                continue;
            }
            let path_text = path.value(i);
            if cached.as_ref().is_none_or(|(text, _)| text != path_text) {
                cached = Some((path_text.to_string(), parse_path(path_text)));
            }
            let instructions = cached.as_ref().and_then(|(_, p)| p.as_ref());
            match instructions.and_then(|p| get_json_object(json.value(i), p)) {
                Some(value) => builder.append_value(value),
                None => builder.append_null(),
            }
        }
        Ok(Arc::new(builder.finish()))
    }
}

impl ScalarUDFImpl for GetJsonObject {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!(
            "`return_type` should not be called; `return_field_from_args` is used instead"
        )
    }

    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), DataType::Utf8, true)))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 2 {
            return Err(invalid_arg_count_exec_err(
                Self::NAME,
                (2, 2),
                arg_types.len(),
            ));
        }
        for data_type in arg_types {
            if !matches!(
                data_type,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
            ) {
                return exec_err!("{} expects STRING arguments, got {data_type}", Self::NAME);
            }
        }
        Ok(vec![DataType::Utf8, DataType::Utf8])
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(|args| self.evaluate(args), vec![])(&args.args)
    }
}

/// A step of a parsed JSON path, as in Spark's `PathInstruction`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PathInstruction {
    Subscript,
    Wildcard,
    Key,
    Index(u64),
    Named(String),
}

/// Parses a JSON path with the grammar of Spark's `JsonPathParser`. Whitespace is not skipped,
/// so it is part of a `.name` step and makes any other step invalid.
/// Whitespace as in the regular expression `\s` of Java.
fn is_path_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r')
}

fn parse_path(path: &str) -> Option<Vec<PathInstruction>> {
    let mut rest = path.strip_prefix('$')?;
    let mut instructions = Vec::new();
    loop {
        if rest.is_empty() {
            return Some(instructions);
        }
        if let Some(r) = rest
            .strip_prefix(".*")
            .or_else(|| rest.strip_prefix("['*']"))
        {
            instructions.push(PathInstruction::Wildcard);
            rest = r;
        } else if let Some(r) = rest.strip_prefix('.') {
            // Spark's path parser skips whitespace before a name and before index digits.
            let r = r.trim_start_matches(is_path_whitespace);
            let end = r.find(['.', '[']).unwrap_or(r.len());
            if end == 0 {
                return None;
            }
            instructions.push(PathInstruction::Key);
            instructions.push(PathInstruction::Named(r[..end].to_string()));
            rest = &r[end..];
        } else if let Some(r) = rest.strip_prefix("['") {
            let end = r.find('\'').unwrap_or(r.len());
            if end == 0 {
                return None;
            }
            let name = &r[..end];
            rest = r[end..].strip_prefix("']")?;
            instructions.push(PathInstruction::Key);
            instructions.push(PathInstruction::Named(name.to_string()));
        } else {
            let r = rest.strip_prefix('[')?;
            let (operand, r) = if let Some(r) = r.strip_prefix('*') {
                (PathInstruction::Wildcard, r)
            } else {
                let r = r.trim_start_matches(is_path_whitespace);
                let end = r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len());
                let index = r[..end].parse::<u64>().ok()?;
                (PathInstruction::Index(index), &r[end..])
            };
            rest = r.strip_prefix(']')?;
            instructions.push(PathInstruction::Subscript);
            instructions.push(operand);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    /// The number as Jackson writes it back.
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    /// Fields in document order, keeping duplicate names.
    Object(Vec<(String, JsonValue)>),
}

fn get_json_object(json: &str, path: &[PathInstruction]) -> Option<String> {
    let value = JsonParser::new(json).parse_document(path)?;
    let mut generator = Generator::default();
    if evaluate(&value, &mut generator, Style::Raw, path) {
        Some(generator.output)
    } else {
        None
    }
}

/// A JSON reader with the options of Spark's `get_json_object`.
struct JsonParser<'a> {
    input: &'a [u8],
    text: &'a str,
    position: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            input: text.as_bytes(),
            text,
            position: 0,
        }
    }

    /// Parses the first JSON value. Text after it is not read, except that a number must be
    /// followed by whitespace or the end of the input, as Jackson requires at the top level.
    /// Only the parts of the value that `path` can reach are kept; the rest is checked for
    /// syntax errors only.
    fn parse_document(&mut self, path: &[PathInstruction]) -> Option<JsonValue> {
        self.skip_whitespace();
        if self.position >= self.input.len() {
            return None;
        }
        let value = self.parse_value_for(0, path)?;
        if matches!(value, JsonValue::Number(_))
            && !matches!(self.peek(), None | Some(b' ' | b'\t' | b'\n' | b'\r'))
        {
            return None;
        }
        Some(value)
    }

    fn skip_whitespace(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.input.get(self.position) {
            self.position += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.position).copied()
    }

    /// Parses a value, keeping only the object fields named by a leading key of `path` and the
    /// array element at a leading index. Other array elements are kept as `null` so that the
    /// index still applies. Any other path keeps the whole value.
    fn parse_value_for(&mut self, depth: usize, path: &[PathInstruction]) -> Option<JsonValue> {
        use PathInstruction::*;
        if depth > 1000 {
            return None;
        }
        self.skip_whitespace();
        match (self.peek()?, path) {
            (b'{', [Key, Named(name), rest @ ..]) => self.parse_object_for(depth, name, rest),
            (b'[', [Subscript, Index(index), rest @ ..]) => {
                self.parse_array_for(depth, *index, rest)
            }
            _ => self.parse_value(depth),
        }
    }

    fn parse_object_for(
        &mut self,
        depth: usize,
        name: &str,
        path: &[PathInstruction],
    ) -> Option<JsonValue> {
        self.position += 1;
        let mut fields = Vec::new();
        self.skip_whitespace();
        if self.peek()? == b'}' {
            self.position += 1;
            return Some(JsonValue::Object(fields));
        }
        loop {
            self.skip_whitespace();
            let quote = self.peek()?;
            if quote != b'"' && quote != b'\'' {
                return None;
            }
            let matches = self.string_equals(quote, name)?;
            self.skip_whitespace();
            if self.peek()? != b':' {
                return None;
            }
            self.position += 1;
            if matches {
                let value = self.parse_value_for(depth + 1, path)?;
                fields.push((name.to_string(), value));
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_whitespace();
            match self.peek()? {
                b',' => self.position += 1,
                b'}' => {
                    self.position += 1;
                    return Some(JsonValue::Object(fields));
                }
                _ => return None,
            }
        }
    }

    fn parse_array_for(
        &mut self,
        depth: usize,
        index: u64,
        path: &[PathInstruction],
    ) -> Option<JsonValue> {
        self.position += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek()? == b']' {
            self.position += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            if items.len() as u64 == index {
                items.push(self.parse_value_for(depth + 1, path)?);
            } else {
                self.skip_value(depth + 1)?;
                items.push(JsonValue::Null);
            }
            self.skip_whitespace();
            match self.peek()? {
                b',' => self.position += 1,
                b']' => {
                    self.position += 1;
                    return Some(JsonValue::Array(items));
                }
                _ => return None,
            }
        }
    }

    /// Reads a string and tells whether it equals `name`.
    fn string_equals(&mut self, quote: u8, name: &str) -> Option<bool> {
        let start = self.position;
        self.skip_string(quote)?;
        let raw = self.text.get(start + 1..self.position - 1)?;
        if !raw.contains('\\') {
            return Some(raw == name);
        }
        let end = self.position;
        self.position = start;
        let value = self.parse_string(quote)?;
        debug_assert_eq!(self.position, end);
        Some(value == name)
    }

    /// Checks a value for syntax errors as [`Self::parse_value`] does, without keeping it.
    fn skip_value(&mut self, depth: usize) -> Option<()> {
        if depth > 1000 {
            return None;
        }
        self.skip_whitespace();
        match self.peek()? {
            b'{' => {
                self.position += 1;
                self.skip_whitespace();
                if self.peek()? == b'}' {
                    self.position += 1;
                    return Some(());
                }
                loop {
                    self.skip_whitespace();
                    let quote = self.peek()?;
                    if quote != b'"' && quote != b'\'' {
                        return None;
                    }
                    self.skip_string(quote)?;
                    self.skip_whitespace();
                    if self.peek()? != b':' {
                        return None;
                    }
                    self.position += 1;
                    self.skip_value(depth + 1)?;
                    self.skip_whitespace();
                    match self.peek()? {
                        b',' => self.position += 1,
                        b'}' => {
                            self.position += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.position += 1;
                self.skip_whitespace();
                if self.peek()? == b']' {
                    self.position += 1;
                    return Some(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_whitespace();
                    match self.peek()? {
                        b',' => self.position += 1,
                        b']' => {
                            self.position += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            quote @ (b'"' | b'\'') => self.skip_string(quote),
            b't' => self.parse_literal("true", JsonValue::Null).map(|_| ()),
            b'f' => self.parse_literal("false", JsonValue::Null).map(|_| ()),
            b'n' => self.parse_literal("null", JsonValue::Null).map(|_| ()),
            b'-' | b'0'..=b'9' => self.scan_number().map(|_| ()),
            _ => None,
        }
    }

    /// Checks a string for syntax errors as [`Self::parse_string`] does, without keeping it.
    fn skip_string(&mut self, quote: u8) -> Option<()> {
        self.position += 1;
        loop {
            let c = self.peek()?;
            self.position += 1;
            if c == quote {
                return Some(());
            }
            if c != b'\\' {
                continue;
            }
            match self.peek()? {
                b'"' | b'\\' | b'/' | b'\'' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.position += 1;
                }
                b'u' => {
                    self.position += 1;
                    self.parse_hex4()?;
                }
                _ => return None,
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Option<JsonValue> {
        // Jackson limits nesting to 1000 levels by default.
        if depth > 1000 {
            return None;
        }
        self.skip_whitespace();
        match self.peek()? {
            b'{' => self.parse_object(depth),
            b'[' => self.parse_array(depth),
            quote @ (b'"' | b'\'') => self.parse_string(quote).map(JsonValue::String),
            b't' => self.parse_literal("true", JsonValue::Bool(true)),
            b'f' => self.parse_literal("false", JsonValue::Bool(false)),
            b'n' => self.parse_literal("null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => None,
        }
    }

    fn parse_literal(&mut self, literal: &str, value: JsonValue) -> Option<JsonValue> {
        let end = self.position + literal.len();
        if self.input.get(self.position..end)? != literal.as_bytes() {
            return None;
        }
        // Jackson rejects a literal followed by more identifier characters, such as `truex`.
        if self
            .input
            .get(end)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
        {
            return None;
        }
        self.position = end;
        Some(value)
    }

    fn parse_object(&mut self, depth: usize) -> Option<JsonValue> {
        self.position += 1;
        let mut fields = Vec::new();
        self.skip_whitespace();
        if self.peek()? == b'}' {
            self.position += 1;
            return Some(JsonValue::Object(fields));
        }
        loop {
            self.skip_whitespace();
            let quote = self.peek()?;
            if quote != b'"' && quote != b'\'' {
                return None;
            }
            let name = self.parse_string(quote)?;
            self.skip_whitespace();
            if self.peek()? != b':' {
                return None;
            }
            self.position += 1;
            let value = self.parse_value(depth + 1)?;
            fields.push((name, value));
            self.skip_whitespace();
            match self.peek()? {
                b',' => self.position += 1,
                b'}' => {
                    self.position += 1;
                    return Some(JsonValue::Object(fields));
                }
                _ => return None,
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Option<JsonValue> {
        self.position += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek()? == b']' {
            self.position += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_whitespace();
            match self.peek()? {
                b',' => self.position += 1,
                b']' => {
                    self.position += 1;
                    return Some(JsonValue::Array(items));
                }
                _ => return None,
            }
        }
    }

    /// Parses a string in double or single quotes. Control characters may appear unescaped.
    fn parse_string(&mut self, quote: u8) -> Option<String> {
        self.position += 1;
        let mut value = String::new();
        let mut start = self.position;
        loop {
            let c = self.peek()?;
            if c == quote {
                value.push_str(self.text.get(start..self.position)?);
                self.position += 1;
                return Some(value);
            }
            if c != b'\\' {
                self.position += 1;
                continue;
            }
            value.push_str(self.text.get(start..self.position)?);
            self.position += 1;
            let escaped = self.peek()?;
            self.position += 1;
            match escaped {
                b'"' => value.push('"'),
                b'\\' => value.push('\\'),
                b'/' => value.push('/'),
                // Jackson accepts an escaped single quote when single quotes are allowed.
                b'\'' => value.push('\''),
                b'b' => value.push('\u{8}'),
                b'f' => value.push('\u{c}'),
                b'n' => value.push('\n'),
                b'r' => value.push('\r'),
                b't' => value.push('\t'),
                b'u' => {
                    let unit = self.parse_hex4()?;
                    let c = if (0xD800..0xDC00).contains(&unit)
                        && self.input.get(self.position..self.position + 2) == Some(b"\\u")
                    {
                        let saved = self.position;
                        self.position += 2;
                        let low = self.parse_hex4()?;
                        if (0xDC00..0xE000).contains(&low) {
                            char::from_u32(0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00))
                        } else {
                            self.position = saved;
                            None
                        }
                    } else {
                        char::from_u32(unit)
                    };
                    value.push(c.unwrap_or(char::REPLACEMENT_CHARACTER));
                }
                _ => return None,
            }
            start = self.position;
        }
    }

    fn parse_hex4(&mut self) -> Option<u32> {
        let digits = self.text.get(self.position..self.position + 4)?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.position += 4;
        u32::from_str_radix(digits, 16).ok()
    }

    /// Parses a number with JSON's grammar, without a leading `+`, leading zeros, or a bare `.`.
    fn parse_number(&mut self) -> Option<JsonValue> {
        let (start, is_float) = self.scan_number()?;
        let text = self.text.get(start..self.position)?;
        let number = if is_float {
            let value = text.parse::<f64>().ok()?;
            if value.is_infinite() {
                // Jackson quotes non-finite numbers that it writes.
                let sign = if value < 0.0 { "-" } else { "" };
                format!("\"{sign}Infinity\"")
            } else {
                spark_f64_to_string(value)
            }
        } else {
            match text.parse::<i64>() {
                Ok(value) => value.to_string(),
                Err(_) => text.to_string(),
            }
        };
        Some(JsonValue::Number(number))
    }

    /// Reads a number, returning where it starts and whether it has a fraction or exponent.
    fn scan_number(&mut self) -> Option<(usize, bool)> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }
        let digits = |parser: &mut Self| {
            let begin = parser.position;
            while parser.peek().is_some_and(|c| c.is_ascii_digit()) {
                parser.position += 1;
            }
            parser.position - begin
        };
        let integral_start = self.position;
        let integral = digits(self);
        if integral == 0 || (integral > 1 && self.input[integral_start] == b'0') {
            return None;
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            self.position += 1;
            if digits(self) == 0 {
                return None;
            }
            is_float = true;
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.position += 1;
            if let Some(b'+' | b'-') = self.peek() {
                self.position += 1;
            }
            if digits(self) == 0 {
                return None;
            }
            is_float = true;
        }
        Some((start, is_float))
    }
}

/// How a matched value is written, as in Spark's `WriteStyle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    Raw,
    Quoted,
    Flatten,
}

/// A compact JSON writer that separates values the way Jackson's generator does.
#[derive(Debug, Default)]
struct Generator {
    output: String,
    /// The number of values written in each open array.
    arrays: Vec<usize>,
    root_values: usize,
}

impl Generator {
    fn before_value(&mut self) {
        match self.arrays.last_mut() {
            Some(count) => {
                if *count > 0 {
                    self.output.push(',');
                }
                *count += 1;
            }
            None => {
                if self.root_values > 0 {
                    self.output.push(' ');
                }
                self.root_values += 1;
            }
        }
    }

    fn write_raw(&mut self, text: &str) {
        self.output.push_str(text);
    }

    fn write_raw_value(&mut self, text: &str) {
        self.before_value();
        self.output.push_str(text);
    }

    fn start_array(&mut self) {
        self.before_value();
        self.output.push('[');
        self.arrays.push(0);
    }

    fn end_array(&mut self) {
        self.arrays.pop();
        self.output.push(']');
    }

    fn copy(&mut self, value: &JsonValue) {
        self.before_value();
        write_compact(&mut self.output, value);
    }
}

fn write_compact(output: &mut String, value: &JsonValue) {
    match value {
        JsonValue::Null => output.push_str("null"),
        JsonValue::Bool(true) => output.push_str("true"),
        JsonValue::Bool(false) => output.push_str("false"),
        JsonValue::Number(number) => output.push_str(number),
        JsonValue::String(s) => write_string(output, s),
        JsonValue::Array(items) => {
            output.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    output.push(',');
                }
                write_compact(output, item);
            }
            output.push(']');
        }
        JsonValue::Object(fields) => {
            output.push('{');
            for (i, (name, value)) in fields.iter().enumerate() {
                if i > 0 {
                    output.push(',');
                }
                write_string(output, name);
                output.push(':');
                write_compact(output, value);
            }
            output.push('}');
        }
    }
}

/// Writes a JSON string with the escapes Jackson uses: `"`, `\` and control characters.
fn write_string(output: &mut String, value: &str) {
    output.push('"');
    for c in value.chars() {
        match c {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{8}' => output.push_str("\\b"),
            '\u{c}' => output.push_str("\\f"),
            c if u32::from(c) < 0x20 => output.push_str(&format!("\\u{:04X}", u32::from(c))),
            c => output.push(c),
        }
    }
    output.push('"');
}

/// Spark's `GetJsonObject.evaluatePath` over a parsed value. Returns whether anything matched.
fn evaluate(
    value: &JsonValue,
    generator: &mut Generator,
    style: Style,
    path: &[PathInstruction],
) -> bool {
    use PathInstruction::*;
    match (value, path) {
        (JsonValue::String(s), []) if style == Style::Raw => {
            generator.write_raw(s);
            true
        }
        (JsonValue::Array(items), []) if style == Style::Flatten => {
            let mut dirty = false;
            for item in items {
                dirty |= evaluate(item, generator, style, &[]);
            }
            dirty
        }
        (_, []) => {
            generator.copy(value);
            true
        }
        (JsonValue::Object(fields), [Key, Named(name), rest @ ..]) => fields
            .iter()
            .filter(|(field, value)| field == name && *value != JsonValue::Null)
            .any(|(_, value)| evaluate(value, generator, style, rest)),
        // Two wildcards flatten the nested arrays into one, as Hive does.
        (JsonValue::Array(items), [Subscript, Wildcard, Subscript, Wildcard, rest @ ..]) => {
            let mut dirty = false;
            generator.start_array();
            for item in items {
                dirty |= evaluate(item, generator, Style::Flatten, rest);
            }
            generator.end_array();
            dirty
        }
        (JsonValue::Array(items), [Subscript, Wildcard, rest @ ..]) if style != Style::Quoted => {
            let next_style = match style {
                Style::Raw => Style::Quoted,
                other => other,
            };
            let mut buffer = Generator::default();
            buffer.start_array();
            let mut dirty = 0;
            for item in items {
                if evaluate(item, &mut buffer, next_style, rest) {
                    dirty += 1;
                }
            }
            buffer.end_array();
            let text = buffer.output;
            if dirty > 1 {
                generator.write_raw_value(&text);
            } else if dirty == 1 {
                generator.write_raw_value(&text[1..text.len() - 1]);
            }
            dirty > 0
        }
        (JsonValue::Array(items), [Subscript, Wildcard, rest @ ..]) => {
            let mut dirty = false;
            generator.start_array();
            for item in items {
                dirty |= evaluate(item, generator, Style::Quoted, rest);
            }
            generator.end_array();
            dirty
        }
        (JsonValue::Array(items), [Subscript, Index(index), rest @ ..]) => {
            let style = if matches!(rest, [Subscript, Wildcard, ..]) {
                Style::Quoted
            } else {
                style
            };
            usize::try_from(*index)
                .ok()
                .and_then(|index| items.get(index))
                .is_some_and(|item| evaluate(item, generator, style, rest))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(json: &str, path: &str) -> Option<String> {
        get_json_object(json, &parse_path(path)?)
    }

    const DOC: &str = r#"{"a": 1, "b": {"c": [1, 2, {"d": "x"}]}, "e": 1.50, "f": null, "g": "s", "h": true, "big": 12345678901234567890}"#;

    #[test]
    fn test_values_match_spark() {
        assert_eq!(get(DOC, "$.a").as_deref(), Some("1"));
        assert_eq!(get(DOC, "$.b").as_deref(), Some(r#"{"c":[1,2,{"d":"x"}]}"#));
        assert_eq!(get(DOC, "$.b.c[2].d").as_deref(), Some("x"));
        assert_eq!(get(DOC, "$.e").as_deref(), Some("1.5"));
        assert_eq!(get(DOC, "$.f"), None);
        assert_eq!(get(DOC, "$.h").as_deref(), Some("true"));
        assert_eq!(get(DOC, "$.big").as_deref(), Some("12345678901234567890"));
        assert_eq!(get(DOC, "$.b.c[*]").as_deref(), Some(r#"[1,2,{"d":"x"}]"#));
        assert_eq!(get(DOC, "$.zz"), None);
        assert_eq!(
            get(DOC, "$").as_deref(),
            Some(
                r#"{"a":1,"b":{"c":[1,2,{"d":"x"}]},"e":1.5,"f":null,"g":"s","h":true,"big":12345678901234567890}"#
            )
        );
        assert_eq!(get(DOC, "$.g").as_deref(), Some("s"));
    }

    #[test]
    fn test_wildcards_match_spark() {
        assert_eq!(
            get(r#"[{"a":1},{"a":2}]"#, "$[*].a").as_deref(),
            Some("[1,2]")
        );
        assert_eq!(get(r#"[{"a":1},{"b":2}]"#, "$[*].a").as_deref(), Some("1"));
        assert_eq!(get(r#"[{"b":1}]"#, "$[*].a"), None);
        assert_eq!(
            get(r#"[{"a":1},{"a":2}]"#, "$[0]").as_deref(),
            Some(r#"{"a":1}"#)
        );
        assert_eq!(get(r#"["x","y"]"#, "$[*]").as_deref(), Some(r#"["x","y"]"#));
        assert_eq!(get(r#"["x"]"#, "$[*]").as_deref(), Some(r#""x""#));
        assert_eq!(get(r#"[[1,2],[3]]"#, "$[*][*]").as_deref(), Some("[1,2,3]"));
        assert_eq!(
            get(r#"{"a":[[1,2],[3]]}"#, "$.a[0][*]").as_deref(),
            Some("[1,2]")
        );
        assert_eq!(get(r#"{"a":1}"#, "$.*"), None);
        assert_eq!(get(r#"{"a":1}"#, "$['*']"), None);
        assert_eq!(
            get(r#"{"a":[[1,2],[3]]}"#, "$.a[*][0]").as_deref(),
            Some("[1,3]")
        );
        assert_eq!(get("[[1,2],[3,4]]", "$[*][1]").as_deref(), Some("[2,4]"));
        assert_eq!(get("[1,[2,3]]", "$[*]").as_deref(), Some("[1,[2,3]]"));
        assert_eq!(get("[1,null]", "$[*]").as_deref(), Some("[1,null]"));
        assert_eq!(get("[]", "$[*]"), None);
        let nested = r#"{"a":[{"b":[1,2]},{"b":[3]}]}"#;
        assert_eq!(get(nested, "$.a[*].b").as_deref(), Some("[[1,2],[3]]"));
        assert_eq!(get(nested, "$.a[*].b[*]").as_deref(), Some("[[1,2],[3]]"));
    }

    #[test]
    fn test_parser_options_match_spark() {
        assert_eq!(get("{'a': 1}", "$.a").as_deref(), Some("1"));
        assert_eq!(get("{'a': 'it\\'s'}", "$.a").as_deref(), Some("it's"));
        assert_eq!(get(r#"{"a":1,}"#, "$.a"), None);
        assert_eq!(get("not json", "$.a"), None);
        assert_eq!(get(r#"{"a": 1.0E2}"#, "$.a").as_deref(), Some("100.0"));
        assert_eq!(get(r#"{"a": 1e20}"#, "$.a").as_deref(), Some("1.0E20"));
        assert_eq!(get(r#"{"a": -0.0}"#, "$.a").as_deref(), Some("-0.0"));
        assert_eq!(get(r#"{"a": -0}"#, "$.a").as_deref(), Some("0"));
        assert_eq!(get(r#"{"a": 01}"#, "$.a"), None);
        assert_eq!(get(r#"{"a":[]}"#, "$.a").as_deref(), Some("[]"));
        assert_eq!(get(r#"{"a":"xé"}"#, "$.a").as_deref(), Some("xé"));
        assert_eq!(get("{\"a\":\"x\ny\"}", "$.a").as_deref(), Some("x\ny"));
        assert_eq!(
            get("{\"a\":[\"x\ny\"]}", "$.a").as_deref(),
            Some(r#"["x\ny"]"#)
        );
        assert_eq!(get(r#"{"a":1} trailing"#, "$.a").as_deref(), Some("1"));
        assert_eq!(get("1 2", "$").as_deref(), Some("1"));
        assert_eq!(get("1x", "$"), None);
        assert_eq!(get("1]", "$"), None);
        assert_eq!(get("true]", "$").as_deref(), Some("true"));
        assert_eq!(get(r#"{"a":[1,2]}"#, "$.a[ 1]").as_deref(), Some("2"));
        assert_eq!(get(r#"{"a":1}"#, "$. a").as_deref(), Some("1"));
        assert_eq!(get(r#"{" a":1}"#, "$. a"), None);
        assert_eq!(get(r#"{"a":1}"#, "$ .a"), None);
        assert_eq!(get(r#"{"a":[1]}"#, "$.a[ *]"), None);
        // A syntax error in a part the path does not reach still gives NULL.
        assert_eq!(get(r#"{"a":1,"b":[1,}"#, "$.a"), None);
        assert_eq!(get(r#"{"b":"\x","a":1}"#, "$.a"), None);
        assert_eq!(get(r#"[{"x":},2]"#, "$[1]"), None);
        assert_eq!(get(r#"[1,2,3x]"#, "$[0]"), None);
        assert_eq!(get(r#"{"a":1,"b":2"#, "$.a"), None);
        assert_eq!(get(r#"{"a":1} trailing"#, "$.a").as_deref(), Some("1"));
        assert_eq!(get(r#"{"a\u0062":1}"#, "$.ab").as_deref(), Some("1"));
        assert_eq!(get(r#"{"a":1,"a":2}"#, "$.a").as_deref(), Some("1"));
        assert_eq!(get(r#"{"a":1,"a":2}"#, "$.a").as_deref(), Some("1"));
        assert_eq!(get(r#"{"a":null,"a":2}"#, "$.a").as_deref(), Some("2"));
        assert_eq!(get(r#"{"a":{"b":[1]},"c":[1,}"#, "$.a"), None);
        assert_eq!(get("", "$"), None);
        assert_eq!(get("null", "$").as_deref(), Some("null"));
        assert_eq!(
            get(r#"{"a":1e400}"#, "$.a").as_deref(),
            Some(r#""Infinity""#)
        );
        assert_eq!(get(r#"{"a":truex}"#, "$.a"), None);
        assert_eq!(get(r#"{"a":"it\'s"}"#, "$.a").as_deref(), Some("it's"));
        assert_eq!(
            get(r#"{"a":123456789.123456789}"#, "$.a").as_deref(),
            Some("1.2345678912345679E8")
        );
        assert_eq!(get(r#"{"a":1E-7}"#, "$.a").as_deref(), Some("1.0E-7"));
        assert_eq!(get("{\"a\":[\"\t\"]}", "$.a").as_deref(), Some(r#"["\t"]"#));
        assert_eq!(
            get(r#"{"a":"\u00e9\ud83d\ude00"}"#, "$.a").as_deref(),
            Some("é\u{1F600}")
        );
    }

    #[test]
    fn test_paths_match_spark() {
        assert_eq!(get(r#"{"a b":1}"#, "$.a b").as_deref(), Some("1"));
        assert_eq!(get(r#"{"a.b":1}"#, "$['a.b']").as_deref(), Some("1"));
        assert_eq!(get(r#"{"a":[1,2]}"#, "$.a[ 1 ]"), None);
        assert_eq!(get(r#"{"a":1}"#, "$.a "), None);
        assert_eq!(get(r#"{"a":1}"#, " $.a"), None);
        assert_eq!(get(r#"{"a":[1,2]}"#, "$.a[5]"), None);
        assert_eq!(parse_path("a"), None);
        assert_eq!(parse_path("$."), None);
        assert_eq!(parse_path("$[x]"), None);
        assert_eq!(parse_path("$"), Some(vec![]));
    }
}
