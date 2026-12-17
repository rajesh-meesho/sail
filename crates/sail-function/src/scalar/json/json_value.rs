// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use indexmap::IndexMap;
use jiter::{Jiter, JiterResult, Peek};
use sail_common_datafusion::display::spark_f64_to_string;

/// The most arrays and objects a document may nest. A deeper document is read as invalid,
/// which bounds the recursion of [`read_value`] on small thread stacks.
const MAX_NESTING_DEPTH: usize = 128;

/// A parsed JSON value whose numbers keep their source text, so that a DECIMAL read from a
/// number sees every digit, as Spark's JSON reader does.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum JsonValue {
    Null,
    Bool(bool),
    Number(JsonNumber),
    String(String),
    Array(Vec<JsonValue>),
    /// A repeated key keeps its first position and its last value.
    Object(IndexMap<String, JsonValue>),
}

/// The source text of a JSON number.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct JsonNumber(String);

impl JsonNumber {
    /// The value of a number written without a fraction or exponent that fits in `i64`.
    pub(super) fn as_i64(&self) -> Option<i64> {
        if self.0.contains(['.', 'e', 'E']) {
            None
        } else {
            self.0.parse().ok()
        }
    }

    /// The nearest `f64`, including `NaN` and the infinities.
    pub(super) fn as_f64(&self) -> Option<f64> {
        self.0.parse().ok()
    }

    /// The number as it was written.
    pub(super) fn text(&self) -> &str {
        &self.0
    }
}

/// The number as Spark writes one read as a STRING: an integer with all its digits, and any
/// other number as Java's `Double.toString` writes its nearest `f64`. As in Jackson, `NaN` and
/// the infinities, including a number too large for `f64`, are written as JSON strings.
impl fmt::Display for JsonNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.0.contains(['.', 'e', 'E', 'N', 'I']) {
            // An integer has no negative zero.
            return f.write_str(if self.0 == "-0" { "0" } else { &self.0 });
        }
        match self.as_f64() {
            Some(value) if value.is_finite() => f.write_str(&spark_f64_to_string(value)),
            Some(value) => write!(f, "\"{}\"", spark_f64_to_string(value)),
            None => f.write_str(&self.0),
        }
    }
}

/// Compact JSON text, with numbers written as [`JsonNumber`] displays them.
impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsonValue::Null => f.write_str("null"),
            JsonValue::Bool(value) => write!(f, "{value}"),
            JsonValue::Number(number) => write!(f, "{number}"),
            JsonValue::String(value) => write_json_string(f, value),
            JsonValue::Array(values) => {
                f.write_str("[")?;
                for (i, value) in values.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{value}")?;
                }
                f.write_str("]")
            }
            JsonValue::Object(entries) => {
                f.write_str("{")?;
                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write_json_string(f, key)?;
                    write!(f, ":{value}")?;
                }
                f.write_str("}")
            }
        }
    }
}

fn write_json_string(f: &mut fmt::Formatter<'_>, value: &str) -> fmt::Result {
    match serde_json::to_string(value) {
        Ok(text) => f.write_str(&text),
        Err(_) => Err(fmt::Error),
    }
}

/// Parses one JSON document, or returns `None` if it is not valid JSON. As in Spark, `NaN`,
/// `Infinity` and `-Infinity` are read as numbers.
pub(super) fn parse_json_value(text: &str) -> Option<JsonValue> {
    let mut jiter = Jiter::new(text.as_bytes()).with_allow_inf_nan();
    let peek = jiter.peek().ok()?;
    let value = read_value(&mut jiter, peek, 0).ok().flatten()?;
    jiter.finish().ok()?;
    Some(value)
}

/// Reads the value that starts with `peek`, or `None` when it nests too deeply.
fn read_value(jiter: &mut Jiter, peek: Peek, depth: usize) -> JiterResult<Option<JsonValue>> {
    Ok(Some(match peek {
        Peek::Null => {
            jiter.known_null()?;
            JsonValue::Null
        }
        Peek::True | Peek::False => JsonValue::Bool(jiter.known_bool(peek)?),
        Peek::String => JsonValue::String(jiter.known_str()?.to_owned()),
        Peek::Array => {
            if depth >= MAX_NESTING_DEPTH {
                return Ok(None);
            }
            let mut values = Vec::new();
            let mut next = jiter.known_array()?;
            while let Some(peek) = next {
                let Some(value) = read_value(jiter, peek, depth + 1)? else {
                    return Ok(None);
                };
                values.push(value);
                next = jiter.array_step()?;
            }
            JsonValue::Array(values)
        }
        Peek::Object => {
            if depth >= MAX_NESTING_DEPTH {
                return Ok(None);
            }
            let mut entries = IndexMap::new();
            let mut key = jiter.known_object()?.map(str::to_owned);
            while let Some(name) = key {
                let peek = jiter.peek()?;
                let Some(value) = read_value(jiter, peek, depth + 1)? else {
                    return Ok(None);
                };
                entries.insert(name, value);
                key = jiter.next_key()?.map(str::to_owned);
            }
            JsonValue::Object(entries)
        }
        _ => {
            let bytes = jiter.known_number_bytes(peek)?;
            // A number is ASCII, as the parser has validated it.
            JsonValue::Number(JsonNumber(String::from_utf8_lossy(bytes).into_owned()))
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<JsonValue, String> {
        parse_json_value(text).ok_or_else(|| format!("not valid JSON: {text}"))
    }

    #[test]
    fn test_numbers_keep_their_text() -> Result<(), String> {
        let value = parse(
            r#"{"a": 123456789012345678.123, "b": 1.10, "c": -0, "d": 1E2, "e": 7, "f": 12345678901234567890, "g": -0.0, "h": 1e-5}"#,
        )?;
        let JsonValue::Object(entries) = &value else {
            return Err(format!("not an object: {value:?}"));
        };
        let number = |key: &str| match entries.get(key) {
            Some(JsonValue::Number(number)) => Ok(number.clone()),
            other => Err(format!("{key} is not a number: {other:?}")),
        };
        assert_eq!(number("a")?.text(), "123456789012345678.123");
        assert_eq!(number("b")?.text(), "1.10");
        assert_eq!(number("b")?.to_string(), "1.1");
        assert_eq!(number("c")?.to_string(), "0");
        assert_eq!(number("d")?.to_string(), "100.0");
        assert_eq!(number("b")?.as_i64(), None);
        assert_eq!(number("b")?.as_f64(), Some(1.1));
        assert_eq!(number("c")?.as_i64(), Some(0));
        assert_eq!(number("d")?.as_i64(), None);
        assert_eq!(number("d")?.as_f64(), Some(100.0));
        assert_eq!(number("e")?.as_i64(), Some(7));
        assert_eq!(number("f")?.to_string(), "12345678901234567890");
        assert_eq!(number("g")?.to_string(), "-0.0");
        assert_eq!(number("h")?.to_string(), "1.0E-5");
        assert_eq!(
            value.to_string(),
            r#"{"a":1.2345678901234568E17,"b":1.1,"c":0,"d":100.0,"e":7,"f":12345678901234567890,"g":-0.0,"h":1.0E-5}"#
        );
        Ok(())
    }

    #[test]
    fn test_repeated_keys_keep_the_first_position_and_last_value() -> Result<(), String> {
        let value = parse(r#"{"a": 1, "b": "x\"y", "a": [true, null]}"#)?;
        assert_eq!(value.to_string(), r#"{"a":[true,null],"b":"x\"y"}"#);
        Ok(())
    }

    #[test]
    fn test_non_finite_numbers() -> Result<(), String> {
        let value = parse("[NaN, Infinity, -Infinity]")?;
        let JsonValue::Array(values) = &value else {
            return Err(format!("not an array: {value:?}"));
        };
        let floats = values
            .iter()
            .map(|value| match value {
                JsonValue::Number(number) => Ok(number.as_f64()),
                other => Err(format!("not a number: {other:?}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert!(floats[0].is_some_and(f64::is_nan));
        assert_eq!(floats[1..], [Some(f64::INFINITY), Some(f64::NEG_INFINITY)]);
        assert_eq!(value.to_string(), r#"["NaN","Infinity","-Infinity"]"#);
        let value = parse("[1e400, -1e400, 1e-400]")?;
        assert_eq!(value.to_string(), r#"["Infinity","-Infinity",0.0]"#);
        Ok(())
    }

    #[test]
    fn test_invalid_documents() {
        for text in ["", "{", "[1,]", "{\"a\": 1} x", "nan", "01", "'a'"] {
            assert_eq!(parse_json_value(text), None, "{text}");
        }
        let deep = "[".repeat(MAX_NESTING_DEPTH + 1) + &"]".repeat(MAX_NESTING_DEPTH + 1);
        assert_eq!(parse_json_value(&deep), None);
        let deep = "[".repeat(MAX_NESTING_DEPTH) + &"]".repeat(MAX_NESTING_DEPTH);
        assert!(parse_json_value(&deep).is_some());
    }
}
