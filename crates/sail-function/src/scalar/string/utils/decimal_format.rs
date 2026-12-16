// SPDX-License-Identifier: Apache-2.0

use datafusion_common::{Result, exec_err};

/// Spark's default pattern when an empty string is passed to format_number.
const DEFAULT_PATTERN: &str = "#,###,###,###,###,###,##0";

/// Parsed representation of a DecimalFormat pattern.
#[derive(Debug, Clone)]
pub struct ParsedPattern {
    pub grouping_size: usize,
    pub min_integer_digits: usize,
    pub decimal_digits: usize,
    pub min_decimal_digits: usize,
}

/// Validates that a pattern contains only valid DecimalFormat characters.
fn validate_pattern(pattern: &str) -> Result<()> {
    let dot_count = pattern.chars().filter(|c| *c == '.').count();
    if dot_count > 1 {
        return exec_err!(
            "`format_number` pattern contains multiple decimal separators: '{pattern}'"
        );
    }
    for ch in pattern.chars() {
        if !matches!(ch, '#' | '0' | ',' | '.') {
            return exec_err!(
                "`format_number` pattern contains invalid character '{ch}': '{pattern}'"
            );
        }
    }
    Ok(())
}

/// Parses a DecimalFormat pattern string into its components.
pub fn parse_pattern(pattern: &str) -> Result<ParsedPattern> {
    let pattern = if pattern.is_empty() {
        DEFAULT_PATTERN
    } else {
        pattern
    };
    validate_pattern(pattern)?;

    let (integer_part, frac_part) = match pattern.find('.') {
        Some(pos) => (&pattern[..pos], Some(&pattern[pos + 1..])),
        None => (pattern, None),
    };

    let grouping_size = match integer_part.rfind(',') {
        Some(last_comma) => integer_part.len() - last_comma - 1,
        None => 0,
    };

    let min_integer_digits = integer_part.chars().filter(|c| *c == '0').count();

    let decimal_digits =
        frac_part.map_or(0, |f| f.chars().filter(|c| *c == '#' || *c == '0').count());
    let min_decimal_digits = frac_part.map_or(0, |f| f.chars().filter(|c| *c == '0').count());

    Ok(ParsedPattern {
        grouping_size,
        min_integer_digits,
        decimal_digits,
        min_decimal_digits,
    })
}

/// A number to format as Java's `DecimalFormat` does in Spark's `format_number`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FormatInput {
    /// A DOUBLE, or a FLOAT widened to DOUBLE.
    Float(f64),
    /// An exact value: an integer, or the unscaled value and scale of a DECIMAL.
    Exact { unscaled: i128, scale: u32 },
}

impl FormatInput {
    /// Java's text for a value that has no digits, such as infinity.
    pub fn non_finite_text(&self) -> Option<&'static str> {
        match self {
            FormatInput::Float(v) if v.is_nan() => Some("NaN"),
            FormatInput::Float(v) if v.is_infinite() && *v > 0.0 => Some("\u{221e}"),
            FormatInput::Float(v) if v.is_infinite() => Some("-\u{221e}"),
            _ => None,
        }
    }

    /// Writes the value with exactly `decimal_places` fraction digits and no grouping.
    ///
    /// A DOUBLE is written with the digits of its shortest representation, padded with zeros;
    /// when digits must be dropped it is rounded by its exact binary value, half to even. An exact
    /// value is rounded half to even. A negative value that rounds to zero keeps its sign.
    pub fn to_fixed(self, decimal_places: usize) -> String {
        match self {
            FormatInput::Float(value) => {
                let shortest = format!("{value}");
                let fraction = shortest.split_once('.').map_or(0, |(_, f)| f.len());
                if decimal_places < fraction {
                    format!("{value:.decimal_places$}")
                } else if fraction == 0 {
                    if decimal_places == 0 {
                        shortest
                    } else {
                        format!("{shortest}.{}", "0".repeat(decimal_places))
                    }
                } else {
                    format!("{shortest}{}", "0".repeat(decimal_places - fraction))
                }
            }
            FormatInput::Exact { unscaled, scale } => {
                let negative = unscaled < 0;
                let mut magnitude = unscaled.unsigned_abs();
                let mut scale = scale as usize;
                if decimal_places < scale {
                    let drop = (scale - decimal_places) as u32;
                    match 10u128.checked_pow(drop) {
                        Some(factor) => {
                            let (quotient, remainder) = (magnitude / factor, magnitude % factor);
                            let twice = remainder * 2;
                            magnitude = if twice > factor || (twice == factor && quotient % 2 == 1)
                            {
                                quotient + 1
                            } else {
                                quotient
                            };
                        }
                        None => magnitude = 0,
                    }
                    scale = decimal_places;
                }
                let mut digits = magnitude.to_string();
                if digits.len() <= scale {
                    digits = format!("{}{digits}", "0".repeat(scale + 1 - digits.len()));
                }
                let (integer, fraction) = digits.split_at(digits.len() - scale);
                let mut text = String::with_capacity(digits.len() + decimal_places + 2);
                if negative {
                    text.push('-');
                }
                text.push_str(integer);
                if decimal_places > 0 {
                    text.push('.');
                    text.push_str(fraction);
                    text.push_str(&"0".repeat(decimal_places - scale));
                }
                text
            }
        }
    }
}

/// Formats a number using a parsed DecimalFormat pattern.
pub fn format_with_parsed_pattern(value: &FormatInput, parsed: &ParsedPattern) -> String {
    if let Some(text) = value.non_finite_text() {
        return text.to_string();
    }
    let formatted = value.to_fixed(parsed.decimal_digits);
    let trimmed =
        trim_optional_decimals(&formatted, parsed.decimal_digits, parsed.min_decimal_digits);
    let padded = pad_integer_digits(&trimmed, parsed.min_integer_digits);
    if parsed.grouping_size > 0 {
        insert_grouping(&padded, parsed.grouping_size)
    } else {
        padded
    }
}

/// Trims trailing optional decimal zeros (those beyond min_decimal_digits).
fn trim_optional_decimals(
    formatted: &str,
    decimal_digits: usize,
    min_decimal_digits: usize,
) -> String {
    if decimal_digits <= min_decimal_digits {
        return formatted.to_string();
    }

    let (int_part, dec_part) = match formatted.split_once('.') {
        Some((i, d)) => (i, d),
        None => return formatted.to_string(),
    };

    let mut dec_chars: Vec<char> = dec_part.chars().collect();
    while dec_chars.len() > min_decimal_digits && dec_chars.last() == Some(&'0') {
        dec_chars.pop();
    }

    if dec_chars.is_empty() {
        int_part.to_string()
    } else {
        format!("{}.{}", int_part, dec_chars.iter().collect::<String>())
    }
}

/// Pads the integer part with leading zeros to meet the minimum digit count.
fn pad_integer_digits(s: &str, min_digits: usize) -> String {
    if min_digits <= 1 {
        return s.to_string();
    }

    let (integer_part, rest) = match s.find('.') {
        Some(pos) => (&s[..pos], Some(&s[pos..])),
        None => (s, None),
    };

    let negative = integer_part.starts_with('-');
    let digits = if negative {
        &integer_part[1..]
    } else {
        integer_part
    };

    if digits.len() >= min_digits {
        return s.to_string();
    }

    let padding = min_digits - digits.len();
    let mut result = String::with_capacity(s.len() + padding);
    if negative {
        result.push('-');
    }
    for _ in 0..padding {
        result.push('0');
    }
    result.push_str(digits);
    if let Some(r) = rest {
        result.push_str(r);
    }
    result
}

/// Inserts grouping separators into the integer part of a formatted number string.
pub fn insert_grouping(s: &str, grouping_size: usize) -> String {
    if grouping_size == 0 {
        return s.to_string();
    }

    let (integer_part, decimal_part) = match s.find('.') {
        Some(pos) => (&s[..pos], Some(&s[pos..])),
        None => (s, None),
    };

    let negative = integer_part.starts_with('-');
    let digits = if negative {
        &integer_part[1..]
    } else {
        integer_part
    };

    let mut result = String::with_capacity(s.len() + digits.len() / grouping_size);
    if negative {
        result.push('-');
    }

    let len = digits.len();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i) % grouping_size == 0 {
            result.push(',');
        }
        result.push(ch);
    }

    if let Some(dec) = decimal_part {
        result.push_str(dec);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_to_fixed_matches_java_decimal_format() {
        let exact = |unscaled: i128, scale: u32, d: usize| {
            FormatInput::Exact { unscaled, scale }.to_fixed(d)
        };
        assert_eq!(exact(2675, 3, 2), "2.68");
        assert_eq!(exact(2665, 3, 2), "2.66");
        assert_eq!(exact(25, 1, 0), "2");
        assert_eq!(exact(35, 1, 0), "4");
        assert_eq!(exact(-1, 3, 2), "-0.00");
        assert_eq!(exact(123_456_789_012_345_678, 4, 4), "12345678901234.5678");
        assert_eq!(
            exact(9_223_372_036_854_775_807, 0, 1),
            "9223372036854775807.0"
        );
        assert_eq!(exact(5, 0, 2), "5.00");
        let float = |v: f64, d: usize| FormatInput::Float(v).to_fixed(d);
        assert_eq!(float(2.675, 2), "2.67");
        assert_eq!(float(0.000125, 5), "0.00013");
        assert_eq!(float(0.1 + 0.2, 20), "0.30000000000000004000");
        assert_eq!(
            float(1.234_567_890_123_456_7e20, 1),
            "123456789012345670000.0"
        );
        assert_eq!(float(1e-7, 10), "0.0000001000");
        assert_eq!(float(-0.0, 2), "-0.00");
        assert_eq!(float(-0.001, 2), "-0.00");
        assert_eq!(float(2.5, 0), "2");
        assert_eq!(float(f64::from(0.1f32), 10), "0.1000000015");
    }
}
