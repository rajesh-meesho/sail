// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, LazyLock};

use datafusion::arrow::datatypes::DataType;
use datafusion::functions::expr_fn;
use datafusion::functions::regex::expr_fn as regex_fn;
use datafusion::functions::regex::regexpcount::RegexpCountFunc;
use datafusion_common::types::NativeType;
use datafusion_common::{DFSchema, ScalarValue};
use datafusion_expr::expr::{HigherOrderFunction, Lambda, LambdaVariable};
use datafusion_expr::{
    ExprSchemable, HigherOrderUDF, Operator, ScalarUDF, cast, expr, lit, try_cast, when,
};
use datafusion_functions_nested::expr_fn::array_element;
use datafusion_spark::function::math::expr_fn as math_fn;
use datafusion_spark::function::string::elt::SparkElt;
use datafusion_spark::function::string::expr_fn as string_fn;
use datafusion_spark::function::string::format_string::FormatStringFunc;
use datafusion_spark::function::string::length::SparkLengthFunc;
use regex_syntax::hir::Look;
use sail_common_datafusion::utils::items::ItemTaker;
use sail_function::scalar::array::array_transform::ArrayTransform;
use sail_function::scalar::conversion::cast_string_to_int32::CastStringToInt32;
use sail_function::scalar::conversion::legacy_cast_to_integer::LegacyCastToInteger;
use sail_function::scalar::conversion::to_string::ToUtf8;
use sail_function::scalar::string::base32::{FromBase32, ToBase32};
use sail_function::scalar::string::base64::{Base64, Unbase64};
use sail_function::scalar::string::btrim::BTrimFunc;
use sail_function::scalar::string::concat_ws::ConcatWs;
use sail_function::scalar::string::encode_decode::{Decode, Encode};
use sail_function::scalar::string::format_float::{FloatConversion, FormatFloatConversion};
use sail_function::scalar::string::format_number::FormatNumber;
use sail_function::scalar::string::initcap::InitCap;
use sail_function::scalar::string::jaro_winkler::JaroWinklerSimilarity;
use sail_function::scalar::string::length::{BitLength, OctetLength};
use sail_function::scalar::string::levenshtein::Levenshtein;
use sail_function::scalar::string::lower::LowerFunc;
use sail_function::scalar::string::ltrim::LtrimFunc;
use sail_function::scalar::string::make_valid_utf8::MakeValidUtf8;
use sail_function::scalar::string::mask::Mask;
use sail_function::scalar::string::quote::Quote;
use sail_function::scalar::string::randstr::Randstr;
use sail_function::scalar::string::regexp_extract_all::{RegexpExtract, RegexpExtractAll};
use sail_function::scalar::string::regexp_instr::RegexpInstr;
use sail_function::scalar::string::replace::ReplaceFunc;
use sail_function::scalar::string::rtrim::RtrimFunc;
use sail_function::scalar::string::sentences::Sentences;
use sail_function::scalar::string::soundex::Soundex;
use sail_function::scalar::string::split::Split;
use sail_function::scalar::string::to_binary::{ToBinary, TryToBinary};
use sail_function::scalar::string::to_char::ToChar;
use sail_function::scalar::string::to_number::ToNumber;
use sail_function::scalar::string::upper::UpperFunc;

use crate::error::{PlanError, PlanResult};
use crate::function::common::{
    FunctionContextInput, ScalarFunction, ScalarFunctionInput, legacy_cast_string_to_number,
};
use crate::function::scalar::datetime::date_format;
use crate::function::scalar::lambda::lambda_with_fresh_parameter;

fn is_single_capture_extract(pattern: &expr::Expr, replacement: &expr::Expr) -> bool {
    let (expr::Expr::Literal(pattern, _), expr::Expr::Literal(replacement, _)) =
        (pattern, replacement)
    else {
        return false;
    };
    let (Some(pattern), Some("$1")) = (
        pattern.try_as_str().flatten(),
        replacement.try_as_str().flatten(),
    ) else {
        return false;
    };
    if !pattern.starts_with('^') {
        return false;
    }
    let Some(short_pattern) = pattern.strip_suffix(".*$") else {
        return false;
    };

    // Absolute start anchoring makes global and single replacement equivalent.
    regex_syntax::parse(short_pattern).is_ok_and(|pattern| {
        let properties = pattern.properties();
        properties.look_set_prefix().contains(Look::Start)
            && properties.explicit_captures_len() == 1
    })
}

fn regexp_replace(string: expr::Expr, pattern: expr::Expr, replacement: expr::Expr) -> expr::Expr {
    if is_single_capture_extract(&pattern, &replacement) {
        regex_fn::regexp_replace(string, pattern, lit("${1}"), None)
    } else {
        regex_fn::regexp_replace(string, pattern, replacement, Some(lit("g")))
    }
}

fn regexp_substr(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let (string, pattern) = input
        .arguments
        .two()
        .map_err(|_| PlanError::invalid("regexp_substr requires 2 arguments"))?;
    let wrapped_pattern = expr_fn::concat_ws(lit(""), vec![lit("("), pattern, lit(")")]);
    let matches = regex_fn::regexp_match(string, wrapped_pattern, None);
    Ok(array_element(matches, lit(1i64)))
}

fn regexp_instr(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let (string, pattern, index) = match input.arguments.len() {
        2 => {
            let (string, pattern) = input.arguments.two()?;
            (string, pattern, lit(0i32))
        }
        3 => input.arguments.three()?,
        _ => {
            return Err(PlanError::analysis(
                "regexp_instr requires 2 or 3 arguments",
            ));
        }
    };
    let schema = input.function_context.schema;
    for arg in [&string, &pattern] {
        if arg.get_type(schema)?.is_nested() {
            return Err(PlanError::analysis(
                "regexp_instr requires string arguments",
            ));
        }
    }
    let index_type = index.get_type(schema)?;
    if !(index_type.is_numeric() || index_type.is_string() || index_type.is_null()) {
        return Err(PlanError::analysis(
            "regexp_instr requires an integer index",
        ));
    }
    let ansi_mode = input.function_context.plan_config.ansi_mode;
    let index = if index_type.is_string() && !ansi_mode {
        ScalarUDF::from(CastStringToInt32::new()).call(vec![index])
    } else {
        // ANSI conversion is deferred until the search arguments are evaluated.
        // Non-ANSI numeric narrowing preserves NULLs, and the converted value is unused.
        index
    };
    Ok(expr::Expr::HigherOrderFunction(
        expr::HigherOrderFunction::new(
            Arc::new(HigherOrderUDF::new_from_impl(RegexpInstr::new(ansi_mode))),
            vec![
                cast(string, DataType::Utf8),
                cast(pattern, DataType::Utf8),
                lambda_with_fresh_parameter(index, "_regexp_instr")?,
            ],
        ),
    ))
}

/// `format_string` with a literal format. Java writes a FLOAT or DOUBLE for `%e`, `%f` and `%g`
/// from the digits of `Double.toString` rounded half up, which [`FormatFloatConversion`] does,
/// and writes a FLOAT, DOUBLE or BOOLEAN for `%s` as `CAST(value AS STRING)` does, such as
/// `1.0E10`, and a DECIMAL as `BigDecimal.toString` does in both ANSI modes, such as `0E-10`.
/// Each such conversion is planned as a `%s` conversion of a string computed for it, added as a
/// new argument; the other conversions are given explicit argument indexes.
fn format_string(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        mut arguments,
        function_context,
    } = input;
    let Some(expr::Expr::Literal(
        ScalarValue::Utf8(Some(format))
        | ScalarValue::LargeUtf8(Some(format))
        | ScalarValue::Utf8View(Some(format)),
        _,
    )) = arguments.first()
    else {
        return Ok(ScalarUDF::from(FormatStringFunc::new()).call(arguments));
    };
    let format = format.clone();
    let conversions = format_conversions(&format);
    // A conversion without an argument raises as in Java. Arguments added below must not take
    // its place.
    if conversions
        .iter()
        .any(|c| c.argument.is_some_and(|index| index >= arguments.len()))
    {
        return Ok(ScalarUDF::from(FormatStringFunc::new()).call(arguments));
    }
    let mut added = vec![];
    let mut rewritten = Vec::with_capacity(conversions.len());
    for conversion in &conversions {
        let Some(index) = conversion.argument.filter(|&index| index > 0) else {
            rewritten.push(None);
            continue;
        };
        let Some(argument) = arguments.get(index) else {
            rewritten.push(None);
            continue;
        };
        let body = format[conversion.body.clone()].replace('<', "");
        let data_type = argument.get_type(function_context.schema)?;
        let text = match (conversion.conversion, data_type) {
            (b'e' | b'E' | b'f' | b'g' | b'G', DataType::Float32 | DataType::Float64)
                if FloatConversion::parse(&body).is_some() =>
            {
                Some((
                    ScalarUDF::from(FormatFloatConversion::new()).call(vec![
                        cast(argument.clone(), DataType::Float64),
                        lit(body.clone()),
                    ]),
                    "s".to_string(),
                ))
            }
            (b's' | b'S', DataType::Float32 | DataType::Float64 | DataType::Boolean) => Some((
                implicit_string_argument(argument.clone(), &function_context)?,
                body,
            )),
            (b's' | b'S', DataType::Decimal128(..) | DataType::Decimal256(..)) => Some((
                ScalarUDF::from(ToUtf8::new().with_java_decimal_notation(true))
                    .call(vec![argument.clone()]),
                body,
            )),
            _ => None,
        };
        rewritten.push(text.map(|(argument, body)| {
            added.push(argument);
            format!("%{}${body}", arguments.len() + added.len() - 1)
        }));
    }
    if added.is_empty() {
        return Ok(ScalarUDF::from(FormatStringFunc::new()).call(arguments));
    }
    let mut planned = String::with_capacity(format.len());
    let mut end = 0;
    for (conversion, text) in conversions.iter().zip(rewritten) {
        planned.push_str(&format[end..conversion.start]);
        end = conversion.end;
        match (text, conversion.argument) {
            (Some(text), _) => planned.push_str(&text),
            (None, Some(index)) => {
                let body = format[conversion.body.clone()].replace('<', "");
                planned.push_str(&format!("%{index}${body}"));
            }
            (None, None) => planned.push_str(&format[conversion.start..conversion.end]),
        }
    }
    planned.push_str(&format[end..]);
    arguments[0] = lit(planned);
    arguments.extend(added);
    Ok(ScalarUDF::from(FormatStringFunc::new()).call(arguments))
}

/// A conversion of a `format_string` format.
struct FormatConversion {
    /// The byte range of the conversion, from its `%`.
    start: usize,
    end: usize,
    /// The byte range of the flags, width, precision and conversion, after any `n$` index.
    body: std::ops::Range<usize>,
    /// The position of the argument in the function call, where the format is at 0.
    argument: Option<usize>,
    /// The conversion character, such as `s` or `f`.
    conversion: u8,
}

/// The conversions of a Java format string that take an argument, with the arguments they refer
/// to.
fn format_conversions(format: &str) -> Vec<FormatConversion> {
    let bytes = format.as_bytes();
    let mut conversions = Vec::new();
    let mut next = 1;
    let mut previous = None;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        let digits = |i: usize| bytes[i..].iter().take_while(|b| b.is_ascii_digit()).count();
        let mut explicit = None;
        let n = digits(i);
        if n > 0 && bytes.get(i + n) == Some(&b'$') {
            // An index too large to parse refers to no argument.
            explicit = Some(format[i..i + n].parse::<usize>().ok());
            i += n + 1;
        }
        let body_start = i;
        let mut relative = false;
        while let Some(&b) = bytes.get(i) {
            if !b"-#+ 0,(<".contains(&b) {
                break;
            }
            relative |= b == b'<';
            i += 1;
        }
        i += digits(i);
        if bytes.get(i) == Some(&b'.') {
            i += digits(i + 1) + 1;
        }
        let Some(&conversion) = bytes.get(i) else {
            break;
        };
        i += 1;
        if matches!(conversion, b'%' | b'n') {
            continue;
        }
        if matches!(conversion, b't' | b'T') {
            i += 1;
        }
        let Some(end) = (i <= bytes.len() && format.is_char_boundary(i)).then_some(i) else {
            break;
        };
        let argument = if relative {
            previous
        } else if let Some(index) = explicit {
            index
        } else {
            next += 1;
            Some(next - 1)
        };
        previous = argument;
        conversions.push(FormatConversion {
            start,
            end,
            body: body_start..end,
            argument,
            conversion,
        });
    }
    conversions
}

/// Wraps a function whose arguments at `indexes` Spark takes as INT, such as a position, a length
/// or a count, so that those arguments are cast to INT as Spark's implicit cast does.
pub(super) fn with_int_arguments(
    indexes: &'static [usize],
    function: ScalarFunction,
) -> ScalarFunction {
    Arc::new(move |input: ScalarFunctionInput| {
        let ScalarFunctionInput {
            arguments,
            function_context,
        } = input;
        let arguments = arguments
            .into_iter()
            .enumerate()
            .map(|(index, arg)| {
                if indexes.contains(&index) {
                    int_argument(arg, &function_context)
                } else {
                    Ok(arg)
                }
            })
            .collect::<PlanResult<Vec<_>>>()?;
        function(ScalarFunctionInput {
            arguments,
            function_context,
        })
    })
}

/// Casts a FLOAT, DOUBLE, DECIMAL or string argument to INT as `CAST(value AS INT)` does. A
/// number is rounded toward zero. Integer arguments are left as they are.
fn int_argument(
    arg: expr::Expr,
    function_context: &FunctionContextInput,
) -> PlanResult<expr::Expr> {
    integer_argument(arg, function_context, DataType::Int32)
}

/// Casts a FLOAT, DOUBLE, DECIMAL or string argument to the integer type `to` as `CAST` does.
/// Integer arguments are left as they are.
fn integer_argument(
    arg: expr::Expr,
    function_context: &FunctionContextInput,
    to: DataType,
) -> PlanResult<expr::Expr> {
    let ansi_mode = function_context.plan_config.ansi_mode;
    let from = arg.get_type(function_context.schema)?;
    Ok(match from {
        DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..) => {
            if !ansi_mode && LegacyCastToInteger::applies(&from, &to) {
                ScalarUDF::new_from_impl(LegacyCastToInteger::new(to)).call(vec![arg])
            } else {
                cast(arg, to)
            }
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View if !ansi_mode => {
            legacy_cast_string_to_number(arg, &to)
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => cast(arg, to),
        _ => arg,
    })
}

/// Spark's `chr`: the character of the low 8 bits of the BIGINT code, such as `A` for 321, or
/// an empty string for a negative code.
fn chr(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        arguments,
        function_context,
    } = input;
    let code = integer_argument(arguments.one()?, &function_context, DataType::Int64)?;
    let code = cast(code, DataType::Int64);
    Ok(
        when(code.clone().lt(lit(0_i64)), lit("")).otherwise(expr_fn::chr(
            expr::Expr::BinaryExpr(expr::BinaryExpr::new(
                Box::new(code),
                Operator::BitwiseAnd,
                Box::new(lit(255_i64)),
            )),
        ))?,
    )
}

/// Wraps a function whose arguments Spark takes as strings where `is_string` holds for their
/// index, so that those arguments are cast with [`atomic_string_argument`].
pub(super) fn with_string_arguments(
    is_string: fn(usize) -> bool,
    function: ScalarFunction,
) -> ScalarFunction {
    Arc::new(move |input: ScalarFunctionInput| {
        let ScalarFunctionInput {
            arguments,
            function_context,
        } = input;
        let arguments = arguments
            .into_iter()
            .enumerate()
            .map(|(index, arg)| {
                if is_string(index) {
                    atomic_string_argument(arg, &function_context)
                } else {
                    Ok(arg)
                }
            })
            .collect::<PlanResult<Vec<_>>>()?;
        function(ScalarFunctionInput {
            arguments,
            function_context,
        })
    })
}

/// Casts a number, BOOLEAN, date, time, timestamp or interval argument of a string function to
/// a string as `CAST(value AS STRING)` does, so `1.0E10` is `1.0E10`. Strings, binary values and
/// other types are left as they are.
fn atomic_string_argument(
    arg: expr::Expr,
    function_context: &FunctionContextInput,
) -> PlanResult<expr::Expr> {
    let data_type = arg.get_type(function_context.schema)?;
    if data_type.is_numeric() || data_type.is_temporal() || data_type == DataType::Boolean {
        implicit_string_argument(arg, function_context)
    } else {
        Ok(arg)
    }
}

fn substr(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        mut arguments,
        function_context,
    } = input;
    let length_opt = (arguments.len() == 3).then(|| arguments.pop()).flatten();
    let (string, position) = arguments
        .two()
        .map_err(|_| PlanError::invalid("substr requires 2 or 3 arguments"))?;
    let string = cast_to_logical_string_or_try(
        atomic_string_argument(string, &function_context)?,
        function_context.schema,
        false,
    )?;
    // Spark takes the characters from `start` to `start + length`, both 0-based, where `start` is
    // `position - 1` for a positive position, 0 for position 0, and counts from the end of the
    // string for a negative position. Both ends are clamped to the string, so a negative length
    // or a range before the start of the string gives an empty string. A literal position of 1
    // or more is passed as it is, and a literal position 0 is the same as 1.
    let literal_position = match integer_literal(&position) {
        Some(n) if n > 0 => Some(position.clone()),
        Some(0) => Some(lit(1i64)),
        _ => None,
    };
    let substr_res = match (literal_position, length_opt) {
        (Some(position), None) => expr_fn::substr(string, position),
        (Some(position), Some(length)) => {
            expr_fn::substring(string, position, non_negative(length)?)
        }
        (None, length) => {
            let position = cast(position, DataType::Int64);
            let start = when(position.clone().gt(lit(0i64)), position.clone() - lit(1i64))
                .when(position.clone().eq(lit(0i64)), lit(0i64))
                .otherwise(
                    cast(expr_fn::char_length(string.clone()), DataType::Int64) + position,
                )?;
            let clamped_start = non_negative(start.clone())?;
            match length {
                None => expr_fn::substr(string, clamped_start + lit(1i64)),
                Some(length) => expr_fn::substring(
                    string,
                    clamped_start.clone() + lit(1i64),
                    non_negative(start + cast(length, DataType::Int64) - clamped_start)?,
                ),
            }
        }
    };
    // TODO: Spark client throws "UNEXPECTED EXCEPTION: ArrowInvalid('Unrecognized type: 24')"
    //  when the return type is Utf8View.
    Ok(cast(substr_res, DataType::Utf8))
}

/// `lpad` or `rpad` with a negative length clamped to 0, which gives an empty string as in Spark.
fn pad(
    function: fn(Vec<expr::Expr>) -> expr::Expr,
    mut args: Vec<expr::Expr>,
) -> PlanResult<expr::Expr> {
    if let Some(length) = args.get_mut(1) {
        let value = std::mem::replace(length, lit(ScalarValue::Null));
        *length = non_negative(value)?;
    }
    Ok(function(args))
}

fn integer_literal(expr: &expr::Expr) -> Option<i64> {
    match expr {
        expr::Expr::Literal(ScalarValue::Int64(Some(n)), _) => Some(*n),
        expr::Expr::Literal(ScalarValue::Int32(Some(n)), _) => Some(i64::from(*n)),
        _ => None,
    }
}

/// The value, or 0 where it is negative. NULL stays NULL. An integer literal that is not negative
/// is returned as it is, and other values are cast to BIGINT.
fn non_negative(value: expr::Expr) -> PlanResult<expr::Expr> {
    if integer_literal(&value).is_some_and(|n| n >= 0) {
        return Ok(value);
    }
    let value = cast(value, DataType::Int64);
    Ok(when(value.clone().lt(lit(0i64)), lit(0i64)).otherwise(value)?)
}

fn overlay(mut args: Vec<expr::Expr>) -> PlanResult<expr::Expr> {
    if args.len() == 4
        && matches!(
            args[3],
            expr::Expr::Literal(ScalarValue::Int64(Some(-1)), _)
                | expr::Expr::Literal(ScalarValue::Int32(Some(-1)), _)
        )
    {
        args.pop();
    }
    Ok(expr_fn::overlay(args))
}

fn position(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        mut arguments,
        function_context,
    } = input;
    let start_opt = (arguments.len() == 3).then(|| arguments.pop()).flatten();
    let (substr, str) = arguments
        .into_iter()
        .map(|expr| {
            cast_to_logical_string_or_try(
                atomic_string_argument(expr, &function_context)?,
                function_context.schema,
                false,
            )
        })
        .collect::<PlanResult<Vec<_>>>()?
        .two()
        .map_err(|_| PlanError::invalid("position requires 2 or 3 arguments"))?;
    Ok(match start_opt {
        Some(start) => {
            let str_from_pos = expr_fn::substr(str, start.clone());
            let pos = expr_fn::strpos(str_from_pos, substr);
            when(start.clone().lt_eq(lit(0)), lit(0))
                .when(pos.clone().eq(lit(0)), lit(0))
                .when(pos.clone().gt(lit(0)), start + pos - lit(1))
                .end()?
        }
        None => expr_fn::strpos(str, substr),
    })
}

fn space(n: expr::Expr) -> expr::Expr {
    expr_fn::repeat(lit(" "), n)
}

fn replace(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        mut arguments,
        function_context,
    } = input;
    let replacement = (arguments.len() == 3)
        .then(|| arguments.pop())
        .flatten()
        .unwrap_or_else(|| lit(""));
    let (str, substr) = arguments
        .two()
        .map_err(|_| PlanError::invalid("replace requires 2 or 3 arguments"))?;
    let arguments = [str, substr, replacement]
        .into_iter()
        .map(|arg| implicit_string_argument(arg, &function_context))
        .collect::<PlanResult<Vec<_>>>()?;
    Ok(ScalarUDF::from(ReplaceFunc::new()).call(arguments))
}

/// Like Spark's `upper` and `lower`, binary input becomes a string with each invalid UTF-8
/// sequence replaced by U+FFFD, and non-null input stays non-null.
fn case_conversion_argument(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let schema = input.function_context.schema;
    let arg = atomic_string_argument(input.arguments.one()?, &input.function_context)?;
    match arg.get_type(schema)? {
        DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => {
            Ok(ScalarUDF::from(MakeValidUtf8::preserving_nullability()).call(vec![arg]))
        }
        _ => cast_to_logical_string_or_try(arg, schema, false),
    }
}

fn lower(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    Ok(ScalarUDF::from(LowerFunc::new()).call(vec![case_conversion_argument(input)?]))
}

fn upper(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    Ok(ScalarUDF::from(UpperFunc::new()).call(vec![case_conversion_argument(input)?]))
}

fn startswith(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    in_str_str_out_bool(expr_fn::starts_with)(input)
}

fn endswith(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    in_str_str_out_bool(expr_fn::ends_with)(input)
}

fn contains(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    in_str_str_out_bool(expr_fn::contains)(input)
}

/// Spark measures the character length of string data and the byte length of binary data,
/// so binary must reach the function as-is. Any other type is measured as its string form,
/// via the Spark-compatible cast rather than the Arrow one, which renders a timestamp with
/// a time zone suffix. Collections have no string form in Spark and are rejected.
fn length_argument(input: ScalarFunctionInput, name: &str) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        arguments,
        function_context,
    } = input;
    let arg = arguments.one()?;
    let data_type = arg.get_type(function_context.schema)?;
    match data_type {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => Ok(arg),
        DataType::FixedSizeBinary(_) => Ok(cast(arg, DataType::Binary)),
        DataType::Null => Ok(cast(arg, DataType::Utf8)),
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::FixedSizeList(_, _)
        | DataType::Struct(_)
        | DataType::Map(_, _)
        | DataType::Union(_, _) => Err(PlanError::invalid(format!(
            "`{name}` does not support {data_type} input"
        ))),
        _ => Ok(ScalarUDF::from(
            ToUtf8::new()
                .with_timezone(Some(function_context.plan_config.session_timezone.clone())),
        )
        .call(vec![arg])),
    }
}

fn length(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arg = length_argument(input, "length")?;
    Ok(ScalarUDF::from(SparkLengthFunc::new()).call(vec![arg]))
}

fn bit_length(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arg = length_argument(input, "bit_length")?;
    Ok(ScalarUDF::from(BitLength::new()).call(vec![arg]))
}

fn octet_length(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arg = length_argument(input, "octet_length")?;
    Ok(ScalarUDF::from(OctetLength::new()).call(vec![arg]))
}

fn ascii(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    in_str_out_i32(expr_fn::ascii)(input)
}

fn btrim(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let arguments = input
        .arguments
        .into_iter()
        .map(|arg| implicit_string_argument(arg, &input.function_context))
        .collect::<PlanResult<Vec<_>>>()?;
    Ok(ScalarUDF::from(BTrimFunc::new()).call(arguments))
}

/// `trim`, `ltrim` and `rtrim` take the trim string first, unlike the native functions.
fn trim_function(
    func: impl Fn(Vec<expr::Expr>) -> expr::Expr + Send + Sync + 'static,
) -> impl Fn(ScalarFunctionInput) -> PlanResult<expr::Expr> + Send + Sync + 'static {
    move |input: ScalarFunctionInput| {
        let ScalarFunctionInput {
            arguments,
            function_context,
        } = input;
        let arguments = arguments
            .into_iter()
            .rev()
            .map(|arg| implicit_string_argument(arg, &function_context))
            .collect::<PlanResult<Vec<_>>>()?;
        Ok(func(arguments))
    }
}

/// Spark casts each argument of `concat_ws` that is not a string to a string, and the elements
/// of an array argument to strings, so `concat_ws(',', array(1, 2))` is `1,2`.
fn concat_ws(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        arguments,
        function_context,
    } = input;
    let arguments = arguments
        .into_iter()
        .map(|arg| string_or_string_array_argument(arg, &function_context))
        .collect::<PlanResult<Vec<_>>>()?;
    Ok(ScalarUDF::from(ConcatWs::new()).call(arguments))
}

/// Casts an argument that is not a string to a string, and the elements of an array argument
/// that are not strings to strings, as Spark does for `concat_ws` and `array_join`.
pub(super) fn string_or_string_array_argument(
    arg: expr::Expr,
    function_context: &FunctionContextInput,
) -> PlanResult<expr::Expr> {
    let element = match arg.get_type(function_context.schema)? {
        DataType::List(field) | DataType::LargeList(field) | DataType::FixedSizeList(field, _) => {
            field
        }
        _ => return implicit_string_argument(arg, function_context),
    };
    // An array of strings is joined as it is, and the function rejects nested elements.
    if element.data_type().is_null()
        || element.data_type().is_nested()
        || NativeType::from(element.data_type()) == NativeType::String
    {
        return Ok(arg);
    }
    let parameter = "__sail_string_element".to_string();
    let variable = expr::Expr::LambdaVariable(LambdaVariable::new(
        parameter.clone(),
        Some(Arc::clone(&element)),
    ));
    let body = implicit_string_argument(variable, function_context)?;
    Ok(expr::Expr::HigherOrderFunction(HigherOrderFunction::new(
        Arc::clone(&SPARK_STRING_ARRAY_TRANSFORM_UDF),
        vec![arg, expr::Expr::Lambda(Lambda::new(vec![parameter], body))],
    )))
}

static SPARK_STRING_ARRAY_TRANSFORM_UDF: LazyLock<Arc<HigherOrderUDF>> =
    LazyLock::new(|| Arc::new(HigherOrderUDF::new_from_impl(ArrayTransform::new())));

/// Spark implicitly casts an atomic argument of a string function, such as `trim` or `replace`,
/// to a string in both ANSI modes (`ImplicitCastInputTypes`, where `Cast.canANSIStoreAssign`
/// accepts any atomic type for a string). A value is cast like `CAST(value AS STRING)`, and binary
/// is cast like it is for `upper` and `lower`. Nested values are left as they are, so the function
/// signature rejects them like Spark does.
fn implicit_string_argument(
    arg: expr::Expr,
    function_context: &FunctionContextInput,
) -> PlanResult<expr::Expr> {
    let schema = function_context.schema;
    let (_, field) = arg.to_field(schema)?;
    Ok(match NativeType::from(field.data_type()) {
        NativeType::Null
        | NativeType::String
        | NativeType::List(_)
        | NativeType::FixedSizeList(_, _)
        | NativeType::Struct(_)
        | NativeType::Union(_)
        | NativeType::Map(_) => arg,
        NativeType::Binary => cast_to_logical_string_or_try(arg, schema, false)?,
        NativeType::FixedSizeBinary(_) => cast(cast(arg, DataType::Binary), DataType::Utf8),
        _ => {
            // TODO: Match Spark's scientific notation for non-ANSI decimals
            //  once the shared numeric formatter supports it.
            let mut arguments = vec![arg];
            if let Some(interval) = field
                .metadata()
                .get(sail_common::spec::SAIL_SPARK_INTERVAL_METADATA_KEY)
            {
                // Physical expression serialization does not preserve intermediate field metadata.
                arguments.push(lit(interval.clone()));
            }
            ScalarUDF::new_from_impl(
                ToUtf8::new()
                    .with_timezone(Some(function_context.plan_config.session_timezone.clone())),
            )
            .call(arguments)
        }
    })
}

fn cast_to_logical_string_or_try(
    arg: expr::Expr,
    schema: &DFSchema,
    is_try: bool,
) -> PlanResult<expr::Expr> {
    let data_type = match arg.get_type(schema)? {
        DataType::LargeBinary | DataType::LargeUtf8 => DataType::LargeUtf8,
        DataType::Utf8View => DataType::Utf8View,
        _ => DataType::Utf8,
    };
    Ok(if is_try {
        try_cast(arg, data_type)
    } else {
        cast(arg, data_type)
    })
}

fn validate_utf8_or_try(input: ScalarFunctionInput, is_try: bool) -> PlanResult<expr::Expr> {
    cast_to_logical_string_or_try(
        input.arguments.one()?,
        input.function_context.schema,
        is_try,
    )
}

fn validate_utf8(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    validate_utf8_or_try(input, false)
}

fn try_validate_utf8(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    validate_utf8_or_try(input, true)
}

fn is_valid_utf8(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    Ok(try_validate_utf8(input)?.is_not_null())
}

fn in_str_str_out_bool(
    func: impl Fn(expr::Expr, expr::Expr) -> expr::Expr,
) -> impl Fn(ScalarFunctionInput) -> PlanResult<expr::Expr> {
    move |input: ScalarFunctionInput| {
        let (arg1, arg2) = input
            .arguments
            .into_iter()
            .map(|expr| {
                cast_to_logical_string_or_try(
                    atomic_string_argument(expr, &input.function_context)?,
                    input.function_context.schema,
                    false,
                )
            })
            .collect::<PlanResult<Vec<_>>>()?
            .two()?;
        Ok(func(arg1, arg2))
    }
}

fn in_str_out_i32(
    func: impl Fn(expr::Expr) -> expr::Expr,
) -> impl Fn(ScalarFunctionInput) -> PlanResult<expr::Expr> {
    move |input: ScalarFunctionInput| Ok(cast(func(validate_utf8(input)?), DataType::Int32))
}

/// Dispatch for `to_char(expr, format)` and its alias `to_varchar`, following Spark's
/// `ToCharacterBuilder`: datetime input formats like `date_format`, binary input is
/// converted to a base64, hexadecimal, or UTF-8 string, and any other input is
/// formatted as a decimal value according to a number format.
fn to_char(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let ScalarFunctionInput {
        arguments,
        function_context,
    } = input;
    let (value, format) = arguments
        .two()
        .map_err(|_| PlanError::invalid("to_char requires 2 arguments"))?;
    match value.get_type(function_context.schema)? {
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) => {
            date_format(value, format, &function_context)
        }
        DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => {
            // Spark requires a foldable format for binary input since the format
            // determines the conversion function.
            let expr::Expr::Literal(scalar, _) = &format else {
                return Err(PlanError::invalid(
                    "to_char: the `format` parameter must be a string literal for binary input",
                ));
            };
            match scalar.try_as_str() {
                Some(Some(name)) => match name.trim().to_lowercase().as_str() {
                    "base64" => Ok(ScalarUDF::from(Base64::new()).call(vec![value])),
                    "hex" => Ok(math_fn::hex(value)),
                    "utf-8" => Ok(ScalarUDF::from(Decode::new()).call(vec![value, format])),
                    invalid => Err(PlanError::invalid(format!(
                        "to_char: the value of the `format` parameter expects one of binary formats 'base64', 'hex', 'utf-8', but got '{invalid}'"
                    ))),
                },
                Some(None) => Err(PlanError::invalid(
                    "to_char: the `format` parameter expects a non-NULL value for binary input",
                )),
                None => Err(PlanError::invalid(
                    "to_char: the `format` parameter must be a string literal for binary input",
                )),
            }
        }
        _ => {
            let ansi_mode = function_context.plan_config.ansi_mode;
            Ok(ScalarUDF::from(ToChar::new(ansi_mode)).call(vec![value, format]))
        }
    }
}

/// `decode(bin, charset)` decodes bytes. With more arguments, `decode(expr, search, result, ...
/// [, default])` gives the result of the first search value equal to `expr`, where NULL equals
/// NULL, as Spark does.
fn decode(input: ScalarFunctionInput) -> PlanResult<expr::Expr> {
    let mut arguments = input.arguments;
    if arguments.len() < 3 {
        return Ok(ScalarUDF::from(Decode::new()).call(arguments));
    }
    let value = arguments.remove(0);
    let default = if arguments.len() % 2 == 1 {
        arguments.pop()
    } else {
        None
    };
    let mut pairs = arguments.into_iter();
    let mut when_then_expr = vec![];
    while let (Some(search), Some(result)) = (pairs.next(), pairs.next()) {
        when_then_expr.push((
            Box::new(expr::Expr::BinaryExpr(expr::BinaryExpr::new(
                Box::new(value.clone()),
                Operator::IsNotDistinctFrom,
                Box::new(search),
            ))),
            Box::new(result),
        ));
    }
    Ok(expr::Expr::Case(expr::Case {
        expr: None,
        when_then_expr,
        else_expr: default.map(Box::new),
    }))
}

pub(super) fn list_built_in_string_functions() -> Vec<(&'static str, ScalarFunction)> {
    use crate::function::common::ScalarFunctionBuilder as F;

    vec![
        ("ascii", with_string_arguments(|_| true, F::custom(ascii))),
        ("base64", F::udf(Base64::new())),
        ("bit_length", F::custom(bit_length)),
        ("btrim", F::custom(btrim)),
        ("char", F::custom(chr)),
        ("char_length", F::custom(length)),
        ("character_length", F::custom(length)),
        ("chr", F::custom(chr)),
        ("collate", F::unknown("collate")),
        ("collation", F::unknown("collation")),
        ("concat_ws", F::custom(concat_ws)),
        ("contains", F::custom(contains)),
        ("decode", F::custom(decode)),
        (
            "elt",
            with_string_arguments(|i| i > 0, F::udf(SparkElt::new())),
        ),
        ("encode", F::udf(Encode::new())),
        ("endswith", F::custom(endswith)),
        ("find_in_set", F::binary(expr_fn::find_in_set)),
        ("format_number", F::udf(FormatNumber::new())),
        ("format_string", F::custom(format_string)),
        ("from_base32", F::udf(FromBase32::new())),
        (
            "initcap",
            with_string_arguments(|_| true, F::udf(InitCap::new())),
        ),
        (
            "instr",
            with_string_arguments(
                |_| true,
                F::custom(|input| match input.arguments.len() {
                    2 => {
                        let (string, substring) = input.arguments.two()?;
                        Ok(expr_fn::instr(string, substring))
                    }
                    3 | 4 => Err(PlanError::todo("function: instr with start or occurrence")),
                    _ => Err(PlanError::invalid("instr requires 2, 3, or 4 arguments")),
                }),
            ),
        ),
        ("is_valid_utf8", F::custom(is_valid_utf8)),
        (
            "jaro_winkler_similarity",
            F::udf(JaroWinklerSimilarity::new()),
        ),
        ("lcase", F::custom(lower)),
        (
            "left",
            // Spark gives an empty string for a negative length.
            with_int_arguments(
                &[1],
                with_string_arguments(
                    |i| i == 0,
                    F::binary(|string, length| {
                        non_negative(length).map(|length| expr_fn::left(string, length))
                    }),
                ),
            ),
        ),
        ("len", F::custom(length)),
        ("length", F::custom(length)),
        (
            "levenshtein",
            with_string_arguments(|i| i < 2, F::udf(Levenshtein::new())),
        ),
        ("locate", F::custom(position)),
        ("lower", F::custom(lower)),
        (
            "lpad",
            with_int_arguments(
                &[1],
                with_string_arguments(|i| i != 1, F::var_arg(|args| pad(expr_fn::lpad, args))),
            ),
        ),
        (
            "ltrim",
            F::custom(trim_function(|args| {
                ScalarUDF::from(LtrimFunc::new()).call(args)
            })),
        ),
        ("luhn_check", F::unary(string_fn::luhn_check)),
        ("make_valid_utf8", F::udf(MakeValidUtf8::new())),
        ("mask", F::udf(Mask::new())),
        ("octet_length", F::custom(octet_length)),
        (
            "overlay",
            with_string_arguments(|i| i < 2, F::var_arg(overlay)),
        ),
        ("position", F::custom(position)),
        ("printf", F::custom(format_string)),
        ("quote", F::udf(Quote::new())),
        ("randstr", F::udf(Randstr::new())),
        (
            "regexp_count",
            with_string_arguments(|i| i < 2, F::udf(RegexpCountFunc::new())),
        ),
        (
            "regexp_extract",
            with_string_arguments(|i| i < 2, F::udf(RegexpExtract::new())),
        ),
        (
            "regexp_extract_all",
            with_string_arguments(|i| i < 2, F::udf(RegexpExtractAll::new())),
        ),
        (
            "regexp_instr",
            with_string_arguments(|i| i < 2, F::custom(regexp_instr)),
        ),
        (
            "regexp_replace",
            with_string_arguments(|i| i < 3, F::ternary(regexp_replace)),
        ),
        (
            "regexp_substr",
            with_string_arguments(|i| i < 2, F::custom(regexp_substr)),
        ),
        (
            "repeat",
            with_int_arguments(
                &[1],
                with_string_arguments(|i| i == 0, F::binary(expr_fn::repeat)),
            ),
        ),
        ("replace", F::custom(replace)),
        (
            "right",
            // Spark gives an empty string for a negative length.
            with_int_arguments(
                &[1],
                with_string_arguments(
                    |i| i == 0,
                    F::binary(|string, length| {
                        non_negative(length).map(|length| expr_fn::right(string, length))
                    }),
                ),
            ),
        ),
        (
            "rpad",
            with_int_arguments(
                &[1],
                with_string_arguments(|i| i != 1, F::var_arg(|args| pad(expr_fn::rpad, args))),
            ),
        ),
        (
            "rtrim",
            F::custom(trim_function(|args| {
                ScalarUDF::from(RtrimFunc::new()).call(args)
            })),
        ),
        ("sentences", F::udf(Sentences::new())),
        ("soundex", F::udf(Soundex::new())),
        ("space", with_int_arguments(&[0], F::unary(space))),
        (
            "split",
            with_string_arguments(|i| i < 2, F::udf(Split::new())),
        ),
        (
            "split_part",
            with_int_arguments(
                &[2],
                with_string_arguments(|i| i < 2, F::ternary(expr_fn::split_part)),
            ),
        ),
        ("startswith", F::custom(startswith)),
        ("substr", with_int_arguments(&[1, 2], F::custom(substr))),
        ("substring", with_int_arguments(&[1, 2], F::custom(substr))),
        (
            "substring_index",
            with_int_arguments(
                &[2],
                with_string_arguments(|i| i < 2, F::ternary(expr_fn::substr_index)),
            ),
        ),
        ("to_base32", F::udf(ToBase32::new())),
        ("to_binary", F::udf(ToBinary::new())),
        ("to_char", F::custom(to_char)),
        ("to_number", F::udf(ToNumber::new(false))),
        ("to_varchar", F::custom(to_char)),
        (
            "translate",
            with_string_arguments(|_| true, F::ternary(expr_fn::translate)),
        ),
        (
            "trim",
            F::custom(trim_function(|args| {
                ScalarUDF::from(BTrimFunc::new()).call(args)
            })),
        ),
        ("try_to_binary", F::udf(TryToBinary::new())),
        ("try_to_number", F::udf(ToNumber::new(true))),
        ("try_validate_utf8", F::custom(try_validate_utf8)),
        ("ucase", F::custom(upper)),
        ("unbase64", F::udf(Unbase64::new())),
        ("upper", F::custom(upper)),
        ("validate_utf8", F::custom(validate_utf8)),
        ("strpos", F::binary(expr_fn::strpos)),
    ]
}
