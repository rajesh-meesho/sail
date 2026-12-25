// SPDX-License-Identifier: Apache-2.0

//! The substitution of `${...}` references in SQL text, which Spark applies before parsing.

use std::borrow::Cow;
use std::future::Future;
use std::sync::Arc;

use datafusion::prelude::SessionContext;
use sail_common_datafusion::extension::SessionExtensionAccessor;

use crate::error::{SparkError, SparkResult};
use crate::session::SparkSession;

tokio::task_local! {
    /// The session of the request whose SQL text is being parsed.
    static SESSION: Arc<SparkSession>;
}

/// Runs a request with its session available to [`substitute`].
pub(crate) async fn with_session<F: Future>(ctx: &SessionContext, future: F) -> F::Output {
    match ctx.extension::<SparkSession>() {
        Ok(spark) => SESSION.scope(spark, future).await,
        Err(_) => future.await,
    }
}

/// The SQL text with its `${...}` references replaced by the session configuration, as Spark
/// does before parsing unless `spark.sql.variable.substitute` is false. A reference without a
/// prefix, or with the prefix `spark`, `sparkconf`, `hivevar` or `hiveconf`, gives the value of
/// the configuration key it names, or an empty string if the key is not set, with the references
/// in that value replaced in turn. A reference with any other prefix is kept: Spark reads
/// `env` and `system` from the server process, which this does not expose. Outside a request the
/// text is kept.
pub(crate) fn substitute(sql: &str) -> SparkResult<Cow<'_, str>> {
    if !sql.contains("${") {
        return Ok(Cow::Borrowed(sql));
    }
    let Ok(spark) = SESSION.try_with(Arc::clone) else {
        return Ok(Cow::Borrowed(sql));
    };
    let enabled = spark
        .get_config_if_set("spark.sql.variable.substitute")?
        .is_none_or(|value| !value.trim().eq_ignore_ascii_case("false"));
    if !enabled {
        return Ok(Cow::Borrowed(sql));
    }
    let lookup = |key: &str| spark.get_config_if_set(key);
    Ok(Cow::Owned(substitute_with(sql, &lookup, &mut Vec::new())?))
}

fn substitute_with(
    text: &str,
    lookup: &dyn Fn(&str) -> SparkResult<Option<String>>,
    references: &mut Vec<String>,
) -> SparkResult<String> {
    let mut output = String::with_capacity(text.len());
    let mut copied = 0;
    let mut search = 0;
    while let Some(found) = text[search..].find("${") {
        let start = search + found;
        let Some(Reference { prefix, name, end }) = reference_at(text, start) else {
            search = start + 1;
            continue;
        };
        output.push_str(&text[copied..start]);
        let whole = &text[start..end];
        if matches!(
            prefix,
            None | Some("spark" | "sparkconf" | "hivevar" | "hiveconf")
        ) {
            let reference = &whole[2..whole.len() - 1];
            if references.iter().any(|r| r == reference) {
                return Err(SparkError::invalid(format!(
                    "Circular reference in {text}: {reference}"
                )));
            }
            let value = lookup(name)?.unwrap_or_default();
            references.push(reference.to_string());
            output.push_str(&substitute_with(&value, lookup, references)?);
            references.pop();
        } else {
            output.push_str(whole);
        }
        copied = end;
        search = end;
    }
    output.push_str(&text[copied..]);
    Ok(output)
}

struct Reference<'a> {
    prefix: Option<&'a str>,
    name: &'a str,
    /// The byte after the closing brace.
    end: usize,
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r')
}

/// The reference at byte `start` of `text`, where `${` is, as Spark's pattern
/// `\$\{(?:(\w+?):)?(\S+?)\}` with ASCII classes matches it there.
fn reference_at(text: &str, start: usize) -> Option<Reference<'_>> {
    let body = start + 2;
    let words = text[body..]
        .find(|c: char| !is_word(c))
        .unwrap_or(text.len() - body);
    if words > 0
        && text[body + words..].starts_with(':')
        && let Some((name, end)) = name_at(text, body + words + 1)
    {
        return Some(Reference {
            prefix: Some(&text[body..body + words]),
            name,
            end,
        });
    }
    name_at(text, body).map(|(name, end)| Reference {
        prefix: None,
        name,
        end,
    })
}

/// The name that starts at byte `start` of `text`: the shortest nonempty run of characters
/// without whitespace that a `}` follows, and the byte after that brace.
fn name_at(text: &str, start: usize) -> Option<(&str, usize)> {
    let mut chars = text[start..].char_indices();
    let (_, first) = chars.next()?;
    if is_space(first) {
        return None;
    }
    for (i, c) in chars {
        if c == '}' {
            return Some((&text[start..start + i], start + i + 1));
        }
        if is_space(c) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn run(text: &str, values: &[(&str, &str)]) -> SparkResult<String> {
        let values: HashMap<String, String> = values
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let lookup = |key: &str| Ok(values.get(key).cloned());
        substitute_with(text, &lookup, &mut Vec::new())
    }

    #[test]
    fn references_follow_spark() -> SparkResult<()> {
        let values = [("a", "1"), ("b", "${a}2"), ("x.y", "z")];
        assert_eq!(run("SELECT ${a} + ${x.y}", &values)?, "SELECT 1 + z");
        assert_eq!(run("${spark:a}${hivevar:a}${hiveconf:b}", &values)?, "1112");
        assert_eq!(run("[${missing}]", &values)?, "[]");
        assert_eq!(
            run("${env:HOME} ${foo:a}", &values)?,
            "${env:HOME} ${foo:a}"
        );
        assert_eq!(run("${a b} ${ a} ${a", &values)?, "${a b} ${ a} ${a");
        assert_eq!(run("$${a}$", &values)?, "$1$");
        assert_eq!(run("${a:}", &[("a:", "v")])?, "v");
        assert_eq!(run("é ${a} ü", &values)?, "é 1 ü");
        Ok(())
    }

    #[test]
    fn circular_references_raise() {
        let values = [("a", "${b}"), ("b", "${hivevar:a}"), ("c", "${c}")];
        assert!(run("${a}", &values).is_err());
        assert!(run("${c}", &values).is_err());
        assert!(run("${b}", &[("b", "${a}"), ("a", "1")]).is_ok());
    }
}
