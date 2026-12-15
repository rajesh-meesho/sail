// SPDX-License-Identifier: Apache-2.0

use std::io::{self, Read};

use bytes::Bytes;
use datafusion_common::Result;
use datafusion_common::config::CsvOptions;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};

const READ_BUFFER_SIZE: usize = 8 * 1024;
const UTF8_BOM: &[u8] = b"\xef\xbb\xbf";
const REPLACEMENT_CHARACTER: &[u8] = "\u{FFFD}".as_bytes();

#[derive(Debug, PartialEq)]
enum Utf8Unit {
    Valid(usize),
    Malformed(usize),
    Incomplete,
}

fn is_continuation(byte: u8) -> bool {
    byte & 0xc0 == 0x80
}

/// Classifies the next UTF-8 unit and returns the maximal malformed prefix length.
fn classify_utf8_unit(input: &[u8], end_of_input: bool) -> Utf8Unit {
    let first = input[0];
    match first {
        0x00..=0x7f => Utf8Unit::Valid(1),
        0xc2..=0xdf => {
            if input.len() < 2 {
                return if end_of_input {
                    Utf8Unit::Malformed(1)
                } else {
                    Utf8Unit::Incomplete
                };
            }
            if is_continuation(input[1]) {
                Utf8Unit::Valid(2)
            } else {
                Utf8Unit::Malformed(1)
            }
        }
        0xe0..=0xef => {
            if input.len() < 2 {
                return if end_of_input {
                    Utf8Unit::Malformed(1)
                } else {
                    Utf8Unit::Incomplete
                };
            }

            let second = input[1];
            if !is_continuation(second) || (first == 0xe0 && second < 0xa0) {
                return Utf8Unit::Malformed(1);
            }
            if input.len() < 3 {
                return if end_of_input {
                    Utf8Unit::Malformed(2)
                } else {
                    Utf8Unit::Incomplete
                };
            }

            let third = input[2];
            if !is_continuation(third) {
                Utf8Unit::Malformed(2)
            } else if first == 0xed && second >= 0xa0 {
                // A complete UTF-16 surrogate sequence is one malformed three-byte unit.
                Utf8Unit::Malformed(3)
            } else {
                Utf8Unit::Valid(3)
            }
        }
        0xf0..=0xf4 => {
            if input.len() < 2 {
                return if end_of_input {
                    Utf8Unit::Malformed(1)
                } else {
                    Utf8Unit::Incomplete
                };
            }

            let second = input[1];
            if !is_continuation(second)
                || (first == 0xf0 && second < 0x90)
                || (first == 0xf4 && second > 0x8f)
            {
                return Utf8Unit::Malformed(1);
            }
            if input.len() < 3 {
                return if end_of_input {
                    Utf8Unit::Malformed(2)
                } else {
                    Utf8Unit::Incomplete
                };
            }

            if !is_continuation(input[2]) {
                return Utf8Unit::Malformed(2);
            }
            if input.len() < 4 {
                return if end_of_input {
                    Utf8Unit::Malformed(3)
                } else {
                    Utf8Unit::Incomplete
                };
            }

            if is_continuation(input[3]) {
                Utf8Unit::Valid(4)
            } else {
                Utf8Unit::Malformed(3)
            }
        }
        _ => Utf8Unit::Malformed(1),
    }
}

#[derive(Debug, Default)]
struct LossyUtf8Decoder {
    incomplete: Vec<u8>,
}

impl LossyUtf8Decoder {
    fn decode_bytes(&mut self, input: Bytes) -> Bytes {
        if self.incomplete.is_empty() && std::str::from_utf8(&input).is_ok() {
            return input;
        }
        self.decode(&input)
    }

    fn decode(&mut self, input: &[u8]) -> Bytes {
        let mut bytes = std::mem::take(&mut self.incomplete);
        bytes.extend_from_slice(input);
        self.repair(bytes, false)
    }

    fn finish(&mut self) -> Bytes {
        let bytes = std::mem::take(&mut self.incomplete);
        self.repair(bytes, true)
    }

    fn repair(&mut self, bytes: Vec<u8>, end_of_input: bool) -> Bytes {
        if std::str::from_utf8(&bytes).is_ok() {
            return Bytes::from(bytes);
        }

        let mut output = Vec::with_capacity(bytes.len());
        let mut offset = 0;

        while offset < bytes.len() {
            match classify_utf8_unit(&bytes[offset..], end_of_input) {
                Utf8Unit::Valid(length) => {
                    output.extend_from_slice(&bytes[offset..offset + length]);
                    offset += length;
                }
                Utf8Unit::Malformed(length) => {
                    output.extend_from_slice(REPLACEMENT_CHARACTER);
                    offset += length;
                }
                Utf8Unit::Incomplete => {
                    self.incomplete.extend_from_slice(&bytes[offset..]);
                    break;
                }
            }
        }

        debug_assert!(self.incomplete.len() <= 3);
        Bytes::from(output)
    }
}

/// Drops the lines that are empty after trimming, as Spark does before it parses CSV rows
/// line by line (`CSVExprUtils.filterCommentAndEmpty`, where `String.trim` strips every
/// character up to U+0020). Such characters are single bytes in UTF-8.
#[derive(Debug)]
struct BlankLineFilter {
    terminator: Option<u8>,
    /// The bytes of the current line, held back while they are all whitespace.
    blank: Vec<u8>,
    /// Whether the current line has a byte that is not whitespace.
    in_line: bool,
    after_cr: AfterCr,
}

/// Whether the previous line ended with `\r`, so that a `\n` right after it belongs to it.
#[derive(Debug, Default, Clone, Copy)]
enum AfterCr {
    #[default]
    No,
    Kept,
    Dropped,
}

impl BlankLineFilter {
    fn new(terminator: Option<u8>) -> Self {
        Self {
            terminator,
            blank: Vec::new(),
            in_line: false,
            after_cr: AfterCr::No,
        }
    }

    fn after_line_end(&self, byte: u8, after_cr: AfterCr) -> AfterCr {
        if self.terminator.is_none() && byte == b'\r' {
            after_cr
        } else {
            AfterCr::No
        }
    }

    /// Without a terminator, csv_core ends a record at `\n`, `\r` or `\r\n`.
    fn is_terminator(&self, byte: u8) -> bool {
        match self.terminator {
            Some(terminator) => byte == terminator,
            None => byte == b'\n' || byte == b'\r',
        }
    }

    fn find_terminator(&self, input: &[u8]) -> Option<usize> {
        match self.terminator {
            Some(terminator) => memchr::memchr(terminator, input),
            None => memchr::memchr2(b'\n', b'\r', input),
        }
    }

    /// Returns the input without its blank lines, or the input itself if it has none.
    /// A blank line that the input ends with is held back until the line ends.
    fn filter(&mut self, input: Bytes) -> Bytes {
        let mut output: Option<Vec<u8>> = None;
        // `input[kept..position]` is kept, but not copied into `output` yet.
        let mut kept = 0;
        let mut position = 0;
        while position < input.len() {
            if self.in_line {
                match self.find_terminator(&input[position..]) {
                    Some(offset) => {
                        position += offset;
                        self.after_cr = self.after_line_end(input[position], AfterCr::Kept);
                        self.in_line = false;
                        position += 1;
                    }
                    None => position = input.len(),
                }
                continue;
            }
            match std::mem::take(&mut self.after_cr) {
                AfterCr::Kept if input[position] == b'\n' => {
                    position += 1;
                    continue;
                }
                AfterCr::Dropped if input[position] == b'\n' => {
                    output
                        .get_or_insert_with(Vec::new)
                        .extend_from_slice(&input[kept..position]);
                    position += 1;
                    kept = position;
                    continue;
                }
                _ => {}
            }
            let end = position
                + input[position..]
                    .iter()
                    .take_while(|&&byte| byte <= b' ' && !self.is_terminator(byte))
                    .count();
            if end < input.len() && !self.is_terminator(input[end]) {
                if !self.blank.is_empty() {
                    let output = output.get_or_insert_with(Vec::new);
                    output.extend_from_slice(&input[kept..position]);
                    output.append(&mut self.blank);
                    kept = position;
                }
                self.in_line = true;
                position = end + 1;
                continue;
            }
            if end == position && self.blank.is_empty() {
                // An empty line is kept: the parsers skip it between records,
                // and keep it inside a quoted value.
                self.after_cr = self.after_line_end(input[position], AfterCr::Kept);
                position += 1;
                continue;
            }
            output
                .get_or_insert_with(Vec::new)
                .extend_from_slice(&input[kept..position]);
            if end < input.len() {
                self.blank.clear();
                self.after_cr = self.after_line_end(input[end], AfterCr::Dropped);
                position = end + 1;
            } else {
                self.blank.extend_from_slice(&input[position..end]);
                position = end;
            }
            kept = position;
        }
        match output {
            None => input,
            Some(mut output) => {
                output.extend_from_slice(&input[kept..]);
                Bytes::from(output)
            }
        }
    }
}

/// Where the filter is within a record, following csv_core with `double_quote` on.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FieldState {
    /// No byte of the current record has been read.
    RecordStart,
    /// A delimiter was read and the next field has no byte yet.
    FieldStart,
    Unquoted,
    Quoted,
    /// The escape byte was read inside a quoted field.
    QuotedEscape,
    /// A quote was read inside a quoted field: it ends the quotes unless another follows.
    QuoteInQuoted,
    Comment,
}

/// Writes `nullValue` into every unquoted empty field.
///
/// Spark reads an unquoted empty field as `nullValue` and a quoted empty field (`""`) as
/// an empty string. The parsers drop the quotes before the null pattern is applied, so the
/// two can only be told apart here. Empty lines and the header are left as they are.
#[derive(Debug)]
struct EmptyFieldFilter {
    delimiter: u8,
    quote: u8,
    escape: Option<u8>,
    comment: Option<u8>,
    terminator: Option<u8>,
    /// The bytes written for an empty field: `nullValue`, quoted if the parser would
    /// otherwise split or skip it.
    marker: Vec<u8>,
    in_header: bool,
    state: FieldState,
    /// How many bytes of a leading UTF-8 BOM have been read, which the parser skips,
    /// or `None` once the input is past where one could be.
    bom: Option<usize>,
}

impl EmptyFieldFilter {
    fn new(options: &CsvOptions, null_value: &str) -> Self {
        let delimiter = options.delimiter;
        let quote = options.quote;
        let escape = options.escape;
        let comment = options.comment;
        let terminator = options.terminator;
        let special = |byte: u8| {
            byte == delimiter
                || byte == quote
                || Some(byte) == escape
                || byte == b'\n'
                || byte == b'\r'
                || Some(byte) == terminator
        };
        let bytes = null_value.as_bytes();
        let marker = if bytes.iter().any(|&b| special(b)) || bytes.first().copied() == comment {
            let mut marker = vec![quote];
            for &byte in bytes {
                if byte == quote || Some(byte) == escape {
                    marker.push(escape.unwrap_or(quote));
                }
                marker.push(byte);
            }
            marker.push(quote);
            marker
        } else {
            bytes.to_vec()
        };
        Self {
            delimiter,
            quote,
            escape,
            comment,
            terminator,
            marker,
            in_header: options.has_header.unwrap_or(false),
            state: FieldState::RecordStart,
            bom: Some(0),
        }
    }

    /// Without a terminator, csv_core ends a record at `\n`, `\r` or `\r\n`.
    fn is_terminator(&self, byte: u8) -> bool {
        match self.terminator {
            Some(terminator) => byte == terminator,
            None => byte == b'\n' || byte == b'\r',
        }
    }

    /// The offset of the next byte that can end an unquoted field.
    fn find_field_end(&self, input: &[u8]) -> Option<usize> {
        match self.terminator {
            Some(terminator) => memchr::memchr2(self.delimiter, terminator, input),
            None => memchr::memchr3(self.delimiter, b'\n', b'\r', input),
        }
    }

    /// The offset of the next byte that can change the state of a quoted field.
    fn find_quoted_end(&self, input: &[u8]) -> Option<usize> {
        match self.escape {
            Some(escape) => memchr::memchr2(self.quote, escape, input),
            None => memchr::memchr(self.quote, input),
        }
    }

    fn end_record(&mut self) {
        self.in_header = false;
        self.state = FieldState::RecordStart;
    }

    /// Returns the input with the marker before every delimiter or terminator that ends an
    /// unquoted empty field, or the input itself if it has none.
    fn filter(&mut self, input: Bytes) -> Bytes {
        let mut output: Option<Vec<u8>> = None;
        // `input[kept..position]` is kept, but not copied into `output` yet.
        let mut kept = 0;
        let mut position = 0;
        while let Some(read) = self.bom
            && position < input.len()
        {
            if input[position] == UTF8_BOM[read] {
                position += 1;
                self.bom = (read + 1 < UTF8_BOM.len()).then_some(read + 1);
            } else {
                self.bom = None;
                if read > 0 {
                    // The bytes of an incomplete BOM are field bytes.
                    self.state = FieldState::Unquoted;
                }
            }
        }
        while position < input.len() {
            match self.state {
                FieldState::Unquoted => match self.find_field_end(&input[position..]) {
                    Some(offset) => {
                        position += offset;
                        if input[position] == self.delimiter {
                            self.state = FieldState::FieldStart;
                        } else {
                            self.end_record();
                        }
                        position += 1;
                    }
                    None => position = input.len(),
                },
                FieldState::Quoted => match self.find_quoted_end(&input[position..]) {
                    Some(offset) => {
                        position += offset;
                        self.state = if input[position] == self.quote {
                            FieldState::QuoteInQuoted
                        } else {
                            FieldState::QuotedEscape
                        };
                        position += 1;
                    }
                    None => position = input.len(),
                },
                FieldState::QuotedEscape => {
                    self.state = FieldState::Quoted;
                    position += 1;
                }
                // A comment ends at the record terminator, as in Spark and the projected decoder.
                FieldState::Comment => {
                    match memchr::memchr(self.terminator.unwrap_or(b'\n'), &input[position..]) {
                        Some(offset) => {
                            // A comment line is not a record, so the header may still follow.
                            self.state = FieldState::RecordStart;
                            position += offset + 1;
                        }
                        None => position = input.len(),
                    }
                }
                state => {
                    let byte = input[position];
                    let ends_field = byte == self.delimiter || self.is_terminator(byte);
                    if state == FieldState::QuoteInQuoted {
                        self.state = if byte == self.quote {
                            FieldState::Quoted
                        } else {
                            FieldState::Unquoted
                        };
                        if !ends_field {
                            position += 1;
                        }
                        continue;
                    }
                    if state == FieldState::RecordStart {
                        if self.comment == Some(byte) {
                            self.state = FieldState::Comment;
                            position += 1;
                            continue;
                        }
                        if self.is_terminator(byte) {
                            // An empty line has no field.
                            position += 1;
                            continue;
                        }
                    }
                    if ends_field {
                        if !self.in_header {
                            let output = output.get_or_insert_with(|| {
                                Vec::with_capacity(input.len() + 16 * self.marker.len())
                            });
                            output.extend_from_slice(&input[kept..position]);
                            output.extend_from_slice(&self.marker);
                            kept = position;
                        }
                        if byte == self.delimiter {
                            self.state = FieldState::FieldStart;
                        } else {
                            self.end_record();
                        }
                    } else if byte == self.quote {
                        self.state = FieldState::Quoted;
                    } else {
                        self.state = FieldState::Unquoted;
                    }
                    position += 1;
                }
            }
        }
        match output {
            None => input,
            Some(mut output) => {
                output.extend_from_slice(&input[kept..]);
                Bytes::from(output)
            }
        }
    }

    /// Returns the marker if the input ends with an unquoted empty field.
    fn finish(&mut self) -> Bytes {
        if self.state == FieldState::FieldStart && !self.in_header {
            self.state = FieldState::RecordStart;
            Bytes::from(self.marker.clone())
        } else {
            Bytes::new()
        }
    }
}

/// Prepares the bytes of a CSV file for the parser: invalid UTF-8 is replaced, and
/// blank lines are dropped unless values may span lines.
#[derive(Debug, Default)]
pub(super) struct CsvInputDecoder {
    utf8: LossyUtf8Decoder,
    blank_lines: Option<BlankLineFilter>,
    empty_fields: Option<EmptyFieldFilter>,
}

impl CsvInputDecoder {
    pub(super) fn new(options: &CsvOptions) -> Self {
        // With `multiLine`, Spark parses the file as one stream and keeps blank lines as records.
        let multi_line = options.newlines_in_values.unwrap_or(false);
        Self {
            utf8: LossyUtf8Decoder::default(),
            blank_lines: (!multi_line).then(|| BlankLineFilter::new(options.terminator)),
            empty_fields: options
                .null_value
                .as_deref()
                .filter(|null_value| !null_value.is_empty())
                .map(|null_value| EmptyFieldFilter::new(options, null_value)),
        }
    }

    fn decode_bytes(&mut self, input: Bytes) -> Bytes {
        let decoded = self.utf8.decode_bytes(input);
        self.filter(decoded)
    }

    fn decode(&mut self, input: &[u8]) -> Bytes {
        let decoded = self.utf8.decode(input);
        self.filter(decoded)
    }

    fn finish(&mut self) -> Bytes {
        let decoded = self.utf8.finish();
        let decoded = self.filter(decoded);
        match &mut self.empty_fields {
            Some(filter) => {
                let end = filter.finish();
                if end.is_empty() {
                    decoded
                } else {
                    [decoded, end].concat().into()
                }
            }
            None => decoded,
        }
    }

    fn filter(&mut self, input: Bytes) -> Bytes {
        let input = match &mut self.blank_lines {
            Some(filter) => filter.filter(input),
            None => input,
        };
        match &mut self.empty_fields {
            Some(filter) => filter.filter(input),
            None => input,
        }
    }
}

pub(super) struct CsvInputReader<R> {
    input: R,
    decoder: CsvInputDecoder,
    decoded: Bytes,
    decoded_offset: usize,
    finished: bool,
}

impl<R> CsvInputReader<R> {
    pub(super) fn new(input: R, decoder: CsvInputDecoder) -> Self {
        Self {
            input,
            decoder,
            decoded: Bytes::new(),
            decoded_offset: 0,
            finished: false,
        }
    }
}

impl<R: Read> Read for CsvInputReader<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }

        loop {
            if self.decoded_offset < self.decoded.len() {
                let available = &self.decoded[self.decoded_offset..];
                let length = available.len().min(output.len());
                output[..length].copy_from_slice(&available[..length]);
                self.decoded_offset += length;
                return Ok(length);
            }

            if self.finished {
                return Ok(0);
            }

            let mut input = [0; READ_BUFFER_SIZE];
            let length = self.input.read(&mut input)?;
            self.decoded = if length == 0 {
                self.finished = true;
                self.decoder.finish()
            } else {
                self.decoder.decode(&input[..length])
            };
            self.decoded_offset = 0;
        }
    }
}

pub(super) fn decode_csv_input_stream<'a>(
    input: BoxStream<'a, Result<Bytes>>,
    decoder: CsvInputDecoder,
) -> BoxStream<'a, Result<Bytes>> {
    stream::unfold(
        (input, decoder, false),
        |(mut input, mut decoder, mut finished)| async move {
            loop {
                if finished {
                    return None;
                }

                match input.try_next().await {
                    Ok(Some(bytes)) => {
                        let decoded = decoder.decode_bytes(bytes);
                        if !decoded.is_empty() {
                            return Some((Ok(decoded), (input, decoder, finished)));
                        }
                    }
                    Ok(None) => {
                        finished = true;
                        let decoded = decoder.finish();
                        if !decoded.is_empty() {
                            return Some((Ok(decoded), (input, decoder, finished)));
                        }
                    }
                    Err(error) => {
                        return Some((Err(error), (input, decoder, finished)));
                    }
                }
            }
        },
    )
    .boxed()
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read};

    use bytes::Bytes;
    use datafusion_common::Result;
    use datafusion_common::config::CsvOptions;
    use futures::{StreamExt, stream};

    use super::{
        BlankLineFilter, CsvInputDecoder, CsvInputReader, EmptyFieldFilter, LossyUtf8Decoder,
        UTF8_BOM, decode_csv_input_stream,
    };

    fn split_bytes(input: &[u8], boundary_mask: usize) -> Vec<Bytes> {
        let mut chunks = Vec::new();
        let mut start = 0;
        for boundary in 1..input.len() {
            if boundary_mask & (1 << (boundary - 1)) != 0 {
                chunks.push(Bytes::copy_from_slice(&input[start..boundary]));
                start = boundary;
            }
        }
        chunks.push(Bytes::copy_from_slice(&input[start..]));
        chunks
    }

    fn assert_decoder_output_for_all_chunkings(input: &[u8], expected: &[u8]) {
        let boundary_count = input.len().saturating_sub(1);
        for boundary_mask in 0..(1 << boundary_count) {
            let mut decoder = LossyUtf8Decoder::default();
            let mut output = Vec::new();
            for chunk in split_bytes(input, boundary_mask) {
                output.extend_from_slice(&decoder.decode_bytes(chunk));
            }
            output.extend_from_slice(&decoder.finish());
            assert_eq!(output, expected, "boundary mask {boundary_mask:#b}");
        }
    }

    #[test]
    fn test_lossy_utf8_decoder_replaces_invalid_sequences() {
        let mut decoder = LossyUtf8Decoder::default();
        let mut output = decoder.decode(b"caf\xe9_bad_\xff").to_vec();
        output.extend_from_slice(&decoder.finish());

        assert_eq!(output, "caf\u{FFFD}_bad_\u{FFFD}".as_bytes());
    }

    #[test]
    fn test_lossy_utf8_decoder_preserves_multibyte_characters_across_chunks() {
        let input = "caf\u{e9}_\u{1F980}".as_bytes();
        let chunks = [&input[..4], &input[4..7], &input[7..9], &input[9..]];
        let mut decoder = LossyUtf8Decoder::default();
        let mut output = Vec::new();

        for chunk in chunks {
            output.extend_from_slice(&decoder.decode(chunk));
        }
        output.extend_from_slice(&decoder.finish());

        assert_eq!(output, input);
    }

    #[test]
    fn test_lossy_utf8_decoder_matches_jdk_malformed_units_for_all_chunkings() {
        let replacement = "\u{FFFD}".as_bytes();
        let triple_replacement = "\u{FFFD}\u{FFFD}\u{FFFD}".as_bytes();

        for input in [b"\xed\xa0\x80".as_slice(), b"\xed\xbf\xbf", b"\xed\xa0"] {
            assert_decoder_output_for_all_chunkings(input, replacement);
        }
        assert_decoder_output_for_all_chunkings(b"\xed\xa0x", "\u{FFFD}x".as_bytes());
        assert_decoder_output_for_all_chunkings(b"\xe0\x80\x80", triple_replacement);
        assert_decoder_output_for_all_chunkings(b"\xf0\x90\x80x", "\u{FFFD}x".as_bytes());
        assert_decoder_output_for_all_chunkings(
            "\u{e9}\u{1F980}".as_bytes(),
            "\u{e9}\u{1F980}".as_bytes(),
        );
    }

    fn assert_filter_output_for_all_chunkings(
        terminator: Option<u8>,
        input: &[u8],
        expected: &[u8],
    ) {
        let boundary_count = input.len().saturating_sub(1);
        for boundary_mask in 0..(1 << boundary_count) {
            let mut filter = BlankLineFilter::new(terminator);
            let output = split_bytes(input, boundary_mask)
                .into_iter()
                .map(|chunk| filter.filter(chunk))
                .collect::<Vec<_>>()
                .concat();
            assert_eq!(
                String::from_utf8_lossy(&output),
                String::from_utf8_lossy(expected),
                "input {:?}, boundary mask {boundary_mask:#b}",
                String::from_utf8_lossy(input),
            );
        }
    }

    fn csv_options(configure: impl FnOnce(&mut CsvOptions)) -> CsvOptions {
        let mut options = CsvOptions {
            has_header: Some(false),
            ..CsvOptions::default()
        };
        configure(&mut options);
        options
    }

    fn assert_empty_fields_for_all_chunkings(
        options: &CsvOptions,
        null_value: &str,
        input: &[u8],
        expected: &[u8],
    ) {
        let boundary_count = input.len().saturating_sub(1);
        for boundary_mask in 0..(1 << boundary_count) {
            let mut filter = EmptyFieldFilter::new(options, null_value);
            let mut output = split_bytes(input, boundary_mask)
                .into_iter()
                .map(|chunk| filter.filter(chunk))
                .collect::<Vec<_>>()
                .concat();
            output.extend_from_slice(&filter.finish());
            assert_eq!(
                String::from_utf8_lossy(&output),
                String::from_utf8_lossy(expected),
                "input {:?}, boundary mask {boundary_mask:#b}",
                String::from_utf8_lossy(input),
            );
        }
    }

    #[test]
    fn test_empty_field_filter_marks_unquoted_empty_fields() {
        let options = csv_options(|_| {});
        assert_empty_fields_for_all_chunkings(&options, "N", b",a,\n\"\",b\n", b"N,a,N\n\"\",b\n");
    }

    #[test]
    fn test_empty_field_filter_skips_header_and_empty_lines() {
        let options = csv_options(|o| o.has_header = Some(true));
        assert_empty_fields_for_all_chunkings(&options, "N", b"a,\n\n,b\n", b"a,\n\nN,b\n");
    }

    #[test]
    fn test_empty_field_filter_ignores_delimiters_in_quotes() {
        let options = csv_options(|_| {});
        assert_empty_fields_for_all_chunkings(&options, "N", b"\"x,\"\"\",\n", b"\"x,\"\"\",N\n");
        let options = csv_options(|o| o.escape = Some(b'\\'));
        assert_empty_fields_for_all_chunkings(&options, "N", b"\"a\\\",\",\n", b"\"a\\\",\",N\n");
    }

    #[test]
    fn test_empty_field_filter_marks_fields_before_crlf_and_end_of_input() {
        let options = csv_options(|_| {});
        assert_empty_fields_for_all_chunkings(&options, "N", b"1,\r\n2,", b"1,N\r\n2,N");
    }

    #[test]
    fn test_empty_field_filter_skips_comment_lines() {
        let options = csv_options(|o| {
            o.comment = Some(b'#');
            o.has_header = Some(true);
        });
        assert_empty_fields_for_all_chunkings(&options, "N", b"#,,\nh,\n,1\n", b"#,,\nh,\nN,1\n");
    }

    #[test]
    fn test_empty_field_filter_quotes_a_marker_the_parser_would_split() {
        let options = csv_options(|_| {});
        assert_empty_fields_for_all_chunkings(&options, "a,b", b",\n", b"\"a,b\",\"a,b\"\n");
        assert_eq!(
            EmptyFieldFilter::new(&options, "a\"b").marker,
            b"\"a\"\"b\""
        );
        let options = csv_options(|o| o.escape = Some(b'\\'));
        assert_eq!(
            EmptyFieldFilter::new(&options, "a\"b").marker,
            b"\"a\\\"b\""
        );
        let options = csv_options(|o| o.comment = Some(b'#'));
        assert_eq!(EmptyFieldFilter::new(&options, "#").marker, b"\"#\"");
    }

    /// Parses CSV input as arrow-csv does, returning each record's fields.
    fn csv_core_records(options: &CsvOptions, input: &[u8]) -> Vec<Vec<Vec<u8>>> {
        let mut builder = csv_core::ReaderBuilder::new();
        builder
            .delimiter(options.delimiter)
            .quote(options.quote)
            .escape(options.escape)
            .comment(options.comment);
        if let Some(terminator) = options.terminator {
            builder.terminator(csv_core::Terminator::Any(terminator));
        }
        let mut reader = builder.build();
        let mut records = Vec::new();
        let mut output = vec![0; 4 * input.len() + 64];
        let mut ends = vec![0; 4 * input.len() + 64];
        // A record read over several calls continues in the rest of the buffers, and its field
        // ends count from the start of the record.
        let (mut written, mut ended) = (0, 0);
        let mut input = input;
        loop {
            let (result, read, more_written, more_ended) =
                reader.read_record(input, &mut output[written..], &mut ends[ended..]);
            input = &input[read..];
            written += more_written;
            ended += more_ended;
            match result {
                csv_core::ReadRecordResult::Record => {
                    let mut start = 0;
                    records.push(
                        ends[..ended]
                            .iter()
                            .map(|&end| {
                                let field = output[start..end].to_vec();
                                start = end;
                                field
                            })
                            .collect(),
                    );
                    (written, ended) = (0, 0);
                }
                csv_core::ReadRecordResult::End => return records,
                csv_core::ReadRecordResult::InputEmpty => {}
                csv_core::ReadRecordResult::OutputFull
                | csv_core::ReadRecordResult::OutputEndsFull => {
                    unreachable!("the output buffers fit the input")
                }
            }
        }
    }

    /// Parses CSV input with the projected decoder over four string columns, padding short
    /// records and dropping extra fields, returning each row's values.
    fn projected_rows(
        options: &CsvOptions,
        input: &[u8],
    ) -> std::result::Result<Vec<Vec<Option<String>>>, String> {
        use datafusion::arrow::array::{Array, AsArray};
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion_datasource::decoder::Decoder;

        use super::super::projected::{ProjectedCsvDecoder, ProjectedCsvOptions};

        let fields = (0..4)
            .map(|i| Field::new(format!("c{i}"), DataType::Utf8, true))
            .collect::<Vec<_>>();
        let mut decoder = ProjectedCsvDecoder::try_new(ProjectedCsvOptions {
            schema: std::sync::Arc::new(Schema::new(fields)),
            projection: (0..4).collect(),
            delimiter: options.delimiter,
            quote: options.quote,
            escape: options.escape,
            comment: options.comment,
            terminator: options.terminator,
            has_header: options.has_header.unwrap_or(false),
            truncated_rows: true,
            ignore_extra_fields: true,
            null_regex: None,
            batch_size: 1024,
            eq_filters: Vec::new(),
        })
        .map_err(|e| e.to_string())?;
        let mut batches = Vec::new();
        let mut buf = input;
        while !buf.is_empty() {
            let decoded = decoder.decode(buf).map_err(|e| e.to_string())?;
            buf = &buf[decoded..];
            if decoded == 0 {
                batches.extend(decoder.flush().map_err(|e| e.to_string())?);
            }
        }
        decoder.decode(&[]).map_err(|e| e.to_string())?;
        batches.extend(decoder.flush().map_err(|e| e.to_string())?);
        Ok(batches
            .iter()
            .flat_map(|batch| {
                (0..batch.num_rows()).map(move |row| {
                    batch
                        .columns()
                        .iter()
                        .map(|column| {
                            let column = column.as_string::<i32>();
                            (!column.is_null(row)).then(|| column.value(row).to_string())
                        })
                        .collect()
                })
            })
            .collect())
    }

    #[test]
    fn test_empty_field_filter_only_fills_empty_fields_as_csv_core_reads_them() {
        // Every short input, and a fixed sample of longer ones, over an alphabet of the bytes
        // that drive the parser, for each option set. Parsing the filtered input must give the
        // same records, with only empty fields outside the header changed.
        let option_sets = [
            csv_options(|_| {}),
            csv_options(|o| o.escape = Some(b'\\')),
            csv_options(|o| {
                o.comment = Some(b'#');
                o.has_header = Some(true);
            }),
            csv_options(|o| {
                o.terminator = Some(b'|');
                o.comment = Some(b'#');
            }),
            csv_options(|o| o.escape = Some(b'"')),
        ];
        let alphabet = *b",\"\\#\n\r|a";
        let mut inputs = Vec::new();
        for length in 0..=4 {
            for mut index in 0..alphabet.len().pow(length) {
                let mut input = Vec::new();
                for _ in 0..length {
                    input.push(alphabet[index % alphabet.len()]);
                    index /= alphabet.len();
                }
                inputs.push(input);
            }
        }
        // A comment line followed by a quoted value that spans a line break.
        inputs.push(b"#x|\"\n\",,\"|".to_vec());
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..4000 {
            let length = 5 + next() % 8;
            inputs.push(
                (0..length)
                    .map(|_| alphabet[(next() % alphabet.len() as u64) as usize])
                    .collect(),
            );
        }
        let marker = b"N";
        for options in &option_sets {
            let header = options.has_header.unwrap_or(false);
            for input in &inputs {
                for bom in [false, true] {
                    let input = if bom {
                        [UTF8_BOM, input].concat()
                    } else {
                        input.clone()
                    };
                    let mut filter = EmptyFieldFilter::new(options, "N");
                    let mut filtered = filter.filter(Bytes::from(input.clone())).to_vec();
                    filtered.extend_from_slice(&filter.finish());
                    let expected_rows = projected_rows(options, &input);
                    let actual_rows = projected_rows(options, &filtered);
                    match (&expected_rows, &actual_rows) {
                        (Ok(expected_rows), Ok(actual_rows)) => {
                            assert_eq!(expected_rows.len(), actual_rows.len(), "{input:?}");
                            for (expected, actual) in expected_rows.iter().zip(actual_rows) {
                                for (expected, actual) in expected.iter().zip(actual) {
                                    // Without a null pattern an empty field reads as null.
                                    assert!(
                                        expected == actual
                                            || (expected.is_none()
                                                && actual.as_deref() == Some("N")),
                                        "projected {input:?} {filtered:?}"
                                    );
                                }
                            }
                        }
                        _ => assert_eq!(
                            expected_rows.is_ok(),
                            actual_rows.is_ok(),
                            "projected {input:?} {filtered:?}"
                        ),
                    }
                    let expected = csv_core_records(options, &input);
                    let actual = csv_core_records(options, &filtered);
                    let context = format!(
                        "input {:?}, filtered {:?}, expected {expected:?}, actual {actual:?}, \
                             header {header}",
                        String::from_utf8_lossy(&input),
                        String::from_utf8_lossy(&filtered)
                    );
                    assert_eq!(expected.len(), actual.len(), "{context}");
                    for (index, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
                        assert_eq!(expected.len(), actual.len(), "{context}");
                        for (expected, actual) in expected.iter().zip(actual) {
                            if expected != actual {
                                assert!(
                                    expected.is_empty()
                                        && actual == marker
                                        && !(header && index == 0),
                                    "{context}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_blank_line_filter_drops_lines_that_are_empty_after_trimming() {
        assert_filter_output_for_all_chunkings(None, b"a\n   \nb\n", b"a\nb\n");
        assert_filter_output_for_all_chunkings(None, b"a\r\n \t\r\nb\r\n", b"a\r\nb\r\n");
        assert_filter_output_for_all_chunkings(None, b"a\r \rb\r", b"a\rb\r");
        assert_filter_output_for_all_chunkings(None, b"\n\x0c\n\na\n", b"\n\na\n");
        assert_filter_output_for_all_chunkings(None, b"a\n \t", b"a\n");
    }

    #[test]
    fn test_blank_line_filter_keeps_empty_lines() {
        // The parsers skip empty lines between records, and keep them inside quoted values.
        assert_filter_output_for_all_chunkings(
            None,
            b"a\n\n\"p\n\nq\"\r\n\r\n",
            b"a\n\n\"p\n\nq\"\r\n\r\n",
        );
    }

    #[test]
    fn test_blank_line_filter_keeps_lines_with_content() {
        assert_filter_output_for_all_chunkings(None, b"a\r\nb\r\n", b"a\r\nb\r\n");
        assert_filter_output_for_all_chunkings(None, b"  a,\t\n \t b\n", b"  a,\t\n \t b\n");
        assert_filter_output_for_all_chunkings(None, "\u{a0}\n".as_bytes(), "\u{a0}\n".as_bytes());
    }

    #[test]
    fn test_blank_line_filter_splits_lines_at_the_terminator() {
        assert_filter_output_for_all_chunkings(Some(b';'), b"a; \n;b\n ;", b"a;b\n ;");
    }

    #[test]
    fn test_csv_input_decoder_keeps_blank_lines_for_multi_line_values() {
        for (newlines_in_values, expected) in [
            (None, b"a\nb\n".as_slice()),
            (Some(false), b"a\nb\n"),
            (Some(true), b"a\n  \nb\n"),
        ] {
            let options = CsvOptions {
                newlines_in_values,
                ..CsvOptions::default()
            };
            let mut decoder = CsvInputDecoder::new(&options);
            let mut output = decoder.decode(b"a\n  \nb\n").to_vec();
            output.extend_from_slice(&decoder.finish());
            assert_eq!(
                output, expected,
                "newlines_in_values {newlines_in_values:?}"
            );
        }
    }

    #[test]
    fn test_lossy_utf8_reader_replaces_incomplete_sequence_at_end_of_input() -> std::io::Result<()>
    {
        let mut reader =
            CsvInputReader::new(Cursor::new(b"value\xf0\x9f"), CsvInputDecoder::default());
        let mut output = String::new();
        reader.read_to_string(&mut output)?;

        assert_eq!(output, "value\u{FFFD}");
        Ok(())
    }

    #[test]
    fn test_lossy_utf8_reader_replaces_surrogate_unit_once() -> std::io::Result<()> {
        let input = b"value_\xed\xa0\x80_done";
        let chunks = Cursor::new(&input[..7]).chain(Cursor::new(&input[7..]));
        let mut reader = CsvInputReader::new(chunks, CsvInputDecoder::default());
        let mut output = String::new();
        reader.read_to_string(&mut output)?;

        assert_eq!(output, "value_\u{FFFD}_done");
        Ok(())
    }

    #[tokio::test]
    async fn test_lossy_utf8_stream_preserves_split_multibyte_character() -> Result<()> {
        let input = stream::iter([
            Ok(Bytes::from_static(b"caf\xc3")),
            Ok(Bytes::from_static(b"\xa9\xf0\x9f")),
            Ok(Bytes::from_static(b"\xa6\x80")),
        ])
        .boxed();
        let output = decode_csv_input_stream(input, CsvInputDecoder::default())
            .collect::<Vec<Result<Bytes>>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .concat();

        assert_eq!(output, "caf\u{e9}\u{1F980}".as_bytes());
        Ok(())
    }

    #[tokio::test]
    async fn test_lossy_utf8_stream_replaces_surrogate_unit_once_for_all_chunkings() -> Result<()> {
        let input = b"\xed\xa0\x80";
        for boundary_mask in 0..(1 << (input.len() - 1)) {
            let stream = stream::iter(
                split_bytes(input, boundary_mask)
                    .into_iter()
                    .map(Ok::<_, datafusion_common::DataFusionError>),
            )
            .boxed();
            let output = decode_csv_input_stream(stream, CsvInputDecoder::default())
                .collect::<Vec<Result<Bytes>>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()?
                .concat();

            assert_eq!(
                output,
                "\u{FFFD}".as_bytes(),
                "boundary mask {boundary_mask:#b}"
            );
        }
        Ok(())
    }
}
