// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the CoNLL-U input and output formats of UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2015 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! UDPipe 1 CoNLL-U input and output (`input_format_conllu`, `output_format_conllu`, version 2).

use super::sentence::{EmptyNode, MultiwordToken, Sentence};

const COLUMNS: [&str; 10] = ["ID", "FORM", "LEMMA", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC"];

/// `utils::parse_int`: C whitespace around, an optional sign, digits, 32-bit range.
pub fn parse_int(text: &str, name: &str) -> Result<i32, String> {
    let is_space = |b: u8| matches!(b, b' ' | b'\x0c' | b'\n' | b'\r' | b'\t' | b'\x0b');
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_space(bytes[i]) {
        i += 1;
    }
    let mut positive = true;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        positive = bytes[i] == b'+';
        i += 1;
    }
    if i == bytes.len() {
        return Err(format!("Cannot parse {name} int value '{text}': empty string."));
    }
    let mut value: i32 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        let digit = (bytes[i] - b'0') as i32;
        value = if positive {
            value.checked_mul(10).and_then(|v| v.checked_add(digit))
        } else {
            value.checked_mul(10).and_then(|v| v.checked_sub(digit))
        }
        .ok_or_else(|| {
            format!("Cannot parse {name} int value '{text}': {} occured.", if positive { "overflow" } else { "underflow" })
        })?;
        i += 1;
    }
    while i < bytes.len() && is_space(bytes[i]) {
        i += 1;
    }
    if i < bytes.len() {
        return Err(format!("Cannot parse {name} int value '{text}': non-digit character found."));
    }
    Ok(value)
}

fn non_empty(field: &str) -> String {
    if field == "_" { String::new() } else { field.to_string() }
}

/// Reads sentences from CoNLL-U text, one `next_sentence` at a time.
pub struct ConlluReader<'t> {
    text: &'t str,
}

impl<'t> ConlluReader<'t> {
    pub fn new(text: &'t str) -> Self {
        ConlluReader { text }
    }

    /// `Ok(None)` at the end of the text.
    pub fn next_sentence(&mut self) -> Result<Option<Sentence>, String> {
        let mut s = Sentence::default();
        let mut last_multiword_token = 0;

        while !self.text.is_empty() {
            // Read line
            let line_len = self.text.find(['\r', '\n']).unwrap_or(self.text.len());
            let line = &self.text[..line_len];
            let mut rest = &self.text[line_len..];
            if rest.starts_with("\r\n") {
                rest = &rest[2..];
            } else if rest.starts_with('\n') {
                rest = &rest[1..];
            }
            self.text = rest;

            // Empty lines denote end of tree, unless at the beginning
            if line.is_empty() {
                if s.is_empty() {
                    continue;
                }
                break;
            }

            if line.starts_with('#') {
                // Store comments at the beginning and ignore the rest
                if s.is_empty() {
                    s.comments.push(line.to_string());
                }
                continue;
            }

            let tokens: Vec<&str> = line.split('\t').collect();
            if tokens.len() != 10 {
                return Err(format!("The CoNLL-U line '{line}' does not contain 10 columns!"));
            }
            for (i, token) in tokens.iter().enumerate() {
                if token.is_empty() {
                    return Err(format!("The CoNLL-U line '{line}' contains empty column {}!", COLUMNS[i]));
                }
                if i != 1 && i != 2 && i != 9 && token.contains(' ') {
                    return Err(format!("The CoNLL-U line '{line}' contains spaces in column {}!", COLUMNS[i]));
                }
            }

            // Multiword tokens
            if tokens[0].contains('-') {
                let parts: Vec<&str> = tokens[0].split('-').collect();
                if parts.len() != 2 {
                    return Err(format!("Cannot parse ID of multiword token '{line}'!"));
                }
                let from = parse_int(parts[0], "CoNLL-U id")?;
                let to = parse_int(parts[1], "CoNLL-U id")?;
                if from != s.words.len() as i32 {
                    return Err(format!("Incorrect ID '{}' of multiword token '{line}'!", parts[0]));
                }
                if to < from {
                    return Err(format!("Incorrect range '{}' of multiword token '{line}'!", tokens[0]));
                }
                if from <= last_multiword_token {
                    return Err(format!("Multiword token '{line}' overlaps with the previous one!"));
                }
                last_multiword_token = to;
                for i in 2..9 {
                    let ok = if i == 5 { tokens[i] == "_" || tokens[i] == "Typo=Yes" } else { tokens[i] == "_" };
                    if !ok {
                        return Err(if i == 5 {
                            format!("Column {} of an multi-word token '{line}' is not empty or Typo=Yes!", COLUMNS[i])
                        } else {
                            format!("Column {} of an multi-word token '{line}' is not empty!", COLUMNS[i])
                        });
                    }
                }
                s.multiword_tokens.push(MultiwordToken {
                    id_first: from,
                    id_last: to,
                    form: tokens[1].to_string(),
                    misc: non_empty(tokens[9]),
                    feats: non_empty(tokens[5]),
                });
                continue;
            }

            // Empty nodes
            if tokens[0].contains('.') {
                let parts: Vec<&str> = tokens[0].split('.').collect();
                if parts.len() != 2 {
                    return Err(format!("Cannot parse ID of empty node '{line}'!"));
                }
                let id = parse_int(parts[0], "CoNLL-U empty node id")?;
                let index = parse_int(parts[1], "CoNLL-U empty node index")?;
                if id != s.words.len() as i32 - 1 {
                    return Err(format!("Incorrect ID '{}' of empty node token '{line}'!", parts[0]));
                }
                let valid = match s.empty_nodes.last() {
                    None => index == 1,
                    Some(last) => (last.id < id && index == 1) || (last.id == id && index == last.index + 1),
                };
                if !valid {
                    return Err(format!("Incorrect ID index '{}' of empty node token '{line}'!", parts[1]));
                }
                for i in 6..8 {
                    if tokens[i] != "_" {
                        return Err(format!("Column {} of an empty node token '{line}' is not an empty!", COLUMNS[i]));
                    }
                }
                s.empty_nodes.push(EmptyNode {
                    id,
                    index,
                    form: tokens[1].to_string(),
                    lemma: tokens[2].to_string(),
                    upostag: non_empty(tokens[3]),
                    xpostag: non_empty(tokens[4]),
                    feats: non_empty(tokens[5]),
                    deps: non_empty(tokens[8]),
                    misc: non_empty(tokens[9]),
                });
                continue;
            }

            // Word ID and head
            let id = parse_int(tokens[0], "CoNLL-U id")?;
            if id != s.words.len() as i32 {
                return Err(format!("Incorrect ID '{}' of CoNLL-U line '{line}'!", tokens[0]));
            }
            let head = if tokens[6] == "_" {
                -1
            } else {
                let head = parse_int(tokens[6], "CoNLL-U head")?;
                if head < 0 {
                    return Err(format!("Numeric head value '{}' cannot be negative!", tokens[0]));
                }
                head
            };

            let word = s.add_word(tokens[1]);
            word.lemma = tokens[2].to_string();
            word.upostag = non_empty(tokens[3]);
            word.xpostag = non_empty(tokens[4]);
            word.feats = non_empty(tokens[5]);
            word.head = head;
            word.deprel = non_empty(tokens[7]);
            word.deps = non_empty(tokens[8]);
            word.misc = non_empty(tokens[9]);
        }

        // Check that we got word for the last multiword token
        if last_multiword_token >= s.words.len() as i32 {
            return Err(format!(
                "There are words missing for multiword token '{}'!",
                s.multiword_tokens.last().unwrap().form
            ));
        }

        // Check heads
        for word in &s.words[1..] {
            if word.head >= s.words.len() as i32 {
                return Err(format!("Node ID '{}' form '{}' has too large head: '{}'!", word.id, word.form, word.head));
            }
        }

        Ok(if s.is_empty() { None } else { Some(s) })
    }
}

fn underscore_on_empty(field: &str) -> &str {
    if field.is_empty() { "_" } else { field }
}

/// `output_format_conllu::write_sentence` (version 2), including the final empty line.
pub fn write_sentence(s: &Sentence, output: &mut String) {
    use std::fmt::Write;

    for comment in &s.comments {
        output.push_str(comment);
        output.push('\n');
    }
    let (mut multiword_token, mut empty_node) = (0, 0);
    for i in 0..s.words.len() {
        if i > 0 {
            if let Some(mwt) = s.multiword_tokens.get(multiword_token)
                && i as i32 == mwt.id_first
            {
                writeln!(
                    output,
                    "{}-{}\t{}\t_\t_\t_\t{}\t_\t_\t_\t{}",
                    mwt.id_first,
                    mwt.id_last,
                    mwt.form,
                    underscore_on_empty(&mwt.feats),
                    underscore_on_empty(&mwt.misc)
                )
                .unwrap();
                multiword_token += 1;
            }
            let w = &s.words[i];
            write!(
                output,
                "{i}\t{}\t{}\t{}\t{}\t{}\t",
                w.form,
                underscore_on_empty(&w.lemma),
                underscore_on_empty(&w.upostag),
                underscore_on_empty(&w.xpostag),
                underscore_on_empty(&w.feats)
            )
            .unwrap();
            if w.head < 0 {
                output.push('_');
            } else {
                write!(output, "{}", w.head).unwrap();
            }
            writeln!(
                output,
                "\t{}\t{}\t{}",
                underscore_on_empty(&w.deprel),
                underscore_on_empty(&w.deps),
                underscore_on_empty(&w.misc)
            )
            .unwrap();
        }
        while let Some(node) = s.empty_nodes.get(empty_node)
            && i as i32 == node.id
        {
            writeln!(
                output,
                "{i}.{}\t{}\t{}\t{}\t{}\t{}\t_\t_\t{}\t{}",
                node.index,
                node.form,
                underscore_on_empty(&node.lemma),
                underscore_on_empty(&node.upostag),
                underscore_on_empty(&node.xpostag),
                underscore_on_empty(&node.feats),
                underscore_on_empty(&node.deps),
                underscore_on_empty(&node.misc)
            )
            .unwrap();
            empty_node += 1;
        }
    }
    output.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_int_like_cpp() {
        assert_eq!(parse_int(" 12 ", "x"), Ok(12));
        assert_eq!(parse_int("-3", "x"), Ok(-3));
        assert!(parse_int("", "x").is_err());
        assert!(parse_int("1a", "x").is_err());
        assert!(parse_int("2147483648", "x").is_err());
        assert_eq!(parse_int("-2147483648", "x"), Ok(i32::MIN));
    }

    #[test]
    fn round_trip_drops_inner_comments() {
        let text = "# a\n1-2\tAby\t_\t_\t_\t_\t_\t_\t_\t_\n1\tA\ta\t_\t_\t_\t0\troot\t_\t_\n# inner\n\
                    2\tby\tbýt\t_\t_\t_\t1\taux\t_\tSpaceAfter=No\n2.1\tx\tx\t_\t_\t_\t_\t_\t1:dep\t_\n\n";
        let mut reader = ConlluReader::new(text);
        let sentence = reader.next_sentence().unwrap().unwrap();
        assert!(reader.next_sentence().unwrap().is_none());
        let mut output = String::new();
        write_sentence(&sentence, &mut output);
        assert_eq!(output, text.replace("# inner\n", ""));
    }
}
