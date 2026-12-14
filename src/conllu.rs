// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the CoNLL-U reading and writing of UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2> (udpipe2_dataset.py),
// Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! CoNLL-U reading and writing, replicating `UDPipe2Dataset` (prediction only).

use std::fmt::Write as _;
use std::sync::LazyLock;

use regex::Regex;

use crate::lemma::apply_lemma_rule;
use crate::vocab::Vocabulary;

pub const FORMS: usize = 0;
pub const LEMMAS: usize = 1;
pub const UPOS: usize = 2;
pub const XPOS: usize = 3;
pub const FEATS: usize = 4;
pub const HEAD: usize = 5;
pub const DEPREL: usize = 6;
pub const DEPS: usize = 7;
pub const MISC: usize = 8;
pub const FACTORS: usize = 9;
pub const FACTOR_NAMES: [&str; FACTORS] = ["FORMS", "LEMMAS", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC"];

// Python's `\d` is any Unicode decimal digit, as the regex crate's `\d`.
// Python's `\s` additionally contains U+001C..U+001F (see `pystr::is_space`).
static RE_EXTRAS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:#|\d+-|\d+\.)").unwrap());
static RE_VARIANT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^#[\s\x1C-\x1F]*variant[\s\x1C-\x1F]*=[\s\x1C-\x1F]*([^\s\x1C-\x1F]+)").unwrap()
});

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sentence {
    /// Per word, the 9 columns after ID.
    pub words: Vec<[String; FACTORS]>,
    /// `extras[i]`: lines printed before word `i` (`i == len`: after the last word).
    pub extras: Vec<String>,
    /// The value of the last `# variant =` comment seen before the sentence started.
    pub variant: String,
}

impl Sentence {
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for Error {}

fn append_line(extras: &mut String, line: &str) {
    if !extras.is_empty() {
        extras.push('\n');
    }
    extras.push_str(line);
}

/// Split CoNLL-U text into sentences, keeping comments, multiword tokens and empty nodes.
///
/// As the original (which reads `io.StringIO(text)`), lines are split on "\n" only and
/// trailing "\r"/"\n" characters are stripped. Comments after the last sentence that
/// follow an empty line are dropped, as in the original.
pub fn read_conllu(text: &str) -> Result<Vec<Sentence>, Error> {
    let mut sentences: Vec<Sentence> = Vec::new();
    let mut pending_extras = String::new();
    let mut in_sentence = false;
    let mut variant = String::new();

    let text = text.strip_suffix('\n').unwrap_or(text);
    if text.is_empty() {
        return Ok(sentences);
    }
    for (number, line) in text.split('\n').enumerate() {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            in_sentence = false;
            continue;
        }
        if RE_EXTRAS.is_match(line) {
            if let Some(captures) = RE_VARIANT.captures(line) {
                variant = captures[1].to_string();
            }
            if in_sentence {
                let sentence = sentences.last_mut().unwrap();
                while sentence.extras.len() <= sentence.words.len() {
                    sentence.extras.push(String::new());
                }
                append_line(sentence.extras.last_mut().unwrap(), line);
            } else {
                append_line(&mut pending_extras, line);
            }
            continue;
        }
        if !in_sentence {
            let extras = std::mem::take(&mut pending_extras);
            sentences.push(Sentence {
                words: Vec::new(),
                extras: if extras.is_empty() { Vec::new() } else { vec![extras] },
                variant: variant.clone(),
            });
            in_sentence = true;
        }
        let mut columns = line.split('\t').skip(1);
        let mut word: [String; FACTORS] = Default::default();
        for (factor, field) in word.iter_mut().enumerate() {
            *field = columns
                .next()
                .ok_or_else(|| Error {
                    line: number + 1,
                    message: format!("expected 10 tab-separated columns, found {}", factor + 1),
                })?
                .to_string();
        }
        sentences.last_mut().unwrap().words.push(word);
    }
    Ok(sentences)
}

/// Predicted values for one sentence: `overrides[factor]` are ids into the factor's
/// vocabulary (for HEAD, the head itself; negative = "_"), one per word.
pub type Overrides<'a> = [Option<&'a [i64]>; FACTORS];

/// Write one sentence as `UDPipe2Dataset.write_sentence` does (with the final empty line).
pub fn write_sentence(sentence: &Sentence, overrides: &Overrides, vocabulary: &Vocabulary, output: &mut String) -> Result<(), String> {
    let length = sentence.len();
    for i in 0..=length {
        if let Some(extras) = sentence.extras.get(i)
            && !extras.is_empty()
        {
            output.push_str(extras);
            output.push('\n');
        }
        if i == length {
            break;
        }
        write!(output, "{}", i + 1).unwrap();
        let form = &sentence.words[i][FORMS];
        for factor in 0..FACTORS {
            let mut field = sentence.words[i][factor].as_str();
            let owned;
            if let Some(values) = overrides[factor] {
                let value = *values.get(i).ok_or_else(|| format!("{} override too short", FACTOR_NAMES[factor]))?;
                if factor == HEAD {
                    owned = if value >= 0 { value.to_string() } else { "_".to_string() };
                } else {
                    let words = &vocabulary.words[factor];
                    let word = usize::try_from(value)
                        .ok()
                        .and_then(|value| words.get(value))
                        .ok_or_else(|| format!("{} id {value} out of range", FACTOR_NAMES[factor]))?;
                    if factor == LEMMAS {
                        owned = match apply_lemma_rule(form, word) {
                            Some(lemma) if !lemma.is_empty() => lemma,
                            Some(_) => form.clone(),
                            None => {
                                eprintln!(
                                    "Applying lemma rule failed for form '{form}' and rule '{word}', using the form as lemma"
                                );
                                form.clone()
                            }
                        };
                    } else {
                        owned = word.clone();
                    }
                }
                field = &owned;
            }
            output.push('\t');
            output.push_str(field);
        }
        output.push('\n');
    }
    output.push('\n');
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "# newdoc\n# variant = cs_cac\n# sent_id = 1\n1-2\tAby\t_\t_\t_\t_\t_\t_\t_\t_\n\
        1\tAby\taby\tSCONJ\t_\t_\t0\troot\t_\t_\n2\tby\tbýt\tAUX\t_\t_\t1\taux\t_\t_\n2.1\tx\t_\t_\t_\t_\t_\t_\t_\t_\n\
        # trailing\n\n# sent_id = 2\n1\tAhoj\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\r\n\n# lost\n";

    #[test]
    fn reads_extras_and_variants() {
        let sentences = read_conllu(TEXT).unwrap();
        assert_eq!(sentences.len(), 2);
        assert_eq!(sentences[0].len(), 2);
        assert_eq!(sentences[0].variant, "cs_cac");
        assert_eq!(sentences[0].extras, vec![
            "# newdoc\n# variant = cs_cac\n# sent_id = 1\n1-2\tAby\t_\t_\t_\t_\t_\t_\t_\t_".to_string(),
            String::new(),
            "2.1\tx\t_\t_\t_\t_\t_\t_\t_\t_\n# trailing".to_string(),
        ]);
        assert_eq!(sentences[1].words[0][8], "SpaceAfter=No");
        assert_eq!(sentences[1].variant, "cs_cac");
    }

    #[test]
    fn round_trip_without_overrides() {
        let sentences = read_conllu(TEXT).unwrap();
        let vocabulary = Vocabulary::default();
        let mut output = String::new();
        for sentence in &sentences {
            write_sentence(sentence, &Default::default(), &vocabulary, &mut output).unwrap();
        }
        let expected = TEXT.replace("\r", "").replace("# lost\n", "");
        assert_eq!(output, expected);
    }

    #[test]
    fn rejects_short_lines() {
        let error = read_conllu("# c\n1\tA\t_\n").unwrap_err();
        assert_eq!(error.line, 2);
    }

    #[test]
    fn variant_with_python_whitespace() {
        let sentences = read_conllu("#\x1Cvariant=\x1Fabc\x1Cdef\n1\ta\t_\t_\t_\t_\t_\t_\t_\t_\n").unwrap();
        assert_eq!(sentences[0].variant, "abc");
    }
}
