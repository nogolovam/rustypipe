// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the multiword token splitter of UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2016 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! UDPipe 1 multiword token splitter (`multiword_splitter`).
//!
//! Rules are keyed by the *byte-reversed* lowercased UTF-8 form, exactly as in C++.

use std::collections::HashMap;

use super::binary::{Error, Stream};
use super::sentence::{MultiwordToken, Sentence};
use super::unilib::{self, L, LUT};

#[derive(Default)]
struct Rule {
    words: Vec<String>,
}

pub struct MultiwordSplitter {
    version: u32,
    full_rules: HashMap<Vec<u8>, Rule>,
    suffix_rules: HashMap<Vec<u8>, Rule>,
}

fn string(bytes: Vec<u8>) -> Result<String, Error> {
    String::from_utf8(bytes).map_err(|_| "Invalid UTF-8 in multiword splitter rules".to_string())
}

impl MultiwordSplitter {
    pub fn load(stream: &mut Stream) -> Result<Self, Error> {
        let version = stream.get()? as u32;
        if !(1..=2).contains(&version) {
            return Err("Unsupported multiword splitter version".into());
        }
        let mut data = stream.decompress()?;
        let mut splitter = MultiwordSplitter { version, full_rules: HashMap::new(), suffix_rules: HashMap::new() };

        for _ in 0..data.next_4b()? {
            let mut rule = data.next_bytes()?;
            rule.reverse();
            let info = splitter.full_rules.entry(rule).or_default();
            for _ in 0..data.next_1b()? {
                info.words.push(string(data.next_bytes()?)?);
            }
            if info.words.is_empty() {
                return Err("Empty multiword splitter rule".into());
            }
        }
        if version >= 2 {
            for _ in 0..data.next_4b()? {
                let mut rule = data.next_bytes()?;
                rule.reverse();
                let info = splitter.suffix_rules.entry(rule.clone()).or_default();
                for _ in 0..data.next_1b()? {
                    info.words.push(string(data.next_bytes()?)?);
                }
                if info.words.is_empty() {
                    return Err("Empty multiword splitter rule".into());
                }
                // Add prefixes of the suffix with empty data
                while rule.pop().is_some() && !rule.is_empty() {
                    splitter.suffix_rules.entry(rule.clone()).or_default();
                }
            }
        }
        if !data.is_end() {
            return Err("Trailing data in multiword splitter".into());
        }
        Ok(splitter)
    }

    pub fn append_token(&self, token: &str, misc: &str, s: &mut Sentence) {
        s.add_word("");
        let mut buffer = unilib::map_str(token, unilib::lowercase).into_bytes();
        buffer.reverse();

        let mut prefix_len = 0;
        let mut rule = self.full_rules.get(&buffer);
        if rule.is_none() {
            if self.version >= 2 {
                let mut suffix_len = 0;
                while suffix_len + 1 < buffer.len() {
                    suffix_len += 1;
                    match self.suffix_rules.get(&buffer[..suffix_len]) {
                        None => break,
                        Some(suffix_rule) => {
                            if !suffix_rule.words.is_empty() {
                                rule = Some(suffix_rule);
                                prefix_len = buffer.len() - suffix_len;
                            }
                        }
                    }
                }
            }
            if prefix_len == 0 {
                // No match
                let word = s.words.last_mut().unwrap();
                word.form = token.to_string();
                if !misc.is_empty() {
                    word.misc = misc.to_string();
                }
                return;
            }
        }
        let rule = rule.unwrap();

        // Determine casing
        #[derive(PartialEq)]
        enum Casing {
            First,
            All,
            Other,
        }
        let mut casing = Casing::Other;
        let first = token.chars().next().map_or(0, |c| c as u32);
        if unilib::category(first) & LUT != 0 {
            casing = Casing::All;
            if token.chars().any(|c| unilib::category(c as u32) & (L & !LUT) != 0) {
                casing = Casing::First;
            }
        }

        let id = s.words.last().unwrap().id;
        s.multiword_tokens.push(MultiwordToken {
            id_first: id,
            id_last: id + rule.words.len() as i32 - 1,
            form: token.to_string(),
            misc: misc.to_string(),
            feats: String::new(),
        });

        let mut form = String::new();
        if prefix_len > 0 {
            // prefix_len is measured in bytes of lowercased characters
            let mut lowercased = String::new();
            let mut consumed = 0;
            for c in token.chars() {
                if lowercased.len() >= prefix_len {
                    break;
                }
                unilib::push_char(&mut lowercased, unilib::lowercase(c as u32));
                consumed += c.len_utf8();
            }
            form.push_str(&token[..consumed]);
        }
        for c in rule.words[0].chars() {
            let c = c as u32;
            let upper = casing == Casing::All || (casing == Casing::First && form.is_empty());
            unilib::push_char(&mut form, if upper { unilib::uppercase(c) } else { c });
        }
        s.words.last_mut().unwrap().form = form;

        for word in &rule.words[1..] {
            if casing != Casing::All {
                s.add_word(word);
            } else {
                s.add_word(&unilib::map_str(word, unilib::uppercase));
            }
        }
    }
}
