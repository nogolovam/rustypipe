// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the Unicode and GRU tokenizers of MorphoDiTa, as included in UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2015-2016 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! UDPipe 1's GRU tokenizer (MorphoDiTa `unicode_tokenizer` + `gru_tokenizer`).

use super::gru::{self, END_OF_SENTENCE, NO_SPLIT, Network, Outcome};
use super::ragel;
use super::unilib::{self, Category, P, PO, ZS};

#[derive(Clone, Copy, Debug)]
pub struct CharInfo {
    pub chr: u32,
    pub cat: Category,
    /// Byte offset in the text.
    pub byte: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenRange {
    pub start: usize,
    pub length: usize,
}

/// The loaded tokenizer model (`gru_tokenizer_factory`).
pub struct GruTokenizerModel {
    pub url_email_tokenizer: u32,
    pub segment: usize,
    pub allow_spaces: bool,
    pub network: Network,
}

pub struct GruTokenizer<'m> {
    model: &'m GruTokenizerModel,
    /// The characters of the text, plus a sentinel (code point 0) at its end.
    pub chars: Vec<CharInfo>,
    current: usize,
    network_index: usize,
    network_length: usize,
    network_chars: Vec<(u32, Category)>,
    network_outcomes: Vec<Outcome>,
    network_offsets: Vec<usize>,
}

impl<'m> GruTokenizer<'m> {
    pub fn new(model: &'m GruTokenizerModel) -> Self {
        let mut tokenizer = GruTokenizer {
            model,
            chars: Vec::new(),
            current: 0,
            network_index: 0,
            network_length: 0,
            network_chars: Vec::new(),
            network_outcomes: Vec::new(),
            network_offsets: Vec::new(),
        };
        tokenizer.set_text("");
        tokenizer
    }

    pub fn set_text(&mut self, text: &str) {
        self.current = 0;
        self.chars.clear();
        for (byte, chr) in text.char_indices() {
            let chr = chr as u32;
            self.chars.push(CharInfo { chr, cat: unilib::category(chr), byte });
        }
        self.chars.push(CharInfo { chr: 0, cat: unilib::category(0), byte: text.len() });
    }

    /// `unicode_tokenizer::next_sentence`: the token ranges (in characters) of the next sentence.
    pub fn next_sentence(&mut self, tokens: &mut Vec<TokenRange>) -> bool {
        tokens.clear();
        if self.current >= self.chars.len() - 1 {
            return false;
        }
        self.next_sentence_gru(tokens)
    }

    fn is_space(&self, index: usize) -> bool {
        let c = &self.chars[index];
        (c.cat & ZS) != 0 || c.chr == '\r' as u32 || c.chr == '\n' as u32 || c.chr == '\t' as u32
    }

    fn emergency_sentence_split(&self, tokens: &[TokenRange]) -> bool {
        let last_cat = || self.chars[tokens.last().unwrap().start].cat;
        tokens.len() >= 500 || (tokens.len() >= 450 && last_cat() & P != 0) || (tokens.len() >= 400 && last_cat() & PO != 0)
    }

    fn tokenize_url_email(&mut self, tokens: &mut Vec<TokenRange>) -> bool {
        if self.current >= self.chars.len() - 1 {
            return false;
        }
        self.model.url_email_tokenizer != 0
            && ragel::url_email(self.model.url_email_tokenizer, &self.chars, &mut self.current, tokens)
    }

    fn next_sentence_gru(&mut self, tokens: &mut Vec<TokenRange>) -> bool {
        tokens.clear();
        if self.current == 0 {
            self.network_index = 0;
            self.network_length = 0;
        }
        let end = self.chars.len() - 1;

        let mut eos = false;
        while !eos && !self.emergency_sentence_split(tokens) {
            while self.current < end && self.is_space(self.current) {
                if self.next_outcome() == END_OF_SENTENCE && !tokens.is_empty() {
                    break;
                }
            }
            if self.current >= end {
                break;
            }

            // We have a beginning of a token. Try if it is an URL.
            if self.tokenize_url_email(tokens) {
                while self.network_index < self.network_length && self.network_offsets[self.network_index] < self.current {
                    let outcome = self.network_outcomes[self.network_index].outcome;
                    self.network_index += 1;
                    if outcome == END_OF_SENTENCE && !tokens.is_empty() {
                        eos = true;
                    }
                }
                continue;
            }

            // Slurp current token
            let token_start = self.current;
            loop {
                let outcome = self.next_outcome();
                eos = outcome == END_OF_SENTENCE;
                if outcome != NO_SPLIT || self.current >= end {
                    break;
                }
            }
            tokens.push(TokenRange { start: token_start, length: self.current - token_start });
        }

        !tokens.is_empty()
    }

    fn next_outcome(&mut self) -> u8 {
        if self.network_index >= self.network_length {
            let end = self.chars.len() - 1;
            let segment = self.model.segment;

            // Compute the required window
            self.network_index = 0;
            self.network_length = 0;
            self.network_chars.clear();
            self.network_outcomes.clear();
            self.network_offsets.clear();

            let mut offset = self.current;
            loop {
                self.network_offsets.push(offset);
                if !(offset < end && self.network_length < segment) {
                    break;
                }
                if self.is_space(offset) {
                    self.network_chars.push(gru::SPACE);
                    while offset + 1 < end && self.is_space(offset + 1) {
                        offset += 1;
                    }
                } else {
                    self.network_chars.push((self.chars[offset].chr, self.chars[offset].cat));
                }
                self.network_length += 1;
                offset += 1;
            }
            // Add a space to the end on the EOD
            if self.network_length < segment && self.network_chars.last().unwrap().0 != ' ' as u32 {
                self.network_chars.push(gru::SPACE);
            }
            self.network_outcomes.resize(self.network_chars.len(), Outcome::default());

            self.model.network.classify(&self.network_chars, &mut self.network_outcomes);

            // Add spacing token/sentence breaks
            for i in 0..self.network_length - 1 {
                if self.is_space(self.network_offsets[i + 1]) {
                    // Detect EOS on the following space or \n\n or \r\n\r\n, or if there is end of text
                    let mut eos = self.network_outcomes[i + 1].outcome == END_OF_SENTENCE;
                    if i + 2 == self.network_length {
                        eos = true;
                    }
                    let limit = self.network_offsets[i + 2];
                    let mut j = self.network_offsets[i + 1];
                    let chr = |k: usize| self.chars[k].chr;
                    while j + 1 < limit && !eos {
                        eos = (chr(j) == '\n' as u32 && chr(j + 1) == '\n' as u32)
                            || (j + 3 < limit
                                && chr(j) == '\r' as u32
                                && chr(j + 1) == '\n' as u32
                                && chr(j + 2) == '\r' as u32
                                && chr(j + 3) == '\n' as u32);
                        j += 1;
                    }
                    if eos {
                        self.network_outcomes[i].outcome = END_OF_SENTENCE;
                    }

                    // Force EOT if not allowing spaces, and also detect EOT on the following space
                    if self.network_outcomes[i].outcome == NO_SPLIT
                        && (!self.model.allow_spaces || self.network_outcomes[i + 1].outcome == gru::END_OF_TOKEN)
                    {
                        self.network_outcomes[i].outcome = gru::END_OF_TOKEN;
                    }
                }
            }

            // Adjust network_length to suitable break
            if self.network_length == segment && self.network_length >= 10 {
                self.network_length -= 5;
                while self.network_length > segment / 2 {
                    self.network_length -= 1;
                    if self.network_outcomes[self.network_length].outcome != NO_SPLIT {
                        break;
                    }
                }
            }
        }
        self.current = self.network_offsets[self.network_index + 1];
        let outcome = self.network_outcomes[self.network_index].outcome;
        self.network_index += 1;
        outcome
    }
}
