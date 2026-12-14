// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the tokenizer model and tokenizer input format of UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2015 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Loading UDPipe 1 tokenizer models and turning raw text into sentences
//! (`model_morphodita_parsito::new_tokenizer`, `morphodita_tokenizer_wrapper`,
//! `input_format_presegmented_tokenizer`).

use super::binary::{Error, Stream};
use super::gru::Network;
use super::sentence::{Sentence, misc};
use super::splitter::MultiwordSplitter;
use super::segmenter::{GruTokenizer, GruTokenizerModel, TokenRange};
use super::unilib::{self, ZS};

const TOKENIZER_ID_GRU: u8 = 3;

pub struct TokenizerModel {
    gru: GruTokenizerModel,
    splitter: MultiwordSplitter,
}

impl TokenizerModel {
    /// Load a UDPipe 1 model (as the `<treebank>.tokenizer` files of UDPipe 2 models);
    /// only its tokenizer is used.
    pub fn load(data: &[u8]) -> Result<Self, Error> {
        let mut stream = Stream::new(data);
        let name_len = stream.get()? as usize;
        if stream.read(name_len)? != b"morphodita_parsito" {
            return Err("Not a UDPipe 1 morphodita_parsito model".into());
        }
        let version = stream.get()?;
        if !(1..=3).contains(&version) {
            return Err(format!("Unsupported UDPipe 1 model version {version}"));
        }
        if version >= 2 && (stream.get()? != 0x7F || stream.get()? != 0x7F) {
            return Err("Bad UDPipe 1 model sentinel".into());
        }
        if stream.get()? == 0 {
            return Err("The UDPipe 1 model contains no tokenizer".into());
        }

        // tokenizer_factory::load + gru_tokenizer_factory::load
        if stream.get()? != TOKENIZER_ID_GRU {
            return Err("Only GRU tokenizers are supported".into());
        }
        let gru_version = stream.get()?;
        if !(1..=2).contains(&gru_version) {
            return Err(format!("Unsupported GRU tokenizer version {gru_version}"));
        }
        let mut data = stream.decompress()?;
        let url_email_tokenizer = data.next_1b()?;
        let segment = data.next_2b()? as usize;
        let allow_spaces = if gru_version >= 2 { data.next_1b()? != 0 } else { false };
        let network = Network::load(&mut data)?;
        if !data.is_end() {
            return Err("Trailing data in GRU tokenizer".into());
        }

        let splitter = MultiwordSplitter::load(&mut stream)?;
        Ok(TokenizerModel { gru: GruTokenizerModel { url_email_tokenizer, segment, allow_spaces, network }, splitter })
    }
}

/// Tokenizer options, as the `tokenizer` parameter of the UDPipe REST API
/// (`named_values` syntax: `name[=value]` separated by `;`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TokenizerOptions {
    pub normalized_spaces: bool,
    pub ranges: bool,
    pub presegmented: bool,
}

impl TokenizerOptions {
    pub fn parse(options: &str) -> Result<Self, Error> {
        let mut result = TokenizerOptions::default();
        for part in options.split(';').filter(|part| !part.is_empty()) {
            let name = part.split('=').next().unwrap();
            if part[name.len()..].starts_with("=file:") || part[name.len()..].starts_with("=data:") {
                return Err(format!("Unsupported tokenizer option value in '{part}'"));
            }
            match name {
                "normalized_spaces" => result.normalized_spaces = true,
                "ranges" => result.ranges = true,
                "presegmented" => result.presegmented = true,
                "joint_with_parsing" | "joint_max_sentence_len" | "joint_change_boundary_logprob"
                | "joint_sentence_logprob" => {
                    return Err(format!("Tokenizer option '{name}' needs a UDPipe 1 parser, not supported"));
                }
                _ => {} // Unknown options are ignored, as in UDPipe 1.
            }
        }
        Ok(result)
    }
}

fn is_space_char(c: char) -> bool {
    (unilib::category(c as u32) & ZS) != 0 || c == '\r' || c == '\n' || c == '\t'
}

/// `morphodita_tokenizer_wrapper`: turns token ranges into sentences, recording
/// spaces in MISC and adding `# newdoc`, `# newpar`, `# sent_id` and `# text`.
struct Wrapper<'m> {
    tokenizer: GruTokenizer<'m>,
    splitter: &'m MultiwordSplitter,
    normalized_spaces: bool,
    token_ranges: bool,

    new_document: bool,
    preceeding_newlines: usize,
    sentence_id: usize,

    /// The text given to `set_text`, and the unconsumed part `text_start..text_end` of it.
    source: String,
    text_start: usize,
    text_end: usize,
    /// Byte offset of the tokenizer's text in `source`.
    tokenizer_offset: usize,
    unicode_offset: usize,
    text_unicode_length: usize,
    saved_spaces: String,
    tokens: Vec<TokenRange>,
    tok_misc: String,
}

impl<'m> Wrapper<'m> {
    fn new(model: &'m TokenizerModel, normalized_spaces: bool, token_ranges: bool) -> Self {
        Wrapper {
            tokenizer: GruTokenizer::new(&model.gru),
            splitter: &model.splitter,
            normalized_spaces,
            token_ranges,
            new_document: true,
            preceeding_newlines: 2,
            sentence_id: 1,
            source: String::new(),
            text_start: 0,
            text_end: 0,
            tokenizer_offset: 0,
            unicode_offset: 0,
            text_unicode_length: 0,
            saved_spaces: String::new(),
            tokens: Vec::new(),
            tok_misc: String::new(),
        }
    }

    fn set_text(&mut self, text: &str) {
        // Start by skipping spaces and copying them to saved_spaces
        let mut start = 0;
        for c in text.chars() {
            if !is_space_char(c) {
                break;
            }
            self.saved_spaces.push(c);
            start += c.len_utf8();
            self.unicode_offset += 1;
        }
        let text = &text[start..];

        // Offset unicode_offset by length of previous text, update text_unicode_length for the new text
        self.unicode_offset += self.text_unicode_length;
        self.text_unicode_length = text.chars().count();

        self.source = text.to_string();
        self.text_start = 0;
        self.text_end = self.source.len();
        self.tokenizer_offset = 0;
        self.tokenizer.set_text(&self.source);
    }

    fn next_sentence(&mut self, s: &mut Sentence) -> bool {
        loop {
            let mut following_newlines = 0;
            s.clear();

            if !self.tokenizer.next_sentence(&mut self.tokens) {
                // Save unused text parts.
                if self.text_start < self.text_end {
                    self.saved_spaces.push_str(&self.source[self.text_start..self.text_end]);
                    self.text_start = self.text_end;
                }
                return false;
            }

            // Byte ranges of the forms in `source`.
            let chars = &self.tokenizer.chars;
            let mut forms: Vec<(usize, usize)> = self
                .tokens
                .iter()
                .map(|t| (self.tokenizer_offset + chars[t.start].byte, self.tokenizer_offset + chars[t.start + t.length].byte))
                .collect();
            // Trim spaces (the tokenizer should not produce them) and remove empty forms.
            let bytes = self.source.as_bytes();
            let trim = |b: u8| matches!(b, b'\r' | b'\n' | b'\t' | b' ');
            forms.retain_mut(|(start, end)| {
                while *start < *end && trim(bytes[*start]) {
                    *start += 1;
                }
                while *end > *start && trim(bytes[*end - 1]) {
                    *end -= 1;
                }
                start < end
            });
            if forms.is_empty() {
                continue;
            }

            for i in 0..forms.len() {
                let (form_start, form_end) = forms[i];
                let original = &self.source[form_start..form_end];

                // The form might contain spaces, even '\r', '\n' or '\t',
                // which we change to space. We also normalize multiple spaces to one.
                let mut form = String::with_capacity(original.len());
                for c in original.chars() {
                    let c = if c == '\r' || c == '\n' || c == '\t' { ' ' } else { c };
                    if c != ' ' || !form.ends_with(' ') {
                        form.push(c);
                    }
                }

                // Track pre-sentence spaces and store SpacesBefore
                if i == 0 {
                    if form_start > self.text_start {
                        self.saved_spaces.push_str(&self.source[self.text_start..form_start]);
                    }
                    self.preceeding_newlines += self.saved_spaces.matches('\n').count();
                }
                if !self.normalized_spaces {
                    let spaces_before = if i == 0 { self.saved_spaces.as_str() } else { "" };
                    misc::set_spaces_before(&mut self.tok_misc, spaces_before);
                }
                self.saved_spaces.clear();

                // Track post-sentence spaces and store SpaceAfter, SpacesInToken and SpacesAfter
                if i + 1 == forms.len() {
                    self.text_start = form_end;
                    for c in self.source[self.text_start..self.text_end].chars() {
                        if !is_space_char(c) {
                            break;
                        }
                        self.saved_spaces.push(c);
                        self.text_start += c.len_utf8();
                    }
                    following_newlines += self.saved_spaces.matches('\n').count();
                }
                if self.normalized_spaces {
                    let space_after =
                        if i + 1 == forms.len() { !self.saved_spaces.is_empty() } else { forms[i + 1].0 > form_end };
                    misc::set_space_after(&mut self.tok_misc, space_after);
                } else {
                    let in_token = if form.len() != original.len() { original } else { "" };
                    misc::set_spaces_in_token(&mut self.tok_misc, in_token);
                    let after = if i + 1 == forms.len() {
                        self.saved_spaces.as_str()
                    } else {
                        &self.source[form_end..forms[i + 1].0]
                    };
                    misc::set_spaces_after(&mut self.tok_misc, after);
                }
                self.saved_spaces.clear();

                // Store TokenRange if requested (indexed as in UDPipe 1, even after removals)
                if self.token_ranges {
                    let token = self.tokens[i];
                    misc::set_token_range(
                        &mut self.tok_misc,
                        self.unicode_offset + token.start,
                        self.unicode_offset + token.start + token.length,
                    );
                }

                self.splitter.append_token(&form, &self.tok_misc, s);
            }

            if self.new_document {
                s.set_new_doc(true, "");
                self.new_document = false;
            }
            if self.preceeding_newlines >= 2 {
                s.set_new_par(true);
            }
            self.preceeding_newlines = following_newlines;

            s.set_sent_id(&self.sentence_id.to_string());
            self.sentence_id += 1;
            s.comments.push(text_comment(s));
            return true;
        }
    }
}

/// The "# text = " comment from the tokens (multiword tokens or words) and SpaceAfter.
fn text_comment(s: &Sentence) -> String {
    let mut comment = String::from("# text = ");
    let (mut i, mut j) = (1, 0);
    while i < s.words.len() {
        let (form, misc_field) = match s.multiword_tokens.get(j) {
            Some(mwt) if mwt.id_first == i as i32 => {
                i = mwt.id_last as usize;
                j += 1;
                (&mwt.form, &mwt.misc)
            }
            _ => (&s.words[i].form, &s.words[i].misc),
        };
        comment.push_str(form);
        if i + 1 < s.words.len() && misc::get_space_after(misc_field) {
            comment.push(' ');
        }
        i += 1;
    }
    comment
}

/// Tokenize raw text into sentences, as the UDPipe 2 server does for `tokenizer=<options>`
/// (one `setText` of the whole text, then `nextSentence` until the end).
pub fn tokenize(model: &TokenizerModel, text: &str, options: &TokenizerOptions) -> Vec<Sentence> {
    let mut wrapper = Wrapper::new(model, options.normalized_spaces, options.ranges);
    let mut sentences = Vec::new();
    if !options.presegmented {
        wrapper.set_text(text);
        let mut s = Sentence::default();
        while wrapper.next_sentence(&mut s) {
            sentences.push(std::mem::take(&mut s));
        }
        return sentences;
    }

    // input_format_presegmented_tokenizer: every line is one sentence.
    let mut new_document = true;
    let mut preceeding_newlines = 2;
    let mut sentence_id = 1;
    let mut rest = text;
    loop {
        let mut s = Sentence::default();
        let mut following_newlines = 0;
        while !rest.is_empty() && s.is_empty() {
            // Move the next line from `rest`, including leading and following newlines
            let bytes = rest.as_bytes();
            let mut len = 0;
            while len < bytes.len() && (bytes[len] == b'\n' || bytes[len] == b'\r') {
                preceeding_newlines += (bytes[len] == b'\n') as usize;
                len += 1;
            }
            while len < bytes.len() && bytes[len] != b'\n' && bytes[len] != b'\r' {
                len += 1;
            }
            while len < bytes.len() && (bytes[len] == b'\n' || bytes[len] == b'\r') {
                following_newlines += (bytes[len] == b'\n') as usize;
                len += 1;
            }
            let line = &rest[..len];
            rest = &rest[len..];

            // Add all tokens from the line to `s`
            wrapper.set_text(line);
            let mut partial = Sentence::default();
            while wrapper.next_sentence(&mut partial) {
                let offset = s.words.len() as i32 - 1;
                for mut word in partial.words.drain(1..) {
                    word.id += offset;
                    if word.head > 0 {
                        word.head += offset;
                    }
                    s.words.push(word);
                }
                for mut mwt in partial.multiword_tokens.drain(..) {
                    mwt.id_first += offset;
                    mwt.id_last += offset;
                    s.multiword_tokens.push(mwt);
                }
            }

            if s.is_empty() {
                preceeding_newlines += following_newlines;
                following_newlines = 0;
            }
        }
        if s.is_empty() {
            return sentences;
        }
        if new_document {
            s.set_new_doc(true, "");
        }
        new_document = false;
        if preceeding_newlines >= 2 {
            s.set_new_par(true);
        }
        preceeding_newlines = following_newlines;
        s.set_sent_id(&sentence_id.to_string());
        sentence_id += 1;
        s.comments.push(text_comment(&s));
        sentences.push(s);
    }
}
