// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the batch preparation of UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2> (udpipe2_dataset.py),
// Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Network inputs for a batch of sentences, as `UDPipe2Dataset.next_batch`.

use std::collections::HashMap;

use crate::conllu::{FORMS, Sentence};
use crate::vocab::Vocabulary;

pub const PAD: i64 = 0;
pub const UNK: i64 = 1;
pub const ROOT: i64 = 2;
pub const MAX_FORM_LENGTH: usize = 64;

/// Row-major int64 arrays; word-level arrays have shape `[batch, max_len + 1]`
/// (position 0 is the root), `charseqs` has shape `[charseq_count, max_charseq_len]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    pub batch: usize,
    pub max_len: usize,
    pub sentence_lens: Vec<i64>,
    pub word_ids: Vec<i64>,
    pub charseq_ids: Vec<i64>,
    pub charseqs: Vec<i64>,
    pub charseq_lens: Vec<i64>,
    pub max_charseq_len: usize,
    pub variants: Vec<i64>,
}

impl Batch {
    pub fn charseq_count(&self) -> usize {
        self.charseq_lens.len()
    }
}

/// The original's predefined character sequences of the forms "<pad>", "<unk>", "<root>".
fn special_charseq(form: &str) -> Option<i64> {
    match form {
        "<pad>" => Some(PAD),
        "<unk>" => Some(UNK),
        "<root>" => Some(ROOT),
        _ => None,
    }
}

/// `variant` (the model's treebank, as the server's `override_variant`) overrides
/// the sentences' own `# variant =` comments.
pub fn make_batch(sentences: &[&Sentence], vocabulary: &Vocabulary, variant: Option<&str>) -> Batch {
    let batch = sentences.len();
    let max_len = sentences.iter().map(|s| s.len()).max().unwrap_or(0);
    let width = max_len + 1;

    let mut word_ids = vec![0i64; batch * width];
    let mut charseq_ids = vec![0i64; batch * width];
    let mut charseqs: Vec<Vec<i64>> = Vec::new();
    let mut charseqs_map: HashMap<&str, i64> = HashMap::new();
    for (i, sentence) in sentences.iter().enumerate() {
        let forms = std::iter::once("<root>").chain(sentence.words.iter().map(|word| word[FORMS].as_str()));
        for (j, form) in forms.enumerate() {
            word_ids[i * width + j] = if j == 0 { ROOT } else { *vocabulary.forms_map.get(form).unwrap_or(&UNK) };
            let id = *charseqs_map.entry(form).or_insert_with(|| {
                charseqs.push(match special_charseq(form) {
                    Some(id) => vec![id],
                    None => form
                        .chars()
                        .take(MAX_FORM_LENGTH)
                        .map(|c| *vocabulary.alphabet_map.get(&c).unwrap_or(&UNK))
                        .collect(),
                });
                charseqs.len() as i64 - 1
            });
            charseq_ids[i * width + j] = id;
        }
    }

    let charseq_lens: Vec<i64> = charseqs.iter().map(|c| c.len() as i64).collect();
    let max_charseq_len = charseqs.iter().map(Vec::len).max().unwrap_or(0);
    let mut charseqs_flat = vec![0i64; charseqs.len() * max_charseq_len];
    for (i, charseq) in charseqs.iter().enumerate() {
        charseqs_flat[i * max_charseq_len..i * max_charseq_len + charseq.len()].copy_from_slice(charseq);
    }

    let variants = sentences
        .iter()
        .map(|s| *vocabulary.variant_map.get(variant.unwrap_or(&s.variant)).unwrap_or(&0))
        .collect();

    Batch {
        batch,
        max_len,
        sentence_lens: sentences.iter().map(|s| s.len() as i64).collect(),
        word_ids,
        charseq_ids,
        charseqs: charseqs_flat,
        charseq_lens,
        max_charseq_len,
        variants,
    }
}
