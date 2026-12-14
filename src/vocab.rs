//! Model vocabularies, loaded from the converter's `mappings.json`.

use std::collections::HashMap;

use serde::Deserialize;

use crate::conllu::{FACTORS, FACTOR_NAMES};

#[derive(Debug, Clone, Default)]
pub struct Vocabulary {
    /// Per factor, id -> string (for LEMMAS, lemma rules).
    pub words: [Vec<String>; FACTORS],
    pub forms_map: HashMap<String, i64>,
    /// Characters of the FORMS alphabet. Entries longer than one code point
    /// ("<pad>", "<unk>", "<root>") can never match a character of a form.
    pub alphabet_map: HashMap<char, i64>,
    pub variant_map: HashMap<String, i64>,
}

#[derive(Deserialize)]
struct Factor {
    words: Vec<String>,
    #[serde(default)]
    alphabet: Vec<String>,
}

#[derive(Deserialize)]
struct Mappings {
    factors: HashMap<String, Factor>,
    variants: Vec<String>,
}

/// Python's `{key: i for i, key in enumerate(keys)}`: later duplicates win.
fn index_map<K: std::hash::Hash + Eq>(keys: impl Iterator<Item = K>) -> HashMap<K, i64> {
    let mut map = HashMap::new();
    for (i, key) in keys.enumerate() {
        map.insert(key, i as i64);
    }
    map
}

impl Vocabulary {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let mut mappings: Mappings = serde_json::from_str(json).map_err(|e| format!("invalid mappings: {e}"))?;
        let mut words: [Vec<String>; FACTORS] = Default::default();
        for (factor, name) in FACTOR_NAMES.iter().enumerate() {
            words[factor] = mappings
                .factors
                .get_mut(*name)
                .map(|factor| std::mem::take(&mut factor.words))
                .ok_or_else(|| format!("mappings lack factor {name}"))?;
        }
        let alphabet = &mappings.factors["FORMS"].alphabet;
        let mut alphabet_map = HashMap::new();
        for (i, entry) in alphabet.iter().enumerate() {
            let mut chars = entry.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                alphabet_map.insert(c, i as i64);
            }
        }
        Ok(Vocabulary {
            forms_map: index_map(words[0].iter().cloned()),
            words,
            alphabet_map,
            variant_map: index_map(mappings.variants.into_iter()),
        })
    }
}
