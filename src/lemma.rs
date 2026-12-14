// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the lemma rules of UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2> (udpipe2_dataset.py),
// Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Lemma rules: exact port of `UDPipe2Dataset._apply_lemma_rule`.

use crate::pystr;

const COPY: char = '→';
const DELETE: char = '-';
const INSERT: char = '+';
const SEPARATOR: char = '¦';

/// Apply a lemma rule to a form.
///
/// `None` means the original raised an exception that escapes
/// `_apply_lemma_rule` (malformed rule); the caller then uses the form as the
/// lemma. Errors raised inside the original's inner `try` block are handled
/// here as there: the lemma becomes the lowercased form, then casing applies.
pub fn apply_lemma_rule(form: &str, lemma_rule: &str) -> Option<String> {
    let (casing, rule) = lemma_rule.split_once(';')?;
    let rule: Vec<char> = rule.chars().collect();

    let mut lemma: Vec<char>;
    if rule.first() == Some(&'a') {
        lemma = rule[1..].to_vec();
    } else {
        let form = pystr::lower(&form.chars().collect::<Vec<_>>());
        let rules: Vec<&[char]> = pystr::slice(&rule, Some(1), None).split(|&c| c == SEPARATOR).collect();
        if rules.len() != 2 {
            return None;
        }
        let mut rule_sources = [0isize; 2];
        for (r, source) in rules.iter().zip(rule_sources.iter_mut()) {
            let mut i = 0;
            while i < r.len() {
                if r[i] == COPY || r[i] == DELETE {
                    *source += 1;
                } else {
                    if r[i] != INSERT {
                        return None;
                    }
                    i += 1;
                }
                i += 1;
            }
        }
        lemma = apply_edit_scripts(&form, &rules, &rule_sources).unwrap_or(form);
    }

    for rule in casing.split(SEPARATOR) {
        if rule == "↓0" || rule.is_empty() {
            continue;
        }
        let mut chars = rule.chars();
        let case = chars.next().unwrap();
        let offset = pystr::parse_int(chars.as_str())?;
        let head = pystr::slice(&lemma, None, Some(offset));
        let tail = pystr::slice(&lemma, Some(offset), None);
        let tail = if case == '↑' { pystr::upper(tail) } else { pystr::lower(tail) };
        lemma = [head, &tail].concat();
    }

    Some(lemma.into_iter().collect())
}

/// The original's inner `try` block; `None` stands for a caught exception.
fn apply_edit_scripts(form: &[char], rules: &[&[char]], rule_sources: &[isize; 2]) -> Option<Vec<char>> {
    let form_len = form.len() as isize;
    let mut lemma = Vec::new();
    for (i, rule) in rules.iter().enumerate() {
        let mut offset = if i == 0 { 0 } else { form_len - rule_sources[1] };
        let mut j = 0;
        while j < rule.len() {
            match rule[j] {
                COPY => {
                    lemma.push(pystr::index(form, offset)?);
                    offset += 1;
                }
                DELETE => offset += 1,
                _ => {
                    // Validated as INSERT by the caller.
                    lemma.push(*rule.get(j + 1)?);
                    j += 1;
                }
            }
            j += 1;
        }
        if i == 0 {
            lemma.extend_from_slice(pystr::slice(form, Some(rule_sources[0]), Some(form_len - rule_sources[1])));
        }
    }
    Some(lemma)
}

#[cfg(test)]
mod tests {
    use super::apply_lemma_rule;

    #[test]
    fn regular_rules() {
        // Rules and results from the original `_gen_lemma_rule` / `_apply_lemma_rule`.
        for (form, rule, lemma) in [
            ("Psy", "↓0;d¦+e→-", "pes"),
            ("Psy", "↓0;d¦--+e+s", "pes"),
            ("dělali", "↓0;d¦--+t", "dělat"),
            ("Praze", "↑0¦↓1;d¦--+h+a", "Praha"),
            ("byl", "↓0;d¦--+ý+t", "být"),
            ("NATO", "↑0;d¦", "NATO"),
            ("Iráku", "↑0¦↓1;d¦-", "Irák"),
            ("nejlepší", "↓0;adobrý", "dobrý"),
            ("ΟΔΟΣ", "↓0;d¦-+ό→", "οδός"),
            ("ΟΔΟΣ", "↓0;d¦--+ό+ς", "οδός"),
        ] {
            assert_eq!(apply_lemma_rule(form, rule), Some(lemma.into()), "{form} {rule}");
        }
    }

    #[test]
    fn python_exception_paths() {
        // No ';' or a malformed script: the exception escapes.
        assert_eq!(apply_lemma_rule("x", "abc"), None);
        assert_eq!(apply_lemma_rule("x", "↓0;d-"), None);
        assert_eq!(apply_lemma_rule("x", "↓0;dx¦"), None);
        assert_eq!(apply_lemma_rule("x", "↑;d¦"), None);
        // Index out of range inside the inner try: lemma = lowercased form.
        assert_eq!(apply_lemma_rule("AB", "↓0;d→→→¦"), Some("ab".into()));
        // Trailing '+': IndexError inside the inner try.
        assert_eq!(apply_lemma_rule("AB", "↓0;d+¦"), Some("ab".into()));
        // Negative offsets wrap around as in Python.
        assert_eq!(apply_lemma_rule("ab", "↓0;d¦→→→"), Some("abab".into()));
        // Negative casing offsets.
        assert_eq!(apply_lemma_rule("abcd", "↓0¦↑-2;d¦"), Some("abCD".into()));
    }
}
