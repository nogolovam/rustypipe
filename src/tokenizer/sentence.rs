// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the sentence representation of UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2015 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! UDPipe 1 sentence representation (`sentence`, `word`, `multiword_token`,
//! `empty_node`, `token`) with the same MISC and comment manipulation.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Word {
    pub id: i32,
    pub form: String,
    pub lemma: String,
    pub upostag: String,
    pub xpostag: String,
    pub feats: String,
    pub head: i32,
    pub deprel: String,
    pub deps: String,
    pub misc: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MultiwordToken {
    pub id_first: i32,
    pub id_last: i32,
    pub form: String,
    pub misc: String,
    pub feats: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EmptyNode {
    pub id: i32,
    pub index: i32,
    pub form: String,
    pub lemma: String,
    pub upostag: String,
    pub xpostag: String,
    pub feats: String,
    pub deps: String,
    pub misc: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sentence {
    /// `words[0]` is the technical root.
    pub words: Vec<Word>,
    pub multiword_tokens: Vec<MultiwordToken>,
    pub empty_nodes: Vec<EmptyNode>,
    pub comments: Vec<String>,
}

pub const ROOT_FORM: &str = "<root>";

impl Default for Sentence {
    fn default() -> Self {
        let mut sentence =
            Sentence { words: Vec::new(), multiword_tokens: Vec::new(), empty_nodes: Vec::new(), comments: Vec::new() };
        sentence.clear();
        sentence
    }
}

impl Sentence {
    pub fn clear(&mut self) {
        self.words.clear();
        self.multiword_tokens.clear();
        self.empty_nodes.clear();
        self.comments.clear();
        let root = self.add_word(ROOT_FORM);
        root.lemma = ROOT_FORM.into();
        root.upostag = ROOT_FORM.into();
        root.xpostag = ROOT_FORM.into();
        root.feats = ROOT_FORM.into();
    }

    pub fn is_empty(&self) -> bool {
        self.words.len() == 1
    }

    pub fn add_word(&mut self, form: &str) -> &mut Word {
        let id = self.words.len() as i32;
        self.words.push(Word { id, form: form.into(), head: -1, ..Default::default() });
        self.words.last_mut().unwrap()
    }

    pub fn set_new_doc(&mut self, new_doc: bool, id: &str) {
        self.remove_comment("newdoc");
        self.remove_comment("newdoc id");
        if new_doc && !id.is_empty() {
            self.set_comment("newdoc id", id);
        } else if new_doc {
            self.set_comment("newdoc", "");
        }
    }

    pub fn get_new_par(&self) -> bool {
        self.has_comment("newpar id") || self.has_comment("newpar")
    }

    pub fn set_new_par(&mut self, new_par: bool) {
        self.remove_comment("newpar");
        self.remove_comment("newpar id");
        if new_par {
            self.set_comment("newpar", "");
        }
    }

    pub fn set_sent_id(&mut self, id: &str) {
        self.remove_comment("sent_id");
        if !id.is_empty() {
            self.set_comment("sent_id", id);
        }
    }

    /// Position after "#" and spaces/tabs, if `comment` starts with `name` there.
    fn comment_name_end(comment: &str, name: &str) -> Option<usize> {
        let bytes = comment.as_bytes();
        if bytes.first() != Some(&b'#') {
            return None;
        }
        let mut j = 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        bytes[j..].starts_with(name.as_bytes()).then_some(j + name.len())
    }

    fn has_comment(&self, name: &str) -> bool {
        self.comments.iter().any(|comment| Self::comment_name_end(comment, name).is_some())
    }

    pub fn remove_comment(&mut self, name: &str) {
        self.comments.retain(|comment| Self::comment_name_end(comment, name).is_none());
    }

    pub fn set_comment(&mut self, name: &str, value: &str) {
        self.remove_comment(name);
        let mut comment = format!("# {name}");
        if !value.is_empty() {
            comment.push_str(" = ");
            comment.extend(value.chars().map(|c| if c == '\r' || c == '\n' { ' ' } else { c }));
        }
        self.comments.push(comment);
    }
}

/// MISC field helpers of `token`, operating on a MISC string.
pub mod misc {
    fn field_at(misc: &str, index: usize, name: &str) -> bool {
        misc.as_bytes()[index..].starts_with(name.as_bytes()) && misc.as_bytes().get(index + name.len()) == Some(&b'=')
    }

    fn next_field(misc: &str, index: usize) -> usize {
        match misc[index..].find('|') {
            Some(position) => index + position + 1,
            None => misc.len(),
        }
    }

    pub fn get<'a>(misc: &'a str, name: &str) -> Option<&'a str> {
        let mut index = 0;
        while index < misc.len() {
            if field_at(misc, index, name) {
                let start = index + name.len() + 1;
                let end = misc[start..].find('|').map_or(misc.len(), |position| start + position);
                return Some(&misc[start..end]);
            }
            index = next_field(misc, index);
        }
        None
    }

    pub fn remove(misc: &mut String, name: &str) {
        let mut index = 0;
        while index < misc.len() {
            if field_at(misc, index, name) {
                let end = misc[index + name.len() + 1..].find('|').map_or(misc.len(), |p| index + name.len() + 1 + p);
                // Be careful to delete at most one neighboring '|'
                if index > 0 {
                    // The following field now starts at `index`.
                    misc.replace_range(index - 1..end, "");
                } else {
                    let end = if end < misc.len() { end + 1 } else { end };
                    misc.replace_range(index..end, "");
                }
            } else {
                index = next_field(misc, index);
            }
        }
    }

    /// Remove the field and start it anew at the end; the value is appended by the caller.
    pub fn start(misc: &mut String, name: &str) {
        remove(misc, name);
        if !misc.is_empty() {
            misc.push('|');
        }
        misc.push_str(name);
        misc.push('=');
    }

    pub fn get_space_after(misc: &str) -> bool {
        get(misc, "SpaceAfter") != Some("No")
    }

    pub fn set_space_after(misc: &mut String, space_after: bool) {
        if space_after {
            remove(misc, "SpaceAfter");
        } else {
            start(misc, "SpaceAfter");
            misc.push_str("No");
        }
    }

    fn append_escaped_spaces(spaces: &str, output: &mut String) {
        for c in spaces.chars() {
            match c {
                ' ' => output.push_str("\\s"),
                '|' => output.push_str("\\p"),
                '\t' => output.push_str("\\t"),
                '\r' => output.push_str("\\r"),
                '\n' => output.push_str("\\n"),
                '\\' => output.push_str("\\\\"),
                c => output.push(c),
            }
        }
    }

    fn set_escaped(misc: &mut String, name: &str, value: &str) {
        if value.is_empty() {
            remove(misc, name);
        } else {
            start(misc, name);
            append_escaped_spaces(value, misc);
        }
    }

    pub fn set_spaces_before(misc: &mut String, spaces: &str) {
        set_escaped(misc, "SpacesBefore", spaces);
    }

    pub fn set_spaces_in_token(misc: &mut String, spaces: &str) {
        set_escaped(misc, "SpacesInToken", spaces);
    }

    pub fn set_spaces_after(misc: &mut String, spaces: &str) {
        if spaces.is_empty() {
            set_space_after(misc, false);
            remove(misc, "SpacesAfter");
        } else if spaces == " " {
            set_space_after(misc, true);
            remove(misc, "SpacesAfter");
        } else {
            set_space_after(misc, true);
            start(misc, "SpacesAfter");
            append_escaped_spaces(spaces, misc);
        }
    }

    pub fn set_token_range(misc: &mut String, start_offset: usize, end_offset: usize) {
        start(misc, "TokenRange");
        misc.push_str(&format!("{start_offset}:{end_offset}"));
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fields() {
            let mut misc = String::from("A=1|SpaceAfter=No|B=2");
            assert!(!get_space_after(&misc));
            set_space_after(&mut misc, true);
            assert_eq!(misc, "A=1|B=2");
            set_spaces_after(&mut misc, "\n ");
            assert_eq!(misc, "A=1|B=2|SpacesAfter=\\n\\s");
            remove(&mut misc, "A");
            assert_eq!(misc, "B=2|SpacesAfter=\\n\\s");
            set_spaces_after(&mut misc, "");
            assert_eq!(misc, "B=2|SpaceAfter=No");
        }
    }
}
