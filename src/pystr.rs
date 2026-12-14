//! Python string semantics needed for exact replication of UDPipe 2.
//!
//! Strings are handled as sequences of code points (`Vec<char>`), as Python
//! indexes `str`. Case mapping uses Rust's full Unicode mapping, which like
//! Python's `str.lower()`/`str.upper()` applies SpecialCasing (e.g. "ß" -> "SS")
//! and the Final_Sigma rule. The Unicode versions of Rust and of the reference
//! Python may differ; this only matters for characters assigned recently.

/// Python `seq[i]`: negative indices count from the end; `None` = IndexError.
pub fn index<T: Copy>(seq: &[T], i: isize) -> Option<T> {
    let len = seq.len() as isize;
    let i = if i < 0 { i + len } else { i };
    if (0..len).contains(&i) { Some(seq[i as usize]) } else { None }
}

/// Python `seq[start:stop]` (step 1), with Python's clamping of out-of-range bounds.
pub fn slice<T>(seq: &[T], start: Option<isize>, stop: Option<isize>) -> &[T] {
    let len = seq.len() as isize;
    let clamp = |i: isize| -> usize {
        let i = if i < 0 { i + len } else { i };
        i.clamp(0, len) as usize
    };
    let start = start.map_or(0, clamp);
    let stop = stop.map_or(len as usize, clamp);
    if start < stop { &seq[start..stop] } else { &seq[0..0] }
}

pub fn lower(chars: &[char]) -> Vec<char> {
    chars.iter().collect::<String>().to_lowercase().chars().collect()
}

pub fn upper(chars: &[char]) -> Vec<char> {
    chars.iter().collect::<String>().to_uppercase().chars().collect()
}

/// Python's `str.isspace()` / regex `\s`: Unicode White_Space plus U+001C..U+001F
/// (Python also counts characters with bidirectional class B or S).
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1C}'..='\u{1F}').contains(&c)
}

/// Python `int(s)` for base 10, restricted to ASCII digits: surrounding
/// whitespace, an optional sign and single underscores between digits.
/// (Python also accepts non-ASCII decimal digits; lemma rules never contain them.)
pub fn parse_int(s: &str) -> Option<isize> {
    let s = s.trim_matches(is_space);
    let (negative, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if digits.is_empty() || digits.starts_with('_') || digits.ends_with('_') || digits.contains("__") {
        return None;
    }
    let mut value: isize = 0;
    for c in digits.chars() {
        if c == '_' {
            continue;
        }
        let digit = c.to_digit(10)? as isize;
        value = value.checked_mul(10)?.checked_add(digit)?;
    }
    Some(if negative { -value } else { value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_indexing() {
        let s: Vec<char> = "abc".chars().collect();
        assert_eq!(index(&s, 0), Some('a'));
        assert_eq!(index(&s, -1), Some('c'));
        assert_eq!(index(&s, -3), Some('a'));
        assert_eq!(index(&s, -4), None);
        assert_eq!(index(&s, 3), None);
        assert_eq!(slice(&s, Some(1), None), &['b', 'c']);
        assert_eq!(slice(&s, None, Some(-1)), &['a', 'b']);
        assert_eq!(slice(&s, Some(-10), Some(10)), &['a', 'b', 'c']);
        assert_eq!(slice(&s, Some(2), Some(1)), &[] as &[char]);
        assert_eq!(slice(&s, Some(5), None), &[] as &[char]);
    }

    #[test]
    fn python_case_mapping() {
        let chars = |s: &str| s.chars().collect::<Vec<_>>();
        assert_eq!(upper(&chars("ß")), chars("SS"));
        assert_eq!(lower(&chars("İ")), chars("i\u{307}"));
        assert_eq!(lower(&chars("ΟΔΟΣ")), chars("οδος"));
        assert_eq!(lower(&chars("Σ")), chars("σ"));
    }

    #[test]
    fn python_int() {
        assert_eq!(parse_int("12"), Some(12));
        assert_eq!(parse_int("-3"), Some(-3));
        assert_eq!(parse_int(" +1_0 "), Some(10));
        assert_eq!(parse_int(""), None);
        assert_eq!(parse_int("-"), None);
        assert_eq!(parse_int("1__0"), None);
        assert_eq!(parse_int("x"), None);
    }
}
