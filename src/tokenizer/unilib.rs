// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on UniLib, as included in UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2014 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Unicode data of UniLib 3.3.1 (Unicode 15.0.0), as used by UDPipe 1.
//!
//! The tables are generated from UniLib itself (scripts/unilib/), so categories,
//! case mappings and NFKD decompositions match UDPipe 1 exactly, independently of
//! the Unicode version of Rust's standard library.

use super::unilib_tables::{CATEGORY_BLOCKS, CATEGORY_INDEX, LOWERCASE, NFKD_FIRST, UPPERCASE};

pub type Category = u32;

pub const LU: Category = 1 << 1;
pub const LL: Category = 1 << 2;
pub const LT: Category = 1 << 3;
pub const LM: Category = 1 << 4;
pub const LO: Category = 1 << 5;
pub const LUT: Category = LU | LT;
pub const L: Category = LU | LL | LT | LM | LO;
pub const PC: Category = 1 << 12;
pub const PD: Category = 1 << 13;
pub const PS: Category = 1 << 14;
pub const PE: Category = 1 << 15;
pub const PI: Category = 1 << 16;
pub const PF: Category = 1 << 17;
pub const PO: Category = 1 << 18;
pub const P: Category = PC | PD | PS | PE | PI | PF | PO;
pub const ZS: Category = 1 << 23;
pub const CN: Category = 1 << 30;

const CHARS: u32 = 0x110000;

pub fn category(chr: u32) -> Category {
    if chr < CHARS {
        1 << CATEGORY_BLOCKS[CATEGORY_INDEX[(chr >> 8) as usize] as usize][(chr & 0xFF) as usize]
    } else {
        CN
    }
}

fn lookup(table: &[(u32, u32)], chr: u32) -> u32 {
    match table.binary_search_by_key(&chr, |&(from, _)| from) {
        Ok(index) => table[index].1,
        Err(_) => chr,
    }
}

pub fn lowercase(chr: u32) -> u32 {
    lookup(&LOWERCASE, chr)
}

pub fn uppercase(chr: u32) -> u32 {
    lookup(&UPPERCASE, chr)
}

/// The first code point of the NFKD decomposition of `chr`.
pub fn nfkd_first(chr: u32) -> u32 {
    lookup(&NFKD_FIRST, chr)
}

/// UTF-8 encoding of a code point; UniLib's tables only map to valid scalar values,
/// anything else (never produced) becomes U+FFFD as in UniLib's encoder.
pub fn push_char(output: &mut String, chr: u32) {
    output.push(char::from_u32(chr).unwrap_or('\u{FFFD}'));
}

/// `utf8::map(f, str)`: apply a code point mapping to every character.
pub fn map_str(text: &str, f: fn(u32) -> u32) -> String {
    let mut output = String::with_capacity(text.len());
    for c in text.chars() {
        push_char(&mut output, f(c as u32));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_properties() {
        assert_eq!(category('A' as u32), LU);
        assert_eq!(category('ž' as u32), LL);
        assert_eq!(category(' ' as u32), ZS);
        assert_eq!(category('.' as u32), PO);
        assert_eq!(category(0x10FFFF), CN);
        assert_eq!(lowercase('Ž' as u32), 'ž' as u32);
        assert_eq!(uppercase('ß' as u32), 'ß' as u32); // single code point mapping only
        assert_eq!(nfkd_first('é' as u32), 'e' as u32);
        assert_eq!(nfkd_first('ﬁ' as u32), 'f' as u32);
    }
}
