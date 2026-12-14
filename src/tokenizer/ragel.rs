// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the Ragel URL/e-mail tokenizer of MorphoDiTa, as included in UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2015 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! URL and e-mail recognition of UDPipe 1 (MorphoDiTa `ragel_tokenizer::ragel_url_email`):
//! a port of the Ragel-generated table-driven state machine.

use super::ragel_tables::*;
use super::segmenter::{CharInfo, TokenRange};

/// `ragel_tokenizer::ragel_char`: ASCII as is, four special characters, else 128 + a
/// hash of the category bit.
fn ragel_char(chr: &CharInfo) -> i16 {
    let mapped = match chr.chr {
        c if c < 128 => return c as i16,
        0x2026 => 160,
        0x2019 => 161,
        0x2018 => 162,
        0x2010 => 163,
        _ => 128,
    };
    if mapped != 128 {
        return mapped;
    }
    (128 + (chr.cat.wrapping_mul(0x077CB531) >> 27)) as i16
}

/// Try to recognize a URL or an e-mail starting at `current`; on success, push it
/// to `tokens`, move `current` after it and return true.
pub fn url_email(version: u32, chars: &[CharInfo], current: &mut usize, tokens: &mut Vec<TokenRange>) -> bool {
    let pe = chars.len() - 1;
    let start = *current;
    let mut end = *current;
    let mut parens: usize = 0;
    let mut cs = START as usize;

    if *current != pe {
        loop {
            let c = ragel_char(&chars[*current]);
            let mut widec = c;

            // Conditions
            let cond_offset = COND_OFFSETS[cs] as usize;
            let klen = COND_LENGTHS[cs] as isize;
            if klen > 0 {
                let keys = &COND_KEYS[cond_offset * 2..];
                let (mut lower, mut upper) = (0isize, (klen << 1) - 2);
                while upper >= lower {
                    let mid = lower + (((upper - lower) >> 1) & !1);
                    if widec < keys[mid as usize] {
                        upper = mid - 2;
                    } else if widec > keys[mid as usize + 1] {
                        lower = mid + 2;
                    } else {
                        match COND_SPACES[cond_offset + (mid as usize >> 1)] {
                            0 => {
                                widec = 256 + c;
                                if version >= 2 {
                                    widec += 256;
                                }
                            }
                            1 => {
                                widec = 768 + c;
                                if parens != 0 {
                                    widec += 256;
                                }
                            }
                            _ => {}
                        }
                        break;
                    }
                }
            }

            // Transitions
            let mut keys = KEY_OFFSETS[cs] as usize;
            let mut trans = INDEX_OFFSETS[cs] as usize;
            let mut found = false;
            let klen = SINGLE_LENGTHS[cs] as isize;
            if klen > 0 {
                let (mut lower, mut upper) = (keys as isize, keys as isize + klen - 1);
                while upper >= lower {
                    let mid = lower + ((upper - lower) >> 1);
                    let key = TRANS_KEYS[mid as usize];
                    if widec < key {
                        upper = mid - 1;
                    } else if widec > key {
                        lower = mid + 1;
                    } else {
                        trans += mid as usize - keys;
                        found = true;
                        break;
                    }
                }
                if !found {
                    keys += klen as usize;
                    trans += klen as usize;
                }
            }
            if !found {
                let klen = RANGE_LENGTHS[cs] as isize;
                if klen > 0 {
                    let (mut lower, mut upper) = (keys as isize, keys as isize + (klen << 1) - 2);
                    while upper >= lower {
                        let mid = lower + (((upper - lower) >> 1) & !1);
                        if widec < TRANS_KEYS[mid as usize] {
                            upper = mid - 2;
                        } else if widec > TRANS_KEYS[mid as usize + 1] {
                            lower = mid + 2;
                        } else {
                            trans += (mid as usize - keys) >> 1;
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        trans += klen as usize;
                    }
                }
            }

            let trans = INDICIES[trans] as usize;
            cs = TRANS_TARGS[trans] as usize;
            match TRANS_ACTIONS[trans] {
                1 => end = *current + 1,
                2 => {
                    parens += 1;
                    end = *current + 1;
                }
                3 => parens = parens.saturating_sub(1),
                4 => {
                    parens = parens.saturating_sub(1);
                    end = *current + 1;
                }
                _ => {}
            }

            if cs == 0 {
                break;
            }
            *current += 1;
            if *current == pe {
                break;
            }
        }
    }

    if end > start {
        tokens.push(TokenRange { start, length: end - start });
        *current = end;
        true
    } else {
        *current = start;
        false
    }
}
