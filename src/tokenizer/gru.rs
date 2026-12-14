// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the GRU tokenizer network of MorphoDiTa, as included in UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2016 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The GRU tokenizer network of UDPipe 1 (MorphoDiTa `gru_tokenizer_network`).
//!
//! Results are bit-identical to the C++ implementation: every sum is accumulated in
//! the same order with separately rounded multiplications and additions (Rust never
//! fuses them into FMA), and `exp`/`tanh` are the platform's single-precision libm
//! functions, as the C++ `std::exp(float)`/`std::tanh(float)`. The speed-up comes
//! from storing the recurrent matrices transposed, so that the loops run across
//! output units, which the compiler vectorizes without changing any sum's order.

use std::collections::HashMap;

use super::binary::{Decoder, Error};
use super::unilib::{Category, ZS};

pub const NO_SPLIT: u8 = 0;
pub const END_OF_TOKEN: u8 = 1;
pub const END_OF_SENTENCE: u8 = 2;

#[derive(Clone, Copy, Default)]
pub struct Outcome {
    pub outcome: u8,
    pub w: [f32; 3],
    /// Index into the embedding caches.
    embedding: usize,
}

/// A row-major matrix with a bias, as the C++ `matrix<R, C>`.
struct Matrix {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Matrix {
    fn load(data: &mut Decoder, rows: usize, cols: usize) -> Result<Self, Error> {
        let mut w = Vec::with_capacity(rows * cols);
        for _ in 0..rows {
            w.extend(data.next_f32s(cols)?);
        }
        Ok(Matrix { w, b: data.next_f32s(rows)? })
    }

    fn transposed(&self, d: usize) -> Vec<f32> {
        let mut t = vec![0.0; d * d];
        for j in 0..d {
            for k in 0..d {
                t[k * d + j] = self.w[j * d + k];
            }
        }
        t
    }
}

struct Gru {
    x: Matrix,
    x_r: Matrix,
    x_z: Matrix,
    /// Transposed H, H_r, H_z: `t[k * D + j] = w[j][k]`.
    h_t: Vec<f32>,
    h_r_t: Vec<f32>,
    h_z_t: Vec<f32>,
}

impl Gru {
    fn load(data: &mut Decoder, d: usize) -> Result<Self, Error> {
        let x = Matrix::load(data, d, d)?;
        let x_r = Matrix::load(data, d, d)?;
        let x_z = Matrix::load(data, d, d)?;
        let h = Matrix::load(data, d, d)?;
        let h_r = Matrix::load(data, d, d)?;
        let h_z = Matrix::load(data, d, d)?;
        Ok(Gru { h_t: h.transposed(d), h_r_t: h_r.transposed(d), h_z_t: h_z.transposed(d), x, x_r, x_z })
    }
}

pub struct Network {
    d: usize,
    /// Character -> index of its embedding cache.
    embeddings: HashMap<u32, usize>,
    /// Per embedding (the last one is the empty embedding), 6 rows of D:
    /// X, X_r, X_z products of the forward and then of the backward GRU.
    caches: Vec<f32>,
    empty_embedding: usize,
    gru_fwd: Gru,
    gru_bwd: Gru,
    projection_fwd: Matrix,
    projection_bwd: Matrix,
    unknown_chars: HashMap<Category, u32>,
}

impl Network {
    pub fn load(data: &mut Decoder) -> Result<Self, Error> {
        if data.next_1b()? != 1 {
            return Err("Unsupported GRU tokenizer network version".into());
        }
        let d = data.next_1b()? as usize;
        if ![16, 24, 64].contains(&d) {
            return Err(format!("Unsupported GRU tokenizer dimension {d}"));
        }

        let mut embedding_chars = Vec::new();
        let mut embedding_values = Vec::new();
        let mut embeddings = HashMap::new();
        for _ in 0..data.next_4b()? {
            let chr = data.next_4b()?;
            let values = data.next_f32s(d)?;
            // As `network->embeddings[chr]` + memcpy: a repeated character overwrites.
            match embeddings.get(&chr) {
                Some(&index) => embedding_values[index] = values,
                None => {
                    embeddings.insert(chr, embedding_chars.len());
                    embedding_chars.push(chr);
                    embedding_values.push(values);
                }
            }
        }

        let gru_fwd = Gru::load(data, d)?;
        let gru_bwd = Gru::load(data, d)?;
        let projection_fwd = Matrix::load(data, 3, d)?;
        let projection_bwd = Matrix::load(data, 3, d)?;

        let mut unknown_chars = HashMap::new();
        for _ in 0..data.next_1b()? {
            let category = data.next_4b()?;
            unknown_chars.insert(category, data.next_4b()?);
        }

        // cache_embeddings(): cache[i] = sum_j e[j] * X[i][j], accumulated from 0 in order of j.
        let mut caches = Vec::with_capacity((embedding_values.len() + 1) * 6 * d);
        for e in &embedding_values {
            for matrix in [&gru_fwd.x, &gru_fwd.x_r, &gru_fwd.x_z, &gru_bwd.x, &gru_bwd.x_r, &gru_bwd.x_z] {
                for i in 0..d {
                    let mut sum = 0.0f32;
                    for j in 0..d {
                        sum += e[j] * matrix.w[i * d + j];
                    }
                    caches.push(sum);
                }
            }
        }
        let empty_embedding = embedding_values.len();
        caches.extend(std::iter::repeat_n(0.0, 6 * d));

        Ok(Network {
            d,
            embeddings,
            caches,
            empty_embedding,
            gru_fwd,
            gru_bwd,
            projection_fwd,
            projection_bwd,
            unknown_chars,
        })
    }

    fn embedding(&self, chr: u32, category: Category) -> usize {
        if let Some(&index) = self.embeddings.get(&chr) {
            return index;
        }
        // Try a substitute character: the first character of the NFKD decomposition,
        // with IDEOGRAPHIC COMMA/FULL STOP replaced by ',' and '.'.
        let mut substitute = super::unilib::nfkd_first(chr);
        if substitute == 0x3001 {
            substitute = ',' as u32;
        }
        if substitute == 0x3002 {
            substitute = '.' as u32;
        }
        if substitute != chr
            && let Some(&index) = self.embeddings.get(&substitute)
        {
            return index;
        }
        self.unknown_chars
            .get(&category)
            .and_then(|unknown| self.embeddings.get(unknown))
            .copied()
            .unwrap_or(self.empty_embedding)
    }

    /// Classify every character (`(chr, category)`) of a segment.
    pub fn classify(&self, chars: &[(u32, Category)], outcomes: &mut [Outcome]) {
        match self.d {
            16 => self.classify_d::<16>(chars, outcomes),
            24 => self.classify_d::<24>(chars, outcomes),
            64 => self.classify_d::<64>(chars, outcomes),
            _ => unreachable!(),
        }
    }

    fn classify_d<const D: usize>(&self, chars: &[(u32, Category)], outcomes: &mut [Outcome]) {
        if chars.is_empty() {
            return;
        }
        for (outcome, &(chr, category)) in outcomes.iter_mut().zip(chars) {
            outcome.embedding = self.embedding(chr, category);
            outcome.w = [self.projection_fwd.b[0], self.projection_fwd.b[1], self.projection_fwd.b[2]];
        }

        let n = outcomes.len();
        for direction in 0..2 {
            let (gru, projection) =
                if direction == 0 { (&self.gru_fwd, &self.projection_fwd) } else { (&self.gru_bwd, &self.projection_bwd) };
            let (h_t, h_r_t, h_z_t) = (&gru.h_t[..D * D], &gru.h_r_t[..D * D], &gru.h_z_t[..D * D]);
            let (b, b_r, b_z) = (&gru.x.b[..D], &gru.x_r.b[..D], &gru.x_z.b[..D]);

            let mut state = [0.0f32; D];
            let mut update = [0.0f32; D];
            let mut reset = [0.0f32; D];
            let mut candidate = [0.0f32; D];
            for i in 0..n {
                let outcome = &mut outcomes[if direction == 0 { i } else { n - 1 - i }];
                let cache_start = (outcome.embedding * 6 + direction * 3) * D;
                let cache = &self.caches[cache_start..cache_start + 3 * D];

                for j in 0..D {
                    update[j] = b_z[j] + cache[2 * D + j];
                    reset[j] = b_r[j] + cache[D + j];
                }
                for k in 0..D {
                    let s = state[k];
                    let (row_z, row_r) = (&h_z_t[k * D..(k + 1) * D], &h_r_t[k * D..(k + 1) * D]);
                    for j in 0..D {
                        update[j] += s * row_z[j];
                        reset[j] += s * row_r[j];
                    }
                }
                for j in 0..D {
                    update[j] = 1.0 / (1.0 + (-update[j]).exp());
                    reset[j] = 1.0 / (1.0 + (-reset[j]).exp());
                    reset[j] *= state[j];
                }

                for j in 0..D {
                    candidate[j] = b[j] + cache[j];
                }
                for k in 0..D {
                    let r = reset[k];
                    let row = &h_t[k * D..(k + 1) * D];
                    for j in 0..D {
                        candidate[j] += r * row[j];
                    }
                }
                for j in 0..D {
                    candidate[j] = candidate[j].tanh();
                    state[j] = update[j] * state[j] + (1.0 - update[j]) * candidate[j];
                }

                for (j, w) in outcome.w.iter_mut().enumerate() {
                    for k in 0..D {
                        *w += projection.w[j * D + k] * state[k];
                    }
                }
            }
        }

        for outcome in outcomes.iter_mut() {
            outcome.outcome = (outcome.w[1] > outcome.w[0]) as u8;
            if outcome.w[2] > outcome.w[outcome.outcome as usize] {
                outcome.outcome = 2;
            }
        }
    }
}

/// The category UniLib gives to the space the tokenizer inserts.
pub const SPACE: (u32, Category) = (' ' as u32, ZS);
