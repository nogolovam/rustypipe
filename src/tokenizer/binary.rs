// This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
//
// Copyright 2026 Michaela Nogolová and Lennert De Smet.
// Based on the binary model decoding of UDPipe 1 <https://github.com/ufal/udpipe>,
// Copyright 2015 Institute of Formal and Applied Linguistics, Faculty of
// Mathematics and Physics, Charles University in Prague, Czech Republic.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! UDPipe 1 binary model data: `binary_decoder` and `compressor::load` (raw LZMA).

use std::io::Read;

pub type Error = String;

pub struct Decoder {
    data: Vec<u8>,
    position: usize,
}

impl Decoder {
    fn take(&mut self, length: usize) -> Result<&[u8], Error> {
        let end = self.position.checked_add(length).filter(|&end| end <= self.data.len());
        let end = end.ok_or_else(|| "No more data in binary_decoder".to_string())?;
        let slice = &self.data[self.position..end];
        self.position = end;
        Ok(slice)
    }

    pub fn next_1b(&mut self) -> Result<u32, Error> {
        Ok(self.take(1)?[0] as u32)
    }

    pub fn next_2b(&mut self) -> Result<u32, Error> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u32)
    }

    pub fn next_4b(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    /// A string with a 1-byte length (255 = a 4-byte length follows), as raw bytes.
    pub fn next_bytes(&mut self) -> Result<Vec<u8>, Error> {
        let mut length = self.next_1b()?;
        if length == 255 {
            length = self.next_4b()?;
        }
        Ok(self.take(length as usize)?.to_vec())
    }

    pub fn next_f32s(&mut self, count: usize) -> Result<Vec<f32>, Error> {
        let bytes = self.take(count.checked_mul(4).ok_or("overflow")?)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
    }

    pub fn is_end(&self) -> bool {
        self.position >= self.data.len()
    }
}

/// A byte stream over a model file, as the C++ `istream`.
pub struct Stream<'a> {
    pub data: &'a [u8],
    pub position: usize,
}

impl<'a> Stream<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Stream { data, position: 0 }
    }

    pub fn get(&mut self) -> Result<u8, Error> {
        let byte = *self.data.get(self.position).ok_or("Unexpected end of model file")?;
        self.position += 1;
        Ok(byte)
    }

    pub fn read(&mut self, length: usize) -> Result<&'a [u8], Error> {
        let end = self.position.checked_add(length).filter(|&end| end <= self.data.len());
        let end = end.ok_or("Unexpected end of model file")?;
        let slice = &self.data[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.read(4)?.try_into().unwrap()))
    }

    /// `compressor::load`: lengths, a checksum, LZMA properties and the compressed data.
    pub fn decompress(&mut self) -> Result<Decoder, Error> {
        let uncompressed_len = self.read_u32()?;
        let compressed_len = self.read_u32()?;
        let poor_crc = self.read_u32()?;
        let expected = uncompressed_len
            .wrapping_mul(19991)
            .wrapping_add(compressed_len.wrapping_mul(199999991))
            .wrapping_add(1234567890);
        if poor_crc != expected {
            return Err("Bad checksum of compressed model data".into());
        }
        let props = self.read(5)?;
        let compressed = self.read(compressed_len as usize)?;

        let mut input = props.to_vec();
        input.extend_from_slice(compressed);
        let mut reader = std::io::BufReader::new(&input[..]);
        let mut output = Vec::with_capacity(uncompressed_len as usize);
        let options = lzma_rs::decompress::Options {
            unpacked_size: lzma_rs::decompress::UnpackedSize::UseProvided(Some(uncompressed_len as u64)),
            ..Default::default()
        };
        lzma_rs::lzma_decompress_with_options(&mut reader, &mut output, &options)
            .map_err(|e| format!("Cannot decompress model data: {e}"))?;
        if output.len() != uncompressed_len as usize {
            return Err("Decompressed model data have unexpected length".into());
        }
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).map_err(|e| e.to_string())?;
        if !rest.is_empty() {
            return Err("Compressed model data have unexpected length".into());
        }
        Ok(Decoder { data: output, position: 0 })
    }
}
