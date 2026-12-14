//! The tokenizer (GRU tokenizer with multiword token splitting) and the CoNLL-U reading and
//! writing that the UDPipe 2 server applies to its input and output. Based on UDPipe 1
//! <https://github.com/ufal/udpipe>; each file's header names the part it is based on.

mod binary;
pub mod conllu;
mod gru;
pub mod model;
mod ragel;
#[rustfmt::skip]
mod ragel_tables;
pub mod sentence;
mod splitter;
pub mod segmenter;
pub mod unilib;
#[rustfmt::skip]
mod unilib_tables;

pub use model::{TokenizerModel, TokenizerOptions, tokenize};
pub use sentence::Sentence;

/// Read all sentences of CoNLL-U text with UDPipe 1's reader.
pub fn read_conllu(text: &str) -> Result<Vec<Sentence>, String> {
    let mut reader = conllu::ConlluReader::new(text);
    let mut sentences = Vec::new();
    while let Some(sentence) = reader.next_sentence()? {
        sentences.push(sentence);
    }
    Ok(sentences)
}

/// Write sentences with UDPipe 1's CoNLL-U writer.
pub fn write_conllu(sentences: &[Sentence]) -> String {
    let mut output = String::new();
    for sentence in sentences {
        conllu::write_sentence(sentence, &mut output);
    }
    output
}
