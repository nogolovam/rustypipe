//! rustypipe core: the CPU-side work of UDPipe 2 inference.

pub mod batch;
pub mod cle;
pub mod conllu;
pub mod grs;
pub mod lemma;
pub mod pystr;
pub mod tokenizer;
pub mod vocab;

#[cfg(feature = "python")]
mod python;
