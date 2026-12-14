//! Python bindings (module `rustypipe._core`).
//!
//! Arrays cross the boundary without numpy: results are returned as
//! `(bytearray, shape)` pairs of native-endian int64 (wrapped on the Python
//! side with `torch.frombuffer`), and inputs are read from typed memoryviews.

use std::collections::HashMap;
use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};

use crate::conllu::{self, FACTOR_NAMES, FACTORS, Sentence};
use crate::{batch, cle, grs, lemma, tokenizer, vocab};

fn i64_bytes(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn array<'py>(py: Python<'py>, values: &[i64], shape: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
    debug_assert_eq!(values.len(), shape.iter().product::<usize>());
    (PyByteArray::new(py, &i64_bytes(values)), shape).into_pyobject(py).map(Bound::into_any)
}

/// A C-contiguous buffer copied out together with its shape.
fn read_buffer<T: pyo3::buffer::Element + Copy>(py: Python<'_>, buffer: &PyBuffer<T>) -> PyResult<(Vec<T>, Vec<usize>)> {
    if !buffer.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer must be C-contiguous"));
    }
    Ok((buffer.to_vec(py)?, buffer.shape().to_vec()))
}

#[pyclass(module = "rustypipe._core", frozen)]
struct Vocabulary(vocab::Vocabulary);

#[pymethods]
impl Vocabulary {
    /// Load the vocabularies from a converted model's mappings.json.
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let json = std::fs::read_to_string(&path).map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?;
        py.detach(|| vocab::Vocabulary::from_json(&json)).map(Self).map_err(PyValueError::new_err)
    }

    /// The vocabulary of a factor ("FORMS", "LEMMAS", ...).
    fn words(&self, factor: &str) -> PyResult<Vec<String>> {
        let index = factor_index(factor)?;
        Ok(self.0.words[index].clone())
    }
}

fn factor_index(name: &str) -> PyResult<usize> {
    FACTOR_NAMES
        .iter()
        .position(|&n| n == name)
        .ok_or_else(|| PyKeyError::new_err(format!("unknown factor {name}")))
}

/// Sentences read from CoNLL-U, with everything needed to write them back.
#[pyclass(module = "rustypipe._core", frozen)]
struct Document {
    sentences: Vec<Sentence>,
}

impl Document {
    fn range(&self, start: usize, end: usize) -> PyResult<&[Sentence]> {
        if start > end || end > self.sentences.len() {
            return Err(PyIndexError::new_err(format!("bad sentence range {start}..{end}")));
        }
        Ok(&self.sentences[start..end])
    }
}

#[pymethods]
impl Document {
    #[staticmethod]
    fn from_conllu(py: Python<'_>, text: &str) -> PyResult<Self> {
        let sentences = py.detach(|| conllu::read_conllu(text)).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { sentences })
    }

    fn __len__(&self) -> usize {
        self.sentences.len()
    }

    fn sentence_lens(&self) -> Vec<usize> {
        self.sentences.iter().map(Sentence::len).collect()
    }

    /// The forms of sentences `start..end` (input of the contextualized embeddings).
    fn forms(&self, start: usize, end: usize) -> PyResult<Vec<Vec<String>>> {
        Ok(self
            .range(start, end)?
            .iter()
            .map(|s| s.words.iter().map(|w| w[conllu::FORMS].clone()).collect())
            .collect())
    }

    /// Network inputs for sentences `start..end`: a dict of `(bytearray, shape)`.
    #[pyo3(signature = (vocabulary, start, end, variant=None))]
    fn batch<'py>(
        &self,
        py: Python<'py>,
        vocabulary: &Vocabulary,
        start: usize,
        end: usize,
        variant: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sentences: Vec<&Sentence> = self.range(start, end)?.iter().collect();
        if sentences.is_empty() {
            return Err(PyValueError::new_err("empty batch"));
        }
        let b = py.detach(|| batch::make_batch(&sentences, &vocabulary.0, variant));
        let width = b.max_len + 1;
        let dict = PyDict::new(py);
        dict.set_item("sentence_lens", array(py, &b.sentence_lens, vec![b.batch])?)?;
        dict.set_item("word_ids", array(py, &b.word_ids, vec![b.batch, width])?)?;
        dict.set_item("charseqs", array(py, &b.charseqs, vec![b.charseq_count(), b.max_charseq_len])?)?;
        dict.set_item("charseq_lens", array(py, &b.charseq_lens, vec![b.charseq_count()])?)?;
        dict.set_item("charseq_ids", array(py, &b.charseq_ids, vec![b.batch, width])?)?;
        dict.set_item("variants", array(py, &b.variants, vec![b.batch])?)?;
        Ok(dict)
    }

    /// CoNLL-U of sentences `start..end`. `overrides` maps factor names to 2-D int64
    /// buffers `[end - start, >= max length]` of predicted ids (HEAD: the heads).
    #[pyo3(signature = (vocabulary, start, end, overrides=None))]
    fn write(
        &self,
        py: Python<'_>,
        vocabulary: &Vocabulary,
        start: usize,
        end: usize,
        overrides: Option<HashMap<String, PyBuffer<i64>>>,
    ) -> PyResult<String> {
        let sentences = self.range(start, end)?;
        let mut arrays: Vec<(usize, Vec<i64>, usize)> = Vec::new();
        for (name, buffer) in overrides.iter().flatten() {
            let factor = factor_index(name)?;
            let (values, shape) = read_buffer(py, buffer)?;
            if shape.len() != 2 || shape[0] != sentences.len() {
                return Err(PyValueError::new_err(format!("{name} override has shape {shape:?}")));
            }
            arrays.push((factor, values, shape[1]));
        }
        py.detach(|| -> Result<String, String> {
            let mut output = String::new();
            for (i, sentence) in sentences.iter().enumerate() {
                let mut sentence_overrides: conllu::Overrides = [None; FACTORS];
                for (factor, values, width) in &arrays {
                    sentence_overrides[*factor] = Some(&values[i * width..(i + 1) * width]);
                }
                conllu::write_sentence(sentence, &sentence_overrides, &vocabulary.0, &mut output)?;
            }
            Ok(output)
        })
        .map_err(PyValueError::new_err)
    }
}

/// Decode the heads of a batch: `heads_logs` is a float64 buffer `[batch, rows, cols]`.
/// Returns `(bytearray, [batch, rows])` of int64 heads (0 beyond each sentence's length).
#[pyfunction]
fn decode_heads<'py>(
    py: Python<'py>,
    heads_logs: PyBuffer<f64>,
    lens: Vec<usize>,
    single_root: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (logs, shape) = read_buffer(py, &heads_logs)?;
    let [batch, rows, cols] = shape[..] else {
        return Err(PyValueError::new_err(format!("heads_logs must be 3-D, got shape {shape:?}")));
    };
    if lens.len() != batch || lens.iter().any(|&len| len > rows || len >= cols) {
        return Err(PyValueError::new_err("sentence lengths do not fit heads_logs"));
    }
    let heads = py
        .detach(|| -> Result<Vec<i64>, String> {
            let mut heads = vec![0i64; batch * rows];
            for (i, &length) in lens.iter().enumerate() {
                let sentence_logs = &logs[i * rows * cols..(i + 1) * rows * cols];
                let decoded = cle::decode_heads(sentence_logs, cols, length, single_root)
                    .map_err(|d| format!("sentence {i}: node {d} has no possible head"))?;
                heads[i * rows..i * rows + length].copy_from_slice(&decoded);
            }
            Ok(heads)
        })
        .map_err(PyValueError::new_err)?;
    array(py, &heads, vec![batch, rows])
}

/// UDPipe 1's Python binding (SWIG) passes text as a C string, so the server only sees
/// the text up to the first NUL character.
fn until_nul(text: &str) -> &str {
    text.split('\0').next().unwrap()
}

/// The UDPipe 2 server refuses sentences with more than this many words.
const MAX_SENTENCE_WORDS: usize = 1000;

/// Sentences in UDPipe 1's representation (from its tokenizer or CoNLL-U reader).
#[pyclass(module = "rustypipe._core", frozen)]
struct Sentences(Vec<tokenizer::Sentence>);

#[pymethods]
impl Sentences {
    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// Number of syntactic words.
    fn words(&self) -> usize {
        self.0.iter().map(|s| s.words.len() - 1).sum()
    }

    /// Fail as the UDPipe 2 server does on a sentence longer than 1000 words.
    fn check_length(&self) -> PyResult<()> {
        if self.0.iter().any(|s| s.words.len() - 1 > MAX_SENTENCE_WORDS) {
            return Err(PyValueError::new_err(format!("A sentence is longer than {MAX_SENTENCE_WORDS} words")));
        }
        Ok(())
    }

    /// CoNLL-U of sentences `start..end` (default: all), with UDPipe 1's writer.
    #[pyo3(signature = (start=0, end=None))]
    fn write_conllu(&self, py: Python<'_>, start: usize, end: Option<usize>) -> PyResult<String> {
        let end = end.unwrap_or(self.0.len());
        if start > end || end > self.0.len() {
            return Err(PyIndexError::new_err(format!("bad sentence range {start}..{end}")));
        }
        Ok(py.detach(|| tokenizer::write_conllu(&self.0[start..end])))
    }
}

/// Read CoNLL-U with UDPipe 1's reader (as the UDPipe 2 server reads its input).
#[pyfunction]
fn read_conllu(py: Python<'_>, text: &str) -> PyResult<Sentences> {
    let text = until_nul(text);
    py.detach(|| tokenizer::read_conllu(text)).map(Sentences).map_err(PyValueError::new_err)
}

/// A UDPipe 1 tokenizer model (the `<treebank>.tokenizer` files of UDPipe 2 models).
#[pyclass(module = "rustypipe._core", frozen)]
struct Tokenizer(tokenizer::TokenizerModel);

#[pymethods]
impl Tokenizer {
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let data = std::fs::read(&path).map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?;
        py.detach(|| tokenizer::TokenizerModel::load(&data))
            .map(Self)
            .map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))
    }

    /// Tokenize raw text; `options` as the REST API's `tokenizer` parameter
    /// (`presegmented`, `normalized_spaces`, `ranges`, separated by `;`).
    #[pyo3(signature = (text, options=""))]
    fn tokenize(&self, py: Python<'_>, text: &str, options: &str) -> PyResult<Sentences> {
        let options = tokenizer::TokenizerOptions::parse(options).map_err(PyValueError::new_err)?;
        let text = until_nul(text);
        Ok(Sentences(py.detach(|| tokenizer::tokenize(&self.0, text, &options))))
    }
}

/// `UDPipe2Dataset._apply_lemma_rule`; `None` where the original raises.
#[pyfunction]
fn apply_lemma_rule(form: &str, lemma_rule: &str) -> Option<String> {
    lemma::apply_lemma_rule(form, lemma_rule)
}

/// A Grew rule file compiled for one strategy.
#[pyclass(module = "rustypipe._core", frozen)]
struct Grs(grs::engine::Grs);

#[pymethods]
impl Grs {
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf, strategy: &str) -> PyResult<Self> {
        py.detach(|| {
            let items = grs::parser::parse_file(&path).map_err(|e| e.to_string())?;
            let strategy = grs::parser::parse_strategy(strategy).map_err(|e| e.to_string())?;
            grs::engine::Grs::new(&items, &strategy)
        })
        .map(Self)
        .map_err(PyValueError::new_err)
    }

    /// Rewrite CoNLL-U text as `grew transform -config sud` does, on `threads` threads.
    fn transform(&self, py: Python<'_>, text: &str, threads: usize) -> PyResult<String> {
        py.detach(|| {
            let sentences = conllu::read_conllu(text).map_err(|e| e.to_string())?;
            self.0.transform(&sentences, threads)
        })
        .map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Vocabulary>()?;
    m.add_class::<Document>()?;
    m.add_function(wrap_pyfunction!(decode_heads, m)?)?;
    m.add_function(wrap_pyfunction!(apply_lemma_rule, m)?)?;
    m.add_class::<Sentences>()?;
    m.add_class::<Tokenizer>()?;
    m.add_class::<Grs>()?;
    m.add_function(wrap_pyfunction!(read_conllu, m)?)?;
    Ok(())
}
