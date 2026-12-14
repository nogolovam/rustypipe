# Verification

For the UD -> SUD conversion, see [sud.md](sud.md).

How rustypipe's output was checked against UDPipe 2. The pass criterion is the original
UDPipe 2 (TensorFlow) running locally on CPU: rustypipe on CPU must give the same output for
every line. Comparisons use `tests/reference/compare_outputs.py` (value differences per column)
and `tests/reference/diagnose.py` (the network's scores at each differing value).

## Against local UDPipe 2 (TensorFlow, CPU)

The original server code (branch `udpipe-2`) run locally in WSL with the scripts in
`benchmarks/tf/`. Czech model `czech-pdtc-ud-2.17-251125`, UD 2.17 test sets.

| Test set | Words | From CoNLL-U | From raw text |
|---|---:|---|---|
| CAC | 10,862 | identical | identical |
| FicTree | 16,705 | identical | identical |
| CLTT | 11,409 | identical | identical |

The Rust core is also tested against the original implementations it replaces: the UDPipe 1
tokenizer and CoNLL-U I/O against `ufal.udpipe` (`tests/test_tokenizer.py`), and the UDPipe 2
dataset, lemma rules and tree decoding against `udpipe2_dataset.py` (`tests/test_core.py`).

## Against the LINDAT service (GPU)

The LINDAT REST service runs UDPipe 2 on GPUs. Its results differ from local UDPipe 2 on CPU in
a few values whose scores are practically tied; the differences change with the batch a
sentence is in, and a differing sentence sent alone usually agrees with rustypipe. They are
reduced-precision numerics on the service's side.

From CoNLL-U input, values differing from LINDAT:

| Model / test set | Words | Differing values |
|---|---:|---|
| Czech CAC | 10,862 | 0 |
| Czech FicTree | 16,705 | 1 |
| Czech CLTT | 11,409 | 5 |
| Czech PDT-C | 305,808 | 43 |
| German GSD | 16,499 | 0 |
| German HDT | 331,663 | 184 (0.055 %) |
| Greek Cretan, GDT; Norwegian Bokmål | 41,131 | 0 |
| Greek GUD; Spanish AnCora, GSD; Estonian EDT, EWT; Norwegian Nynorsk | 162,647 | 8 |

All inspected differences are near-ties (relative score gaps around 1e-4 to 1e-3). For German
HDT, the 12 sentences with the largest gaps agree with rustypipe when sent to LINDAT alone, and
rustypipe and LINDAT are right equally often against the gold annotation.

## GPU against CPU

rustypipe 0.2.0 on an NVIDIA RTX 5070 Ti (torch 2.15.0+cu132) against rustypipe on the CPU of
the same machine (Ryzen 7 9700X, one process with 16 threads), Czech model, from CoNLL-U and
raw text:

| Test set | Words | CPU | GPU | Speed-up | Values differing from CPU |
|---|---:|---:|---:|---:|---|
| CAC | 10,862 | 17.5 s | 0.9 s | 19x | 1 (FEATS) |
| FicTree | 16,705 | 31.4 s | 1.8 s | 17x | none (byte-identical) |
| PDT-C | 305,808 | 370 s | 22.8 s | 16x | 7 (XPOS 2, HEAD 3, DEPREL 2) |

Times are from CoNLL-U input, model loading excluded. Tokenization and sentence splitting are
identical. All eight differing values are near-ties in the CPU scores (relative gaps 1e-6 to
1e-4), as for LINDAT: GPU output is not byte-identical to UDPipe 2 on CPU, but differs only
where the model's scores are practically equal.
