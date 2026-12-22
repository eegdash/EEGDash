---
pretty_name: EEGDash Corpus v0 (superseded)
tags:
- eeg
- neuroscience
- foundation-model
- zarr
viewer: false
---

# EEGDash Corpus v0 (superseded)

> **EEGDash Corpus v0 is superseded by [`eegdash-corpus-reve-v0`](https://eegdash.org/corpus/reve_v0.html).**

## Why

| | v0 | `eegdash-corpus-reve-v0` |
|---|---|---|
| datasets | 77 | 78: v0's 77 and Zhou2016 |
| duplicates | five datasets held twice (2,062 sessions, 227.4 h) | stronger deduplication checks: each recording converted once, by EEGDash's converter, which takes only the files its manifest names |
| pretraining | REVE's own code, patched | integrated with EEGDash and braindecode, for easier pretraining: EEGDash's reader and braindecode's sampler and masks released, the training loop in development |
| download | removed from this repository | through EEGDash, from its public bucket, with no account and no token |

`eegdash-corpus-reve-v0`: 758 buckets, 4,966,388 samples of 10 s at 200 Hz, 13,853.6 h recorded, the same REVE recipe.

## Download `eegdash-corpus-reve-v0`

```bash
pip install git+https://github.com/eegdash/EEGDash.git   # EEGDash's development version, Python 3.11 or newer
```

```python
from eegdash import EEGDashCorpus

corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
corpus.download_zarr(accept_licences=True)                          # either the whole store, 3.75 TB; resumes when run again
corpus.download_zarr(datasets=["nm000138"], accept_licences=True)   # or one dataset
```

From the command line:

```bash
python -m eegdash.corpus download-zarr eegdash-corpus-reve-v0 --cache-dir eegdash-cache --accept-licences
```

Each dataset keeps its own licence; no file is downloaded without accepting them (`accept_licences=True`,
`--accept-licences`).

## The paper's corpus

EEGDash Corpus v0 is the corpus of the paper [arXiv:2611.06356](https://arxiv.org/abs/2611.06356), which describes it
as a checksummed store in this repository. No copy of that store is served any more, and it cannot be rebuilt byte
for byte: the five datasets it held twice came partly from files their archives no longer serve. Its raw datasets are
still fetched and verified by name through EEGDash (`EEGDashCorpus("eegdash-corpus-v0")`), and the code that converted
them is at [eegdash/eegdash-corpus, tag `paper-v2`](https://github.com/eegdash/eegdash-corpus/tree/paper-v2).

| quantity | value |
|---|---:|
| datasets | 77 (56 from OpenNeuro, 21 from NEMAR) |
| subjects | 7,272 (counted per dataset) |
| sessions (recordings kept) | 41,133 |
| hours at 200 Hz | 14,074.7 |
| samples (10 s, 2,000 time points) | 5,045,111 |
| buckets (one per dataset and exact channel set) | 632 |
| files in the store | 44,801 |
| size | 3.78 TB (Blosc-zstd, lossless) |

## Citation

Cite the corpus (preprint: [arXiv:2611.06356](https://arxiv.org/abs/2611.06356)):

```bibtex
@inproceedings{eegdash_corpus_v0,
  title     = {{EEGDash Corpus}: A Training-Ready Public Corpus for {EEG} Foundation Models},
  author    = {Shahi, Kuber and Aristimunha, Bruno and Delorme, Arnaud},
  booktitle = {7th International Workshop on Machine Learning for EEG Signal Processing (MLESP 2026), with IEEE BIBM 2026},
  year      = {2026},
  note      = {arXiv:2611.06356}
}
```

and every dataset you use: `CITATION.bib` has one entry per dataset, keyed by its id (`ds…`, `nm…`), plus REVE, whose
recipe the corpus follows.
