# EEG-Dash

[![PyPI version](https://img.shields.io/pypi/v/eegdash)](https://pypi.org/project/eegdash/)
[![Docs](https://img.shields.io/badge/docs-stable-brightgreen.svg)](https://eegdash.org/)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Python versions](https://img.shields.io/pypi/pyversions/eegdash.svg)](https://pypi.org/project/eegdash/)
[![Downloads](https://pepy.tech/badge/eegdash)](https://pepy.tech/project/eegdash)
[![Coverage](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Feegdash%2FEEGDash%2Fmain%2Fcoverage.json&query=%24.totals.percent_covered_display&suffix=%25&label=coverage)](https://github.com/eegdash/EEGDash/blob/main/coverage.json)

EEG-DaSh is a data-sharing archive and Python library for 950+ BIDS-first EEG, iEEG, MEG, fNIRS, and EMG datasets contributed by collaborating labs and open repositories. It preserves publicly funded research data and exposes it in a form that machine learning and deep learning workflows can use directly.

## Data source

The catalog indexes 985+ BIDS-formatted datasets across 49,000+ participants and 315,000+ recordings from OpenNeuro, NEMAR, and collaborating labs, covering EEG, iEEG, MEG, fNIRS, and EMG. Subjects include healthy controls and clinical groups (ADHD, depression, schizophrenia, dementia, autism, psychosis, epilepsy, and more), spanning resting-state, sleep, meditation, and cognitive paradigms. Browse the live catalog at [eegdash.org/dataset_summary.html](https://eegdash.org/dataset_summary.html) or [data.eegdash.org/catalog](https://data.eegdash.org/catalog).

## Data format

EEGDash queries return a **PyTorch Dataset**. The format plugs directly into PyTorch's `DataLoader` for batching, shuffling, and parallel loading, which matters when training models on large EEG corpora.

## Data preprocessing

EEGDash datasets are [braindecode](https://braindecode.org/stable/index.html) datasets, which are themselves PyTorch datasets. Any preprocessing that works on a braindecode dataset works on an EEGDash dataset. See the braindecode tutorials for the available options.
For Riemannian deep learning on EEG covariance (SPD) matrices, such as SPDNet,
TSMNet or Tensor-CSPNet, see [SPD Learn](https://spdlearn.org/).

## EEG-Dash usage

### Install
Requires Python 3.11 or higher. Use whichever environment manager you prefer.

```bash
pip install eegdash
```

Verify the install in a Python session:

```python
from eegdash import EEGDash
```

See the tutorials at [eegdash.org](https://eegdash.org/) for end-to-end examples.

## Education (coming soon)

We run workshops and student training events with US and Israeli partners, online and in person. 2025 dates will go out on the EEGLABNEWS mailing list. [Subscribe here](https://sccn.ucsd.edu/mailman/listinfo/eeglabnews).

## About EEG-DaSh

EEG-DaSh is a collaborative initiative between the United States and Israel, supported by the National Science Foundation (NSF). The partnership brings together experts from the Swartz Center for Computational Neuroscience (SCCN) at the University of California San Diego (UCSD) and Ben-Gurion University (BGU) in Israel. 

![Screenshot 2024-10-03 at 09 14 06](https://github.com/user-attachments/assets/327639d3-c3b4-46b1-9335-37803209b0d3)



