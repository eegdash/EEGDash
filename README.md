# EEG-Dash

[![PyPI version](https://img.shields.io/pypi/v/eegdash)](https://pypi.org/project/eegdash/)
[![Docs](https://img.shields.io/badge/docs-stable-brightgreen.svg)](https://eegdash.org/)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Python versions](https://img.shields.io/pypi/pyversions/eegdash.svg)](https://pypi.org/project/eegdash/)
[![Downloads](https://pepy.tech/badge/eegdash)](https://pepy.tech/project/eegdash)
[![Tests and coverage checks](https://github.com/eegdash/EEGDash/actions/workflows/tests.yml/badge.svg?branch=develop)](https://github.com/eegdash/EEGDash/actions/workflows/tests.yml?query=branch%3Adevelop)

EEGDash indexes public EEG, iEEG, MEG, fNIRS and EMG recordings from OpenNeuro, NEMAR and collaborating labs. [Search the catalog](https://eegdash.org/dataset_summary.html) or [query the metadata](https://data.eegdash.org/catalog) before downloading signals. The [EEGDash Corpus](https://eegdash.org/corpus/) is a separate, versioned selection for pretraining.

[Five-year maintenance proposal](GOVERNANCE.md) · [Contribute](CONTRIBUTING.md) · [Report a problem](https://github.com/eegdash/EEGDash/issues)

## Recordings and training examples

Use `len(dataset.datasets)` to count recordings. Indexing an unwindowed dataset returns a time sample and a target that can be missing. For labelled minibatches, [map events to labels and create windows](examples/tutorials/00_start_here/plot_02_dataset_to_dataloader.py) before passing the windows to a PyTorch `DataLoader`.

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

## About EEG-DaSh

EEG-DaSh is a collaborative initiative between the United States and Israel, supported by the National Science Foundation (NSF). The partnership brings together experts from the Swartz Center for Computational Neuroscience (SCCN) at the University of California San Diego (UCSD) and Ben-Gurion University (BGU) in Israel. 

![Screenshot 2024-10-03 at 09 14 06](https://github.com/user-attachments/assets/327639d3-c3b4-46b1-9335-37803209b0d3)
