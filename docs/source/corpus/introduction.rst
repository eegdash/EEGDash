:og:description: What EEGDash Corpus is, why it exists, how it was built and checked, and where its numbers come from.

.. meta::
   :description: What EEGDash Corpus is, why it exists, how it was built and checked, and where its numbers come from.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-introduction:

############
Introduction
############

.. corpus-component:: opener
   :eyebrow: EEGDash Corpus
   :lede: Public EEG datasets, collated, licence-checked and converted once, ready to train on.

.. corpus-component:: stats

   |universe|, datasets tracked, REVE's paper and release card
   |v0_datasets|, datasets released, "converted and public, in reve-v0"
   |v0_hours|, hours, in reve-v0
   |v0_download|, to download, "the whole store, no account"

1. What it is
=============

.. corpus-component:: opener
   :eyebrow: 01 · The corpus
   :lede: Public datasets from OpenNeuro and NEMAR, one recipe, one Zarr store.

EEGDash Corpus is a training-ready collection of public EEG datasets, served through
EEGDash from OpenNeuro and NEMAR and converted once with the recipe of REVE, an EEG
foundation model: |recipe_sfreq| Hz, a |recipe_band| Hz band, |recipe_window|-second
samples in microvolts, left un-normalised, with each session's mean and standard
deviation and each channel's position stored beside the samples. The result is one
Zarr store that a trainer reads directly; Zarr is a chunked array format, so a trainer
reads the samples it needs, over the network or from a local copy, without unpacking
the store.

2. Why
======

.. corpus-component:: opener
   :eyebrow: 02 · Why
   :lede: Every group collates the same data; the corpus does it once.

The data behind EEG foundation models is fragmented across archives, file formats,
sampling rates, montages and licences. Each group collates, checks, licenses and
converts its own copy, and that work is not released in a form another model can train
on. The corpus does it once: a group can start from the data rather than from the
collation, with the licence of every dataset accounted for.

3. Starting point: REVE's corpus
================================

.. corpus-component:: opener
   :eyebrow: 03 · Scope
   :lede: |universe| datasets tracked: |v0_datasets| released, |not_redistributable| not redistributable, |excluded| excluded.

The corpus is the part of REVE's pretraining corpus that can be rebuilt from the archives.
REVE's paper names |paper_named| datasets in its reference list of what it pretrained on,
and the release card of its public subset lists |card_entries| entries, |card_only| of which
the paper does not name. These pages track the union, |universe| datasets:

- |v0_datasets| are converted and released in the public half, :ref:`reve-v0 <corpus-reve-v0>`;
- |not_redistributable| cannot be redistributed, of which 11 are converted (HMS is not): |blocked| are blocked by their licences
  (|blocked_nd| No Derivatives, |blocked_none| with no licence stated) and |gated| are
  gated by access agreements that forbid redistribution (|gated_names|). A holder of the
  |blocked| blocked datasets, TDBRAIN, TUEG and I-CARE adds them in the private half,
  :ref:`reve-full-v0 <corpus-reve-full-v0>`, which is never published;
- |excluded| are excluded for other reasons (|excluded_prose|).

.. important::

   Every dataset keeps its own licence. The public store needs no account: a download asks to
   accept the datasets' licences first.

Later versions will add public datasets beyond REVE's, chosen by licence and usability.

4. At a glance
==============

.. corpus-component:: opener
   :eyebrow: 04 · Numbers
   :lede: Every dataset tracked, by status.

.. corpus-figure:: kpis

5. How to get it
================

.. corpus-component:: opener
   :eyebrow: 05 · Access
   :lede: Everything goes through EEGDash, from the training-ready store to one raw dataset.

.. corpus-component:: steps

   install, Install, "EEGDash's development version, Python 3.11 or newer"
   licence, Accept, the datasets' licences, accept_licences=True
   download, Download, "the whole store (|v0_download|) or some datasets' buckets", corpus.download_zarr(accept_licences=True)
   data, Read, the store's metadata, corpus.open_zarr()

:ref:`corpus-download` on the reve-v0 page gives the details. First EEGDash's development
version, which has the corpus code, on Python 3.11 or newer:

.. code-block:: bash

   pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@3f8e689e"

**The public half: the converted store.** reve-v0 is served from EEGDash's public bucket,
with no account. Download it whole (|v0_download|) or the buckets of some datasets, once
the datasets' licences are accepted, and read its metadata:

.. code-block:: python

   from eegdash import EEGDashCorpus

   corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
   corpus.download_zarr(datasets=["nm000138"], accept_licences=True)   # one small dataset, 44 MB
   meta = corpus.open_zarr()

**Every raw dataset of the corpus.** The same object fetches the archives' own files, not
the converted store: it plans files from the catalogue, downloads a few datasets at a time,
verifies the cache by size or checksum, and reports its status. The list of datasets ships
with EEGDash; a custom CSV with a ``dataset_id`` column works too, and the command-line
interface takes the same name, a CSV path or comma-separated ids (:ref:`corpus-raw`).

.. code-block:: python

   print(corpus.plan())
   corpus.download(n_jobs=16, n_datasets=4)

.. note::

   **The private half.** A holder of the datasets that cannot be redistributed converts them
   with EEGDash and merges them onto the downloaded store: :ref:`corpus-reve-full-v0`.

**One raw dataset.** Any dataset of the tables, by its EEGDash id, as an
:class:`~eegdash.api.EEGDashDataset` whose recordings download when first read (here
AlexMI, a small motor-imagery dataset):

.. code-block:: python

   from eegdash import EEGDashDataset
   ds = EEGDashDataset(dataset="nm000138", cache_dir="eegdash-cache")

6. How it was built and checked
===============================

.. corpus-component:: opener
   :eyebrow: 06 · Method
   :lede: Fetched, converted and merged by EEGDash, then checked against the authors' loader and a benchmark.

.. corpus-component:: steps

   download, Fetch, "OpenNeuro and NEMAR, through EEGDash"
   convert, Convert, "the recipe, per recording"
   merge, Merge, the converted parts into one Zarr store
   check, Verify, against the authors' loader and OpenEEGBench

**Fetch.** OpenNeuro and NEMAR datasets through EEGDash into a cache that mirrors the
archives.

**Convert.** The recipe above, per recording, by EEGDash's converter (``python -m
eegdash.corpus shards``, ``convert`` and ``merge``), with a report of what was dropped and
why. Each electrode takes its position from a bank of templates (REVE's public bank
plus the BioSemi-160 and BioSemi-256 caps); for electrodes the bank lacks, the
dataset's own ``electrodes.tsv``, aligned to the bank, places them. The download and
training code is published in `eegdash/eegdash-corpus
<https://github.com/eegdash/eegdash-corpus>`__ (BSD-3-Clause).

**Verify.** In the paper, |check_loader_datasets| datasets were compared against the
authors' own loader sample by sample, and REVE-Base, retrained from scratch on the corpus,
trails the released weights by |check_bench_gap| on |check_bench_tasks| public
OpenEEGBench tasks.

7. Where the numbers come from
==============================

.. corpus-component:: opener
   :eyebrow: 07 · Provenance
   :lede: Every cell carries a provenance label.

.. corpus-component:: table
   :caption: The provenance labels of the tables' cells.

   label, source
   ``zarr``, measured in the converted Zarr store
   ``eegdash``, EEGDash's catalogue records
   ``card``, REVE's release card
   ``stated``, REVE's paper
   ``download``, a downloaded copy

A bucket is one exact channel set of one dataset in the Zarr store. Status vocabulary: Ingested and Converted (reve-v0) · Blocked
(ND Licence) · Gated (Distribution Forbidden) · Excluded.

8. Licences
===========

.. corpus-component:: opener
   :eyebrow: 08 · Licences
   :lede: The licence decides whether a converted copy may be redistributed, and under which terms.

Every dataset tracked, by licence, coloured by status.

.. corpus-figure:: licences

9. Every dataset tracked
========================

.. corpus-component:: opener
   :eyebrow: 09 · Atlas
   :lede: Each dataset's status and, for each one not in the corpus, the reason.

REVE's paper names |paper_named| datasets and its release card lists |card_entries|
entries, |card_only| of them not in the paper: |universe| datasets in all. |v0_datasets|
are converted and released in reve-v0. |not_redistributable| cannot be redistributed:
|blocked| are blocked by their licences (|blocked_nd| No Derivatives, |blocked_none|
with no licence stated) and |gated| are gated by access agreements (|gated_names|).
|excluded| are excluded: |excluded_prose|. Filter the table by text or by status.

.. corpus-figure:: table-all

.. only:: not html

   The table is published as ``_static/corpus_generated/atlas.csv``.
