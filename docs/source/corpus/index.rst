:html_theme.sidebar_primary.remove: true
:html_theme.sidebar_secondary.remove: true
:og:description: EEGDash Corpus: a training-ready collection of public EEG datasets for pretraining EEG foundation models. Release v0, its datasets, licences and download.

.. meta::
   :description: EEGDash Corpus: a training-ready collection of public EEG datasets for pretraining EEG foundation models. Release v0, its datasets, licences and download.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus:

##############
EEGDash Corpus
##############

.. container:: corpus corpus-hero

   .. rst-class:: corpus-lead

   A training-ready collection of public EEG datasets for pretraining EEG
   foundation models, served through EEGDash and converted once with one
   recipe. Release **EEGDash Corpus v0** holds |v0_datasets| datasets
   (|v0_hours| hours, |v0_subjects| subjects, |v0_tokens| tokens): of the
   |universe| datasets REVE's paper and release card name, |v0_datasets| are
   converted and released, |not_redistributable| cannot be redistributed
   (|blocked| blocked by their licences, |gated| gated by access agreements)
   and |excluded| are excluded, each with its reason stated.

.. raw:: html

   <div class="corpus"><svg class="corpus-wave" viewBox="0 0 560 54" aria-hidden="true" focusable="false">
     <path class="w-blue" d="M2,27 L18,27 L24,14 L32,40 L38,27 L70,27 L76,10 L84,44 L90,27 L130,27 L136,18 L144,36 L150,27 L200,27 L206,6 L216,48 L222,27 L280,27 L286,16 L294,38 L300,27 L360,27 L366,12 L374,42 L380,27 L440,27 L446,20 L452,34 L458,27 L510,27 L516,15 L524,39 L530,27 L558,27"/>
     <path class="w-orange" d="M2,30 L40,30 L46,20 L54,40 L60,30 L110,30 L116,14 L126,46 L132,30 L190,30 L196,22 L202,38 L208,30 L270,30 L276,10 L286,50 L292,30 L350,30 L356,18 L364,42 L370,30 L430,30 L436,22 L442,38 L448,30 L500,30 L506,16 L514,44 L520,30 L558,30"/>
   </svg><nav class="corpus-pills" aria-label="Corpus links">
     <a class="corpus-pill-main" href="v0.html#corpus-download">Download the store</a>
     <a href="https://arxiv.org/abs/2611.06356">Paper</a>
     <a href="https://github.com/eegdash/eegdash-corpus">Code</a>
     <a href="v0.html">Dataset</a>
     <a href="pretraining_reve.html">Pretrain REVE</a>
     <a href="#cite">Cite</a>
   </nav>
   <nav class="corpus-subnav" aria-label="On this page">
     <a href="#key-takeaways">Takeaways</a>
     <a href="#start-in-minutes">Start</a>
     <a href="#how-it-was-built">Build</a>
     <a href="#the-three-pages">Pages</a>
     <a href="#in-numbers">Numbers</a>
     <a href="#cite">Cite</a>
   </nav></div>

Key Takeaways
=============

.. corpus-figure:: takeaways

Start in minutes
================

.. container:: corpus corpus-quick

   .. container:: corpus-qcard

      Load the converted store

      .. code-block:: python

         import os
         import zarr  # zarr >= 3

         root = zarr.open_group(os.environ["DATA"], mode="r")
         b = root["0"]
         x = b["data"][0]  # (2000, C) float32, µV: one 10-s sample
         pos = b["positions"][:]  # (C, 3), metres

   .. container:: corpus-qcard

      Or fetch the raw datasets instead

      .. code-block:: python

         from eegdash import EEGDashCorpus

         corpus = EEGDashCorpus(
             "eegdash-corpus-v0", cache_dir="eegdash-cache"
         )
         corpus.download(n_jobs=16, n_datasets=4)
         print(corpus.status())  # offline, from the manifests

One name, two forms: ``EEGDashCorpus("eegdash-corpus-v0")`` plans, downloads,
verifies and reports the raw archives; the Zarr store above is what those
archives were converted into. :ref:`corpus-download` gives both, with licences.

How it was built
================

.. corpus-figure:: pipeline

EEGDash does the multi-dataset work, download, conversion and merge into the
Zarr store; braindecode and REVE take over from the store. Every step reports
what it dropped and why, and the retrained-model check above is the proof the
conversion kept the signal.

.. corpus-figure:: dataset-flow

From recording to model
=======================

Hover or tap a block for what it guarantees. Drag the window: the sample
length follows the recipe's arithmetic, 200 points per second.

.. corpus-figure:: store-arch

Use it
======

.. container:: corpus corpus-usage

   .. tab-set::

      .. tab-item:: Converted store

         .. code-block:: python

            import os
            import zarr  # zarr >= 3

            root = zarr.open_group(os.environ["DATA"], mode="r")
            b = root["0"]
            x = b["data"][0]  # (2000, C) float32, µV

      .. tab-item:: Raw datasets

         .. code-block:: python

            from eegdash import EEGDashCorpus

            corpus = EEGDashCorpus("eegdash-corpus-v0", cache_dir="eegdash-cache")
            corpus.download(n_jobs=16, n_datasets=4)

      .. tab-item:: Pretrain REVE

         .. code-block:: bash

            CKPT=/ckpt/reve-base-v0 bash pretrain.sh

.. raw:: html

   <div class="corpus"><div class="corpus-punch">
     <div class="corpus-punch-k">EEGDash Corpus v0</div>
     <div class="corpus-punch-big">
       <span class="corpus-punch-a">Converted once.<i>one recipe, every dataset</i></span>
       <span class="corpus-punch-b">Open.<i>data, code and checks</i></span>
     </div>
     <div class="corpus-share">
       <a href="https://twitter.com/intent/tweet?text=EEGDash%20Corpus%3A%20public%20EEG%20datasets%2C%20converted%20once%20into%20one%20Zarr%20store&url=https://eegdash.org/corpus/">Share on X</a>
       <a href="https://www.linkedin.com/sharing/share-offsite/?url=https://eegdash.org/corpus/">Share on LinkedIn</a>
       <button type="button" class="corpus-share-copy">Copy link</button>
     </div>
   </div></div>

The three pages
===============

.. container:: corpus corpus-cards-wrap

   .. grid:: 1 1 3 3
      :gutter: 4

      .. grid-item-card:: Introduction
         :link: introduction
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The corpus

         - What the corpus is and why it exists
         - REVE's corpus as the starting point
         - How it was built, checked and licensed
         - The |universe| datasets tracked: why |not_redistributable| cannot be redistributed and |excluded| are excluded

         .. rst-class:: corpus-card-find

         What you will find: the definitions every page uses, the provenance of each number, the licences, the table of every dataset tracked with the reason for each one not in the corpus.

      .. grid-item-card:: EEGDash Corpus v0
         :link: v0
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The release

         - |v0_datasets| datasets, |v0_hours| hours, |v0_subjects| subjects
         - |v0_positions| electrode positions in |v0_buckets| channel sets
         - Hours, channels, subjects, rates, paradigms, recordings, ages and sex, tokens, montages
         - How to download and load it

         .. rst-class:: corpus-card-find

         What you will find: the converted Zarr store measured, the electrode map in 2-D and 3-D, the download, the table of its datasets.

      .. grid-item-card:: Pretraining REVE
         :link: pretraining_reve
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The tutorial

         - Download the converted store
         - Install the code and REVE's trainer
         - Pretrain REVE with the paper's settings
         - One machine, or 16 GPUs on 4 machines

         .. rst-class:: corpus-card-find

         What you will find: three steps and the two scripts behind them, from an empty machine to a pretrained encoder, and the paper's run times and scores.

From the paper
==============

The paper's own figures, in the paper's palette: blue is the released
weights, orange is the corpus. `EEGDash Corpus (arXiv:2611.06356)
<https://arxiv.org/abs/2611.06356>`__

.. corpus-figure:: concept

.. figure:: /_static/corpus_paper/pipeline.png
   :alt: One recording followed through fetch, conversion and storage, with real EEG traces
   :class: corpus-paper-img

   Each recording is fetched as deposited, converted once with REVE's recipe
   and stored in a bucket that keeps its dataset's channel set and licence
   (paper Fig. 2, real traces of one example recording).

.. figure:: /_static/corpus_paper/corpus_bubbles.png
   :alt: Share of datasets, subjects, hours and tokens per paradigm, and hours against mean channels per dataset
   :class: corpus-paper-img

   One dataset, PEERS, holds 65% of the hours and 73% of the tokens; NMT and
   the nine Healthy Brain Network releases hold 63% of the subjects
   (paper Fig. 3).

.. figure:: /_static/corpus_paper/training_loss.png
   :alt: Pretraining reconstruction loss for two seeds over 17 epochs, log scale
   :class: corpus-paper-img

   For both seeds, the pretraining loss falls 3–4× within the first epoch and
   halves again over the next 16 (paper Fig. 5).

.. figure:: /_static/corpus_paper/results_grid.png
   :alt: Chance-adjusted balanced accuracy per OpenEEGBench task for published, rerun, retrained and untrained models
   :class: corpus-paper-img

   Frozen, the retrained encoder matches the released one within its
   two-seed spread (paper Fig. 6).

In numbers
==========

.. corpus-figure:: kpis

.. _cite:

Cite
====

.. container:: corpus corpus-bib

   .. code-block:: bibtex

      @inproceedings{eegdash_corpus_v0,
        title     = {{EEGDash Corpus}: A Training-Ready Public Corpus for {EEG} Foundation Models},
        author    = {Shahi, Kuber and Aristimunha, Bruno and Delorme, Arnaud},
        booktitle = {7th International Workshop on Machine Learning for EEG Signal Processing (MLESP 2026), with IEEE BIBM 2026},
        year      = {2026},
        note      = {arXiv:2611.06356. Dataset: EEGDash/eegdash-corpus-v0 on Hugging Face}
      }

Cite every dataset whose buckets you use as well: the release's
``LICENSES.csv`` and ``CITATION.bib`` key one entry per dataset.

.. toctree::
   :hidden:

   Introduction <introduction>
   EEGDash Corpus v0 <v0>
   Pretraining REVE <pretraining_reve>
