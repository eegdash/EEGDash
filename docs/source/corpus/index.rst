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

   .. rst-class:: corpus-kicker

   MLESP 2026 · with IEEE BIBM 2026

   .. rst-class:: corpus-display

   EEGDash Corpus: a training-ready public corpus for EEG foundation models

   .. rst-class:: corpus-lead

   A training-ready collection of public EEG datasets for pretraining EEG
   foundation models, served through EEGDash and converted once with one
   recipe. Release **EEGDash Corpus v0** holds |v0_datasets| datasets
   (|v0_hours| hours, |v0_subjects| subjects, |v0_tokens| tokens): of the
   |universe| datasets REVE's paper and release card name, |v0_datasets| are
   converted and released, |not_redistributable| cannot be redistributed
   (|blocked| blocked by their licences, |gated| gated by access agreements)
   and |excluded| are excluded, each with its reason stated.

   .. rst-class:: corpus-authors

   Kuber Shahi¹ · Bruno Aristimunha²˒¹ · Arnaud Delorme¹

   .. rst-class:: corpus-affils

   ¹ Swartz Center for Computational Neuroscience, University of California
   San Diego, USA · ² Yneuro, Paris, France — the paper:
   `arXiv:2611.06356 <https://arxiv.org/abs/2611.06356>`__

   .. corpus-figure:: hero-wave

.. raw:: html

   <div class="corpus corpus-subwrap"><nav class="corpus-pills" aria-label="Corpus links">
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
     <a href="#the-corpus">Corpus</a>
     <a href="#from-recording-to-store">Pipeline</a>
     <a href="#the-model-reve">Model</a>
     <a href="#results-in-depth">Results</a>
     <a href="#usage">Usage</a>
     <a href="#cite">BibTeX</a>
   </nav></div>

Key Takeaways
=============

.. corpus-figure:: takeaways

Start in minutes
================

.. container:: corpus corpus-quick

   .. container:: corpus-qcard

      The official interface: EEGDash

      .. code-block:: python

         from eegdash import EEGDashCorpus

         corpus = EEGDashCorpus(
             "eegdash-corpus-v0", cache_dir="eegdash-cache"
         )
         print(corpus.plan())                    # files, bytes, from the catalogue
         corpus.download(n_jobs=16, n_datasets=4)
         print(corpus.verify(level="hash"))      # every file, size then checksum
         print(corpus.status())                  # offline, from the manifests
         shards = corpus.shards("parts/plan")    # plan the conversion
         corpus.convert("parts")                 # shards -> Zarr parts, in EEGDash
         # publish with eegdash.corpus_merge.merge_parts(parts, ...)

   .. container:: corpus-qcard

      Inside the store (only when you need the samples directly)

      .. code-block:: python

         import zarr  # zarr >= 3; EEGDashCorpus above is the front door

         root = zarr.open_group("eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
         b = root["0"]
         x = b["data"][0]  # (2000, C) float32, µV: one 10-s sample
         pos = b["positions"][:]  # (C, 3), metres

One object, the whole path: ``EEGDashCorpus`` plans, downloads, verifies,
shards, converts and reports the corpus; EEGDash does the multi-dataset work
(download → sharding → conversion → merge into the Zarr store) and
braindecode takes over from the store. :ref:`corpus-download` gives the
details, with licences.

1 The corpus
============

Every dataset REVE's paper and release card name is tracked with its licence
and status. |v0_datasets| are fetched through EEGDash from OpenNeuro and
NEMAR, checked against the archives, converted once with REVE's recipe and
merged into one Zarr store. The |not_redistributable| plus |excluded| others
are not in v0, each with its reason stated.

.. corpus-figure:: dataset-flow

.. corpus-figure:: pipeline

Hours by paradigm
-----------------

One dataset dominates: PEERS (ds004395) holds most of the hours and tokens.
The nine Healthy Brain Network releases are the development group; NMT alone
is clinical routine EEG.

.. corpus-figure:: paradigm-hours

Licences travel with the data
-----------------------------

The collection has no licence of its own. Each bucket carries its dataset's
licence in its Zarr attributes; nothing is relicensed.

.. corpus-figure:: licence-hours

Held out, by design
-------------------

The corpus pretrains models that are then scored on OpenEEGBench, so the
conversion refused the benchmark's sources by id.

.. corpus-figure:: held-out

Who is in it
------------

.. figure:: /_static/corpus_paper/corpus_bubbles.png
   :alt: Share of datasets, subjects, hours and tokens per paradigm, and hours against mean channels per dataset
   :class: corpus-paper-img corpus-paper-wide
   :target: /_static/corpus_paper/corpus_bubbles.png

   One dataset, PEERS, holds 65% of the hours and 73% of the tokens; NMT and
   the nine Healthy Brain Network releases hold 63% of the subjects
   (paper Fig. 3).

2 From recording to store
=========================

EEGDash does the multi-dataset work: download, conversion and merge into the
Zarr store. braindecode and REVE take over from the store. Every step reports
what it dropped and why. What each block guarantees is written on it, not
hidden behind a hover (hover still highlights).

.. corpus-figure:: store-arch

.. corpus-figure:: sample-counted

.. figure:: /_static/corpus_paper/pipeline.png
   :alt: One recording followed through fetch, conversion and storage, with real EEG traces
   :class: corpus-paper-img
   :target: /_static/corpus_paper/pipeline.png

   Each recording is fetched as deposited, converted once with REVE's recipe
   and stored in a bucket that keeps its dataset's channel set and licence
   (paper Fig. 2, real traces of one example recording).

3 The model: REVE
=================

REVE is a masked autoencoder. Blocks of patches are hidden, the encoder reads
only what remains, and a light decoder rebuilds the raw EEG. The encoder's
embedding is what downstream models use. Hover or tap a block; drag the
channels and the masking; switch the encoder size; play the masking.

.. corpus-figure:: reve-arch

Training and results
--------------------

REVE-Base, retrained from scratch on the corpus: two seeds, 17 epochs, 23.5 h
on 16 A40 GPUs. The loss falls 3–4× in the first epoch, then halves again.

.. figure:: /_static/corpus_paper/training_loss.png
   :alt: Pretraining reconstruction loss for two seeds over 17 epochs, log scale
   :class: corpus-paper-img
   :target: /_static/corpus_paper/training_loss.png

   For both seeds, the pretraining loss falls 3–4× within the first epoch and
   halves again over the next 16 (paper Fig. 5).

.. corpus-figure:: task-deltas

Results in depth
----------------

Both ways the field scores a foundation model: frozen with a linear probe,
and fully fine-tuned. The corpus-trained encoder matches the released one
frozen, and trails it fine-tuned, exactly as the paper reports; that gap is
the honest price of 14,074 public hours against REVE's 61,415.

.. corpus-figure:: results

.. corpus-figure:: concept

.. figure:: /_static/corpus_paper/results_grid.png
   :alt: Chance-adjusted balanced accuracy per OpenEEGBench task for published, rerun, retrained and untrained models
   :class: corpus-paper-img corpus-paper-wide
   :target: /_static/corpus_paper/results_grid.png

   Frozen, the retrained encoder matches the released one within its
   two-seed spread (paper Fig. 6).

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

5 Usage
=======

Load the converted store, fetch the raw archives, or pretrain REVE yourself:
each in a few lines.

.. container:: corpus corpus-usage

   .. tab-set::

      .. tab-item:: Via EEGDash (official)

         .. code-block:: python

            from eegdash import EEGDashCorpus

            corpus = EEGDashCorpus("eegdash-corpus-v0", cache_dir="eegdash-cache")
            print(corpus.plan())
            corpus.download(n_jobs=16, n_datasets=4)
            print(corpus.verify(level="hash"))
            print(corpus.status())
            for rec in corpus.records():  # every recording, offline
                raw = rec.raw              # an MNE Raw, read on access

      .. tab-item:: Converted store (zarr, direct)

         Accept the dataset licences on Hugging Face, log in, then download
         all 3.6 TB or just the root and one bucket. Zarr 3 opens it directly.

         .. code-block:: bash

            hf auth login
            hf download EEGDash/eegdash-corpus-v0 --repo-type dataset \
                --local-dir eegdash-corpus-v0                     # everything, 3.6 TB
            hf download EEGDash/eegdash-corpus-v0 --repo-type dataset \
                --local-dir eegdash-corpus-v0 \
                --include "eegdash-corpus-v0.zarr/zarr.json" "eegdash-corpus-v0.zarr/0/**"  # root + bucket 0

         .. code-block:: python

            import zarr  # zarr >= 3

            root = zarr.open_group("eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
            b = root["0"]
            x = b["data"][0]  # (2000, C) float32, µV: one 10-s sample

      .. tab-item:: Raw datasets

         .. code-block:: python

            from eegdash import EEGDashCorpus

            corpus = EEGDashCorpus("eegdash-corpus-v0", cache_dir="eegdash-cache")
            corpus.download(n_jobs=16, n_datasets=4)

      .. tab-item:: Pretrain REVE

         From an empty machine to a pretrained encoder (the
         :ref:`tutorial <corpus-pretraining-reve>` has the multi-machine form):

         .. code-block:: bash

            git clone https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus
            python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
            pip install -r requirements-pretraining.txt
            git clone https://github.com/elouayas/reve_eeg.git ../reve_eeg
            bash patches/apply_patches.sh ../reve_eeg
            CKPT=/ckpt/reve-base-v0 bash pretrain.sh  # every GPU on this machine

In numbers
==========

.. corpus-figure:: kpis

.. raw:: html

   <div class="corpus"><div class="corpus-punch">
     <div class="corpus-punch-k">EEGDash Corpus v0</div>
     <div class="corpus-punch-big">
       <span class="corpus-punch-a">Converted once.<i>every dataset, one recipe</i></span>
       <span class="corpus-punch-b">Retrained.<i>frozen, it matches the released REVE</i></span>
     </div>
     <div class="corpus-share">
       <a href="https://x.com/intent/post?text=EEGDash%20Corpus%3A%20public%20EEG%20datasets%2C%20converted%20once%20into%20one%20Zarr%20store&url=https://eegdash.org/corpus/">Share on X</a>
       <a href="https://bsky.app/intent/compose?text=EEGDash%20Corpus%3A%20public%20EEG%20datasets%2C%20converted%20once%20into%20one%20Zarr%20store%20https://eegdash.org/corpus/">Share on Bluesky</a>
       <a href="https://www.linkedin.com/sharing/share-offsite/?url=https://eegdash.org/corpus/">Share on LinkedIn</a>
       <button type="button" class="corpus-share-copy">Copy link</button>
     </div>
   </div></div>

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

.. raw:: html

   <div class="corpus"><div class="corpus-band">
     <div class="corpus-band-row"><span><b>Built on</b> EEGDash · OpenNeuro · NEMAR · REVE · braindecode</span></div>
     <div class="corpus-band-row"><span>Text and figures: the corpus paper (MLESP 2026). Every dataset keeps its own licence (LICENSES.csv).</span></div>
     <div class="corpus-band-row"><a href="https://arxiv.org/abs/2611.06356">arXiv:2611.06356 — read the paper</a></div>
   </div></div>

.. toctree::
   :hidden:

   Introduction <introduction>
   EEGDash Corpus v0 <v0>
   Pretraining REVE <pretraining_reve>
