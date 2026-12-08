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

   .. rst-class:: corpus-authors

   Kuber Shahi¹ · Bruno Aristimunha²˒¹ · Arnaud Delorme¹

   .. rst-class:: corpus-affils

   ¹ Swartz Center for Computational Neuroscience, University of California
   San Diego, USA · ² Yneuro, Paris, France — the paper:
   `arXiv:2611.06356 <https://arxiv.org/abs/2611.06356>`__

   .. corpus-figure:: hero-wave

.. raw:: html

   <div class="corpus corpus-subwrap"><nav class="corpus-pills" aria-label="Corpus links">
     <a class="corpus-pill-main" href="v0.html#corpus-download">Download the corpus</a>
     <a href="https://arxiv.org/abs/2611.06356">Paper</a>
     <a href="https://github.com/eegdash/eegdash-corpus">Code</a>
     <a href="#cite">Cite</a>
   </nav></div>

Key Takeaways
=============

.. corpus-figure:: takeaways

Start in minutes
================

.. container:: corpus corpus-quick

   .. container:: corpus-qcard

      Download from Hugging Face, then open the Zarr store

      **Access.** A Hugging Face account that accepted the repository's terms, and a token
      on the machine that downloads (``hf auth login``).

      .. code-block:: bash

         hf download EEGDash/eegdash-corpus-v0 --repo-type dataset --local-dir eegdash-corpus-v0          # everything, 3.78 TB
         hf download EEGDash/eegdash-corpus-v0 --repo-type dataset --local-dir eegdash-corpus-v0 \
             --include "eegdash-corpus-v0.zarr/zarr.json"                                                  # the root
         hf download EEGDash/eegdash-corpus-v0 --repo-type dataset --local-dir eegdash-corpus-v0 \
             --include "eegdash-corpus-v0.zarr/0/**"                                                       # bucket 0

      .. code-block:: python

         import zarr  # zarr >= 3

         root = zarr.open_group("eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
         b = root["0"]
         x = b["data"][0]                            # (2000, C) float32, µV: one 10-s sample

:ref:`corpus-download` on the v0 page gives the details, with every licence.

1 The corpus
============

Every dataset REVE's paper and release card name is tracked with its licence
and status. |v0_datasets| are fetched through EEGDash from OpenNeuro and
NEMAR, checked against the archives, converted once with REVE's recipe and
merged into one Zarr store. The |not_redistributable| plus |excluded| others
are not in v0, each with its reason stated.

.. corpus-figure:: dataset-flow

.. corpus-figure:: pipeline

1.1 Hours by paradigm
---------------------

One dataset dominates: PEERS (ds004395) holds most of the hours and tokens.
The nine Healthy Brain Network releases are the development group; NMT alone
is clinical routine EEG.

.. corpus-figure:: paradigm-hours

More details: the :ref:`paradigm summary <corpus-paradigm-summary>` of the v0 page, with
hours, subjects and tokens per paradigm.

1.2 Licences travel with the data
---------------------------------

The collection has no licence of its own. Each bucket carries its dataset's
licence in its Zarr attributes; nothing is relicensed.

.. corpus-figure:: licence-hours

More details: the :ref:`v0 page's Download section <corpus-download>` lists every
licence of the release and ``LICENSES.csv``.

1.3 Held out, by design
-----------------------

The corpus pretrains models that are then scored on OpenEEGBench, so the
conversion refused the benchmark's sources by id.

.. corpus-figure:: held-out

1.4 Who is in it
----------------

.. figure:: /_static/corpus_paper/corpus_bubbles.png
   :alt: Share of datasets, subjects, hours and tokens per paradigm, and hours against mean channels per dataset
   :class: corpus-paper-img corpus-paper-wide
   :target: /_static/corpus_paper/corpus_bubbles.png

   One dataset, PEERS, holds 65% of the hours and 73% of the tokens; NMT and
   the nine Healthy Brain Network releases hold 63% of the subjects
   (paper Fig. 2).

More details: :ref:`corpus-v0` measures the store: hours, channels,
subjects, sampling rates, paradigms, recordings, ages and sex.

2 From recording to store
=========================

EEGDash fetches the datasets; the code of `eegdash/eegdash-corpus
<https://github.com/eegdash/eegdash-corpus>`__ converted them and merged them into the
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
   (paper Fig. 3, real traces of one example recording).

3 The model: REVE
=================

REVE is a masked autoencoder. Blocks of patches are hidden, the encoder reads
only what remains, and a light decoder rebuilds the raw EEG. The encoder's
embedding is what downstream models use. Hover or tap a block; drag the
channels and the masking; switch the encoder size; play the masking.

.. corpus-figure:: reve-arch

3.1 Training and results
------------------------

REVE-Base, retrained from scratch on the corpus: two seeds, 17 epochs each, seed 2
in 23.5 h on 16 A40 GPUs and seed 3 in 29.7 h on 16 V100 GPUs. The loss falls 3–4× in
the first epoch, then halves again.

.. figure:: /_static/corpus_paper/training_loss.png
   :alt: Pretraining reconstruction loss for two seeds over 17 epochs, log scale
   :class: corpus-paper-img
   :target: /_static/corpus_paper/training_loss.png

   For both seeds, the pretraining loss falls 3–4× within the first epoch and
   halves again over the next 16 (paper Fig. 5).

.. corpus-figure:: task-deltas

More details: :ref:`corpus-pretraining-reve` gives the paper's run times and
what a run writes.

3.2 Results in depth
--------------------

Both ways the field scores a foundation model: frozen with a linear probe,
and fully fine-tuned. The corpus-trained encoder matches the released one
frozen (0.331 against 0.333, within its two-seed spread), and trails it fine-tuned by 0.052, as the paper reports. Whether the
larger corpus (REVE's 61,415 hours against 14,075 public ones) or OpenEEGBench's
fine-tuning schedule accounts for that gap, the paper's data do not separate.

.. corpus-figure:: results

.. corpus-figure:: concept

.. figure:: /_static/corpus_paper/results_grid.png
   :alt: Chance-adjusted balanced accuracy per OpenEEGBench task for published, rerun, retrained and untrained models
   :class: corpus-paper-img corpus-paper-wide
   :target: /_static/corpus_paper/results_grid.png

   Frozen, the retrained encoder matches the released one within its
   two-seed spread (paper Fig. 6).

More details: :ref:`corpus-pretraining-reve` gives both scores, linear probe and
full fine-tuning, per task.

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

         - What the corpus is, its recipe, and why it exists
         - REVE's corpus as the starting point: |universe| datasets tracked, |v0_datasets| in v0
         - Three ways to get it: the converted store, every raw dataset, one raw dataset
         - How it was built and checked, and where each number comes from

         .. rst-class:: corpus-card-find

         What you will find: the corpus in numbers, the licence of every dataset tracked, and the table of all |universe| with the reason for each one not in v0.

      .. grid-item-card:: EEGDash Corpus v0
         :link: v0
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The release

         - |v0_datasets| datasets, |v0_hours| hours, |v0_subjects| subjects, measured in the Zarr store
         - The download: the store from Hugging Face, the raw datasets through EEGDash
         - |v0_positions| electrode positions in |v0_buckets| channel sets, in 2-D and 3-D
         - Hours, channels, subjects, rates, paradigms, recordings, ages and sex, licences, tokens, montages

         .. rst-class:: corpus-card-find

         What you will find: how to load the store and check its files, the charts of the store, and the table of its |v0_datasets| datasets.

      .. grid-item-card:: Pretraining REVE
         :link: pretraining_reve
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The tutorial

         - Download the converted store with ``download.sh``
         - Install REVE's trainer with the code repository's patches
         - Pretrain with ``pretrain.sh`` and the paper's settings
         - One machine, or 16 GPUs on 4 machines

         .. rst-class:: corpus-card-find

         What you will find: both scripts in full, what a run writes, the paper's run times, the two retrained encoders against the released REVE-Base on seven tasks, and every setting of the scripts.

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
   EEGDash Corpus reve-v0 <reve_v0>
   Pretraining REVE <pretraining_reve>
