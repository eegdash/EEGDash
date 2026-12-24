:html_theme.sidebar_secondary.remove: true
:og:description: EEGDash Corpus: a training-ready collection of public EEG datasets for pretraining EEG foundation models. Release reve-v0, its datasets, licences and download.

.. meta::
   :description: EEGDash Corpus: a training-ready collection of public EEG datasets for pretraining EEG foundation models. Release reve-v0, its datasets, licences and download.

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

   Kuber Shahi · Bruno Aristimunha · Arnaud Delorme

   .. rst-class:: corpus-affils

   Swartz Center for Computational Neuroscience, University of California
   San Diego, USA ·
   `arXiv:2611.06356 <https://arxiv.org/abs/2611.06356>`__

   .. corpus-figure:: hero-wave

.. raw:: html

   <div class="corpus corpus-subwrap"><nav class="corpus-pills" aria-label="Corpus links">
     <a class="corpus-pill-main" href="reve_v0.html#corpus-download">Download the corpus</a>
     <a href="https://arxiv.org/abs/2611.06356">Paper</a>
     <a href="https://github.com/eegdash/eegdash-corpus">Code</a>
     <a href="#cite">Cite</a>
   </nav></div>

The :doc:`EEGDash catalog </dataset_summary>` indexes recordings from many
archives. The EEGDash Python package searches that index and loads data.
The Corpus is a separate, versioned selection of EEG recordings prepared
for training. New catalog entries do not change an existing release.

Check each source license and cite the underlying studies as well as
the release you used.

.. note::

   The paper used ``eegdash-corpus-v0``. The paper's results, on that corpus, stand.
   For ``eegdash-corpus-reve-v0`` we converted those 77 datasets again and
   added Zhou2016 (``nm000115``). See :ref:`corpus-pretraining-reve` for the
   results of retraining REVE on this release.

Key Takeaways
=============

.. corpus-figure:: takeaways

Start in minutes
================

.. container:: corpus corpus-quick

   .. container:: corpus-qcard

      Download with EEGDash, then open the Zarr store

      **Access.** No account: the store is public, and a download asks to accept the
      datasets' licences (``accept_licences=True``).

      .. code-block:: bash

         pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@62c26f9d"

      .. code-block:: python

         from eegdash import EEGDashCorpus

         corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
         corpus.download_zarr(datasets=["nm000138"], accept_licences=True)
         # corpus.download_zarr(accept_licences=True)                          # everything, 3.75 TB
         meta = corpus.open_zarr()                     # eegdash-cache/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr

:ref:`corpus-download` on the reve-v0 page gives the details, with every licence.

1 The corpus
============

Every dataset REVE's paper and release card name is tracked with its licence
and status. |v0_datasets| are fetched through EEGDash from OpenNeuro and
NEMAR, checked against the archives, converted by EEGDash with REVE's recipe
and merged into one Zarr store, reve-v0. The |not_redistributable| plus
|excluded| others are not in reve-v0, each with its reason stated.

.. corpus-figure:: dataset-flow

.. corpus-figure:: pipeline

1.1 Hours by paradigm
---------------------

One dataset dominates: PEERS (ds004395) holds most of the hours and tokens.
The nine Healthy Brain Network releases are the development group; NMT alone
is clinical routine EEG.

.. corpus-figure:: paradigm-hours

More details: the :ref:`paradigm summary <corpus-paradigm-summary>` of the reve-v0 page, with
hours, subjects and tokens per paradigm.

1.2 Licences travel with the data
---------------------------------

The collection has no licence of its own. Each bucket carries its dataset's
licence in its Zarr attributes; nothing is relicensed.

.. corpus-figure:: licence-hours

More details: the :ref:`reve-v0 page's Download section <corpus-download>` lists every
licence of the store.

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

More details: :ref:`corpus-reve-v0` measures the store: hours, channels,
subjects, sampling rates, paradigms, recordings, ages and sex.

2 From recording to store
=========================

EEGDash fetches the datasets, converts them and merges them into the Zarr store;
braindecode and REVE take over from the store, with the scripts of `eegdash/eegdash-corpus
<https://github.com/eegdash/eegdash-corpus>`__. Every step reports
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

In the paper, REVE-Base, retrained from scratch on the corpus: two seeds, 17 epochs each, seed 2
in 23.5 h on 16 A40 GPUs and seed 3 in 29.7 h on 16 V100 GPUs. The loss falls 3–4× in
the first epoch, then halves again.

.. figure:: /_static/corpus_paper/training_loss.png
   :alt: Pretraining reconstruction loss for two seeds over 17 epochs, log scale
   :class: corpus-paper-img
   :target: /_static/corpus_paper/training_loss.png

   For both seeds, the pretraining loss falls 3–4× within the first epoch and
   halves again over the next 16 (paper Fig. 5).

.. corpus-figure:: task-deltas

More details: :ref:`corpus-pretraining-reve` pretrains REVE on reve-v0 and
says what a run writes.

3.2 Results in depth
--------------------

Both ways the field scores a foundation model: frozen with a linear probe,
and fully fine-tuned. In the paper, the corpus-trained encoder matches the
released one frozen (0.331 against 0.333, within its two-seed spread), and
trails it fine-tuned by 0.052 (0.273 against 0.325). Whether the larger corpus
(REVE's 61,415 hours against the paper's 14,075 public ones; reve-v0, converted
again with fixes and with duplicated recordings removed, holds 13,854, fewer hours for one dataset more)
or OpenEEGBench's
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
full fine-tuning, per task, for REVE-Base retrained on reve-v0.

The four pages
==============

.. container:: corpus corpus-cards-wrap

   .. grid:: 1 1 2 2
      :gutter: 4

      .. grid-item-card:: Introduction
         :link: introduction
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The corpus

         - What the corpus is, its recipe, and why it exists
         - REVE's corpus as the starting point: |universe| datasets tracked, |v0_datasets| in reve-v0
         - How to get it with EEGDash: the converted store, every raw dataset, one raw dataset
         - How it was built and checked, and where each number comes from

         .. rst-class:: corpus-card-find

         What you will find: the corpus in numbers, the licence of every dataset tracked, and the table of all |universe| with the reason for each one not in reve-v0.

      .. grid-item-card:: reve-v0 Corpus (Public)
         :link: reve_v0
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The public store

         - |v0_datasets| datasets, |v0_hours| hours, |v0_subjects| subjects, measured in the Zarr store
         - The download through EEGDash, from one dataset to the whole store (|v0_download|)
         - Loading, with REVE's normalisation, and a PyTorch ``Dataset`` for your own model
         - Hours, channels, subjects, rates, paradigms, recordings, ages and sex, licences, tokens, montages

         .. rst-class:: corpus-card-find

         What you will find: how to download, check and load the store, the charts of the store, and the table of its |v0_datasets| datasets.

      .. grid-item-card:: reve-full-v0 Corpus (Public + Private)
         :link: reve_full_v0
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The holder's corpus

         - reve-v0 plus the 11 datasets that may not be redistributed and are converted (HMS, the 12th, is not): 89 datasets, 1,190 buckets
         - Each holder obtains them under their terms; nothing of it is published
         - Converted and merged onto reve-v0 with EEGDash's commands
         - Three checks against the expected buckets, sessions and samples

         .. rst-class:: corpus-card-find

         What you will find: the 11 datasets with their buckets, sessions and samples, the commands from the raw data to the merged corpus, and the checks.

      .. grid-item-card:: Pretraining REVE
         :link: pretraining_reve
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The tutorial

         - Download the converted store with ``download.sh``, through EEGDash
         - Install REVE's trainer with the code repository's patches
         - Pretrain with ``pretrain.sh`` and the baseline's settings
         - One machine, or 16 GPUs on 4 machines

         .. rst-class:: corpus-card-find

         What you will find: both scripts in full, what a run writes, the baseline's run time, the encoder retrained on reve-v0 against the released REVE-Base on seven tasks, and every setting of the scripts.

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
        note      = {arXiv:2611.06356. Dataset: eegdash-corpus-reve-v0, served through EEGDash (\url{https://eegdash.org/corpus/reve_v0.html})}
      }

Cite every dataset whose buckets you use as well: ``corpus/LICENSES.csv`` and
``CITATION.bib`` of the code repository key one entry per dataset.

.. raw:: html

   <div class="corpus"><div class="corpus-punch">
     <div class="corpus-punch-k">eegdash-corpus-reve-v0</div>
     <div class="corpus-punch-big">
       <span class="corpus-punch-a">Converted once.<i>every dataset, one recipe</i></span>
       <span class="corpus-punch-b">Retrained.<i>in the paper, frozen, it matches the released REVE</i></span>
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
   reve-v0 Corpus (Public) <reve_v0>
   reve-full-v0 Corpus (Public + Private) <reve_full_v0>
   Pretraining REVE <pretraining_reve>
