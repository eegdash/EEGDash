:og:description: EEGDash Corpus (MLESP 2026, arXiv:2611.06356): dataset selection, single-recipe Zarr v3 conversion, REVE retraining, and OpenEEGBench evaluation.

.. meta::
   :description: EEGDash Corpus (MLESP 2026, arXiv:2611.06356): dataset selection, single-recipe Zarr v3 conversion, REVE retraining, and OpenEEGBench evaluation.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-paper:

####################
EEGDash Corpus Paper
####################

.. container:: corpus corpus-hero

   .. rst-class:: corpus-kicker

   MLESP 2026 · with IEEE BIBM 2026

   .. rst-class:: corpus-display

   EEGDash Corpus: A Training-Ready Public Corpus for EEG Foundation Models

   .. rst-class:: corpus-authors

   Kuber Shahi¹ · Bruno Aristimunha²˒¹ · Arnaud Delorme¹

   .. rst-class:: corpus-affils

   ¹ Swartz Center for Computational Neuroscience, University of California
   San Diego, USA · ² Yneuro, Paris, France

   .. raw:: html

      <nav class="corpus-pills" aria-label="Paper links">
        <a class="corpus-pill-main" href="https://arxiv.org/abs/2611.06356">Read on arXiv</a>
        <a href="https://arxiv.org/pdf/2611.06356">PDF</a>
        <a href="https://github.com/eegdash/eegdash-corpus">Code</a>
        <a href="v0.html#corpus-download">Dataset (v0)</a>
        <a href="pretraining_reve.html">Reproduce REVE</a>
        <a href="#cite">Cite</a>
      </nav>

1. The corpus
=============

Every dataset REVE's paper and release card name is tracked with its licence
and status. |v0_datasets| are fetched through EEGDash from OpenNeuro and
NEMAR, checked against the archives, converted once with REVE's recipe and
merged into one Zarr store. The |not_redistributable| plus |excluded| others
are not in v0, each with its reason stated.

.. corpus-figure:: dataset-flow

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

2. From recording to store
==========================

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

3. The model: REVE
==================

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

.. _cite:

Cite
====

.. container:: corpus corpus-bib

   .. code-block:: bibtex

      @inproceedings{eegdash_corpus_v0,
        title     = {{EEGDash Corpus}: A Training-Ready Public Corpus for {EEG} Foundation Models},
        author    = {Shahi, Kuber and Aristimunha, Bruno and Delorme, Arnaud},
        booktitle = {7th International Workshop on Machine Learning for EEG Signal Processing
                     (MLESP 2026), with IEEE BIBM 2026},
        year      = {2026},
        note      = {arXiv:2611.06356. Dataset: EEGDash/eegdash-corpus-v0 on Hugging Face}
      }

Cite every dataset whose buckets you use as well: the release's
``LICENSES.csv`` and ``CITATION.bib`` key one entry per dataset.

.. raw:: html

   <div class="corpus"><div class="corpus-punch">
     <div class="corpus-punch-k">EEGDash Corpus · MLESP 2026</div>
     <div class="corpus-punch-big">
       <span class="corpus-punch-a">Converted once.<i>every dataset, one recipe</i></span>
       <span class="corpus-punch-b">Retrained.<i>frozen, it matches the released REVE</i></span>
     </div>
     <div class="corpus-share">
       <a href="https://x.com/intent/post?text=EEGDash%20Corpus%3A%20public%20EEG%20datasets%2C%20converted%20once%20into%20one%20Zarr%20store&url=https://eegdash.org/corpus/paper.html">Share on X</a>
       <a href="https://bsky.app/intent/compose?text=EEGDash%20Corpus%3A%20public%20EEG%20datasets%2C%20converted%20once%20into%20one%20Zarr%20store%20https://eegdash.org/corpus/paper.html">Share on Bluesky</a>
       <a href="https://www.linkedin.com/sharing/share-offsite/?url=https://eegdash.org/corpus/paper.html">Share on LinkedIn</a>
       <button type="button" class="corpus-share-copy" data-url="https://eegdash.org/corpus/paper.html">Copy link</button>
     </div>
   </div></div>

   <div class="corpus"><div class="corpus-band">
     <div class="corpus-band-row"><span><b>Built on</b> EEGDash · OpenNeuro · NEMAR · REVE · braindecode</span></div>
     <div class="corpus-band-row"><span>Text and figures: the corpus paper (MLESP 2026). Every dataset keeps its own licence (LICENSES.csv).</span></div>
     <div class="corpus-band-row"><a href="https://arxiv.org/abs/2611.06356">arXiv:2611.06356 — read the paper</a></div>
   </div></div>
