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

   EEGDash Corpus · Release v0

   .. rst-class:: corpus-display

   Training-ready public EEG for foundation models

   .. rst-class:: corpus-lead

   |v0_datasets| public datasets (|v0_hours| hours, |v0_subjects| subjects,
   |v0_tokens| tokens) from OpenNeuro and NEMAR, verified against the archives
   and converted once into one Zarr v3 store.

   .. corpus-figure:: hero-wave

   .. raw:: html

      <nav class="corpus-pills" aria-label="Corpus actions">
        <a class="corpus-pill-main" href="v0.html#corpus-download">Download Corpus v0</a>
        <a href="v0.html">Explore v0</a>
        <a href="pretraining_reve.html">Pretrain REVE</a>
        <a href="paper.html">Paper &amp; Results</a>
        <a href="https://github.com/eegdash/eegdash-corpus">Code</a>
      </nav>

At a glance
===========

.. corpus-figure:: takeaways

.. corpus-figure:: pipeline

Get started
===========

Open the converted Zarr v3 store directly, fetch raw BIDS archives through
:class:`~eegdash.corpus.EEGDashCorpus`, or pretrain REVE from scratch.
:ref:`corpus-download` gives full access and licence details.

.. container:: corpus corpus-usage

   .. tab-set::

      .. tab-item:: Converted store (Zarr v3)

         Accept the dataset terms on Hugging Face, log in, and download either
         one bucket to try immediately or the full |v0_size| release:

         .. code-block:: bash

            pip install -U huggingface_hub hf_xet zarr
            hf auth login
            # Root metadata + bucket 0 (omit --include for all 3.6 TB):
            hf download EEGDash/eegdash-corpus-v0 --repo-type dataset \
                --local-dir eegdash-corpus-v0 \
                --include "eegdash-corpus-v0.zarr/zarr.json" "eegdash-corpus-v0.zarr/0/**"

         .. code-block:: python

            import numpy as np
            import zarr  # zarr >= 3

            root = zarr.open_group("eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
            b = root["0"]
            x = b["data"][0]                            # (2000, C) float32, µV: one 10-s sample
            mean, sd = b["stats"][int(b["session"][0])] # its session's per-channel mean and SD
            z = np.clip((x - mean) / sd, -15, 15)       # REVE's normalisation, applied at load
            pos = b["positions"][:]                     # (C, 3), metres

      .. tab-item:: Raw datasets (EEGDashCorpus)

         Plan, download, verify, and read raw BIDS archives from OpenNeuro and
         NEMAR — for a subset of dataset ids, a custom CSV, or the full
         ``"eegdash-corpus-v0"`` release:

         .. code-block:: python

            from eegdash import EEGDashCorpus

            corpus = EEGDashCorpus(["ds004395", "nm000138"], cache_dir="eegdash-cache")
            print(corpus.plan())                     # files and bytes, from the catalogue
            corpus.download(n_jobs=8, n_datasets=2)  # resumable parallel download
            print(corpus.verify(level="hash"))       # size and checksum verification
            print(corpus.status())                   # offline summary from manifests
            for rec in corpus.records():             # every recording, offline
                raw = rec.raw                        # an MNE Raw, read on access

      .. tab-item:: Pretrain REVE

         End-to-end single-machine run with the tested release scripts (see
         :ref:`corpus-pretraining-reve` for multi-node 16-GPU settings):

         .. code-block:: bash

            git clone https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus

            # 1. Download the store in a dedicated HF client env (avoids Hub rate limits)
            python3.11 -m venv ../hf-env && source ../hf-env/bin/activate
            pip install -U huggingface_hub hf_xet && hf auth login
            bash download.sh /data && deactivate

            # 2. Install training dependencies and apply REVE's Zarr patches
            python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
            pip install -r requirements-pretraining.txt
            git clone https://github.com/elouayas/reve_eeg.git ../reve_eeg && git -C ../reve_eeg checkout 06a7059
            bash patches/apply_patches.sh ../reve_eeg

            # 3. Launch pretraining across all GPUs on this machine
            DATA=/data/eegdash-corpus-v0/eegdash-corpus-v0.zarr CKPT=/ckpt/reve-base-v0 bash pretrain.sh

Explore the corpus
==================

.. container:: corpus corpus-cards-wrap

   .. grid:: 1 1 2 2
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

         Definitions, provenance of each count, licence rules, and the full table of every tracked dataset with reasons for each exclusion.

      .. grid-item-card:: EEGDash Corpus v0
         :link: v0
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The release

         - |v0_datasets| datasets, |v0_hours| hours, |v0_subjects| subjects
         - |v0_positions| electrode positions in |v0_buckets| channel sets
         - Hours, channels, subjects, rates, paradigms, recordings, demographics, tokens, montages
         - Download, SHA-256 verification, and licence filtering

         .. rst-class:: corpus-card-find

         The converted Zarr store measured in full, interactive 2-D and 3-D electrode coverage maps, download instructions, and the v0 dataset table.

      .. grid-item-card:: Pretraining REVE
         :link: pretraining_reve
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The tutorial

         - Download the converted store reliably at scale
         - Install the environment and REVE's Zarr patches
         - Pretrain REVE with the paper's exact settings
         - Single machine or 16 GPUs across 4 machines

         .. rst-class:: corpus-card-find

         Three steps from an empty Linux machine to a pretrained encoder, with script listings, parameter tables, run times, and benchmark checks.

      .. grid-item-card:: EEGDash Corpus Paper
         :link: paper
         :link-type: doc
         :class-card: corpus-card

         .. rst-class:: corpus-card-label

         The paper

         - Dataset selection flow, paradigm shares, and held-out benchmarks
         - Single-recipe conversion from BIDS recording to Zarr v3 bucket
         - Interactive REVE masked-autoencoder explorer
         - OpenEEGBench linear-probe and fine-tuning evaluation & BibTeX

         .. rst-class:: corpus-card-find

         The MLESP 2026 paper (`arXiv:2611.06356`), interactive architecture and pipeline figures, training curves, per-task scores, and citation details.

Tracked datasets
================

.. corpus-figure:: kpis

.. raw:: html

   <div class="corpus"><div class="corpus-band">
     <div class="corpus-band-row"><span><b>Built on</b> EEGDash · OpenNeuro · NEMAR · REVE · braindecode</span></div>
     <div class="corpus-band-row"><span>Every dataset keeps its own licence (LICENSES.csv). Cite each dataset you use alongside the corpus paper.</span></div>
     <div class="corpus-band-row"><a href="paper.html">EEGDash Corpus Paper</a><span>·</span><a href="paper.html#cite">Cite (BibTeX)</a><span>·</span><a href="https://arxiv.org/abs/2611.06356">arXiv:2611.06356</a></div>
   </div></div>

.. toctree::
   :hidden:

   Introduction <introduction>
   EEGDash Corpus v0 <v0>
   Pretraining REVE <pretraining_reve>
   EEGDash Corpus Paper <paper>
