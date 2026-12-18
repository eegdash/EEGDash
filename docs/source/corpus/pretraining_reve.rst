:og:description: Pretraining REVE on eegdash-corpus-reve-v0 in three steps: download the converted store through EEGDash, install, and pretrain with REVE's own trainer, using two scripts.

.. meta::
   :description: Pretraining REVE on eegdash-corpus-reve-v0 in three steps: download the converted store through EEGDash, install, and pretrain with REVE's own trainer, using two scripts.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-pretraining-reve:

################
Pretraining REVE
################

.. corpus-component:: opener
   :eyebrow: Tutorial · REVE from scratch
   :lede: The REVE foundation model pretrained on eegdash-corpus-reve-v0 with two scripts and REVE's own trainer.

.. corpus-component:: stats

   16, GPUs, "the baseline's run: 4 machines × 4 V100"
   17, epochs, "seed 1, as many epochs as the paper"
   28.7 h, to pretrain, "28 h 42 min on 16 GPUs"
   0.317, linear probe, "mean of seven tasks; released REVE-Base 0.333"
   0.280, full fine-tuning, "mean of seven tasks; released REVE-Base 0.325"

This page pretrains the REVE foundation model from scratch on
:ref:`eegdash-corpus-reve-v0 <corpus-reve-v0>`, in three steps: download the corpus,
install, pretrain. The two scripts it uses, ``download.sh`` and ``pretrain.sh``, come from
the code repository `eegdash/eegdash-corpus <https://github.com/eegdash/eegdash-corpus/tree/reve-eeg-route>`__
and are shown in full below. They run REVE's own training code with the baseline's settings,
whose run used 16 GPUs on 4 machines; the same commands work on one machine with fewer GPUs,
only slower. The repository's README holds the details this page leaves out.

.. corpus-component:: steps

   install, Install, "EEGDash for the download; torch 2.10 and REVE's patched trainer for training", bash patches/apply_patches.sh ../reve_eeg
   download, Download, "the store and its three tables, |v0_download|, once the datasets' licences are accepted", ACCEPT_LICENCES=1 bash download.sh /data
   train, Pretrain, "REVE-Base from scratch, 17 epochs, on every GPU of one machine or several", DATA=... CKPT=... bash pretrain.sh
   score, Score, "linear probe and full fine-tuning on seven OpenEEGBench tasks"

.. admonition:: Before you start

   A Linux machine with NVIDIA GPUs and Python 3.11, and about 4 TB of free disk (the
   download is |v0_download|); no account. Where there is no ``python3.11`` command, any
   Python 3.11 does in its place in the two ``venv`` lines below, a conda environment's
   ``python`` for instance.

1. Download the corpus
======================

.. corpus-component:: opener
   :eyebrow: Step 1 · Download
   :lede: The store and its three tables, |v0_download|, through EEGDash.

The code repository first (at the tag ``reve-eeg-route``, the code this page describes),
then EEGDash's development version in a Python environment of its own (it brings its own
dependencies, braindecode and MNE among them, apart from the training environment's pins),
then the download. Everything on this page goes side by side
into the folder you start in, so pick one outside a small home directory:

.. code-block:: bash

   git clone --branch reve-eeg-route https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus
   python3.11 -m venv ../eegdash-env && source ../eegdash-env/bin/activate
   pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@62c26f9d"
   bash download.sh /data                       # prints the datasets' licence terms and stops
   ACCEPT_LICENCES=1 bash download.sh /data     # accepts them and downloads
   deactivate

The corpus has no licence of its own: each dataset keeps its own (|v0_licences|), and
``download.sh`` prints their terms and downloads nothing until ``ACCEPT_LICENCES=1`` accepts
them. It then fetches the store and its three tables into
``/data/eegdash-corpus-reve-v0`` and prints the path the last step takes. The download runs
for hours, so start it where it survives a logout (``tmux``, ``screen`` or a job); run
again after an interruption, it goes on where it stopped. ``VERIFY=hash`` checks each
file's SHA-256 against the file list as well as its size; ``JOBS=16`` fetches 16 files at a
time.

``download.sh``:

.. code-block:: bash

   #!/bin/bash
   # Download eegdash-corpus-reve-v0, the converted Zarr store and its three tables (3.75 TB, 45,261 files), through EEGDash.
   #
   #   bash download.sh /data                                          # prints the datasets' licence terms, downloads nothing
   #   ACCEPT_LICENCES=1 bash download.sh /data                        # -> /data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
   #   ACCEPT_LICENCES=1 VERIFY=hash JOBS=32 bash download.sh /data    # checks size and SHA-256; 32 files at a time
   #
   # Needs EEGDash's development version, in an environment of its own (README, Quick start, step 1). The corpus has no
   # licence of its own: each dataset keeps its own, and ACCEPT_LICENCES=1 accepts them. After an interruption, run the
   # same line again: a file already there with the listed size (and SHA-256, with VERIFY=hash) is skipped.
   set -euo pipefail
   OUT=${1:?usage: bash download.sh <a directory with 4 TB free>}
   DEST=$OUT/eegdash-corpus-reve-v0

   python - "$DEST" "$OUT" << 'PY'
   import os, sys
   from eegdash import EEGDashCorpus
   from eegdash.corpus import LicenceTermsNotAccepted

   corpus = EEGDashCorpus.from_server("eegdash-corpus-reve-v0")
   try:
       report = corpus.download_zarr(sys.argv[1], accept_licences=os.environ.get("ACCEPT_LICENCES") == "1",
                                     verify=os.environ.get("VERIFY", "size"), n_jobs=int(os.environ.get("JOBS", 8)))
   except LicenceTermsNotAccepted as terms:
       sys.exit(f"{terms}\nTo accept them and download: ACCEPT_LICENCES=1 bash download.sh {sys.argv[2]}")
   print(f"{report.downloaded} files downloaded, {report.skipped} already there")
   PY
   echo "DATA=$DEST/eegdash-corpus-reve-v0.zarr"

2. Install
==========

.. corpus-component:: opener
   :eyebrow: Step 2 · Install
   :lede: torch 2.10 and REVE's training code, patched to read the Zarr store.

A second environment with the packages training needs (torch 2.10, built for CUDA 12.6),
and REVE's training code with the repository's patches, which let it read the Zarr store:

.. code-block:: bash

   python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
   pip install -r requirements-pretraining.txt --extra-index-url https://download.pytorch.org/whl/cu126
   git clone https://github.com/elouayas/reve_eeg.git ../reve_eeg && git -C ../reve_eeg checkout 06a7059
   bash patches/apply_patches.sh ../reve_eeg

3. Pretrain REVE
================

.. corpus-component:: opener
   :eyebrow: Step 3 · Pretrain
   :lede: One line on one machine; the same line on each machine of several.

.. code-block:: bash

   DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh

On one machine this uses every GPU it has. The baseline used 16 GPUs: 4 machines with 4
GPUs each. On several machines, run the same line once on each machine, with three more
variables:

.. code-block:: bash

   # on the first of 4 machines; the same line on the others with NODE_RANK=1, 2 and 3
   NNODES=4 NODE_RANK=0 MAIN_HOST=node01 \
       DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh

- ``NNODES``: the number of machines, 4 here.
- ``NODE_RANK``: the index of the machine the line runs on, 0 on the first, then 1, 2 and 3.
- ``MAIN_HOST``: the name of the first machine, the one with ``NODE_RANK=0``; the others
  connect to it.

The GPUs of each machine are counted as on one machine, so 4 machines with 4 GPUs give
16 training processes. Every machine needs the same number of GPUs and must see the same
``DATA`` and ``CKPT`` folders; training starts once the line runs on all of them.

``pretrain.sh``:

.. code-block:: bash

   #!/bin/bash
   # Pretrain REVE-Base from scratch on eegdash-corpus-reve-v0 with the baseline's settings (17 epochs, peak learning rate
   # 2.4e-4, global batch 300 (REVE's term; 16 x 300 / channels samples per GPU), betas 0.9 and 0.95; the first three are the paper's too), with REVE's own trainer (reve_eeg) patched to read the Zarr store.
   #
   #   DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh
   #
   # One machine: every GPU it has is used. Several machines (the paper: 16 GPUs on 4 machines): run the same line once
   # on each machine, with the number of machines, this machine's index and the first machine's name:
   #
   #   NNODES=4 NODE_RANK=0 MAIN_HOST=node01 DATA=... CKPT=... bash pretrain.sh     # on node01; NODE_RANK=1, 2, 3 on the others
   #
   # REVE's patched code is expected beside this repository (../reve_eeg, as the Quick start clones it); REVE_EEG names
   # another place. Run again with the same CKPT and SEED, it continues after the last saved epoch. It writes $CKPT/run/encoder.pth (the
   # pretrained encoder) and $CKPT/run/loss.csv. Every other setting (SEED, EPOCHS, ENCODER=small, WORKERS,
   # MIXED_PRECISION, ...) is train.sh's, which this script calls: its header lists them.
   set -euo pipefail
   HERE=$(cd "$(dirname "$0")" && pwd)
   : "${DATA:?set DATA to the eegdash-corpus-reve-v0.zarr store (download.sh prints it)}"
   : "${CKPT:?set CKPT to a directory for the checkpoints}"
   export DATA CKPT SEED=${SEED:-1} REVE_EEG=${REVE_EEG:-$(dirname "$HERE")/reve_eeg}   # REVE's code: beside this repository unless REVE_EEG says otherwise
   export RUN=${RUN:-reve-base-reve-v0-seed$SEED}

   grep -q "PATCH 8" "$REVE_EEG/src/utils/data_loading.py" 2> /dev/null || {
     echo "no patched reve_eeg at $REVE_EEG: clone it at 06a7059 and run patches/apply_patches.sh (README, Quick start)" >&2; exit 1; }

   GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}                    # the GPUs of this machine; fewer than it has: also set CUDA_VISIBLE_DEVICES
   export NNODES=${NNODES:-1}
   export NPROC=$((NNODES * GPUS))                           # processes over all machines, one per GPU
   if [ "$NNODES" -gt 1 ]; then                              # where the machines find each other
     : "${MAIN_HOST:?several machines: set MAIN_HOST to the name of the first machine}"
     : "${NODE_RANK:?several machines: set NODE_RANK to the index of this machine, 0 on the first}"
     export ACCELERATE_ARGS="--machine_rank $NODE_RANK --main_process_ip $MAIN_HOST --main_process_port 29500"
   fi
   if [ -d "$CKPT/states/$RUN/last" ]; then export RESUME=True; fi
   bash "$HERE/train.sh"

4. What you get
===============

.. corpus-component:: opener
   :eyebrow: Step 4 · Score
   :lede: The pretrained encoder, and how it scores on seven OpenEEGBench tasks.

The pretrained encoder, ``$CKPT/run/encoder.pth``, and the loss of every epoch,
``$CKPT/run/loss.csv``. The baseline is REVE-Base pretrained once this way on
eegdash-corpus-reve-v0: seed 1, 17 epochs, 16 V100 GPUs (4 machines × 4), 28 h 42 min,
torch 2.10, optimiser betas 0.9 and 0.95.

The encoder, scored on seven public OpenEEGBench tasks, against the released REVE-Base
(chance-adjusted balanced accuracy, 0 = chance; one pretraining seed, mean of 3 scoring
seeds):

.. corpus-component:: score-grid
   :caption: Linear probe. The mean row is computed over the seven tasks.

   task, released REVE-Base, pretrained on reve-v0
   PhysioNet-MI, 0.377, 0.391
   BCIC-IV-2a, 0.191, 0.247
   BCIC-2020-3, 0.088, 0.081
   FACED, 0.167, 0.178
   Mumtaz, 0.681, 0.692
   Zyma, 0.295, 0.269
   CHB-MIT, 0.529, 0.363

.. corpus-component:: score-grid
   :caption: Full fine-tuning. The mean row is computed over the seven tasks.

   task, released REVE-Base, pretrained on reve-v0
   PhysioNet-MI, 0.436, 0.374
   BCIC-IV-2a, 0.352, 0.322
   BCIC-2020-3, 0.041, 0.046
   FACED, 0.183, 0.166
   Mumtaz, 0.675, 0.705
   Zyma, 0.323, 0.127
   CHB-MIT, 0.264, 0.222

The released model's scores are the OpenEEGBench leaderboard's; CHB-MIT, which the
leaderboard does not score, is the released weights run through the same scoring. The
paper's two runs, on the corpus it released, averaged 0.331 with a linear probe and 0.273
fine-tuned.

To use the encoder, convert it to braindecode's format with ``evaluation/export_encoder.py``
from the code repository, which needs braindecode (not in ``requirements-pretraining.txt``;
the repository's full ``requirements.txt`` has it). Then fine-tune it as in
:ref:`the REVE fine-tuning tutorial <sphx_glr_generated_auto_examples_tutorials_70_transfer_foundation_plot_75_finetune_reve.py>`.

5. Settings of the scripts
==========================

.. corpus-component:: opener
   :eyebrow: Reference · Settings
   :lede: Every setting of ``download.sh``, ``pretrain.sh`` and ``train.sh``.

Every setting is an environment variable written before the command, as ``DATA`` and
``CKPT`` are above; ``download.sh`` also takes one argument, the target directory.

5.1 ``download.sh``
-------------------

.. code-block:: bash

   ACCEPT_LICENCES=1 bash download.sh <directory>

.. corpus-component:: table
   :wrap: meaning

   setting, default, meaning
   ``<directory>``, required, "The one argument: a directory with 4 TB free. The store lands in ``<directory>/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr``, its three tables beside it."
   ``ACCEPT_LICENCES``, unset, "``1`` accepts the datasets' licences and downloads; otherwise the script prints the terms and the line to run, downloads nothing and exits with an error."
   ``VERIFY``, ``size``, "How a file already there, and each download, is checked against the file list: ``size``, or ``hash`` (size and SHA-256)."
   ``JOBS``, ``8``, The number of files downloaded at a time.

5.2 ``pretrain.sh``
-------------------

.. code-block:: bash

   DATA=<store> CKPT=<directory> bash pretrain.sh

.. corpus-component:: table
   :wrap: meaning

   setting, default, meaning
   ``DATA``, required, "The store, ``…/eegdash-corpus-reve-v0.zarr``; ``download.sh`` prints the path."
   ``CKPT``, required, "The directory the run writes to. Run again with the same one and the same ``SEED``, the run continues after its last saved epoch."
   ``SEED``, ``1``, Seeds the weights and the batch order. The baseline used 1.
   ``RUN``, ``reve-base-reve-v0-seed$SEED``, The run's name: it names the saved states under ``$CKPT/states/``.
   ``REVE_EEG``, ``../reve_eeg``, "The patched checkout of REVE's code, by default beside this repository."
   ``GPUS``, all of the machine's, "The number of GPUs to use on each machine. It sets only the process count: REVE's code sizes its sampler and learning-rate schedule from the GPUs it sees, so to use fewer than the machine has, also set ``CUDA_VISIBLE_DEVICES`` to that many (``GPUS=2 CUDA_VISIBLE_DEVICES=0,1``)."
   ``NNODES``, ``1``, The number of machines.
   ``NODE_RANK``, required when ``NNODES`` > 1, "The index of the machine the line runs on, 0 on the first."
   ``MAIN_HOST``, required when ``NNODES`` > 1, The name of the first machine; the others connect to it.

5.3 ``train.sh``
----------------

.. code-block:: bash

   DATA=<store> RUN=<name> CKPT=<directory> REVE_EEG=<checkout> SEED=<n> bash train.sh

``pretrain.sh`` calls ``train.sh``, the script that launches REVE's trainer, and passes
these settings on; they can be set on the ``pretrain.sh`` line too. Called by itself,
``train.sh`` needs ``DATA``, ``RUN``, ``CKPT``, ``REVE_EEG`` and ``SEED``, and takes
``NNODES`` (default 1) and ``NPROC``, the number of processes over all machines
(default 1); with fewer than every GPU of a machine, set ``CUDA_VISIBLE_DEVICES`` as
for ``GPUS``.

.. corpus-component:: table
   :wrap: meaning

   setting, default, meaning
   ``EPOCHS``, ``17``, The number of epochs; 17 is the paper's and the baseline's.
   ``ENCODER``, ``base``, "The model size, one of the encoder configurations of REVE's code: ``base`` (the paper's), ``tiny``, ``small`` or ``large``."
   ``LR``, ``2.4e-4``, The peak learning rate.
   ``BETAS``, "``0.9,0.95``", "StableAdamW's two betas, the baseline's; ``0.92,0.999`` is REVE's own default."
   ``BS``, ``300``, REVE's batch-size setting: a batch holds 16 × ``BS`` ÷ channels samples on each GPU.
   ``WORKERS``, ``8``, Data-loading workers per GPU; the baseline's 28 h 42 min used 36.
   ``MIXED_PRECISION``, ``fp16``, "``fp16`` runs on every recent NVIDIA GPU; ``bf16`` on those that support it (A100, H100)."
   ``EXCLUDE_DATASETS``, none, "Dataset ids left out of training, separated by commas (``EXCLUDE_DATASETS=ds004395,nm000338``)."
   ``REVE_ENCODER_EVERY``, ``5``, "Saves a snapshot of the encoder, ``encoder_epoch_<k>.pth``, every so many epochs; ``0`` turns it off."
   ``RESUME``, ``False``, ``True`` continues from the last saved state in ``$CKPT``. ``pretrain.sh`` sets it when that state exists.
   ``ACCELERATE_ARGS``, none, Extra flags for ``accelerate launch``. ``pretrain.sh`` sets them on several machines.

A run writes under ``$CKPT``: ``run/encoder.pth`` (the pretrained encoder, at the end),
``run/encoder_epoch_<k>.pth`` (the snapshots), ``run/loss.csv`` (one row per epoch) and
``states/$RUN/`` (the newest epoch states, at most five, and ``last``, to continue from).
