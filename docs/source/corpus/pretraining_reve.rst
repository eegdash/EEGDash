:og:description: Pretraining REVE on EEGDash Corpus v0 in three steps: download the converted store, install, and pretrain with REVE's own trainer, using two scripts.

.. meta::
   :description: Pretraining REVE on EEGDash Corpus v0 in three steps: download the converted store, install, and pretrain with REVE's own trainer, using two scripts.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-pretraining-reve:

################
Pretraining REVE
################

This page pretrains the REVE foundation model from scratch on EEGDash Corpus v0, in three
steps: download the corpus, install, pretrain. The code repository `eegdash/eegdash-corpus
<https://github.com/eegdash/eegdash-corpus>`__ supplies the scripts and REVE patches.
The paper's runs used 16 GPUs on four machines. The same commands work on
one machine with fewer GPUs. The paper
(`arXiv:2611.06356 <https://arxiv.org/abs/2611.06356>`__) and the repository's README
hold the details this page leaves out.

**Before you start.** A Linux machine with NVIDIA GPUs and Python 3.11, about 4 TB of
free disk (the Hugging Face store is |v0_size|), and credentials for the chosen
download source.

1. Download the corpus
======================

Follow :ref:`the converted-store download instructions <corpus-download-converted>`
and set ``DATA`` to the local Zarr store. Use the full store for training and specify
the same build on every machine. Then clone the training scripts:

.. code-block:: bash

   git clone https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus

2. Install
==========

An environment with the packages training needs, and REVE's training code with the
repository's patches, which let it read the Zarr store:

.. code-block:: bash

   python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
   pip install -r requirements-pretraining.txt
   git clone https://github.com/elouayas/reve_eeg.git ../reve_eeg && git -C ../reve_eeg checkout 06a7059
   bash patches/apply_patches.sh ../reve_eeg

3. Pretrain REVE
================

.. code-block:: bash

   CKPT=/ckpt/reve-base-v0 bash pretrain.sh

On one machine this uses every GPU it has. The paper's runs used 16 GPUs: 4 machines
with 4 GPUs each. On several machines, run the same line once on each machine, with three
more variables:

.. code-block:: bash

   # on the first of 4 machines; the same line on the others with NODE_RANK=1, 2 and 3
   NNODES=4 NODE_RANK=0 MAIN_HOST=node01 \
       CKPT=/ckpt/reve-base-v0 bash pretrain.sh

- ``NNODES``: the number of machines, 4 here.
- ``NODE_RANK``: the index of the machine the line runs on, 0 on the first, then 1, 2 and 3.
- ``MAIN_HOST``: the name of the first machine, the one with ``NODE_RANK=0``; the others
  connect to it.

The GPUs of each machine are counted as on one machine, so 4 machines with 4 GPUs give
16 training processes. Every machine needs the same number of GPUs and must see the same
``DATA`` and ``CKPT`` folders; training starts once the line runs on all of them.

See `pretrain.sh
<https://github.com/eegdash/eegdash-corpus/blob/main/pretrain.sh>`__ for the
launcher and its call to ``train.sh``. Reusing the same ``CKPT`` resumes
the run from its last saved state.

4. What you get
===============

The pretrained encoder, ``$CKPT/run/encoder.pth``, and the loss of every epoch,
``$CKPT/run/loss.csv``. The paper trained REVE-Base twice this way (seeds 2 and 3), 17
epochs each on 16 GPUs across 4 machines: 23.5 hours on A40 GPUs and 29.7 hours on V100
GPUs.

The two encoders, scored on seven public OpenEEGBench tasks, against the released
REVE-Base (chance-adjusted balanced accuracy, 0 = chance; mean of the two runs):

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10 10 10

   * - **Linear probe**
     - PhysioNet-MI
     - BCIC-IV-2a
     - BCIC-2020-3
     - FACED
     - Mumtaz
     - Zyma
     - CHB-MIT
     - mean
   * - released REVE-Base
     - 0.377
     - 0.191
     - 0.088
     - 0.167
     - 0.681
     - 0.295
     - 0.529
     - **0.333**
   * - pretrained on the corpus
     - 0.373
     - 0.230
     - 0.095
     - 0.159
     - 0.694
     - 0.340
     - 0.423
     - **0.331**

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 10 10 10 10 10 10

   * - **Full fine-tuning**
     - PhysioNet-MI
     - BCIC-IV-2a
     - BCIC-2020-3
     - FACED
     - Mumtaz
     - Zyma
     - CHB-MIT
     - mean
   * - released REVE-Base
     - 0.436
     - 0.352
     - 0.041
     - 0.183
     - 0.675
     - 0.323
     - 0.264
     - **0.325**
   * - pretrained on the corpus
     - 0.379
     - 0.296
     - 0.041
     - 0.160
     - 0.667
     - 0.226
     - 0.144
     - **0.273**

The released model's scores are the OpenEEGBench leaderboard's; CHB-MIT, which the
leaderboard does not score, is the released weights run through the same scoring.

To use the encoder, convert it to braindecode's format with ``scripts/export_encoder.py``
from the code repository, then fine-tune it as in
:ref:`the REVE fine-tuning tutorial <sphx_glr_generated_auto_examples_tutorials_70_transfer_foundation_plot_75_finetune_reve.py>`.

5. Settings of the scripts
==========================

Set environment variables before each command. The release repository
documents the download options in `download.sh
<https://github.com/eegdash/eegdash-corpus/blob/main/download.sh>`__,
the distributed launch in `pretrain.sh
<https://github.com/eegdash/eegdash-corpus/blob/main/pretrain.sh>`__, and
the training defaults in `train.sh
<https://github.com/eegdash/eegdash-corpus/blob/main/train.sh>`__.

Training writes ``run/encoder.pth``, periodic ``run/encoder_epoch_<k>.pth``
snapshots, ``run/loss.csv``, and the resume state in ``states/$RUN/`` under
``$CKPT``.
