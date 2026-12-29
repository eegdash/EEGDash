:og:description: Pretraining REVE on eegdash-corpus-reve-v0 with braindecode and EEGDash in three steps: install one environment, download the converted store through EEGDash, and pretrain, using two scripts.

.. meta::
   :description: Pretraining REVE on eegdash-corpus-reve-v0 with braindecode and EEGDash in three steps: install one environment, download the converted store through EEGDash, and pretrain, using two scripts.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-pretraining-reve:

################
Pretraining REVE
################

.. corpus-component:: opener
   :eyebrow: Tutorial · REVE from scratch
   :lede: The REVE foundation model pretrained on eegdash-corpus-reve-v0 with braindecode and EEGDash, using two scripts.

.. corpus-component:: stats

   16, GPUs, "the baseline's run: 4 machines × 4 V100"
   17, epochs, "seed 1, as many epochs as the paper"
   26.2 h, to pretrain, "26 h 15 min on 16 GPUs"
   0.354, linear probe, "mean of seven tasks; released REVE-Base 0.333"
   0.275, full fine-tuning, "mean of seven tasks; released REVE-Base 0.325"

This page pretrains the REVE foundation model from scratch on
:ref:`eegdash-corpus-reve-v0 <corpus-reve-v0>`, in three steps: install, download the corpus,
pretrain. The two scripts it uses, ``download.sh`` and ``pretrain.sh``, come from the code
repository `eegdash/eegdash-corpus <https://github.com/eegdash/eegdash-corpus>`__ and are
shown in full below. Training is braindecode's REVE encoder and block masks, EEGDash's
reader of the store, and the repository's masked-autoencoder loop (``training/``), with the
baseline's settings; the baseline used 16 GPUs on 4 machines, and the same commands work on
one machine with fewer GPUs, only slower: gradients are accumulated to the baseline's 16-GPU
batch, so the learning rate stays. The repository's README holds the details this page leaves
out.

.. corpus-component:: steps

   install, Install, "one environment: torch 2.10, braindecode and EEGDash", pip install -r requirements-training.txt
   download, Download, "the store and its three tables, |v0_download|, once the datasets' licences are accepted", ACCEPT_LICENCES=1 bash download.sh /data
   train, Pretrain, "REVE-Base from scratch, 17 epochs, on every GPU of one machine or several", DATA=... CKPT=... bash pretrain.sh
   score, Score, "linear probe and full fine-tuning on seven OpenEEGBench tasks"

.. admonition:: Before you start

   A Linux machine with NVIDIA GPUs and Python 3.11, and about 4 TB of free disk (the
   download is |v0_download|); no account. Where there is no ``python3.11`` command, any
   Python 3.11 does in its place in the ``venv`` line below, a conda environment's
   ``python`` for instance.

1. Install
==========

.. corpus-component:: opener
   :eyebrow: Step 1 · Install
   :lede: The code repository and one environment, for the download and the training.

The code repository, then one Python environment beside it with what the download and the
training need: torch 2.10 (built for CUDA 12.6) and the development versions of braindecode
and EEGDash. Everything on this page goes side by side into the folder you start in, so pick
one outside a small home directory:

.. code-block:: bash

   git clone https://github.com/eegdash/eegdash-corpus.git && cd eegdash-corpus
   python3.11 -m venv ../reve-env && source ../reve-env/bin/activate
   pip install -r requirements-training.txt --extra-index-url https://download.pytorch.org/whl/cu126

2. Download the corpus
======================

.. corpus-component:: opener
   :eyebrow: Step 2 · Download
   :lede: The store and its three tables, |v0_download|, through EEGDash.

In the same environment:

.. code-block:: bash

   bash download.sh /data                       # prints the datasets' licence terms and stops
   ACCEPT_LICENCES=1 bash download.sh /data     # accepts them and downloads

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
   # Needs EEGDash's development version, which requirements-training.txt installs (README, Quick start). The corpus has no
   # licence of its own: each dataset keeps its own, and ACCEPT_LICENCES=1 accepts them. After an interruption, run the
   # same line again: a file already there with the listed size (and SHA-256, with VERIFY=hash) is skipped.
   set -euo pipefail
   # The download needs no maths threads. On a many-core login node, torch's OpenMP and scipy's OpenBLAS, imported through
   # EEGDash, each starting a thread per core can stall the imports for hours; one each, unless set already.
   export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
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

**On a Slurm cluster**, the repository's ``pretrain.sbatch`` starts these lines as one job:
one task per machine, each running ``pretrain.sh`` with its index. Set its ``#SBATCH`` lines
for your site (an account, a partition, the GPU option), then, from the repository's folder:

.. code-block:: bash

   DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 sbatch pretrain.sbatch

Settings go after the script name (``sbatch pretrain.sbatch data.num_workers=16``).
``download.sh`` needs no GPU and runs for hours: a CPU job suits it
(``sbatch --wrap 'ACCEPT_LICENCES=1 bash download.sh /data'``), as does the install where login
nodes allow no heavy work.

**Fewer GPUs.** Each GPU takes batches of the same size, and every optimiser step averages
the gradients of 16 batches, as on the baseline's 16 GPUs: with fewer GPUs, each accumulates
16 / GPUs batches before a step (``trainer.reference_gpus``). Every step then reads the same
16 batches as on 16 GPUs, at the same learning rate and with the same steps per epoch, only
slower: an epoch took about 1.5 h on 16 V100, so about four times that on 4 (an estimate, not
measured). The number of GPUs must divide 16.

**Saving and resuming.** A state is saved at the end of every epoch only: a run stopped
before its first epoch ends saves nothing, so give a job a time limit longer than one epoch.
To try the setup in minutes, train on one small dataset with smaller batches:
``bash pretrain.sh data.datasets=nm000138 data.tokens=160 trainer.epochs=1`` (AlexMI, 1.1 h; at
the default batch size it would make less than one step). Run the same
line again after an interruption, with the same ``CKPT``, ``SEED``, settings and **number of
GPUs**: the run continues after its last saved epoch. Another number of GPUs is refused, since
it would change which GPU reads which windows.

``pretrain.sh``:

.. code-block:: bash

   #!/bin/bash
   # Pretrain REVE-Base from scratch on eegdash-corpus-reve-v0 with training/ (braindecode and EEGDash) and the baseline's
   # settings, configs/reve-base.yaml (17 epochs, peak learning rate 2.4e-4, global batch 300 (REVE's term; 16 x 300 /
   # channels samples per GPU), betas 0.9 and 0.95; the first three are the paper's too).
   #
   #   DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh
   #
   # One machine: every GPU it has is used (GPUS=2 uses two). Several machines (the baseline: 16 GPUs on 4 machines): run
   # the same line once on each machine, with the number of machines, this machine's index and the first machine's name:
   #
   #   NNODES=4 NODE_RANK=0 MAIN_HOST=node01 DATA=... CKPT=... bash pretrain.sh     # on node01; NODE_RANK=1, 2, 3 on the others
   #
   # SEED (default 1) seeds the weights and the batch order. Any other setting of configs/reve-base.yaml is a key=value
   # after the command (bash pretrain.sh trainer.mixed_precision=bf16 data.num_workers=16). Run again with the same CKPT,
   # SEED, settings and number of GPUs, it continues after the last saved epoch. It writes $CKPT/run/encoder.pth (the pretrained encoder)
   # and $CKPT/run/loss.csv.
   set -euo pipefail
   cd "$(dirname "$0")"
   : "${DATA:?set DATA to the eegdash-corpus-reve-v0.zarr store (download.sh prints it)}"
   : "${CKPT:?set CKPT to a directory for the checkpoints}"

   GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}                    # the GPUs of this machine
   NNODES=${NNODES:-1}
   NPROC=$((NNODES * GPUS))                                  # processes over all machines, one per GPU
   ARGS=(--num_processes "$NPROC" --num_machines "$NNODES")
   if [ "$NPROC" -gt 1 ]; then ARGS+=(--multi_gpu); fi       # stated, not left to a saved `accelerate config`
   if [ "$NNODES" -gt 1 ]; then                              # where the machines find each other
     : "${MAIN_HOST:?several machines: set MAIN_HOST to the name of the first machine}"
     : "${NODE_RANK:?several machines: set NODE_RANK to the index of this machine, 0 on the first}"
     ARGS+=(--machine_rank "$NODE_RANK" --main_process_ip "$MAIN_HOST" --main_process_port 29500)
   fi
   exec accelerate launch "${ARGS[@]}" -m training.train --config configs/reve-base.yaml \
       data.path="$DATA" out="$CKPT" run=run seed="${SEED:-1}" "$@"

4. What you get
===============

.. corpus-component:: opener
   :eyebrow: Step 4 · Score
   :lede: The pretrained encoder, and how it scores on seven OpenEEGBench tasks.

The pretrained encoder in two forms, ``$CKPT/run/encoder/`` (braindecode's, which
``REVE.from_pretrained`` loads) and ``$CKPT/run/encoder.pth`` (REVE's own key layout), and
``$CKPT/run/loss.csv``, the loss of every step. The baseline is REVE-Base pretrained once this
way on eegdash-corpus-reve-v0: seed 1, 17 epochs, 16 V100 GPUs (4 machines × 4), 26 h 15 min,
torch 2.10, optimiser betas 0.9 and 0.95, 36 data-loading workers per GPU.

The encoder, scored on seven public OpenEEGBench tasks, against the released REVE-Base
(chance-adjusted balanced accuracy, 0 = chance; one pretraining seed, the mean of 3 scoring
seeds):

.. corpus-component:: score-grid
   :caption: Linear probe. The mean row is computed over the seven tasks.

   task, released REVE-Base, pretrained on reve-v0
   PhysioNet-MI, 0.377, 0.423
   BCIC-IV-2a, 0.191, 0.231
   BCIC-2020-3, 0.088, 0.095
   FACED, 0.167, 0.173
   Mumtaz, 0.681, 0.717
   Zyma, 0.295, 0.234
   CHB-MIT, 0.529, 0.606

.. corpus-component:: score-grid
   :caption: Full fine-tuning. The mean row is computed over the seven tasks.

   task, released REVE-Base, pretrained on reve-v0
   PhysioNet-MI, 0.436, 0.401
   BCIC-IV-2a, 0.352, 0.313
   BCIC-2020-3, 0.041, 0.057
   FACED, 0.183, 0.170
   Mumtaz, 0.675, 0.621
   Zyma, 0.323, 0.218
   CHB-MIT, 0.264, 0.144

The released model's scores are the OpenEEGBench leaderboard's; CHB-MIT, which the
leaderboard does not score, is the released weights run through the same scoring. With a
linear probe the encoder is above the released model on six of the seven tasks (0.312 against
0.300 without CHB-MIT, the task whose probe varies most between scoring seeds); fine-tuned,
below it on six. The same settings trained with REVE's own code scored 0.317 with
a linear probe and 0.280 fine-tuned; the paper's two runs, on the corpus it released,
averaged 0.331 with a linear probe and 0.273 fine-tuned.

To use the encoder, load ``$CKPT/run/encoder/`` with braindecode's ``REVE.from_pretrained``
and fine-tune it as in
:ref:`the REVE fine-tuning tutorial <sphx_glr_generated_auto_examples_tutorials_70_transfer_foundation_plot_75_finetune_reve.py>`.
The repository's ``evaluation/`` scores it on OpenEEGBench as above.

5. Settings of the scripts
==========================

.. corpus-component:: opener
   :eyebrow: Reference · Settings
   :lede: Every setting of ``download.sh`` and ``pretrain.sh``, and the training settings most often changed.

``download.sh`` takes one argument, the target directory; the other settings of both scripts
are environment variables written before the command, as ``DATA`` and ``CKPT`` are above.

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

   DATA=<store> CKPT=<directory> bash pretrain.sh [key=value ...]

.. corpus-component:: table
   :wrap: meaning

   setting, default, meaning
   ``DATA``, required, "The store, ``…/eegdash-corpus-reve-v0.zarr``; ``download.sh`` prints the path."
   ``CKPT``, required, "The directory the run writes to, in ``$CKPT/run/``. Run again with the same one, the same ``SEED``, the same settings and the same number of GPUs, the run continues after its last saved epoch."
   ``SEED``, ``1``, Seeds the weights and the batch order. The baseline used 1.
   ``GPUS``, all of the machine's, "The number of GPUs to use on each machine. Fewer than the machine has: the first ones, or those ``CUDA_VISIBLE_DEVICES`` names."
   ``NNODES``, ``1``, The number of machines.
   ``NODE_RANK``, required when ``NNODES`` > 1, "The index of the machine the line runs on, 0 on the first."
   ``MAIN_HOST``, required when ``NNODES`` > 1, The name of the first machine; the others connect to it.

5.3 Training settings
---------------------

.. code-block:: bash

   DATA=<store> CKPT=<directory> bash pretrain.sh trainer.mixed_precision=bf16 data.num_workers=16

Every other setting is a key of the repository's ``configs/reve-base.yaml``, which holds the
baseline's values (but 8 workers, not 36, and a snapshot every 5 epochs, not 2) and says on
each line where they come from; write it after the command as
``key=value``. Those most often changed:

.. corpus-component:: table
   :wrap: meaning

   setting, default, meaning
   ``trainer.epochs``, ``17``, The number of epochs; 17 is the paper's and the baseline's.
   ``optimizer.lr``, ``2.4e-4``, The peak learning rate.
   ``optimizer.betas``, "``[0.9,0.95]``", "StableAdamW's two betas, the baseline's; ``[0.92,0.999]`` is REVE's own default."
   ``data.tokens``, ``4800``, "Channel-windows per batch on each GPU: a batch holds 4800 ÷ channels samples (REVE's batch size 300, × 16)."
   ``data.num_workers``, ``8``, Data-loading workers per GPU; the baseline's 26 h 15 min used 36.
   ``trainer.mixed_precision``, ``fp16``, "``fp16`` runs on every recent NVIDIA GPU; ``bf16`` on those that support it (A100, H100)."
   ``data.exclude``, none, "Dataset ids left out of training (``data.exclude=ds004395,nm000338``)."
   ``data.datasets``, all, "Only these dataset ids (``data.datasets=ds005510``): a short trial run."
   ``trainer.encoder_every``, ``5``, "Saves a snapshot of the encoder, ``encoder_epoch_<k>.pth`` and ``encoder_epoch_<k>/``, every so many epochs; ``0`` turns it off."
   ``trainer.keep_states``, ``5``, The number of epoch states kept to continue from.

A run writes under ``$CKPT/run/``: ``encoder/`` and ``encoder.pth`` (the pretrained encoder,
at the end), ``encoder_epoch_<k>/`` and ``encoder_epoch_<k>.pth`` (the snapshots),
``loss.csv`` (epoch, step, loss and learning rate, one row per step), ``config.yaml`` (the
settings used) and ``states/epoch_<k>`` (the newest epoch states, to continue from).
