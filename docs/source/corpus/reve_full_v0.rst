:og:description: reve-full-v0 Corpus (Public + Private): reve-v0 plus the 11 datasets whose terms forbid redistributing a converted copy, built by each holder with EEGDash.

.. meta::
   :description: reve-full-v0 Corpus (Public + Private): reve-v0 plus the 11 datasets whose terms forbid redistributing a converted copy, built by each holder with EEGDash.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-reve-full-v0:

######################################
reve-full-v0 Corpus (Public + Private)
######################################

``eegdash-corpus-reve-full-v0`` is :ref:`reve-v0 <corpus-reve-v0>` plus 11 datasets whose
terms forbid passing on a converted copy: the 8 NEMAR datasets blocked by their licences (No
Derivatives, or none stated), TDBRAIN, the TUH EEG Corpus (TUEG) and I-CARE; HMS, the fourth
gated dataset, is not converted. 89 datasets,
1,190 buckets and 25,965,416 samples. Nothing of it is published, not even a file list: each
holder obtains the datasets under their terms, converts them with EEGDash and merges them onto
the downloaded reve-v0 store. Each holder is responsible for keeping every dataset's terms;
the converted store may not be passed on.

1. What it adds
===============

The 11 datasets, in the store's order, as EEGDash converts them: the first bucket each takes
after reve-v0's |v0_buckets|, its buckets, sessions and samples; for the three that each holder
brings as a BIDS tree, the files and size of that tree. These are the reve-full-v0 store's
own counts; the Introduction's rows for the datasets outside reve-v0 are catalogue or
earlier-conversion figures.

.. csv-table::
   :header: dataset, first bucket, buckets, sessions, samples, BIDS files, GB
   :widths: 22, 13, 11, 12, 14, 14, 14

   ``nm000118``, 758, 1, 9, 765, ,
   ``nm000135``, 759, 1, 45, "9,427", ,
   ``nm000140``, 760, 1, 28, "5,996", ,
   ``nm000144``, 761, 1, 18, "4,941", ,
   ``nm000169``, 762, 1, 8, "1,080", ,
   ``nm000188``, 763, 1, 30, 570, ,
   ``nm000189``, 764, 1, 20, 326, ,
   ``nm000231``, 765, 1, 192, 922, ,
   ``tdbrain-3.1``, 766, 1, "2,940", "38,726", "9,141", 19.56
   ``tueg-2.0.1``, 767, 203, "60,353", "9,195,142", "197,451", "1,678.73"
   ``icare-2.0``, 970, 220, "36,067", "11,741,133", "108,355", "1,693.67"
   **the 11**, , **432**, , "**20,999,028**", ,
   **with reve-v0's 758**, , "**1,190**", , "**25,965,416**", ,

2. Obtain the datasets
======================

Each from its holder, under its terms: the 8 blocked datasets from NEMAR, through EEGDash
(anyone may download them; their licences forbid redistributing a converted copy); TDBRAIN
V3.1 from Brainclinics, after its data use agreement; TUEG 2.0.1 from the Neural Engineering
Data Consortium (NEDC), after registration; I-CARE 2.0 from the Brain Data Science Platform
(BDSP), under its data use agreement.

3. Convert and merge
====================

The whole reve-v0 store first (:ref:`corpus-download`): the merge reads
``eegdash-corpus-reve-v0-manifest.csv`` beside the store and every bucket of it, and writes a
new store, never into reve-v0. One folder holds the 11 datasets, a local one as
``<name>-<version>``; ``gated.csv`` lists them in the store's order, with the licences of the
blocked ones. ``$TUEG_SRC`` and ``$ICARE_SRC`` are the release roots of the copies you hold
(TUEG's holds ``edf/``; I-CARE's holds ``training/``, and ``validation/`` and ``test/`` when
served). TUEG's tree links its EDF files; I-CARE's is written, as EDF from the WFDB records,
so it takes its size in the table again (1,693.67 GB). I-CARE's step needs EEGDash's ``icare`` extra
(``pip install "eegdash[icare] @ git+https://github.com/eegdash/EEGDash.git@3f8e689e"``).

.. code-block:: bash

   C=gated-cache TUEG_SRC=/path/to/tuh_eeg/v2.0.1 ICARE_SRC=/path/to/i-care-2.0
   TDBRAIN_SRC=/path/to/tdbrain-3.1    # TDBRAIN's BIDS tree as you downloaded it
   printf '%s\n' dataset_id,licence nm000118, nm000135,CC-BY-ND-4.0 nm000140,CC-BY-NC-ND-4.0 \
       nm000144,CC-BY-NC-ND-4.0 nm000169,CC-BY-NC-ND-4.0 nm000188,CC-BY-NC-ND-4.0 nm000189,CC-BY-NC-ND-4.0 \
       nm000231, tdbrain-3.1, tueg-2.0.1, icare-2.0, > gated.csv

   # the 8 blocked datasets, from NEMAR
   python -m eegdash.corpus download nm000118,nm000135,nm000140,nm000144,nm000169,nm000188,nm000189,nm000231 \
       --cache-dir $C
   # TUEG and I-CARE as BIDS trees; TDBRAIN, BIDS already, is linked in
   ln -s $TDBRAIN_SRC $C/tdbrain-3.1
   python -m eegdash.corpus bids tueg-2.0.1 --src $TUEG_SRC --cache-dir $C --json tueg-bids.json
   python -m eegdash.corpus bids icare-2.0 --src $ICARE_SRC --cache-dir $C --json icare-bids.json
   # each local dataset's file list, beside its folder, where verify reads it
   for d in tdbrain-3.1 tueg-2.0.1 icare-2.0; do
       python -m eegdash.corpus files $d --cache-dir $C --out $C/$d.files.csv
   done
   # check, plan, convert, then merge onto the whole reve-v0 store
   python -m eegdash.corpus verify gated.csv --cache-dir $C --level size
   python -m eegdash.corpus shards gated.csv --cache-dir $C --out parts/plan
   python -m eegdash.corpus convert gated.csv --cache-dir $C --out parts      # --shard k --n-shards n: one of n processes
   python -m eegdash.corpus merge gated.csv --cache-dir $C --out parts --name eegdash-corpus-reve-full-v0 --dest zarr \
       --base eegdash-cache/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr

The store is ``zarr/eegdash-corpus-reve-full-v0/eegdash-corpus-reve-full-v0.zarr``, with its
bucket and session tables beside it. The merge hard-links reve-v0's chunks (``--link hard``,
the default), so on the same file system it adds about the 11 datasets' size.

4. Three checks
===============

EEGDash's ``merge`` compares no count with an expected one, so a copy that lacks recordings
still merges and trains. Three checks against the table above:

1. After the BIDS step, the recordings kept and left out per dataset, in its ``--json``
   report. For TUEG: 65,816 kept and 3,856 left out, among them the recordings of TUAB and of
   TUEV's training subjects, held out for evaluation.
2. The files and size of each local dataset, as ``files`` prints them.
3. After the merge, the buckets, sessions and samples per dataset in
   ``eegdash-corpus-reve-full-v0-buckets.csv``.

A store that differs from the table keeps a name of its own.

5. Train
========

As on reve-v0 (:ref:`corpus-pretraining-reve`), with ``DATA`` the merged store.
