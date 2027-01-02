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
gated dataset, is not converted. Nothing of it is published, not even a file list: each
holder obtains the datasets under their terms, converts them with EEGDash and merges them onto
the downloaded reve-v0 corpus.

.. corpus-component:: stats

   89, datasets, "|v0_datasets| public + 11 private"
   "72,363", hours, "|v0_hours| public + 58,509 private"
   10.84 B, tokens per epoch, "25,965,416 samples in 1,190 buckets"
   6.62 TB, corpus size, "|v0_download| public + 2.87 TB private"

.. corpus-component:: flow
   :lanes: private=Not redistributable · each holder builds, public=Public · downloaded
   :caption: How reve-full-v0 is built: the 11 datasets converted by each holder, merged onto the downloaded reve-v0.

   lane, icon, title, detail
   private, download, Obtain TUEG and I-CARE, from NEDC and BDSP
   private, convert, BIDS conversion, TUEG and I-CARE as BIDS trees
   private, data, "+ 8 blocked, TDBRAIN", "from NEMAR; TDBRAIN is BIDS already"
   private, convert, Zarr conversion, "11 datasets, 432 buckets"
   public, download, Download reve-v0, "78 datasets, 758 buckets, Zarr"
   join, merge, Merge, "onto reve-v0, into a new corpus"
   join, data, eegdash-corpus-reve-full-v0, "89 datasets, 1,190 buckets"

.. important::

   Each holder is responsible for keeping every dataset's terms; the converted corpus may not
   be passed on.

1. What it adds
===============

.. corpus-component:: opener
   :eyebrow: 01 · Data
   :lede: Eleven datasets, in the corpus's order, with the reve-full-v0 corpus's own counts.

As EEGDash converts them: the first bucket each takes after reve-v0's |v0_buckets|, its
buckets, sessions and samples, and its size in the Zarr corpus (corpus GB); for the three that
each holder brings as a BIDS tree, the files and size of that tree (BIDS files, BIDS GB). The
Introduction's rows for the datasets outside reve-v0 are catalogue or
earlier-conversion figures.

.. corpus-component:: table
   :group: group
   :foot: 2
   :caption: The 11 datasets added to reve-v0, in the corpus's order.

   dataset, first bucket, buckets, sessions, samples, BIDS files, BIDS GB, corpus GB, group
   ``nm000118``, 758, 1, 9, 765, , , 0.04, blocked on NEMAR
   ``nm000135``, 759, 1, 45, "9,427", , , 0.20, blocked on NEMAR
   ``nm000140``, 760, 1, 28, "5,996", , , 0.53, blocked on NEMAR
   ``nm000144``, 761, 1, 18, "4,941", , , 1.00, blocked on NEMAR
   ``nm000169``, 762, 1, 8, "1,080", , , 0.06, blocked on NEMAR
   ``nm000188``, 763, 1, 30, 570, , , 0.06, blocked on NEMAR
   ``nm000189``, 764, 1, 20, 326, , , 0.02, blocked on NEMAR
   ``nm000231``, 765, 1, 192, 922, , , 0.20, blocked on NEMAR
   ``tdbrain-3.1``, 766, 1, "2,940", "38,726", "9,141", 19.56, 6.80, gated
   ``tueg-2.0.1``, 767, 203, "60,353", "9,195,142", "197,451", "1,678.73", "1,305.60", gated
   ``icare-2.0``, 970, 220, "36,067", "11,741,133", "108,355", "1,693.67", "1,554.58", gated
   **the 11**, , **432**, , "**20,999,028**", , , "**2,869.09**",
   **with reve-v0's 758**, , "**1,190**", , "**25,965,416**", , , "**6,620.78**",

2. Obtain the datasets
======================

.. corpus-component:: opener
   :eyebrow: 02 · Obtain
   :lede: Each from its holder, under its terms.

The 8 blocked datasets from NEMAR, through EEGDash (anyone may download them; their licences
forbid redistributing a converted copy); TDBRAIN V3.1 from Brainclinics, after its data use
agreement; TUEG 2.0.1 from the Neural Engineering Data Consortium (NEDC), after registration;
I-CARE 2.0 from the Brain Data Science Platform (BDSP), under its data use agreement.

3. Convert and merge
====================

.. corpus-component:: opener
   :eyebrow: 03 · Build
   :lede: As in the flow above: BIDS trees, then Zarr buckets, then the merge onto reve-v0.

All three steps run in one shell, with one folder (``$C``) that holds the 11 datasets, a local
one as ``<name>-<version>``.

3.1 BIDS conversion
-------------------

TUEG and I-CARE become BIDS trees; TDBRAIN, BIDS already, is linked in. ``$TUEG_SRC`` and
``$ICARE_SRC`` are the release roots of the copies you hold (TUEG's holds ``edf/``; I-CARE's
holds ``training/``, and ``validation/`` and ``test/`` when served). TUEG's tree only links the
EDF files you hold; I-CARE's is written anew, as EDF from the WFDB records, so it needs its full
size on disk again (1,693.67 GB). I-CARE's step needs EEGDash's ``icare`` extra
(``pip install "eegdash[icare] @ git+https://github.com/eegdash/EEGDash.git@62c26f9d"``).
BDSP's I-CARE 2.0 training release names 346 EEG recordings twice (the same bytes under two
record names), and both are converted: ``verify`` (3.2) reports them as a ``TWINS`` line and lists
the pairs under ``twins`` in its ``--json`` report; until BDSP says which name to keep, drop one of each.

.. code-block:: bash

   C=gated-cache TUEG_SRC=/path/to/tuh_eeg/v2.0.1 ICARE_SRC=/path/to/i-care-2.0
   TDBRAIN_SRC=/path/to/tdbrain-3.1    # TDBRAIN's BIDS tree as you downloaded it
   mkdir -p $C && ln -s $TDBRAIN_SRC $C/tdbrain-3.1
   python -m eegdash.corpus bids tueg-2.0.1 --src $TUEG_SRC --cache-dir $C --json tueg-bids.json
   python -m eegdash.corpus bids icare-2.0 --src $ICARE_SRC --cache-dir $C --json icare-bids.json

3.2 Zarr conversion
-------------------

The 8 blocked datasets come from NEMAR, then all 11 are checked and converted into buckets.
``gated.csv`` lists them in the corpus's order, with the licences of the blocked ones.

.. code-block:: bash

   printf '%s\n' dataset_id,licence nm000118, nm000135,CC-BY-ND-4.0 nm000140,CC-BY-NC-ND-4.0 \
       nm000144,CC-BY-NC-ND-4.0 nm000169,CC-BY-NC-ND-4.0 nm000188,CC-BY-NC-ND-4.0 nm000189,CC-BY-NC-ND-4.0 \
       nm000231, tdbrain-3.1, tueg-2.0.1, icare-2.0, > gated.csv
   # the 8 blocked datasets, from NEMAR
   python -m eegdash.corpus download nm000118,nm000135,nm000140,nm000144,nm000169,nm000188,nm000189,nm000231 \
       --cache-dir $C
   # each local dataset's file list, beside its folder, where verify reads it
   for d in tdbrain-3.1 tueg-2.0.1 icare-2.0; do
       python -m eegdash.corpus files $d --cache-dir $C --out $C/$d.files.csv
   done
   # check, plan, convert
   python -m eegdash.corpus verify gated.csv --cache-dir $C --level size
   python -m eegdash.corpus shards gated.csv --cache-dir $C --out parts/plan
   python -m eegdash.corpus convert gated.csv --cache-dir $C --out parts      # --shard k --n-shards n: one of n processes

3.3 Merge onto reve-v0
----------------------

The whole reve-v0 corpus first (:ref:`corpus-download`): the merge reads
``eegdash-corpus-reve-v0-manifest.csv`` beside it and every bucket of it, and writes a new
corpus, never into reve-v0.

.. code-block:: bash

   python -m eegdash.corpus merge gated.csv --cache-dir $C --out parts --name eegdash-corpus-reve-full-v0 --dest zarr \
       --base eegdash-cache/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr

The merged corpus is ``zarr/eegdash-corpus-reve-full-v0/eegdash-corpus-reve-full-v0.zarr``, with
its bucket and session tables beside it. The merge hard-links reve-v0's chunks (``--link hard``,
the default), so on the same file system it adds about the 11 datasets' size (corpus GB).

4. Three checks
===============

.. corpus-component:: opener
   :eyebrow: 04 · Check
   :lede: A copy that lacks recordings still merges and trains; three checks catch it.

EEGDash's ``merge`` compares no count with an expected one. Three checks against the table
above:

1. After the BIDS conversion, the recordings kept and left out per dataset, in its ``--json``
   report. For TUEG: 65,816 kept and 3,856 left out, among them the recordings of TUAB and of
   TUEV's training subjects, held out for evaluation.
2. The files and size of each local dataset, as ``files`` prints them.
3. After the merge, the buckets, sessions and samples per dataset in
   ``eegdash-corpus-reve-full-v0-buckets.csv``.

.. note::

   A corpus that differs from the table keeps a name of its own.

5. Train
========

.. corpus-component:: opener
   :eyebrow: 05 · Train
   :lede: The merged corpus in place of reve-v0's.

As on reve-v0 (:ref:`corpus-pretraining-reve`), with ``DATA`` the merged corpus.
