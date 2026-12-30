:og:description: reve-v0 Corpus (Public): 78 public EEG datasets converted by EEGDash into one Zarr store on EEGDash's public bucket, how to download, load and train on it, and its charts.

.. meta::
   :description: reve-v0 Corpus (Public): 78 public EEG datasets converted by EEGDash into one Zarr store on EEGDash's public bucket, how to download, load and train on it, and its charts.

.. include:: /_static/corpus_generated/numbers.inc

.. _corpus-reve-v0:

#######################
reve-v0 Corpus (Public)
#######################

``eegdash-corpus-reve-v0`` is |v0_datasets| public EEG datasets from OpenNeuro and NEMAR,
converted by EEGDash with REVE's recipe into one Zarr store and served from EEGDash's
public bucket (``s3://eegdash-public/corpora/eegdash-corpus-reve-v0/``). Every number on
this page is measured in the converted store, as of |synced|.

.. corpus-component:: stats

   |v0_datasets|, datasets, OpenNeuro and NEMAR
   |v0_hours|, hours, "|recipe_window| s samples at |recipe_sfreq| Hz"
   |v0_tokens|, tokens per epoch, "|v0_samples| samples in |v0_buckets| buckets"
   |v0_download|, to download, "|v0_files| files, no account"

1. In numbers
=============

.. corpus-component:: opener
   :eyebrow: 01 · The store
   :lede: One Zarr store, every sample in the same format, its tables beside it.

.. corpus-figure:: v0-kpis

.. corpus-component:: table
   :wrap: value, detail
   :caption: The store's format, from the recipe recorded in its root attributes.

   the store, value, detail
   format, Zarr v3, ``eegdash-corpus-reve-v0.zarr``
   recipe, ``reve`` version 1, "``eegdash/corpora/reve-v1.json``, recorded in the store's root attributes"
   samples, |v0_samples|, "|recipe_window| seconds at |recipe_sfreq| Hz (|recipe_points| points)"
   values, float32 microvolts, not normalised
   band-pass, |recipe_band| Hz, "|v0_capped_band| Hz for the |v0_capped| datasets recorded at |v0_capped_rates| Hz"
   stored beside the samples, statistics and positions, "each session's per-channel mean and standard deviation; the electrode positions in metres"
   buckets, |v0_buckets|, one dataset and one exact channel set each
   tokens per epoch, |v0_tokens|,
   tables beside the store, three, "``eegdash-corpus-reve-v0-buckets.csv`` (one row per bucket), ``eegdash-corpus-reve-v0-manifest.csv`` (one row per session), ``eegdash-corpus-reve-v0-licences.csv``"

.. _corpus-download:

2. Download
===========

.. corpus-component:: opener
   :eyebrow: 02 · Get it
   :lede: No account and no token: install EEGDash, accept the datasets' licences, download, open.

.. corpus-component:: steps

   install, Install, "EEGDash's development version, Python 3.11 or newer"
   licence, Accept the licences, "each dataset keeps its own; no file of the store is fetched without ``accept_licences=True``"
   download, Download, "the whole store or some datasets, buckets or licences; resumes when run again", corpus.download_zarr(accept_licences=True)
   data, Open, "the store's root attributes, then any bucket", meta = corpus.open_zarr()

The corpus table,
:download:`eegdash-corpus-reve-v0.csv </_static/corpus_generated/eegdash-corpus-reve-v0.csv>`,
lists the |v0_datasets| datasets, one row each: the dataset id, EEGDash's id for it, the
name, paradigm and archive, subjects, sessions, hours, mean channel count, native sampling
rate, the size of the raw copy (``raw_GB``) and of the dataset's files in the store
(``zarr_GB``), licence
and the terms it sets. It ships with EEGDash: ``EEGDashCorpus("eegdash-corpus-reve-v0")``
reads it offline.

**Install.** EEGDash's development version, which has the corpus code (not yet on PyPI),
on Python 3.11 or newer; it brings zarr (3.1 or newer), NumPy and PyTorch, through
braindecode. :ref:`installation` gives the other ways to install EEGDash.

.. code-block:: bash

   pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@62c26f9d"

.. important::

   **Access.** No account and no token: the store is public. The corpus has no licence of its
   own: each dataset keeps its own, and nothing is relicensed (|v0_licences|). A download reads
   the corpus record and its file list but fetches no file of the store until
   ``accept_licences=True`` is passed; without it, ``LicenceTermsNotAccepted`` gives the terms
   of what would be downloaded: the licences it holds, with how many datasets each, and what
   using them together means (credit for the CC-BY datasets; non-commercial use, share-alike
   or the GPL's terms when a dataset under such a licence is included).

**A first try: one small dataset.** AlexMI (``nm000138``, motor imagery, 44 MB in one
bucket). The file list gives every file's size and SHA-256, with the bucket, dataset and
licence of the files inside a bucket; the store's root ``zarr.json`` and the three tables
come with every subset.

.. code-block:: python

   from eegdash import EEGDashCorpus

   corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
   files = corpus.zarr_file_list(datasets=["nm000138"])
   print(len(files.files), files.total_bytes)        # 16 49441492: its bucket, the root and the three tables
   corpus.download_zarr(datasets=["nm000138"], accept_licences=True)

.. _the-converted-store:

**The whole store**, |v0_download| in |v0_files| files, or the buckets of some datasets,
buckets or licences:

.. code-block:: python

   corpus.download_zarr(accept_licences=True)                          # everything, 3.75 TB
   corpus.download_zarr(buckets=[0, 1], accept_licences=True)
   corpus.download_zarr(licences=["CC0-1.0", "CC-BY-4.0"], accept_licences=True)
   corpus.download_zarr(licence_tier="commercial", accept_licences=True)   # 76 of the 78 datasets

``licence_tier="commercial"`` selects by use, in place of ``licences=``: it keeps the datasets
under CC0-1.0, CC-BY-4.0 and CC-BY-SA-4.0, 76 of the 78 datasets, 44,677 of the 45,261 files;
GPL-3.0 is kept out by choice, for its copyleft terms. Without it, every licence is kept.
It is a convenience filter, not access control: every dataset keeps its own licence, and
the store's root ``zarr.json`` and the tables beside it still name all 78 datasets, so read
a store downloaded with a tier with the same tier, ``meta.dataset(licence_tier="commercial")``.

**From the command line**, the same download with the same options:

.. code-block:: bash

   python -m eegdash.corpus download-zarr eegdash-corpus-reve-v0 --cache-dir eegdash-cache --datasets nm000138 --accept-licences
   python -m eegdash.corpus download-zarr eegdash-corpus-reve-v0 --cache-dir eegdash-cache --licence-tier commercial --accept-licences

Without ``--accept-licences`` it prints the terms and downloads nothing; ``--buckets`` and
``--licences`` take comma-separated lists, ``--dest`` another folder and ``--level hash``
the SHA-256 check below.

The files go to ``<cache_dir>/eegdash-corpus-reve-v0/``: the store in
``eegdash-corpus-reve-v0.zarr`` and the tables beside it. A file already there with its
listed size is skipped, so a download that stopped resumes when run again. A downloaded
file is kept only once it passes the same check; after trying every file, a failure raises
one ``OSError`` that names the failed files.

.. tip::

   For the whole store, start it where it survives a logout (``tmux``, ``screen`` or a job).

**Integrity.** ``verify="hash"`` checks every file, already there or downloaded, against
its SHA-256 as well as its size. The file list, `eegdash-corpus-reve-v0-files.csv
<https://eegdash-public.s3.us-east-2.amazonaws.com/corpora/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0-files.csv>`__
(the corpus record names it), covers every file of the store and the three tables beside it;
its own SHA-256 is |v0_files_sha256|.

.. code-block:: python

   corpus.download_zarr(verify="hash", accept_licences=True)          # sizes and SHA-256

**Train.** :ref:`corpus-pretraining-reve` pretrains REVE on the store in three steps:
install, download, pretrain.

3. Load
=======

.. corpus-component:: opener
   :eyebrow: 03 · Read it
   :lede: The store's description, then one bucket, normalised at load as REVE does.

``open_zarr()`` reads the store's root attributes: its datasets, licences, buckets and
sample count, which describe the whole store whatever part of it was downloaded. A bucket
holds ``data`` (N, 2000, C), float32 microvolts at 200 Hz; ``session`` (N,), the session of
each sample; ``stats`` (S, 2, C), each session's per-channel mean and standard deviation;
and ``positions`` (C, 3), in metres.

.. code-block:: python

   import numpy as np
   import zarr

   meta = corpus.open_zarr()                     # eegdash-cache/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
   print(len(meta.datasets), meta.n_samples, meta.licences["nm000138"])   # 78 4966388 CC-BY-SA-4.0
   bucket = meta.buckets(datasets=["nm000138"])[0]["bucket"]
   b = zarr.open_group(meta.path, mode="r")[str(bucket)]
   print(b.attrs["dataset"], b.attrs["licence"], len(b.attrs["channels"]))
   x = b["data"][0]                              # (2000, C) float32, µV: one 10-s sample
   mean, sd = b["stats"][int(b["session"][0])]   # its session's per-channel mean and SD
   z = np.clip((x - mean) / np.where(sd > 1e-6, sd, np.inf), -15, 15)   # REVE's normalisation, applied at load
   pos = b["positions"][:]                       # (C, 3), metres
   cc0 = [r["bucket"] for r in meta.buckets(licences={"CC0-1.0"})]

The stored statistics are the mean and standard deviation of the whole processed recording,
per channel.

4. Your own model
=================

.. corpus-component:: opener
   :eyebrow: 04 · Train on it
   :lede: A PyTorch ``Dataset`` over the buckets, for any model.

``meta.dataset()`` is a PyTorch ``Dataset`` over the buckets it selects (every bucket by
default; one not downloaded is refused), normalised as above:
each item is a sample (C, 2000), float32, 200 Hz, and its electrode positions (C, 3). It
selects with ``datasets=``, ``buckets=``, ``licences=`` or ``licence_tier="commercial"``;
``normalize=False`` gives the stored microvolts, unclipped; ``metadata=True`` adds to each
item its dataset, bucket, session, row, source file and valid length (2000 in this store).

.. code-block:: python

   from torch.utils.data import DataLoader

   data = meta.dataset(datasets=["nm000138"])
   x, pos = next(iter(DataLoader(data, batch_size=32, shuffle=True)))
   print(x.shape, x.dtype, pos.shape)            # torch.Size([32, 16, 2000]) torch.float32 torch.Size([32, 16, 3])
   raw = meta.dataset(buckets=[bucket], normalize=False)          # the stored µV
   _, _, info = meta.dataset(datasets=["nm000138"], metadata=True)[0]
   print(info["dataset"], info["bucket"], info["session"], info["row"], info["file"])

Samples of different channel counts do not batch together: ``data.n_chans`` gives each
sample's count, for a sampler that batches by it (braindecode's ``GroupedBatchSampler``,
not yet in a stable release).

.. _corpus-raw:

5. The raw datasets
===================

.. corpus-component:: opener
   :eyebrow: 05 · The sources
   :lede: The archives' own files, the ones the converter read: plan, download, verify, status.

The install of :ref:`corpus-download` serves this section too. The raw copy is what the
converter turned into the store: the archives' own files,
fetched through EEGDash into a cache that mirrors each archive's layout. The ids of the
table are EEGDash's: OpenNeuro datasets ``ds…``, NEMAR datasets ``nm…``. EEGDash serves
most OpenNeuro datasets from their re-host on NEMAR, ``on…``, and caches them under that
id; the corpus object follows it, offline too, so the table's ``ds…`` ids work as they
are. One object, :class:`~eegdash.corpus.EEGDashCorpus`, plans, downloads, verifies and
reports the whole list, from the command line or from Python. A path to a CSV
with a ``dataset_id`` column works too, for a custom corpus.

Both interfaces accept the shipped name, ``eegdash-corpus-reve-v0``, as well as a CSV path or
comma-separated dataset ids. The CLI commands below read the optional corpus table linked
above, saved as ``eegdash-corpus-reve-v0.csv``; with the name in its place, no table is needed.
No separate table is needed for the Python example.

.. corpus-component:: steps

   code, Plan, "the files each dataset needs, from the catalogue", python -m eegdash.corpus plan
   download, Download, "a few datasets at a time, smallest first; resumable", python -m eegdash.corpus download
   check, Verify, "offline, sizes or checksums; a ``COMPLETE`` marker", python -m eegdash.corpus verify
   data, Status, "offline, from the manifests", python -m eegdash.corpus status

**Plan.** The files each dataset needs, from EEGDash's catalogue, without downloading:

.. code-block:: bash

   python -m eegdash.corpus plan eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache

One row per dataset: the id it is served under, its state, the files expected and how
many are present, missing or corrupt, the bytes present and expected, the subjects. A
dataset the catalogue does not serve, or whose catalogue lists fewer subjects than the
table, is reported as a problem. Each dataset's plan is written to
``<cache>/<dataset>/.eegdash/manifest.jsonl``; planned again later, the report's
``drift`` (``--json report.json``) lists the files the catalogue added or dropped since.

**Download.** A few datasets at a time, smallest first:

.. code-block:: bash

   python -m eegdash.corpus download eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache \
       --n-jobs 16 --n-datasets 4 --time-budget 21600     # 16 workers over 4 datasets; no new dataset after 6 h

A dataset already complete is skipped after a size check, a file already at its size is
not fetched again, and the datasets the time budget left out are reported as deferred:
the same line, run again, moves only what is missing.

**Verify.** Offline, every expected file against its size (``--level size``) or also
against the archive's checksum (``--level hash``, which reads every file); a dataset
whose files all pass gets a ``.eegdash/COMPLETE`` marker, removed when one fails:

.. code-block:: bash

   python -m eegdash.corpus verify eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache --level hash

**Status.** Offline and without reading the files, from each dataset's
``.eegdash/manifest.jsonl`` and ``COMPLETE``:

.. code-block:: bash

   python -m eegdash.corpus status eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache

Every command exits with status 1 when a dataset has a problem, and ``download``,
``verify`` and ``status`` also when a file is missing. In Python:

.. code-block:: python

   from eegdash import EEGDashCorpus

   corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
   print(corpus.plan())                                           # the catalogue: files, bytes
   corpus.download(n_jobs=16, n_datasets=4, time_budget=6 * 3600)
   print(corpus.verify(level="hash"))                             # sizes, then checksums
   print(corpus.status())                                         # offline, from the manifests
   for rec in corpus.records():                                   # every recording, offline
       raw = rec.raw                                              # an MNE Raw, read on access

For a custom list, pass dataset ids or a CSV you maintain:

.. code-block:: python

   subset = EEGDashCorpus(["ds004395", "nm000138"], cache_dir="eegdash-cache")
   custom = EEGDashCorpus("my-corpus.csv", cache_dir="eegdash-cache")

The CSV needs a ``dataset_id`` column; an optional ``n_subjects`` column is checked
against the catalogue during planning.

6. Electrode coverage
=====================

.. corpus-component:: opener
   :eyebrow: 06 · Charts

One mark per electrode position of the Zarr store (|v0_positions| positions in
|v0_buckets| channel sets), coloured and sized by the hours recorded there or by the
number of datasets that include it.

.. tab-set::

   .. tab-item:: Top view

      .. corpus-figure:: electrodes

   .. tab-item:: 3-D view

      .. corpus-figure:: electrodes-3d

7. Hours per dataset
====================

.. corpus-component:: opener
   :eyebrow: 07 · Charts

.. corpus-figure:: hours

8. Channel count per dataset
============================

.. corpus-component:: opener
   :eyebrow: 08 · Charts

Both bar lists follow the same order; switch it on either.

.. corpus-figure:: channels

9. Distributions
================

.. corpus-component:: opener
   :eyebrow: 09 · Charts

9.1 Channel-count bands
-----------------------

.. corpus-figure:: channel-bands

9.2 Subjects
------------

.. corpus-figure:: subjects

9.3 Native sampling rates
-------------------------

.. corpus-figure:: rates

9.4 Paradigms
-------------

The datasets fall into |v0_paradigms| paradigm groups.

.. corpus-figure:: paradigms

.. _corpus-paradigm-summary:

Paradigm summary
~~~~~~~~~~~~~~~~

The full breakdown behind the chart: dataset and subject counts, hours, tokens per
epoch and their shares. Hours are summed from the channel-set buckets before rounding.

.. corpus-figure:: paradigms-table

9.5 Subjects against hours
--------------------------

.. corpus-figure:: scatter

10. Recordings
==============

.. corpus-component:: opener
   :eyebrow: 10 · Charts

10.1 Recording length
---------------------

How long one recording lasts in each dataset, summarised by its quantiles (the
per-recording lengths themselves are not shipped), on a log axis from minutes to days.

.. corpus-figure:: lengths

10.2 Recordings per subject
---------------------------

How much each subject contributes: recordings and hours per subject, the median subject
and the subject with the most.

.. corpus-figure:: per-subject

11. People
==========

.. corpus-component:: opener
   :eyebrow: 11 · Charts

Ages and sex of the subjects, for the datasets whose records state them.

.. corpus-figure:: people

12. From archive to licence
===========================

.. corpus-component:: opener
   :eyebrow: 12 · Charts

Where the hours come from and under which licence; switch the flow width to datasets
to count datasets instead.

.. corpus-figure:: flow-licence

13. Training budget
===================

.. corpus-component:: opener
   :eyebrow: 13 · Charts

What one training epoch reads: |v0_tokens| tokens, per dataset, grouped by paradigm,
each tile shaded by its share of the tokens.

.. corpus-figure:: tokens

14. Montages
============

.. corpus-component:: opener
   :eyebrow: 14 · Charts

A channel is one electrode. The columns are the datasets, by channel count, and the
rows the |montage_rows| standard names used by at least |montage_min| datasets, so nets
with their own naming, such as EGI or BioSemi, show only the electrodes whose names
coincide.

.. corpus-figure:: montages

15. The |v0_datasets| datasets
==============================

.. corpus-component:: opener
   :eyebrow: 15 · The table
   :title: 15. The |v0_datasets| datasets

.. corpus-figure:: table-v0

.. only:: not html

   The table is published as ``_static/corpus_generated/atlas-reve-v0.csv``.
