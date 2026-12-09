:og:description: EEGDash Corpus reve-v0, the converted Zarr store on EEGDash's public bucket: what it holds, and how to download it and read its metadata with EEGDashCorpus.

.. meta::
   :description: EEGDash Corpus reve-v0, the converted Zarr store on EEGDash's public bucket: what it holds, and how to download it and read its metadata with EEGDashCorpus.

.. _corpus-reve-v0:

######################
EEGDash Corpus reve-v0
######################

``eegdash-corpus-reve-v0`` is the public corpus converted again by EEGDash's own
``convert`` and ``merge`` and served from EEGDash's public bucket
(``s3://eegdash-public/corpora/eegdash-corpus-reve-v0/``). It is downloaded with
:class:`~eegdash.corpus.EEGDashCorpus`, which reads the corpus record on the EEGDash
server for the file list and the bucket.

1. What it holds
================

One Zarr v3 store, ``eegdash-corpus-reve-v0.zarr``, converted with the recipe ``reve``
version 1 (``eegdash/corpora/reve-v1.json``, recorded in the store's root attributes):
samples of 2,000 points, 10 s at 200 Hz, in microvolts. Each bucket holds one dataset
and one channel set.

.. list-table::
   :header-rows: 1

   * - datasets
     - buckets
     - samples
     - files
     - download
   * - 78
     - 758
     - 4,966,388
     - 45,261
     - 3.75 TB

The datasets are the 77 of :ref:`corpus-v0` and ``nm000115``. Their table ships with
EEGDash: ``EEGDashCorpus("eegdash-corpus-reve-v0")`` reads it offline. Every dataset
keeps its own licence: 52 CC0-1.0, 12 CC-BY-4.0, 12 CC-BY-SA-4.0, 1 GPL-3.0 and 1
CC-BY-NC-4.0.

Three tables sit beside the store: ``eegdash-corpus-reve-v0-buckets.csv`` (one row per
bucket), ``eegdash-corpus-reve-v0-manifest.csv`` (one row per session) and
``eegdash-corpus-reve-v0-licences.csv``.

2. Download
===========

The file list gives every file's size and SHA-256, with the bucket, dataset and licence
of the files inside a bucket. A download takes the whole store, or the buckets of some
datasets, buckets or licences; the store's root ``zarr.json`` and the three tables come
with every subset.

.. code-block:: python

   from eegdash import EEGDashCorpus

   corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")
   files = corpus.zarr_file_list(datasets=["nm000115"])
   print(len(files.files), files.total_bytes)        # what a download would fetch

   corpus.download_zarr(datasets=["nm000115"], accept_licences=True)   # one dataset's buckets
   corpus.download_zarr(buckets=[0, 1], verify="hash", accept_licences=True)
   corpus.download_zarr(accept_licences=True)                          # everything, 3.75 TB

The corpus has no licence of its own: each dataset keeps its own, and nothing is
relicensed. A download reads the record and its file list but fetches no file of the
store until ``accept_licences=True`` is passed; without it, ``LicenceTermsNotAccepted``
gives the terms of what would be downloaded: the licences it holds, with how many
datasets each, and what using them together means (credit for the CC-BY datasets;
non-commercial use, share-alike or the GPL's terms when a dataset under such a licence
is included). For the whole store these are the licences of the record's statement: CC0-1.0 (52 datasets), CC-BY-4.0 (12), CC-BY-SA-4.0 (12), GPL-3.0 (1) and
CC-BY-NC-4.0 (1).

The files go to ``<cache_dir>/eegdash-corpus-reve-v0/``: the store in
``eegdash-corpus-reve-v0.zarr`` and the tables beside it. A file already there with its
listed size (and SHA-256, with ``verify="hash"``) is skipped, so a download that stopped
resumes when run again. A downloaded file is kept only once it passes the same check;
after trying every file, a failure raises one ``OSError`` that names the failed files.

3. Read the metadata
====================

``open_zarr()`` reads the store's root attributes: its datasets, licences, buckets and
sample count. These describe the whole store, whatever part of it was downloaded.

.. code-block:: python

   meta = corpus.open_zarr()      # eegdash-cache/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr
   print(len(meta.datasets), meta.n_samples, meta.licences["nm000115"])
   cc0 = [b["bucket"] for b in meta.buckets(licences={"CC0-1.0"})]

4. Add gated datasets
=====================

Datasets that may not be redistributed are not in the store. A holder of one converts it
with ``shards`` and ``convert``, then extends the downloaded store with ``merge`` and
``base=``, which reads ``eegdash-corpus-reve-v0-manifest.csv`` beside the store and needs
every bucket of the store on disk, so the whole store first.
