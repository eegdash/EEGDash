:html_theme.sidebar_secondary.remove: true
:og:description: Search EEGDash with SQL or Python, then open one EEG recording and inspect the first second.

.. meta::
   :description: Search EEGDash with SQL or Python, then open one EEG recording and inspect the first second.

.. currentmodule:: eegdash.api


=================
Quick Start Guide
=================

Browse the :doc:`dataset catalog </dataset_summary>` without installing
anything. The examples below select one recording from Nakanishi2015
(``nm000118``), a study of responses to flickering visual stimuli.

Search metadata without PyTorch
===============================

In `DuckDB <https://duckdb.org/docs/stable/clients/cli/overview>`__, read
just this dataset’s Parquet index. The first remote query may install
DuckDB’s HTTP extension. No EEG samples or Python packages are required.

.. code-block:: sql

   SELECT data_name, dataset, subject, session, run, task
   FROM read_parquet('https://data.eegdash.org/api/eegdash/datasets/nm000118/records.parquet')
   WHERE subject = '1' AND session = '0' AND run = '0' AND task = 'ssvep';

To run the same lightweight metadata query from Python without installing
PyTorch, MNE, or ``eegdash``, install only ``pyarrow``:

.. code-block:: bash

   python -m pip install pyarrow

.. code-block:: python

   import io
   import urllib.request

   import pyarrow.compute as pc
   import pyarrow.parquet as pq

   # Query the static Parquet index with pyarrow only.
   url = "https://data.eegdash.org/api/eegdash/datasets/nm000118/records.parquet"
   with urllib.request.urlopen(url, timeout=30) as response:
       table = pq.read_table(io.BytesIO(response.read()))

   mask = pc.and_(
       pc.and_(pc.equal(table["subject"], "1"), pc.equal(table["session"], "0")),
       pc.and_(pc.equal(table["run"], "0"), pc.equal(table["task"], "ssvep")),
   )
   print(table.filter(mask)["data_name"].to_pylist())

The `catalog snapshot <https://data.eegdash.org/api/eegdash/catalog/lock.json>`__
records the export ID and SHA-256 checksums. Save it with your analysis.
Live API results can change between exports.

Find the same recording in Python
=================================

Use Python 3.11 or later. The base package installs MNE, Braindecode, and
PyTorch, and covers tutorials 00–02. For the preprocessing lesson
(tutorial 10), also install the pinned :ref:`EEGPrep <install_pip>` extra
(``python -m pip install "eegprep[eeglabio]>=0.2.23,<0.3"``) before starting.

.. code-block:: bash

   python -m pip install eegdash

.. code-block:: python

   from eegdash import EEGDash

   # BIDS identifiers are strings, including session and run.
   query = dict(dataset="nm000118", subject="1", session="0", run="0", task="ssvep")
   records = EEGDash().find(query)
   print([{key: row[key] for key in ("data_name", *query)} for row in records])

Expect one row with the same ``data_name`` and five BIDS values as the Parquet query.
Change ``subject`` to ``{"$in": ["1", "2", "3"]}`` to include three participants.
A participant can have several recordings.

Read one second of EEG
======================

Check the `dataset license and citation <https://nemar.org/dataset/nm000118>`__
before reuse. Opening the first recording downloads about 7 MB into
``./eeg_data``. MNE returns a NumPy array with one row per channel.

.. code-block:: python

   from eegdash import EEGDashDataset

   ds = EEGDashDataset(
       cache_dir="./eeg_data", dataset="nm000118", subject="1",
       session="0", run="0", task="ssvep",
   )
   print(len(ds.datasets))  # Number of recordings
   raw = ds.datasets[0].raw
   samples = raw.get_data(start=0, stop=int(raw.info["sfreq"]))
   print(samples.shape)

Count recordings with ``len(ds.datasets)``. The length of the concatenated
dataset counts indexed samples or windows, depending on preprocessing.

Follow the tutorials
====================

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: quickstart-cat-a

   .. grid-item-card:: Find datasets and records
      :link: /generated/auto_examples/tutorials/00_start_here/plot_00_first_search
      :link-type: doc
      :img-top: /_static/thumbs/plot_00_first_search.png
      :columns: 12 6 4 4

      Compare sampling rates and durations for three participants without
      downloading signals.

   .. grid-item-card:: Load one recording and inspect it
      :link: /generated/auto_examples/tutorials/00_start_here/plot_01_first_recording
      :link-type: doc
      :img-top: /_static/thumbs/plot_01_first_recording.png
      :columns: 12 6 4 4

      Inspect annotations, plot the signal and check its spectrum.

   .. grid-item-card:: From dataset to PyTorch DataLoader
      :link: /generated/auto_examples/tutorials/00_start_here/plot_02_dataset_to_dataloader
      :link-type: doc
      :img-top: /_static/thumbs/plot_02_dataset_to_dataloader.png
      :columns: 12 6 4 4

      Create event windows and inspect one batch of inputs and labels.

API configuration
=================

Public queries need no token. Set ``EEGDASH_API_URL`` only if you use a
different server. For connection problems, check
`service health <https://data.eegdash.org/health>`__ and the
:doc:`API reference </api/api_core>`.

Where to go next
================

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: quickstart-next

   .. grid-item-card:: Examples gallery
      :link: /generated/auto_examples/index
      :link-type: doc
      :columns: 12 6 4 4

      Try preprocessing, cross-study evaluation and model training.

   .. grid-item-card:: Concepts
      :link: /concepts/index
      :link-type: doc
      :columns: 12 6 4 4

      Learn how EEGDash loads recordings and how to avoid data leakage.

   .. grid-item-card:: Dataset catalog
      :link: /dataset_summary
      :link-type: doc
      :columns: 12 6 4 4

      Compare datasets by task, signal and study population.

.. seealso::

   See the :doc:`developer notes </developer_notes>` to contribute to EEGDash.
