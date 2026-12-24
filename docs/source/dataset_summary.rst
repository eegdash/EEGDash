:hide_sidebar: true
:html_theme.sidebar_secondary.remove: true
:html_theme.sidebar_primary.remove: true
:og:description: Browse |datasets_plus| BIDS-first EEG, iEEG, MEG, fNIRS, and EMG datasets in the EEGDash Python catalog. Filter by modality, task, subjects, and licence; load any row with a single line of Python.

.. meta::
   :description: Browse |datasets_plus| BIDS-first EEG, iEEG, MEG, fNIRS, and EMG datasets in the EEGDash Python catalog. Filter by modality, task, subjects, and licence; load any row with a single line of Python.

.. _data_summary:

.. only:: html

   .. raw:: html

      <script>
        document.documentElement.classList.add('dataset-summary-page');
      </script>

.. rst-class:: dataset-summary-article

Dataset catalog
===============

Search by dataset ID or tag. Select a dataset to check its study description,
license and citation. For analysis without a Python installation, use the
`Parquet catalog <https://data.eegdash.org/catalog>`__.

.. rst-class:: catalog-totals

   **|datasets_total|** datasets · **|subjects_total|** subjects across studies ·
   **|duration_hours|** hours with timing data · **|modalities_total|** recording modalities

.. only:: html

   .. raw:: html

      <script>
      /* Defer Plotly (~1.45MB gz) until a chart tab is opened. Chart fragments
         call Plotly.newPlot(...).then(cb) at parse (the .then hides a per-chart
         loading spinner); while Plotly is this stub we capture the newPlot args
         AND the .then callbacks, and no-op Plotly.Plots.resize so a window
         resize before Plotly loads can't throw. lazy-charts.js loads the real
         library on first chart-tab activation and replays each newPlot, firing
         the captured .then callbacks. Default tab is the table (no chart) so
         Plotly never loads unless the user explores the charts. */
      (function () {
        'use strict';
        var q = (window.__plotlyQueue = []);
        window.Plotly = {
          __stub: true,
          Plots: { resize: function () {} },
          newPlot: function () {
            var rec = { args: [].slice.call(arguments), then: [] };
            q.push(rec);
            var t = { then: function (cb) { if (cb) rec.then.push(cb); return t; } };
            return t;
          }
        };
      })();
      </script>

   .. tab-set::

      .. tab-item:: Dataset Table

         .. dataset-figure:: table

      .. tab-item:: API Volume

         .. include:: dataset_summary/api_volume.rst

      .. tab-item:: API Coverage

         .. include:: dataset_summary/api_coverage.rst

      .. tab-item:: Participant Distribution

         .. dataset-figure:: kde

      .. tab-item:: Dataset Flow

         .. dataset-figure:: sankey

      .. tab-item:: Dataset Treemap

         .. dataset-figure:: treemap

      .. tab-item:: Clinical Breakdown

         .. dataset-figure:: clinical

      .. tab-item:: Dataset Growth

         .. dataset-figure:: growth

      .. tab-item:: Dataset Map

         .. dataset-figure:: bubble

      .. tab-item:: Sampling Depth

         .. dataset-figure:: isohour

      .. tab-item:: Subject Distribution

         .. dataset-figure:: moabb

.. only:: not html

   Browse the catalog interactively at
   `eegdash.org/dataset_summary.html <https://eegdash.org/dataset_summary.html>`__.
   Download the `catalog tables <https://data.eegdash.org/catalog>`__
   or follow the :doc:`Python quickstart </tutorials/quickstart>`.
