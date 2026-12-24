:html_theme.sidebar_secondary.remove: true
:og:description: Install EEGDash via pip or from source. Python 3.11+ required. Works on Linux, macOS, and Windows for EEG/MEG dataset access and analysis.

.. meta::
   :description: Install EEGDash via pip or from source. Python 3.11+ required. Works on Linux, macOS, and Windows for EEG/MEG dataset access and analysis.

.. _installation:

================
Installation
================

For metadata alone, :doc:`browse the catalog </dataset_summary>` or
:doc:`query its Parquet files </tutorials/quickstart>`. Neither requires PyTorch.

To load recordings, use Python 3.11 or later in a virtual environment.
Install the `PyPI package <eegdash-pypi_>`_ with its dependencies,
including MNE, Braindecode and PyTorch.

.. code-block:: shell

   python -m pip install eegdash

.. include:: tutorial_dependencies.inc

:ref:`Check the installation <install_pip>` and
:doc:`open your first recording </tutorials/quickstart>`.
For development, :ref:`install from source <install_source>`.

.. toctree::
    :hidden:

    install_pip
    install_source

.. include:: /links.inc
