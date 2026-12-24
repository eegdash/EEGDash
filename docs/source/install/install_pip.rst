:html_theme.sidebar_secondary.remove: true
:og:description: Install EEGDash from PyPI with pip. Python 3.11+ required. Includes optional extras for features, docs, and development.

.. meta::
   :description: Install EEGDash from PyPI with pip. Python 3.11+ required. Includes optional extras for features, docs, and development.

.. _install_pip:

Installing from PyPI
~~~~~~~~~~~~~~~~~~~~

Install EEGDash from `PyPI <eegdash-pypi_>`_ with pip:

.. code-block:: shell

   python -m pip install eegdash

.. include:: tutorial_dependencies.inc

Check the interpreter and installed version before starting a notebook.

.. code-block:: shell

   python -c "import sys, eegdash; print(sys.executable, eegdash.__version__)"

If imports fail in a notebook, select the same interpreter as the kernel
and restart it. Then try the :doc:`quickstart </tutorials/quickstart>`.

.. include:: /links.inc
