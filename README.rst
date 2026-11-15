VERACore
========================================

VERACore is a Python application for visualization and engineering analyses of output data from VERA (Virtual Environment for Reactor Applications).
Implemented in Python, it provides instantaneous 2D and 3D images, 1D plots, and alphanumeric data from VERA multi-physics simulations.

Installing
----------------------------------------

VERACore can be installed via pip and can run locally or deployed as a service.
To use it locally within a virtual environment, you can run the following commands:

.. code-block:: console

    python3 -m venv ./vera-env
    source ./vera-env/bin/activate
    pip install -U pip
    pip install vera-core

    vera-core --app --data <path-to-vera-out-file>


Development
----------------------------------------

Setup a virtual environment with a modern Python 3.

.. code-block:: console

    python3 -m venv ./vera-env
    source ./vera-env/bin/activate
    pip install -U pip

Get the code base and build its widgets

.. code-block:: console

    git clone git@github.com:veracity-nuclear/VERACore.git
    cd VERACore

    # Build the custom UI widgets
    cd vue-components
    npm i
    npm run build
    if error on "npm run build" use NODE_OPTIONS=--openssl-legacy-provider npm run build
    cd ..

    # Install local repository into your venv
    pip install -e .

Run the application to test out your changes


.. code-block:: console

    vera-core --server

Licensing
----------------------------------------

Copyright 2026 Veracity Nuclear, Inc. Licensed under the
`Apache License 2.0 <LICENSE>`_.

VERACore is derived from the original `VERACore <https://github.com/Kitware/VERACore>`_
by Kitware, Inc. (Copyright 2022, Kitware, Inc.), also released under the Apache License 2.0.
See `NOTICE <NOTICE>`_ for attribution.

- `DISCLAIMER.md <DISCLAIMER.md>`_: no warranty, **not qualified for nuclear safety-related
  use**, and export-control responsibilities.
- `TRADEMARKS.md <TRADEMARKS.md>`_: the license does not cover the VERACore name or logos.
- `CONTRIBUTING.rst <CONTRIBUTING.rst>`_: contributions require a DCO sign-off.
- `SECURITY.md <SECURITY.md>`_: report vulnerabilities privately.
