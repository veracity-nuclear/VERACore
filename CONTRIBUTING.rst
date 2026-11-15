========================
Contributing to VERACore
========================

#. Clone the repository using ``git clone``
#. Install pre-commit via ``pip install pre-commit``
#. Run ``pre-commit install`` to set up pre-commit hooks
#. Make changes to the code, and commit your changes to a separate branch,
   signing off every commit with ``git commit -s`` (see below)
#. Create a fork of the repository on GitHub
#. Push your branch to your fork, and open a pull request

Tips
####

#. When first creating a new project, it is helpful to run ``pre-commit run --all-files`` to ensure all files pass the pre-commit checks.
#. A quick way to fix ``black`` issues is by installing black (``pip install black``) and running the ``black`` command at the root of your repository.
#. Sometimes, ``black`` and ``flake8`` do not agree. Add options to your ``.flake8`` file to fix these things. See the `flake8 configuration docs <https://flake8.pycqa.org/en/latest/user/configuration.html>`_ for more details.
#. A quick way to fix ``codespell`` issues is by installing codespell (``pip install codespell``) and running the ``codespell -w`` command at the root of your directory.
#. The `.codespellrc file <https://github.com/codespell-project/codespell#using-a-config-file>`_ can be used fix any other codespell issues, such as ignoring certain files, directories, words, or regular expressions.

Licensing of contributions
##########################

VERACore is licensed under the `Apache License 2.0 <LICENSE>`_. By submitting a
contribution you agree that it is licensed under the Apache License 2.0
(Section 5 of the License), including its patent grant. You keep the copyright
in your contribution.

Developer Certificate of Origin (DCO)
#####################################

Every commit must carry a ``Signed-off-by`` line that matches the commit
author. This certifies that you wrote the change, or otherwise have the right
to submit it under the project's license, as described in the
`Developer Certificate of Origin 1.1 <https://developercertificate.org/>`_.

.. code-block:: console

    git commit -s -m "Fix axial plot scaling"
    # adds: Signed-off-by: Your Name <you@example.com>

    # forgot? sign off every commit on your branch:
    git rebase --signoff main
    git push --force-with-lease

A CI check (``.github/workflows/dco.yml``) blocks pull requests with unsigned
commits.

What not to contribute
######################

- **Real VERA input or output files, reactor design data, or any proprietary or
  export-controlled information.** This applies to code, tests, issues,
  screenshots, and PR descriptions. Use synthetic data. See ``DISCLAIMER.md``.
- Code copied from other projects unless its license is compatible with
  Apache-2.0 (for example MIT, BSD, or Apache-2.0) and you keep its copyright
  notice. GPL and other copyleft code cannot be accepted.
- Code your employer owns, unless you have its permission to contribute it.
  This includes work done at a national laboratory or under a government
  contract.
