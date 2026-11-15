# Disclaimer

## No warranty; limitation of liability

VERACore is provided "AS IS", without warranties or conditions of any kind,
express or implied, as set out in Sections 7 and 8 of the
[Apache License, Version 2.0](LICENSE). In no event shall Veracity Nuclear, Inc.,
Kitware, Inc., or any contributor be liable for any damages arising from the
use of this software.

## Not for nuclear safety-related use

VERACore is a visualization and engineering-analysis aid. It has **not** been
developed, verified, validated, or dedicated under a nuclear quality assurance
program (for example 10 CFR 50 Appendix B or ASME NQA-1) unless Veracity
Nuclear, Inc. states otherwise in a separate written agreement.

- Do not use VERACore as the basis for safety-related decisions, licensing
  submittals, plant operation, or reactor protection without independent
  verification under your own qualified QA program.
- Results shown by VERACore depend entirely on the input data you supply.
  You are responsible for checking that the data and the displayed results are
  correct and fit for your purpose.

## Export control

VERACore is publicly available, general-purpose visualization software. Its
source code contains no reactor design data, nuclear data libraries, or
simulation codes. Veracity Nuclear, Inc. makes no representation about the
export-control status of any data you load into or produce with VERACore.

You are responsible for complying with all applicable export-control and
sanctions laws, including U.S. Department of Energy regulations at
10 CFR Part 810, U.S. Nuclear Regulatory Commission regulations at
10 CFR Part 110, and the U.S. Export Administration Regulations (EAR), when you
use, share, or transfer this software or any data used with it.

**Do not attach VERA input or output files, reactor design data, or other
controlled or proprietary information to issues, pull requests, or
discussions in this repository.** Use synthetic or mock data instead
(see `vera_core/data/readers/mock.py` and `dev/create_file.py`).
