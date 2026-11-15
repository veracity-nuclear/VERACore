# Security Policy

## Reporting a vulnerability

Please **do not** report security vulnerabilities in public issues,
pull requests, or discussions.

Report them privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
(the **Security** tab, then **Report a vulnerability**).

Please include:

- the affected version (`vera-core --version` or `vera_core/version.py`),
- steps to reproduce, using synthetic data only (never real reactor data),
- the impact you expect.

We aim to acknowledge reports within 5 business days. We will keep you
informed as we fix the issue and coordinate a disclosure date with you.

## Supported versions

Only the latest released version gets security fixes.

## Scope notes

VERACore can open a network listener for live data streaming (ZeroMQ). The
server mode is meant for trusted networks only. Do not expose it to the
public internet.
