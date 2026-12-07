# Security Policy

## Supported versions

The `main` branch and the latest tagged release receive security fixes.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

Use GitHub's private vulnerability reporting:

1. Open the repository's **Security** tab.
2. Choose **Advisories → Report a vulnerability**.
3. Include a description, reproduction steps, and the affected version.

You can expect an acknowledgement within a few days. This project has no
bug bounty.

## Scope

This repository trains models locally. It does not ship a hosted service,
credentials, or a sandbox for untrusted model files. Loading arbitrary
Hugging Face checkpoints executes their `trust_remote_code` paths if you
enable them; that is the caller's responsibility and is not enabled by this
code.
