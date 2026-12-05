# Contributing

Thanks for your interest in the unofficial Rust recreation. This is a
personal/educational fan project, not an open-source project.

## Before you start

- **Do not add copyrighted game assets.** Use `--no-assets` or your own local
  asset folder.
- Because this repository does not grant an open-source license, please open an
  issue before sending code. Do not submit material you do not have the right
  to contribute.
- Defaults must stay compatible with Evolution 4.0.5. Additive features belong
  in the EXPERIMENTAL tab, off or original by default.
- Save bytes and default settings JSON must stay compatible. Optional values
  are written only when non-default.

## Build and test

```powershell
cargo build --release
cargo test --release
cargo test --release perf_scaling_probe -- --ignored --nocapture
```

Reference-recording tests need your own `extracted/` folder:

```powershell
cargo test --release --features reference-tests
```

## Pull requests

- Keep changes focused and explain the behaviour being changed.
- Add or update tests. Do not delete, skip or weaken a test to make a change
  pass.
- For physics/fitness/save changes, include before/after measurements or a
  fixture comparison.
- Update `README.md` or `docs/` when a user-facing option changes.
- Preserve the performance guardrails in `docs/PERFORMANCE.md`.

## Licensing

This repository is **not open source** and does not grant a license to reuse,
relicense, sell, or redistribute builds. Original Evolution 4.0.5 is Copyright
(c) Keiwan Donyagard, all rights reserved. See `LICENSE` and `NOTICE.md`.
Contributions are accepted only if the author has the right to submit them and
agrees they may be distributed under the same personal/educational terms.
