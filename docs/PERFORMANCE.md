# Performance

Measurements from the development machine, release build, Windows. Numbers
vary with CPU load and population shape.

## Guardrails

| Metric | Target | Measured |
| --- | --- | --- |
| 10k fixed step | <= 3.5 ms | ~3.27 ms |
| 10k spawn | <= 12 ms | ~10.7 ms |
| Working set at 10k | <= 550 MB | ~519 MB |
| 10k at 20x | >= 4.0x | ~4.3x |
| 1k at 100x | >= 30x | ~35x |
| Vibration filter overhead | <= 0.05 ms/step | +0.02..+0.05 ms |

## How it is achieved

- One deterministic `PhysicsWorld` per creature, stepped in parallel with
  Rayon. Creatures never interact, so separating worlds preserves the results.
- Solver and raycast caches reused across steps.
- Winner-only replay instead of recording every creature.
- Parallel spawn for populations of 512+.
- mimalloc as the global allocator.
- Fixed-size activation buffers and allocation-free muscle/force paths.
- O(log n) weighted parent picker with the same random draws and indices as the
  original linear scan.
- The experimental gait tracker is fixed-size (264 bytes/creature) and only
  runs while the filter is enabled.

## Reproduce

```powershell
cargo test --release perf_scaling_probe -- --ignored --nocapture
cargo test --release perf_phase_probe -- --ignored --nocapture
cargo test --release perf_generation_probe -- --ignored --nocapture
cargo test --release vibration_filter_perf_overhead -- --ignored --nocapture
```

Set `EVOLUTION_PERF_LOG=1` for a per-second telemetry log.
