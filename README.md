# Evolution Rust (unofficial)

An independent Rust recreation of **Evolution 4.0.5** by
[Keiwan Donyagard](https://keiwando.com/evolution), built with Rust 2024,
macroquad, Rayon and mimalloc.

This is **not** the original game and is not affiliated with or endorsed by
Keiwan Donyagard. It is an independent engine/UI reimplementation that reads
and writes the original `.evol`, `.creat` and `.evolutiongallery` formats. No
original game asset files (sprites, audio, atlases or compiled game data) are
distributed here; the documentation screenshots show the port running with the
author's own copy of the game.

**This is not an open-source project.** The original Evolution 4.0.5 is
Copyright (c) Keiwan Donyagard, all rights reserved, and is not open source.
This port is published for personal and educational reference only; no license
is granted and no compiled builds are distributed. See `LICENSE` and
`NOTICE.md`.

![Editor](screenshots/editor.png)

## Features

- Editor with joints, bones, muscles, decorations, move/delete/select,
  multi-selection, undo/redo, grid and zoom/pan.
- Universal 11-input brain plus the legacy 6/7-input Running, Jumping,
  ObstacleJump and Climbing brains.
- Five scenes with deterministic 20 ms physics: Running, Jumping,
  ObstacleJump, Climbing and Flying.
- Rank, fitness-proportional, tournament and uniform selection; one-point,
  uniform and gene-mixing recombination; global, chunk and inversion mutation.
- Sequential batching, keep-best, winner replay, ghost cap 63, population
  ceiling 10,000 and the original 1x-100x speed dial.
- Byte-compatible saves, gallery recordings, autosave and a built-in gallery.
- Additive EXPERIMENTAL options, all default-off or default-original:
  - **Disable Vibration**: progress-weighted gait severity; confirmed
    vibrators are removed from the parent pool, while clean gait order and
    fitness are unchanged.
  - **Activation Function**: Sigmoid (original), Tanh, ReLU, Leaky ReLU, ELU,
    Swish/SiLU, GELU and Swim for hidden layers. The output layer always stays
    sigmoid.
  - **Stateless Sigmoid**: compare the original accumulating recurrence with a
    standard stateless feed-forward pass.
  - **Scale Sensor Inputs**: normalise sensors for the non-sigmoid activations.
  - **Weight Initialization**: Original, Xavier or He for the first random
    genome.
  - **Evolve Muscle Strengths**: one inherited 0.25x-2.0x gene per muscle.
  - **Ground Friction**: 0.00-2.00, default 1.00.

| Experimental network controls | Pause EXPERIMENTAL tab |
| --- | --- |
| ![Network controls](screenshots/experimental-network-controls.png) | ![Pause](screenshots/pause-experimental.png) |

Screenshots show the port running with art from the author's own copy of the
original game. No game asset files are included in this repository; the
screenshots are documentation captures. See `screenshots/README.md`.

## Quick start (Windows)

Install stable Rust from <https://rustup.rs>, then:

```powershell
cargo build --release
.\target\release\evolution-rust.exe
```

If you use the GNU toolchain instead of MSVC:

```powershell
rustup toolchain install stable-x86_64-pc-windows-gnu
cargo +stable-x86_64-pc-windows-gnu build --release
.\target\release\evolution-rust.exe
```

The app boots without the original assets using vector fallbacks:

```powershell
.\target\release\evolution-rust.exe --no-assets
```

To use assets from your own installation of the original game, point the
`EVOLUTION_ASSETS` environment variable at the extracted asset root:

```powershell
$env:EVOLUTION_ASSETS = "C:\path\to\your\assets"
.\target\release\evolution-rust.exe
```

Environment overrides:

- `EVOLUTION_ASSETS` - asset root (default: `assets/` next to the executable).
- `EVOLUTION_SAVE_DIR` - save/recording root.
- `EVOLUTION_PERF_LOG=1` - per-second fps/physics/population log.

See [docs/BUILDING.md](docs/BUILDING.md) for details and troubleshooting.

## Controls

- **Editor**: Joint / Bone / Muscle / Move / Delete / Select, SKIN
  decorations, mouse-wheel zoom, middle/right-drag pan, `Ctrl+0` reset, `G`
  grid.
- **Onboarding**: `N` next, `S` or `Esc` skip, `H` help.
- **Simulation**: speed dial `[` / `]`, pause menu, visibility panel, save and
  gallery.
- **Settings**: `Esc` from the editor opens settings; the pause screen has
  Simulation, Neural Network, General and EXPERIMENTAL tabs.

More detail: [docs/CONTROLS.md](docs/CONTROLS.md).

## Performance

Measured on the reference machine (Windows, release build):

- 10,000 creatures: ~3.3 ms per fixed step, ~10.7 ms spawn.
- 1,000 creatures: ~0.40 ms per fixed step.
- Live speed: 10k at 20x ~4.3x, 1k at 100x ~35x.
- Working set: ~519 MB at the 10k ceiling.

Per-creature physics worlds run in parallel with Rayon; solver and raycast
caches, winner-only replay, parallel spawn and mimalloc keep the hot path
allocation-free. See [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Storage and save compatibility

The port stores its own settings and saves separately from the original game:

- Registry: `HKCU\Software\EvolutionRust`
- Saves: `%USERPROFILE%\AppData\LocalLow\EvolutionRust`

`.evol`, `.creat` and `.evolutiongallery` files are byte-compatible. Copy your
own files into `AppData\LocalLow\EvolutionRust\EvolutionSaves` (or
`GalleryRecordings`) to open them here. Default creature designs from the
original game are not distributed; the editor starts with an empty creature
list.

## Testing

```powershell
cargo test --release
```

The clean-clone suite passes without proprietary data. Tests that compare
against reference recordings are gated behind the `reference-tests` feature:

```powershell
# Only if you have your own extracted/ reference folder.
cargo test --release --features reference-tests
```

## License and credits

**No open-source license is granted for this repository.** Evolution 4.0.5 is
Copyright (c) Keiwan Donyagard, all rights reserved, and is not open source.
The author permits cloning and personal/educational experimentation, but not
relicensing, selling, or redistributing a build. This port follows those terms.
See `LICENSE`, `NOTICE.md`, and
<https://keiwando.com/evolution/faq/open-source/>.

No compiled binaries are distributed here. Build locally for personal or
educational use only.

Original game and assets: **Keiwan Donyagard** —
<https://keiwando.com/evolution>. If you enjoy this project, support the
original.

Third-party Rust crates and vendored fonts keep their own licenses; see
`THIRD_PARTY_NOTICES.md`.
