# Building and running

## Requirements

- Windows 10/11 (the app uses Win32 registry storage for settings)
- Rust stable 1.85+ (edition 2024)
- A C toolchain: MSVC Build Tools (recommended) or MinGW-w64
- Optional: a copy of Evolution 4.0.5 assets for full visual fidelity

## MSVC (recommended)

```powershell
rustup default stable-msvc
cargo build --release
.\target\release\evolution-rust.exe
```

## GNU toolchain

```powershell
rustup toolchain install stable-x86_64-pc-windows-gnu
cargo +stable-x86_64-pc-windows-gnu build --release
.\target\release\evolution-rust.exe
```

`rust-toolchain.toml` pins the generic `stable` channel. On Windows, rustup
selects the host toolchain; the explicit `+toolchain` form above overrides it.

## Assets

The repository ships only open-licensed fonts. At runtime the binary looks for
an `assets/` directory next to the executable, then the optional
`EVOLUTION_ASSETS` root:

```powershell
$env:EVOLUTION_ASSETS = "C:\path\to\your\assets"
```

If no assets are found, `--no-assets` (or simply launching without assets)
uses simplified vector fallbacks for some icons. The original game's sprites,
audio and atlases are not included and must come from your own installation.
The README screenshots were captured with a local asset root, so a clean build
looks less detailed than the screenshots.

Other environment variables:

- `EVOLUTION_SAVE_DIR` - save and gallery-recording root.
- `EVOLUTION_PERF_LOG=1` - per-second fps/physics/population log.

## Settings and saves

- Registry: `HKCU\Software\EvolutionRust`
- Saves: `%USERPROFILE%\AppData\LocalLow\EvolutionRust`

The formats are compatible with the original game. Copy `.evol`, `.creat` and
`.evolutiongallery` files into the matching subfolders to use them.

## Tests

```powershell
cargo test --release
```

Reference-recording tests are gated behind a Cargo feature because they need
the proprietary `extracted/` folder from an AssetRipper export:

```powershell
cargo test --release --features reference-tests
```

Without the feature those tests are listed as ignored, and the rest of the
suite still verifies physics, formats, selection, activation semantics,
experimental options and UI state.

## Performance probes

```powershell
cargo test --release perf_scaling_probe -- --ignored --nocapture
cargo test --release vibration_efficiency_probe -- --ignored --nocapture
cargo test --release experimental_network_options_probe -- --ignored --nocapture
```

Set `EVOLUTION_PERF_LOG=1` to write a per-second frame/physics/population log.

## Troubleshooting

- **The exe is locked during rebuild**: close the running app first.
- **No window appears**: launch from a terminal to see the macroquad error; on
  a headless session you need a desktop.
- **Fonts look wrong**: keep `assets/Font/` next to the exe or set
  `EVOLUTION_ASSETS`.
- **Clean clone test failures**: do not run with `--features reference-tests`
  unless you have the `extracted/` reference data.
