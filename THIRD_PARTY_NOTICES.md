# Third-party notices

This file lists third-party components distributed with or linked by Evolution
Rust. The project's own `LICENSE` grants no rights to these components; each
keeps its own license.

## Fonts (`assets/Font/`)

| File | Family | License |
| --- | --- | --- |
| `BebasNeue.otf` | Bebas Neue by Ryoichi Tsunekawa / Dharma Type | SIL Open Font License 1.1 |
| `OpenSans-Regular.ttf`, `OpenSans-Bold.ttf`, `OpenSans-Light.ttf` | Open Sans by Google | Apache License 2.0 |
| `Roboto-Regular.ttf`, `Roboto-Medium.ttf`, `Roboto-Bold.ttf` | Roboto by Google | Apache License 2.0 |
| `LiberationSans.ttf` | Liberation Sans by Google / Red Hat | SIL Open Font License 1.1 |

Full license texts are vendored next to the fonts:

- `assets/Font/OFL.txt` - SIL Open Font License 1.1
- `assets/Font/APACHE-2.0.txt` - Apache License 2.0
- `assets/Font/FONT-NOTICES.md` - per-font copyright notices

## Rust crates

The full dependency graph and versions are pinned in `Cargo.lock`. Each crate
is used under the license declared in its own package metadata. Principal
dependencies:

- macroquad — MIT / Apache-2.0
- Rayon — MIT / Apache-2.0
- mimalloc — MIT
- serde_json — MIT / Apache-2.0

Run `cargo metadata` or inspect the crate sources in the Cargo registry for the
complete license texts.
