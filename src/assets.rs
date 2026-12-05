//! Asset root resolution (D005).
//!
//! The shipping build reads a replaceable `assets/` directory next to the
//! executable (or `EVOLUTION_ASSETS`). During development the AssetRipper
//! export is used as a fallback, but only as a source of fonts/textures that
//! are never redistributed with the Rust build.

use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct AssetRoot {
    roots: Vec<PathBuf>,
    no_assets: bool,
}

/// Candidate asset roots in priority order. Relative paths are resolved from
/// both the working directory and the executable's directory; the latter is
/// what makes a double-clicked release build find its shipped `assets/`.
fn candidates(exe_dir: Option<&std::path::Path>, cwd: Option<&std::path::Path>) -> Vec<PathBuf> {
    let mut bases: Vec<PathBuf> = Vec::new();
    if let Some(cwd) = cwd {
        bases.push(cwd.to_path_buf());
    }
    if let Some(exe_dir) = exe_dir {
        if !bases.iter().any(|p| p == exe_dir) {
            bases.push(exe_dir.to_path_buf());
        }
        // Walk up far enough to cover target/<triple>/release and common
        // `build/` or `dist/` layouts.
        let mut parent = exe_dir.parent();
        for _ in 0..4 {
            let Some(dir) = parent else { break };
            if !bases.iter().any(|p| p == dir) {
                bases.push(dir.to_path_buf());
            }
            parent = dir.parent();
        }
    }
    let mut roots = Vec::new();
    // Vendored open assets first (fonts + open textures), then the local
    // AssetRipper export for proprietary sprites (skins) during dev.
    for base in &bases {
        let p = base.join("assets");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    for base in &bases {
        let p = base.join("extracted/ar_project/ExportedProject/Assets");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    roots
}

impl AssetRoot {
    pub fn discover() -> Self {
        let no_assets = std::env::args().any(|a| a == "--no-assets");
        if no_assets {
            return Self {
                roots: Vec::new(),
                no_assets,
            };
        }
        let mut roots = Vec::new();
        if let Ok(dir) = std::env::var("EVOLUTION_ASSETS") {
            let p = PathBuf::from(dir);
            if p.is_dir() {
                roots.push(p);
            }
        }
        // The shipped executable must work when launched by double-clicking,
        // where the working directory is the executable's folder (or an
        // arbitrary Explorer folder). Search relative to the executable and
        // its ancestors as well as the working directory. In a development
        // `cargo build`, the executable lives under target/<triple>/release,
        // so walking three ancestors finds the repository's `assets/`.
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|p| p.to_path_buf()));
        let cwd = std::env::current_dir().ok();
        for p in candidates(exe_dir.as_deref(), cwd.as_deref()) {
            if p.is_dir() && !roots.contains(&p) {
                roots.push(p);
            }
        }
        Self { roots, no_assets }
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    pub fn no_assets(&self) -> bool {
        self.no_assets
    }

    /// Resolve a path relative to the asset roots. Tries vendored `assets/`
    /// first, then the extracted fallback. Returns `None` when assets
    /// are disabled or the file does not exist in any root.
    pub fn path(&self, relative: &str) -> Option<PathBuf> {
        for root in &self.roots {
            let p = root.join(relative);
            if p.exists() {
                return Some(p);
            }
            // Be tolerant of case/layout drift between the vendored tree
            // (`Font/...`, `Resources/...`) and the AssetRipper tree
            // (`Font/...`, `Resources/...` with different capitalisation).
            let lower = relative.to_ascii_lowercase();
            if lower != relative {
                let q = root.join(&lower);
                if q.exists() {
                    return Some(q);
                }
            }
        }
        None
    }

    /// Load a font with a fallback chain. `relative` is the preferred asset;
    /// the first readable font is returned.
    pub async fn font(&self, relative: &str) -> Option<macroquad::text::Font> {
        let candidates = [
            relative,
            "Font/BebasNeue.otf",
            "Font/OpenSans-Bold.ttf",
            "Font/OpenSans-Regular.ttf",
        ];
        for c in candidates {
            if let Some(p) = self.path(c) {
                if let Ok(f) = macroquad::text::load_ttf_font(p.to_string_lossy().as_ref()).await {
                    return Some(f);
                }
            }
        }
        None
    }

    /// Load a texture, returning `None` when unavailable.
    pub async fn texture(&self, relative: &str) -> Option<macroquad::texture::Texture2D> {
        let p = self.path(relative)?;
        macroquad::texture::load_texture(p.to_string_lossy().as_ref())
            .await
            .ok()
    }
}

/// Directory used for user-generated saves in the development build. The
/// production path mirrors Unity's LocalLow folder and is wired in a later
/// milestone; keeping the writer here makes the editor's Save action usable
/// today without touching the reference installation.
pub fn local_save_dir() -> PathBuf {
    crate::saves::persistent_data_dir()
}

#[cfg(test)]
mod asset_root_tests {
    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "evolution_asset_test_{}_{}",
            tag,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::create_dir_all(&p);
        p
    }

    #[test]
    fn vendored_root_wins_over_fallback() {
        let a = unique_temp_dir("a");
        let b = unique_temp_dir("b");
        std::fs::write(a.join("probe.txt"), b"vendored").unwrap();
        std::fs::write(b.join("probe.txt"), b"fallback").unwrap();
        let root = AssetRoot {
            roots: vec![a.clone(), b.clone()],
            no_assets: false,
        };
        let p = root.path("probe.txt").expect("probe resolves");
        assert_eq!(p, a.join("probe.txt"));
        assert_eq!(std::fs::read_to_string(p).unwrap(), "vendored");
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    #[test]
    fn fallback_used_when_vendored_missing() {
        let a = unique_temp_dir("c");
        let b = unique_temp_dir("d");
        std::fs::write(b.join("only_fallback.txt"), b"x").unwrap();
        let root = AssetRoot {
            roots: vec![a.clone(), b.clone()],
            no_assets: false,
        };
        assert_eq!(
            root.path("only_fallback.txt"),
            Some(b.join("only_fallback.txt"))
        );
        assert!(root.path("does_not_exist.txt").is_none());
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    #[test]
    fn executable_ancestors_supply_assets_for_double_click_launch() {
        let base = unique_temp_dir("exe");
        let exe_dir = base.join("target").join("x86_64-pc-windows-gnu").join("release");
        std::fs::create_dir_all(&exe_dir).unwrap();
        std::fs::create_dir_all(base.join("assets").join("Font")).unwrap();
        std::fs::create_dir_all(
            base.join("extracted")
                .join("ar_project")
                .join("ExportedProject")
                .join("Assets"),
        )
        .unwrap();
        let cwd = base.join("unrelated-cwd");
        std::fs::create_dir_all(&cwd).unwrap();

        let found = candidates(Some(&exe_dir), Some(&cwd));
        assert!(
            found.contains(&base.join("assets")),
            "release build must find repo assets from target/<triple>/release: {found:?}"
        );
        let assets_pos = found.iter().position(|p| p == &base.join("assets")).unwrap();
        let extracted_pos = found
            .iter()
            .position(|p| p.ends_with("extracted/ar_project/ExportedProject/Assets"))
            .unwrap();
        assert!(assets_pos < extracted_pos, "vendored assets win: {found:?}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn no_assets_mode_resolves_nothing() {
        let root = AssetRoot {
            roots: Vec::new(),
            no_assets: true,
        };
        assert!(root.is_empty());
        assert!(root.no_assets());
        assert!(root.path("Font/BebasNeue.otf").is_none());
    }
}
