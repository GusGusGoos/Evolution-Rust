//! Help screen content (E18) and help-page localization (S07).
//!
//! The original stores one text asset per language under
//! `Resources/Text/Help/{en,de,pt,ru}.txt` and parses it with
//! `HelpPageParser`: sections are separated by `#%#%#%Section%#%#%#`, the
//! section title and body by `#-#-#-Text-#-#-#`. The body is TextMeshPro rich
//! text containing `<b>`, `<size=N>`, `<voffset>` and `<sprite index=N>`
//! tags; the five sprite indices map into `Help_Sprites.png`.
//!
//! The text files are proprietary and stay outside the repository. They are
//! read from the asset root at runtime (D005). When a language or the whole
//! asset tree is missing, English is used; a small built-in English help is
//! the final `--no-assets` fallback.

use crate::assets::AssetRoot;
use crate::localization::{Lang, HELP_LANGUAGES};
use std::path::Path;

pub const SECTION_SEPARATOR: &str = "#%#%#%Section%#%#%#";
pub const TITLE_SEPARATOR: &str = "#-#-#-Text-#-#-#";

/// TextMeshPro's default size for the help body (`Text Template` in
/// EditorScene). Inline `<size=N>` tags override it.
pub const BASE_SIZE: f32 = 18.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelpPage {
    pub title: String,
    pub text: String,
}

/// One inline run on a source line. Text runs never contain `\n`.
#[derive(Debug, Clone, PartialEq)]
pub enum HelpSpanKind {
    Text(String),
    Sprite(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HelpSpan {
    pub kind: HelpSpanKind,
    pub bold: bool,
    pub size: f32,
}

/// `HelpPageParser.Parse`: split on the section marker, then on the title
/// marker; the title drops embedded newlines (including the file BOM).
pub fn parse_pages(contents: &str) -> Vec<HelpPage> {
    let contents = contents.trim_start_matches('\u{feff}');
    let normalized = contents.replace("\r\n", "\n");
    // `HelpPageParser` splits on the marker *including* its trailing newline.
    // Fall back to the bare marker for hand-written snippets.
    let section_sep = format!("{SECTION_SEPARATOR}\n");
    let title_sep = format!("{TITLE_SEPARATOR}\n");
    let sections: Vec<&str> = if normalized.contains(&section_sep) {
        normalized.split(&section_sep).collect()
    } else {
        normalized.split(SECTION_SEPARATOR).collect()
    };

    sections
        .into_iter()
        .map(|section| {
            let (title, text) = if let Some((title, text)) = section.split_once(&title_sep) {
                (title, text)
            } else if let Some((title, text)) = section.split_once(TITLE_SEPARATOR) {
                (title, text.trim_start_matches('\n'))
            } else {
                (section, "")
            };
            HelpPage {
                title: title.replace('\n', "").trim().to_string(),
                text: text.to_string(),
            }
        })
        .collect()
}

/// Parse one body line into styled runs, honouring the tags used by the four
/// shipped help files. Unknown tags are ignored rather than shown.
pub fn parse_line(line: &str, base_size: f32) -> Vec<HelpSpan> {
    let mut spans: Vec<HelpSpan> = Vec::new();
    let mut text = String::new();
    let mut bold = false;
    let mut size = base_size;
    let mut size_stack: Vec<f32> = vec![base_size];
    let mut bold_stack: Vec<bool> = vec![false];
    let mut rest = line;

    let flush = |text: &mut String, spans: &mut Vec<HelpSpan>, bold: bool, size: f32| {
        if !text.is_empty() {
            spans.push(HelpSpan {
                kind: HelpSpanKind::Text(std::mem::take(text)),
                bold,
                size,
            });
        }
    };

    while let Some(open) = rest.find('<') {
        let (before, after) = rest.split_at(open);
        text.push_str(before);
        let Some(close) = after.find('>') else {
            text.push_str(after);
            rest = "";
            break;
        };
        let tag = &after[1..close];
        rest = &after[close + 1..];
        match tag {
            "b" => {
                flush(&mut text, &mut spans, bold, size);
                bold = true;
                bold_stack.push(true);
            }
            "/b" => {
                flush(&mut text, &mut spans, bold, size);
                bold_stack.pop();
                bold = *bold_stack.last().unwrap_or(&false);
            }
            "/size" => {
                flush(&mut text, &mut spans, bold, size);
                if size_stack.len() > 1 {
                    size_stack.pop();
                }
                size = *size_stack.last().unwrap_or(&base_size);
            }
            "/voffset" | "voffset" => {}
            _ if tag.starts_with("size=") => {
                if let Ok(value) = tag[5..].parse::<f32>() {
                    flush(&mut text, &mut spans, bold, size);
                    size = value.max(1.0);
                    size_stack.push(size);
                }
            }
            _ if tag.starts_with("sprite index=") => {
                flush(&mut text, &mut spans, bold, size);
                if let Ok(index) = tag["sprite index=".len()..].parse::<usize>() {
                    spans.push(HelpSpan {
                        kind: HelpSpanKind::Sprite(index),
                        bold,
                        size,
                    });
                }
            }
            _ if tag.starts_with("voffset=") => {}
            _ => {}
        }
    }
    text.push_str(rest);
    flush(&mut text, &mut spans, bold, size);
    spans
}

/// All help pages for the four shipped languages. Slots follow the original
/// dropdown order: English, Russian, Portuguese, German.
#[derive(Debug, Clone)]
pub struct HelpLibrary {
    pages: [Vec<HelpPage>; 4],
}

impl HelpLibrary {
    pub fn fallback() -> Self {
        let english = parse_pages(FALLBACK_HELP);
        Self {
            pages: [english.clone(), english.clone(), english.clone(), english],
        }
    }

    pub fn load(assets: &AssetRoot) -> Self {
        Self::from_reader(|code| {
            for relative in [
                format!("Resources/text/help/{code}.txt"),
                format!("Resources/Text/Help/{code}.txt"),
            ] {
                if let Some(path) = assets.path(&relative) {
                    if let Ok(contents) = std::fs::read_to_string(path) {
                        return Some(contents);
                    }
                }
            }
            None
        })
    }

    /// Test/development helper: `root` is the Unity `Assets` directory.
    #[allow(dead_code)]
    pub fn load_from_dir(root: &Path) -> Self {
        Self::from_reader(|code| {
            for relative in [
                Path::new("Resources/text/help").join(format!("{code}.txt")),
                Path::new("Resources/Text/Help").join(format!("{code}.txt")),
            ] {
                let path = root.join(relative);
                if let Ok(contents) = std::fs::read_to_string(path) {
                    return Some(contents);
                }
            }
            None
        })
    }

    fn from_reader(mut read: impl FnMut(&str) -> Option<String>) -> Self {
        let usable = |pages: &[HelpPage]| {
            !pages.is_empty()
                && pages
                    .iter()
                    .any(|p| !p.title.is_empty() || !p.text.is_empty())
        };
        let english = read("en")
            .map(|text| parse_pages(&text))
            .filter(|pages| usable(pages))
            .unwrap_or_else(|| parse_pages(FALLBACK_HELP));
        let mut pages: [Vec<HelpPage>; 4] = [
            english.clone(),
            english.clone(),
            english.clone(),
            english.clone(),
        ];
        for lang in HELP_LANGUAGES {
            let slot = lang.help_slot();
            if let Some(contents) = read(lang.code()) {
                let parsed = parse_pages(&contents);
                if usable(&parsed) {
                    pages[slot] = parsed;
                }
            }
        }
        Self { pages }
    }

    pub fn pages(&self, lang: Lang) -> &[HelpPage] {
        &self.pages[lang.help_slot()]
    }
}

/// Small original-English help used with `--no-assets`. It follows the same
/// section format so the tab list, wrapping and sprite fallbacks stay live.
const FALLBACK_HELP: &str = "\
Evolution
#-#-#-Text-#-#-#
<voffset=-0.5em><b><size=40>Evolution</size></b></voffset>                      <size=75><sprite index=4></size>


Using basic components and a neural network, this evolution simulator lets you build creatures that can learn to run, jump, clear an obstacle and climb a steep hill.


#%#%#%Section%#%#%#
The Creatures
#-#-#-Text-#-#-#
<voffset=-0.5em><b><size=40>The Creatures</size></b></voffset>                      <size=75><sprite index=4></size>


Creatures are built from joints, bones and muscles. Joints connect bones and let them rotate, bones form the skeleton, and muscles pull the bones around. <size=30><sprite index=2></size>


#%#%#%Section%#%#%#
The Brain
#-#-#-Text-#-#-#
<voffset=-0.5em><b><size=40>The Brain</size></b></voffset>                      <size=75><sprite index=3></size>


Every creature has a neural network. Its inputs describe the body and the scene; its outputs drive the muscles. Evolution changes the weights, not the structure.


#%#%#%Section%#%#%#
The Simulation
#-#-#-Text-#-#-#
<voffset=-0.5em><b><size=40>The Simulation</size></b></voffset>                      <size=75><sprite index=4></size>


Each generation simulates a population for a fixed time. Fitness selects the parents of the next generation, and recombination plus mutation create their offspring.


#%#%#%Section%#%#%#
General Tips
#-#-#-Text-#-#-#
<voffset=-0.5em><b><size=40>General Tips</size></b></voffset>                      <size=75><sprite index=0></size>


Start with a simple two-joint creature, keep the muscle count low and give the simulation enough time to show a reliable result.
";

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_root(tag: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "evolution_help_test_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(p.join("Resources/text/help")).unwrap();
        p
    }

    #[test]
    fn parser_matches_reference_separators_and_strips_bom() {
        let pages = parse_pages(
            "\u{feff}First\n#-#-#-Text-#-#-#\nBody one\n#%#%#%Section%#%#%#\nSecond\n#-#-#-Text-#-#-#\nBody <b>two</b>\n",
        );
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].title, "First");
        assert_eq!(pages[0].text, "Body one\n");
        assert_eq!(pages[1].title, "Second");
        assert_eq!(pages[1].text, "Body <b>two</b>\n");
    }

    #[test]
    fn inline_parser_keeps_sizes_bold_and_sprite_indices() {
        let spans = parse_line(
            "<voffset=-0.5em><b><size=40>Title</size></b></voffset> <size=75><sprite index=4></size>",
            BASE_SIZE,
        );
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].kind, HelpSpanKind::Text("Title".into()));
        assert!(spans[0].bold);
        assert_eq!(spans[0].size, 40.0);
        assert_eq!(spans[2].kind, HelpSpanKind::Sprite(4));
        assert_eq!(spans[2].size, 75.0);
    }

    #[test]
    fn fallback_library_has_the_five_reference_sections() {
        let library = HelpLibrary::fallback();
        let pages = library.pages(Lang::En);
        let titles: Vec<&str> = pages.iter().map(|p| p.title.as_str()).collect();
        assert_eq!(
            titles,
            [
                "Evolution",
                "The Creatures",
                "The Brain",
                "The Simulation",
                "General Tips"
            ]
        );
        assert!(pages.iter().all(|p| !p.text.is_empty()));
        assert!(pages[0].text.contains("<sprite index=4>"));
    }

    #[test]
    fn missing_language_falls_back_to_english_pages() {
        let root = temp_root("fallback");
        fs::write(
            root.join("Resources/text/help/en.txt"),
            "Only English\n#-#-#-Text-#-#-#\nEnglish body\n",
        )
        .unwrap();
        let library = HelpLibrary::load_from_dir(&root);
        assert_eq!(library.pages(Lang::En)[0].title, "Only English");
        assert_eq!(library.pages(Lang::De)[0].title, "Only English");
        assert_eq!(library.pages(Lang::Ru)[0].title, "Only English");
        let _ = fs::remove_dir_all(&root);
    }

    /// Development-only check against the AssetRipper text export. The folder
    /// is git-ignored, so clean checkouts skip this test by design (same
    /// policy as the codec reference tests).
    #[test]
    fn extracted_help_has_all_languages_pages_and_sprites() {
        let root = Path::new("extracted/ar_project/ExportedProject/Assets");
        if !root.exists() {
            return;
        }
        let library = HelpLibrary::load_from_dir(root);
        for lang in HELP_LANGUAGES {
            let pages = library.pages(lang);
            assert_eq!(pages.len(), 5, "{:?}", lang);
            assert!(pages
                .iter()
                .all(|p| !p.title.is_empty() && !p.text.is_empty()));
            assert!(pages.iter().any(|p| p.text.contains("<sprite index=")));
        }
        // German titles prove the language file was really swapped in.
        assert_eq!(library.pages(Lang::De)[1].title, "Die Kreaturen");
        assert_eq!(library.pages(Lang::Pt)[1].title, "As Criaturas");
        assert_ne!(library.pages(Lang::Ru)[1].title, "The Creatures");
    }
}
