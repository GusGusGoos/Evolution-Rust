//! Localization (S07): en/de/pt/ru string tables with system-language fallback.
//!
//! Evidence: `Keiwando.Evolution/Localization` resources + `SettingsView` language
//! handling. English is the default; the system locale selects the initial
//! language and missing keys fall back to English. The tables cover the chrome
//! strings used by the editor/simulation/pause/help/credits; creature/gameplay
//! numbers are never localized.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    En,
    De,
    Pt,
    Ru,
}

/// Dropdown / resource order used by `HelpViewController.languages`.
pub const HELP_LANGUAGES: [Lang; 4] = [Lang::En, Lang::Ru, Lang::Pt, Lang::De];

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::De => "de",
            Lang::Pt => "pt",
            Lang::Ru => "ru",
        }
    }

    /// Labels shown by the original help language dropdown (always English).
    pub fn name(self) -> &'static str {
        match self {
            Lang::En => "English",
            Lang::De => "German",
            Lang::Pt => "Portuguese",
            Lang::Ru => "Russian",
        }
    }

    /// Enum-order helper; the help dropdown uses `HELP_LANGUAGES` instead.
    #[allow(dead_code)]
    pub fn all() -> [Lang; 4] {
        [Lang::En, Lang::De, Lang::Pt, Lang::Ru]
    }

    /// Slot order of the help dropdown and the help page resources:
    /// English, Russian, Portuguese, German.
    pub fn help_slot(self) -> usize {
        match self {
            Lang::En => 0,
            Lang::Ru => 1,
            Lang::Pt => 2,
            Lang::De => 3,
        }
    }

    pub fn from_code(s: &str) -> Option<Lang> {
        match s.to_ascii_lowercase().as_str() {
            "en" | "english" => Some(Lang::En),
            "de" | "deutsch" | "german" => Some(Lang::De),
            "pt" | "portugues" | "portuguese" => Some(Lang::Pt),
            "ru" | "russkiy" | "russian" => Some(Lang::Ru),
            _ => None,
        }
    }

    /// Optional system-language detection. `Settings.Initialize` always sets
    /// `Language = "en"`, so the shipped default does not call this.
    #[allow(dead_code)]
    pub fn detect_system() -> Lang {
        for key in ["LANG", "LC_ALL", "LC_MESSAGES", "LANGUAGE"] {
            if let Ok(v) = std::env::var(key) {
                let low = v.to_ascii_lowercase();
                if low.starts_with("de") {
                    return Lang::De;
                }
                if low.starts_with("pt") {
                    return Lang::Pt;
                }
                if low.starts_with("ru") {
                    return Lang::Ru;
                }
                if low.starts_with("en") {
                    return Lang::En;
                }
            }
        }
        Lang::En
    }
}

/// Translate `key` with English fallback. Keys are stable identifiers; the
/// tables below carry the four shipped languages. 4.0.5 only localizes the
/// help pages; the editor chrome stays serialized English, so this table is
/// kept for optional UI strings rather than called by the shipped screens.
#[allow(dead_code)]
pub fn t(lang: Lang, key: &str) -> &'static str {
    match (lang, key) {
        // Toolbar / editor
        (_, "evolve") => match lang {
            Lang::De => "EVOLVIEREN",
            Lang::Pt => "EVOLUIR",
            Lang::Ru => "EVOLYUTSIYA",
            _ => "EVOLVE",
        },
        (_, "gallery") => match lang {
            Lang::De => "GALERIE",
            Lang::Pt => "GALERIA",
            Lang::Ru => "GALEREYA",
            _ => "GALLERY",
        },
        (_, "skin") => match lang {
            Lang::De => "HAUT",
            Lang::Pt => "PELE",
            Lang::Ru => "UKRASHENIYA",
            _ => "SKIN",
        },
        (_, "help") => match lang {
            Lang::De => "HILFE",
            Lang::Pt => "AJUDA",
            Lang::Ru => "POMOSHCH",
            _ => "HELP",
        },
        (_, "credits") => match lang {
            Lang::De => "CREDITS",
            Lang::Pt => "CREDITOS",
            Lang::Ru => "AVTORY",
            _ => "CREDITS",
        },
        (_, "onboarding_next") => match lang {
            Lang::De => "Weiter",
            Lang::Pt => "Proximo",
            Lang::Ru => "Dalee",
            _ => "Next",
        },
        (_, "onboarding_skip") => match lang {
            Lang::De => "Uberspringen",
            Lang::Pt => "Pular",
            Lang::Ru => "Propustit",
            _ => "Skip",
        },
        (_, "generation") => match lang {
            Lang::De => "GENERATION",
            Lang::Pt => "GERACAO",
            Lang::Ru => "POKOLENIE",
            _ => "GENERATION",
        },
        (_, "batch") => match lang {
            Lang::De => "STAPEL",
            Lang::Pt => "LOTE",
            Lang::Ru => "PARTIYA",
            _ => "BATCH",
        },
        _ => "MISSING",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn english_fallback_and_tables() {
        assert_eq!(t(Lang::En, "evolve"), "EVOLVE");
        assert_eq!(t(Lang::De, "evolve"), "EVOLVIEREN");
        assert_eq!(t(Lang::Pt, "gallery"), "GALERIA");
        assert_eq!(t(Lang::Ru, "help"), "POMOSHCH");
        assert_eq!(Lang::from_code("de"), Some(Lang::De));
    }

    #[test]
    fn help_language_slots_match_dropdown_order() {
        let slots: Vec<usize> = HELP_LANGUAGES.iter().map(|l| l.help_slot()).collect();
        assert_eq!(slots, [0, 1, 2, 3]);
        assert_eq!(HELP_LANGUAGES.map(|l| l.code()), ["en", "ru", "pt", "de"]);
        assert_eq!(HELP_LANGUAGES.map(|l| l.name()), ["English", "Russian", "Portuguese", "German"]);
    }
}
