//! Save-file locations, names and writers for `.evolutiongallery` and `.evol`.
//!
//! Evidence: `CreatureRecordingSerializer.cs`, `SimulationSerializer.cs`.
//! Unity's persistentDataPath on Windows is
//! `%USERPROFILE%\AppData\LocalLow\EvolutionRust`; the two subfolders are
//! `GalleryRecordings` and `EvolutionSaves`. This keeps the unofficial port
//! out of the original game's profile.

use std::path::{Path, PathBuf};

use crate::data::binary::Writer;
use crate::data::gallery::GalleryRecording;
use crate::data::stats::SimulationData;

pub fn persistent_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("EVOLUTION_SAVE_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(profile).join("AppData/LocalLow/EvolutionRust");
        return p;
    }
    PathBuf::from("saves")
}

#[derive(Clone, Copy, Debug)]
pub struct LocalDate {
    pub year: u16,
    pub month: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub millis: u16,
}

#[repr(C)]
#[derive(Default)]
struct SystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLocalTime(time: *mut SystemTime);
}

pub fn local_now() -> LocalDate {
    let mut t = SystemTime::default();
    unsafe { GetLocalTime(&mut t) };
    LocalDate {
        year: t.year,
        month: t.month,
        day: t.day,
        hour: t.hour,
        minute: t.minute,
        second: t.second,
        millis: t.milliseconds,
    }
}

/// `DateTime.ToBinary()` for a local DateTime: ticks since 0001-01-01 with the
/// Local kind in the top two bits.
pub fn date_binary(d: LocalDate) -> i64 {
    let days = days_from_civil(d.year as i32, d.month as u32, d.day as u32);
    let secs = (d.hour as i64) * 3600 + (d.minute as i64) * 60 + d.second as i64;
    let ticks = ((days as i64) * 86_400 + secs) * 10_000_000 + (d.millis as i64) * 10_000;
    ticks | (2i64 << 62)
}

/// Howard Hinnant's days_from_civil, with 0001-01-01 as day 0.
fn days_from_civil(year: i32, month: u32, day: u32) -> i32 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_1970 = era * 146_097 + doe as i32 - 719_468;
    days_1970 + 719_162
}

pub fn format_date(d: LocalDate) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let m = MONTHS[(d.month.clamp(1, 12) - 1) as usize];
    format!("{} {:02}, {}", m, d.day, d.year)
}

/// Reverse of `date_binary`: `DateTime.ToBinary()` -> local calendar date.
/// Used for gallery names, which are derived from the recording timestamp
/// rather than the time the save button was pressed.
pub fn date_from_binary(binary: i64) -> LocalDate {
    let ticks = (binary & 0x3FFF_FFFF_FFFF_FFFF).max(0);
    let days = (ticks / 864_000_000_000) as i32;
    let rem = ticks % 864_000_000_000;
    let (year, month, day) = civil_from_days(days);
    let secs = rem / 10_000_000;
    LocalDate {
        year: year as u16,
        month: month as u16,
        day: day as u16,
        hour: (secs / 3600) as u16,
        minute: ((secs / 60) % 60) as u16,
        second: (secs % 60) as u16,
        millis: ((rem % 10_000_000) / 10_000) as u16,
    }
}

/// Howard Hinnant's civil_from_days. `days` counts from 0001-01-01; the
/// algorithm itself uses 1970-01-01 as its epoch, so convert before applying
/// its internal 0000-03-01 offset.
fn civil_from_days(days: i32) -> (i32, u32, u32) {
    let z = days - 719_162 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m as u32, d as u32)
}

fn available_name(dir: &Path, suggested: &str, extension: &str) -> String {
    let mut existing: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                existing.push(name.to_ascii_lowercase());
            }
        }
    }
    let mut candidate = suggested.to_string();
    let mut n = 2;
    while existing.iter().any(|e| {
        e == &format!("{}{}", candidate.to_ascii_lowercase(), extension)
    }) {
        candidate = format!("{suggested} ({n})");
        n += 1;
    }
    candidate
}

/// `CreatureRecordingSerializer.SaveCreatureRecordingFile(recording)`.
pub fn save_gallery(recording: &GalleryRecording) -> Option<String> {
    save_gallery_in(&persistent_data_dir().join("GalleryRecordings"), recording)
}

/// Directory-parameterised writer so the naming/enumeration rules can be
/// tested in a temp folder without touching LocalLow.
fn save_gallery_in(dir: &Path, recording: &GalleryRecording) -> Option<String> {
    std::fs::create_dir_all(dir).ok()?;
    let date = format_date(date_from_binary(recording.date_binary));
    let suggested = format!(
        "{} - {} - Gen {}",
        recording.design.name, date, recording.generation
    );
    let name = available_name(dir, &suggested, ".evolutiongallery");
    let mut w = Writer::new();
    recording.encode_binary(&mut w);
    std::fs::write(dir.join(format!("{name}.evolutiongallery")), w.into_bytes()).ok()?;
    Some(name)
}

/// `SimulationSerializer.SaveSimulation` (binary writes go through the codec
/// already verified byte-identical against reference files). When `existing`
/// is given the file is updated in place, then renamed to the new suggested
/// name if the generation changed, mirroring
/// `SaveSimulationDataUpdatesIntoExistingFile`.
pub fn save_simulation(data: &SimulationData, existing: Option<&Path>) -> Option<PathBuf> {
    let dir = persistent_data_dir().join("EvolutionSaves");
    std::fs::create_dir_all(&dir).ok()?;
    let date = format_date(local_now());
    let suggested = format!(
        "{} - {} - {} - Gen {}",
        data.creature_design.name,
        data.settings.objective.name(),
        date,
        data.best_creatures.len() + 1
    );
    let mut w = Writer::new();
    crate::codec::write_simulation(data, &mut w);
    let bytes = w.into_bytes();

    if let Some(path) = existing.filter(|p| p.exists()) {
        std::fs::write(path, &bytes).ok()?;
        let stem_matches = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case(&suggested))
            .unwrap_or(false);
        if stem_matches {
            return Some(path.to_path_buf());
        }
        let name = available_name(&dir, &suggested, ".evol");
        let new_path = dir.join(format!("{name}.evol"));
        std::fs::rename(path, &new_path).ok()?;
        return Some(new_path);
    }

    let name = available_name(&dir, &suggested, ".evol");
    let path = dir.join(format!("{name}.evol"));
    std::fs::write(&path, &bytes).ok()?;
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_binary_round_trip() {
        let d = LocalDate {
            year: 2026,
            month: 11,
            day: 29,
            hour: 16,
            minute: 42,
            second: 7,
            millis: 123,
        };
        let back = date_from_binary(date_binary(d));
        assert_eq!((back.year, back.month, back.day), (2026, 11, 29));
        assert_eq!((back.hour, back.minute, back.second), (16, 42, 7));
        assert_eq!(back.millis, 123);
        assert_eq!(format_date(back), "Nov 29, 2026");
    }

    /// S06: LocalLow/GalleryRecordings enumeration and unique names. Uses a
    /// temp folder so the test never writes into the real LocalLow data.
    #[test]
    fn gallery_writer_uses_local_date_and_case_insensitive_unique_names() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "evolution_saves_test_{}_{}",
            std::process::id(),
            stamp
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let recording = GalleryRecording {
            generation: 7,
            date_binary: date_binary(LocalDate {
                year: 2026,
                month: 11,
                day: 29,
                hour: 16,
                minute: 42,
                second: 7,
                millis: 0,
            }),
            task: crate::data::creature::Objective::Running,
            stats: Default::default(),
            network_input_count: 8,
            network_output_count: 20,
            network_settings: Default::default(),
            design: crate::data::creature::CreatureDesign {
                name: "TESTER".to_string(),
                ..Default::default()
            },
            scene: Default::default(),
            movement: Default::default(),
        };

        let first = save_gallery_in(&dir, &recording).expect("first gallery save");
        assert_eq!(first, "TESTER - Nov 29, 2026 - Gen 7");
        let first_path = dir.join(format!("{first}.evolutiongallery"));
        let bytes = std::fs::read(&first_path).expect("saved bytes");
        assert_eq!(&bytes[..8], crate::data::gallery::GALLERY_HEADER);

        let second = save_gallery_in(&dir, &recording).expect("second gallery save");
        assert_eq!(second, "TESTER - Nov 29, 2026 - Gen 7 (2)");
        // Enumeration is case-insensitive, matching Unity's file-name check.
        std::fs::write(
            dir.join("TESTER - Nov 29, 2026 - Gen 7 (3).EVOLUTIONGALLERY"),
            b"decoy",
        )
        .expect("uppercase decoy");
        let third = save_gallery_in(&dir, &recording).expect("third gallery save");
        assert_eq!(third, "TESTER - Nov 29, 2026 - Gen 7 (4)");
        assert!(dir.join(format!("{third}.evolutiongallery")).exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
