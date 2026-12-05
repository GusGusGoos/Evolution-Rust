//! Unity PlayerPrefs-compatible registry storage.
//!
//! The port stores its own settings under `HKCU\Software\EvolutionRust`, not in
//! the original game's profile. The encoding mirrors Unity PlayerPrefs:
//! every value name is suffixed with `_h` plus the DJB2-xor hash of the plain
//! key (verified against recorded preference names from the reference
//! installation).
//! Bools/ints are REG_DWORD, strings are UTF-8 REG_BINARY with a trailing NUL,
//! and floats are the 8-byte little-endian IEEE-754 double representation used
//! by the Windows PlayerPrefs backend.

#![cfg(windows)]

use std::ffi::c_void;

type Hkey = isize;
type Dword = u32;

const HKEY_CURRENT_USER: Hkey = -2147483647isize; // 0xFFFFFFFF80000001
const KEY_READ: Dword = 0x20019;
const KEY_WRITE: Dword = 0x20006;
const REG_SZ: Dword = 1;
const REG_BINARY: Dword = 3;
const REG_DWORD: Dword = 4;
const ERROR_SUCCESS: i32 = 0;
const ERROR_FILE_NOT_FOUND: i32 = 2;
const ERROR_MORE_DATA: i32 = 234;

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegOpenKeyExW(
        hkey: Hkey,
        sub_key: *const u16,
        options: Dword,
        sam: Dword,
        result: *mut Hkey,
    ) -> i32;
    fn RegCreateKeyExW(
        hkey: Hkey,
        sub_key: *const u16,
        reserved: Dword,
        class: *const u16,
        options: Dword,
        sam: Dword,
        security: *const c_void,
        result: *mut Hkey,
        disposition: *mut Dword,
    ) -> i32;
    fn RegQueryValueExW(
        hkey: Hkey,
        value_name: *const u16,
        reserved: *mut Dword,
        value_type: *mut Dword,
        data: *mut u8,
        data_size: *mut Dword,
    ) -> i32;
    fn RegSetValueExW(
        hkey: Hkey,
        value_name: *const u16,
        reserved: Dword,
        value_type: Dword,
        data: *const u8,
        data_size: Dword,
    ) -> i32;
    fn RegCloseKey(hkey: Hkey) -> i32;
    #[cfg(test)]
    fn RegDeleteValueW(hkey: Hkey, value_name: *const u16) -> i32;
}

// Isolated from the original game's profile. Existing `.evol` / `.creat`
// files are still byte-compatible; copy them into the EvolutionRust folders.
const SUBKEY: &str = "Software\\EvolutionRust";

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Unity's PlayerPrefs key hash: djb2 with XOR (`hash = hash * 33 ^ c`).
pub fn unity_hash(key: &str) -> u32 {
    let mut hash: u32 = 5381;
    for b in key.bytes() {
        hash = hash.wrapping_mul(33) ^ b as u32;
    }
    hash
}

pub fn value_name(key: &str) -> String {
    format!("{key}_h{}", unity_hash(key))
}

struct Key(Hkey);

impl Drop for Key {
    fn drop(&mut self) {
        unsafe {
            RegCloseKey(self.0);
        }
    }
}

fn open(read: bool) -> Option<Key> {
    let mut handle: Hkey = 0;
    let sub = wide(SUBKEY);
    let access = if read { KEY_READ } else { KEY_READ | KEY_WRITE };
    let rc = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, access, &mut handle) };
    (rc == ERROR_SUCCESS).then_some(Key(handle))
}

fn open_or_create() -> Option<Key> {
    let mut handle: Hkey = 0;
    let mut disposition: Dword = 0;
    let sub = wide(SUBKEY);
    let rc = unsafe {
        RegCreateKeyExW(
            HKEY_CURRENT_USER,
            sub.as_ptr(),
            0,
            std::ptr::null(),
            0,
            KEY_READ | KEY_WRITE,
            std::ptr::null(),
            &mut handle,
            &mut disposition,
        )
    };
    (rc == ERROR_SUCCESS).then_some(Key(handle))
}

fn query_raw(key: &str) -> Option<(Dword, Vec<u8>)> {
    let hkey = open(true)?;
    let name = wide(&value_name(key));
    let mut ty: Dword = 0;
    let mut size: Dword = 0;
    let rc = unsafe {
        RegQueryValueExW(
            hkey.0,
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut ty,
            std::ptr::null_mut(),
            &mut size,
        )
    };
    if rc != ERROR_SUCCESS && rc != ERROR_MORE_DATA {
        return None;
    }
    let mut data = vec![0u8; size as usize];
    let mut ty2 = ty;
    let mut size2 = size;
    let rc = unsafe {
        RegQueryValueExW(
            hkey.0,
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut ty2,
            data.as_mut_ptr(),
            &mut size2,
        )
    };
    if rc != ERROR_SUCCESS {
        return None;
    }
    data.truncate(size2 as usize);
    Some((ty2, data))
}

fn set_raw(key: &str, ty: Dword, data: &[u8]) -> bool {
    let Some(hkey) = open_or_create() else {
        return false;
    };
    let name = wide(&value_name(key));
    let rc = unsafe {
        RegSetValueExW(
            hkey.0,
            name.as_ptr(),
            0,
            ty,
            data.as_ptr(),
            data.len() as Dword,
        )
    };
    rc == ERROR_SUCCESS
}

pub fn get_int(key: &str, default: i32) -> i32 {
    match query_raw(key) {
        Some((REG_DWORD, data)) if data.len() >= 4 => {
            i32::from_le_bytes([data[0], data[1], data[2], data[3]])
        }
        _ => default,
    }
}

pub fn set_int(key: &str, value: i32) -> bool {
    set_raw(key, REG_DWORD, &value.to_le_bytes())
}

pub fn get_bool(key: &str, default: bool) -> bool {
    get_int(key, if default { 1 } else { 0 }) == 1
}

pub fn set_bool(key: &str, value: bool) -> bool {
    set_int(key, if value { 1 } else { 0 })
}

pub fn get_float(key: &str, default: f32) -> f32 {
    match query_raw(key) {
        Some((REG_BINARY, data)) if data.len() == 8 => {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&data);
            f64::from_le_bytes(bytes) as f32
        }
        _ => default,
    }
}

pub fn set_float(key: &str, value: f32) -> bool {
    set_raw(key, REG_BINARY, &(value as f64).to_le_bytes())
}

pub fn get_string(key: &str, default: &str) -> String {
    match query_raw(key) {
        Some((REG_SZ, data)) | Some((REG_BINARY, data)) => {
            let mut bytes = data;
            while bytes.last() == Some(&0) {
                bytes.pop();
            }
            String::from_utf8(bytes).unwrap_or_else(|_| default.to_string())
        }
        _ => default.to_string(),
    }
}

pub fn set_string(key: &str, value: &str) -> bool {
    let mut bytes = value.as_bytes().to_vec();
    bytes.push(0);
    set_raw(key, REG_BINARY, &bytes)
}

/// Test-only PlayerPrefs.DeleteKey equivalent. The shipped game never deletes
/// individual keys (Settings.Reset overwrites them), so this exists to keep
/// the live registry round-trip test self-cleaning.
#[cfg(test)]
fn delete(key: &str) -> bool {
    const KEY_ALL_ACCESS: Dword = 0xF003F;
    let mut handle: Hkey = 0;
    let sub = wide(SUBKEY);
    let rc = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            sub.as_ptr(),
            0,
            KEY_ALL_ACCESS,
            &mut handle,
        )
    };
    if rc != ERROR_SUCCESS {
        return false;
    }
    let hkey = Key(handle);
    let name = wide(&value_name(key));
    let rc = unsafe { RegDeleteValueW(hkey.0, name.as_ptr()) };
    rc == ERROR_SUCCESS
}

/// Preference keys and defaults from `Settings.Initialize`.
pub mod keys {
    pub const SHOW_MUSCLES: &str = "SHOW_MUSCLES_KEY";
    pub const SHOW_MUSCLE_CONTRACTION: &str = "showMuscleContraction";
    pub const HIDDEN_CREATURE_OPACITY: &str = "HIDDEN_CREATURE_OPACITY_KEY";
    pub const DEFAULT_GRID_VISIBILITY: &str = "DEFAULT_GRID_VISIBILITY_KEY";
    pub const FLYING_GRID_VISIBILITY: &str = "FLYING_GRID_VISIBILITY_KEY";
    pub const AUTO_SAVE_ENABLED: &str = "AUTO_SAVE_ENABLED_KEY";
    pub const AUTO_SAVE_DISTANCE: &str = "AUTO_SAVE_DISTANCE_KEY";
    pub const LANGUAGE: &str = "LANGUAGE_KEY";
    pub const VIBRATION_FILTER: &str = "VIBRATION_FILTER_KEY";
    pub const SHOW_ONBOARDING: &str = "SHOW_ONBOARDING_KEY";
    /// `Settings.EditorSettings`: JSON with gridEnabled/gridSize.
    pub const EDITOR_SETTINGS: &str = "EDITOR_SETTINGS_KEY";
    /// `Settings.SimulationSettings`: JSON (key name kept from the original).
    pub const SIMULATION_SETTINGS: &str = "EVOLUTION_SETTINGS";
    /// `Settings.NetworkSettings`: JSON (key name kept from the original).
    pub const NETWORK_SETTINGS: &str = "NEURAL NETWORK SETTINGS";
    /// `Settings.LastCreatureDesign`: JSON creature design restored by the
    /// editor on the next launch.
    pub const LAST_CREATURE_DESIGN: &str = "LAST_CREATURE_DESIGN_KEY";
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimulationPrefs {
    pub show_muscles: bool,
    pub show_muscle_contraction: bool,
    pub hidden_creature_opacity: f32,
    pub default_grid_visibility: f32,
    pub flying_grid_visibility: f32,
    pub auto_save_enabled: bool,
    pub auto_save_distance: i32,
    /// Extra feature: penalise runners/climbers whose joints travel a long
    /// path without net objective progress (V4 gait-aware windows).
    pub vibration_filter_enabled: bool,
}

impl Default for SimulationPrefs {
    fn default() -> Self {
        Self {
            show_muscles: true,
            show_muscle_contraction: false,
            hidden_creature_opacity: 0.225,
            default_grid_visibility: 0.0,
            flying_grid_visibility: 0.5,
            auto_save_enabled: false,
            auto_save_distance: 5,
            vibration_filter_enabled: false,
        }
    }
}

impl SimulationPrefs {
    pub fn load() -> Self {
        let d = Self::default();
        Self {
            show_muscles: get_bool(keys::SHOW_MUSCLES, d.show_muscles),
            show_muscle_contraction: get_bool(
                keys::SHOW_MUSCLE_CONTRACTION,
                d.show_muscle_contraction,
            ),
            hidden_creature_opacity: get_float(
                keys::HIDDEN_CREATURE_OPACITY,
                d.hidden_creature_opacity,
            )
            .clamp(0.0, 1.0),
            default_grid_visibility: get_float(
                keys::DEFAULT_GRID_VISIBILITY,
                d.default_grid_visibility,
            )
            .clamp(0.0, 1.0),
            flying_grid_visibility: get_float(
                keys::FLYING_GRID_VISIBILITY,
                d.flying_grid_visibility,
            )
            .clamp(0.0, 1.0),
            auto_save_enabled: get_bool(keys::AUTO_SAVE_ENABLED, d.auto_save_enabled),
            auto_save_distance: get_int(keys::AUTO_SAVE_DISTANCE, d.auto_save_distance),
            vibration_filter_enabled: get_bool(
                keys::VIBRATION_FILTER,
                d.vibration_filter_enabled,
            ),
        }
    }
}

pub fn set_show_muscles(value: bool) {
    set_bool(keys::SHOW_MUSCLES, value);
}

/// `Settings.ShowOnboarding`: true only until the first launch has shown the
/// tutorial. `Settings.Reset` puts it back to true.
pub fn show_onboarding() -> bool {
    get_bool(keys::SHOW_ONBOARDING, true)
}

pub fn set_show_onboarding(value: bool) {
    set_bool(keys::SHOW_ONBOARDING, value);
}

pub fn set_show_muscle_contraction(value: bool) {
    set_bool(keys::SHOW_MUSCLE_CONTRACTION, value);
}

pub fn set_hidden_creature_opacity(value: f32) {
    set_float(keys::HIDDEN_CREATURE_OPACITY, value.clamp(0.0, 1.0));
}

pub fn set_grid_visibility(value: f32, flying: bool) {
    let key = if flying {
        keys::FLYING_GRID_VISIBILITY
    } else {
        keys::DEFAULT_GRID_VISIBILITY
    };
    set_float(key, value.clamp(0.0, 1.0));
}

pub fn set_auto_save_enabled(value: bool) {
    set_bool(keys::AUTO_SAVE_ENABLED, value);
}

pub fn set_vibration_filter(value: bool) {
    set_bool(keys::VIBRATION_FILTER, value);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_matches_reference_registry_names() {
        assert_eq!(unity_hash("SHOW_MUSCLES_KEY"), 629056707);
        assert_eq!(unity_hash("showMuscleContraction"), 779159101);
        assert_eq!(unity_hash("HIDDEN_CREATURE_OPACITY_KEY"), 4220039581);
        assert_eq!(unity_hash("AUTO_SAVE_ENABLED_KEY"), 3261731206);
        assert_eq!(unity_hash("LANGUAGE_KEY"), 3254237215);
        assert_eq!(unity_hash("SHOW_ONBOARDING_KEY"), 85365898);
        assert_eq!(unity_hash("EVOLUTION_SETTINGS"), 2096248358);
        // Added by the optional X04 filter; it lands in the same Unity key.
        assert_eq!(unity_hash("VIBRATION_FILTER_KEY"), 1103188000);
    }

    #[test]
    fn value_names_match_reference() {
        assert_eq!(value_name("LANGUAGE_KEY"), "LANGUAGE_KEY_h3254237215");
    }

    /// S07: the help dropdown stores its selection in the same LANGUAGE_KEY
    /// value Unity reads. Restore the previous value even on assertion failure.
    #[test]
    fn language_key_round_trips_and_restores() {
        struct Restore(String);
        impl Drop for Restore {
            fn drop(&mut self) {
                set_string(keys::LANGUAGE, &self.0);
            }
        }
        let _restore = Restore(get_string(keys::LANGUAGE, "en"));
        assert!(set_string(keys::LANGUAGE, "de"));
        assert_eq!(get_string(keys::LANGUAGE, "en"), "de");
        assert!(set_string(keys::LANGUAGE, "ru"));
        assert_eq!(get_string(keys::LANGUAGE, "en"), "ru");
        assert_eq!(
            crate::localization::Lang::from_code(&get_string(keys::LANGUAGE, "en")),
            Some(crate::localization::Lang::Ru)
        );
    }

    /// Live registry check against the same HKCU key Unity uses. The unique
    /// name keeps it clear of real saves; the value is deleted afterwards.
    #[test]
    fn registry_round_trip_matches_player_prefs_types() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let key = format!("EVOLUTION_RUST_TEST_{}_{}", std::process::id(), stamp);

        assert_eq!(get_int(&key, -7), -7);
        assert!(set_int(&key, -123456));
        assert_eq!(get_int(&key, 0), -123456);

        assert!(set_bool(&key, true));
        assert!(get_bool(&key, false));
        assert!(set_bool(&key, false));
        assert!(!get_bool(&key, true));

        assert!(set_float(&key, 0.225));
        assert!((get_float(&key, 0.0) - 0.225).abs() < 1e-6);

        assert!(set_string(&key, "de"));
        assert_eq!(get_string(&key, "en"), "de");

        assert!(delete(&key));
        assert_eq!(get_int(&key, 5), 5);
        assert_eq!(get_string(&key, "fallback"), "fallback");
        assert!(!delete(&key));
    }
}
