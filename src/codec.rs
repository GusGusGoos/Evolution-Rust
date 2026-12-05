//! Readers/writers for the original `.creat` and `.evol` file formats.

use std::path::Path;

use crate::data::binary::{Reader, Truncated, Writer};
use crate::data::creature::{BoneData, CreatureDesign, DecorationData, JointData, MuscleData};
use crate::data::scene::{SimulationSceneDescription, Transform2};
use crate::data::settings::{NeuralNetworkSettings, SimulationSettings};
use crate::data::stats::{ChromosomeData, CreatureStats, SimulationData};

pub const CREATURE_HEADER: &[u8; 8] = b"EVOLDSGN";
pub const SIMULATION_HEADER: &[u8; 8] = b"EVOLSIML";

const TAG_JOINTS: u16 = 0;
const TAG_BONES: u16 = 1;
const TAG_MUSCLES: u16 = 2;
const TAG_DECORATIONS: u16 = 3;

fn write_entry_patched(w: &mut Writer, f: impl FnOnce(&mut Writer)) {
    let start = w.len();
    w.u16(0);
    f(w);
    let end = w.len();
    let len = (end - start - 2) as u16;
    w.patch_u16(start, len);
}

pub fn write_creature_design(design: &CreatureDesign, w: &mut Writer) {
    w.raw(CREATURE_HEADER);
    w.u16(1);
    let block = w.begin_block();
    w.string(&design.name);

    let joints = w.begin_block();
    w.u16(TAG_JOINTS);
    w.u32(design.joints.len() as u32);
    for j in &design.joints {
        write_joint(j, w);
    }
    w.end_block(joints);

    let bones = w.begin_block();
    w.u16(TAG_BONES);
    w.u32(design.bones.len() as u32);
    for b in &design.bones {
        write_bone(b, w);
    }
    w.end_block(bones);

    let muscles = w.begin_block();
    w.u16(TAG_MUSCLES);
    w.u32(design.muscles.len() as u32);
    for m in &design.muscles {
        write_muscle(m, w);
    }
    w.end_block(muscles);

    let decorations = w.begin_block();
    w.u16(TAG_DECORATIONS);
    w.u32(design.decorations.len() as u32);
    for d in &design.decorations {
        write_decoration(d, w);
    }
    w.end_block(decorations);

    w.end_block(block);
}

fn write_joint(j: &JointData, w: &mut Writer) {
    write_entry_patched(w, |w| {
        let mut flags = 0u16;
        let write_weight = j.weight != 1.0;
        let write_penalty = j.penalty != 0.0;
        if write_weight {
            flags |= 1;
        }
        if write_penalty {
            flags |= 2;
        }
        w.u16(flags);
        w.i32(j.id);
        w.f32(j.position.x);
        w.f32(j.position.y);
        if write_weight {
            w.f32(j.weight);
        }
        if write_penalty {
            w.f32(j.penalty);
        }
    });
}

fn write_bone(b: &BoneData, w: &mut Writer) {
    write_entry_patched(w, |w| {
        let mut flags = 0u16;
        let write_weight = b.weight != 1.0;
        if write_weight {
            flags |= 1;
        }
        if b.is_wing {
            flags |= 2;
        }
        if b.inverted {
            flags |= 4;
        }
        if b.legacy {
            flags |= 8;
        }
        w.u16(flags);
        w.i32(b.id);
        w.i32(b.start_joint_id);
        w.i32(b.end_joint_id);
        if write_weight {
            w.f32(b.weight);
        }
    });
}

fn write_muscle(m: &MuscleData, w: &mut Writer) {
    write_entry_patched(w, |w| {
        let mut flags = 0u16;
        let write_strength = m.strength != 1.0;
        let write_user = !m.user_id.is_empty();
        if write_strength {
            flags |= 1;
        }
        if m.can_expand {
            flags |= 2;
        }
        if write_user {
            flags |= 4;
        }
        w.u16(flags);
        w.i32(m.id);
        w.i32(m.start_bone_id);
        w.i32(m.end_bone_id);
        if write_strength {
            w.f32(m.strength);
        }
        if write_user {
            let mut s = m.user_id.as_str();
            if s.len() > 10000 {
                let mut cut = 10000;
                while cut > 0 && !s.is_char_boundary(cut) {
                    cut -= 1;
                }
                s = &s[..cut];
            }
            w.string(s);
        }
    });
}

fn write_decoration(d: &DecorationData, w: &mut Writer) {
    write_entry_patched(w, |w| {
        let mut flags = 0u16;
        if d.flip_x {
            flags |= 1;
        }
        if d.flip_y {
            flags |= 2;
        }
        w.u16(flags);
        w.i32(d.id);
        w.i32(d.bone_id);
        w.f32(d.offset.x);
        w.f32(d.offset.y);
        w.f32(d.scale);
        w.f32(d.rotation);
        w.i32(d.decoration_type);
    });
}

/// Reads a creature design including its header. Returns `None` on bad signature/version.
pub fn read_creature_design(r: &mut Reader) -> Option<CreatureDesign> {
    let mut header = [0u8; 8];
    for h in header.iter_mut() {
        *h = r.u8().ok()?;
    }
    if &header != CREATURE_HEADER {
        return None;
    }
    let version = r.u16().ok()?;
    if version > 1 {
        return None;
    }
    let outer_end = r.block_end().ok()?;
    let name = r.string().ok()?;
    let mut joints = Vec::new();
    let mut bones = Vec::new();
    let mut muscles = Vec::new();
    let mut decorations = Vec::new();
    while r.pos() < outer_end {
        let block_end = r.block_end().ok()?;
        let tag = r.u16().ok()?;
        match tag {
            TAG_JOINTS => {
                let count = r.u32().ok()?;
                for _ in 0..count {
                    if let Some(j) = read_joint(r) {
                        joints.push(j);
                    }
                }
            }
            TAG_BONES => {
                let count = r.u32().ok()?;
                for _ in 0..count {
                    if let Some(b) = read_bone(r) {
                        bones.push(b);
                    }
                }
            }
            TAG_MUSCLES => {
                let count = r.u32().ok()?;
                for _ in 0..count {
                    if let Some(m) = read_muscle(r) {
                        muscles.push(m);
                    }
                }
            }
            TAG_DECORATIONS => {
                let count = r.u32().ok()?;
                for _ in 0..count {
                    if let Some(d) = read_decoration(r) {
                        decorations.push(d);
                    }
                }
            }
            _ => {}
        }
        r.seek(block_end);
    }
    r.seek(outer_end);
    Some(CreatureDesign {
        name,
        joints,
        bones,
        muscles,
        decorations,
    })
}

fn read_joint(r: &mut Reader) -> Option<JointData> {
    let end = r.entry_end().ok()?;
    let flags = r.u16().ok()?;
    let id = r.i32().ok()?;
    let x = r.f32().ok()?;
    let y = r.f32().ok()?;
    let weight = if flags & 1 != 0 { r.f32().ok()? } else { 1.0 };
    let penalty = if flags & 2 != 0 { r.f32().ok()? } else { 0.0 };
    r.seek(end);
    Some(JointData {
        id,
        position: macroquad::prelude::Vec2::new(x, y),
        weight,
        penalty,
    })
}

fn read_bone(r: &mut Reader) -> Option<BoneData> {
    let end = r.entry_end().ok()?;
    let flags = r.u16().ok()?;
    let id = r.i32().ok()?;
    let start_joint_id = r.i32().ok()?;
    let end_joint_id = r.i32().ok()?;
    let weight = if flags & 1 != 0 { r.f32().ok()? } else { 1.0 };
    r.seek(end);
    Some(BoneData {
        id,
        start_joint_id,
        end_joint_id,
        weight,
        is_wing: flags & 2 != 0,
        inverted: flags & 4 != 0,
        legacy: flags & 8 != 0,
    })
}

fn read_muscle(r: &mut Reader) -> Option<MuscleData> {
    let end = r.entry_end().ok()?;
    let flags = r.u16().ok()?;
    let id = r.i32().ok()?;
    let start_bone_id = r.i32().ok()?;
    let end_bone_id = r.i32().ok()?;
    let strength = if flags & 1 != 0 { r.f32().ok()? } else { 1.0 };
    let user_id = if flags & 4 != 0 { r.string().ok()? } else { String::new() };
    r.seek(end);
    Some(MuscleData {
        id,
        start_bone_id,
        end_bone_id,
        strength,
        can_expand: flags & 2 != 0,
        user_id,
    })
}

fn read_decoration(r: &mut Reader) -> Option<DecorationData> {
    let end = r.entry_end().ok()?;
    let flags = r.u16().ok()?;
    let id = r.i32().ok()?;
    let bone_id = r.i32().ok()?;
    let x = r.f32().ok()?;
    let y = r.f32().ok()?;
    let scale = r.f32().ok()?;
    let rotation = r.f32().ok()?;
    let decoration_type = r.i32().ok()?;
    r.seek(end);
    Some(DecorationData {
        id,
        bone_id,
        offset: macroquad::prelude::Vec2::new(x, y),
        scale,
        rotation,
        flip_x: flags & 1 != 0,
        flip_y: flags & 2 != 0,
        decoration_type,
    })
}

pub fn encode_creature_design_bytes(design: &CreatureDesign) -> Vec<u8> {
    let mut w = Writer::new();
    write_creature_design(design, &mut w);
    w.into_bytes()
}

pub fn decode_creature_design_bytes(bytes: &[u8]) -> Option<CreatureDesign> {
    let mut r = Reader::new(bytes);
    read_creature_design(&mut r)
}

pub fn write_simulation(data: &SimulationData, w: &mut Writer) {
    w.raw(SIMULATION_HEADER);
    w.u16(1);
    let main = w.begin_block();
    w.u16(data.version as u16);
    data.settings.encode_binary(w);
    data.network_settings.encode_binary(w);
    write_creature_design(&data.creature_design, w);
    data.scene_description.encode_binary(w);
    w.i32(data.last_v2_simulated_generation);
    w.end_block(main);

    let chromo_len = data
        .current_chromosomes
        .first()
        .map(|c| c.len())
        .unwrap_or(0);
    let chromo_block = w.begin_block();
    w.i32(chromo_len as i32);
    let pop = data.settings.population_size.max(0) as usize;
    for i in 0..pop {
        if let Some(row) = data.current_chromosomes.get(i) {
            for j in 0..chromo_len {
                w.f32(*row.get(j).unwrap_or(&0.0));
            }
        } else {
            for _ in 0..chromo_len {
                w.f32(0.0);
            }
        }
    }
    w.end_block(chromo_block);

    w.i32(data.best_creatures.len() as i32);
    for entry in &data.best_creatures {
        if let Some(c) = entry {
            for v in &c.chromosome {
                w.f32(*v);
            }
            c.stats.encode_binary(w);
        } else {
            for _ in 0..chromo_len {
                w.f32(0.0);
            }
            CreatureStats::default().encode_binary(w);
        }
    }
}

pub fn read_simulation(r: &mut Reader, load_all_best: bool) -> Option<SimulationData> {
    let mut header = [0u8; 8];
    for h in header.iter_mut() {
        *h = r.u8().ok()?;
    }
    if &header != SIMULATION_HEADER {
        return None;
    }
    let version = r.u16().ok()?;
    if version > 1 {
        return None;
    }
    let main_end = r.block_end().ok()?;
    let _data_version = r.u16().ok()?;
    let settings = SimulationSettings::decode_binary(r).ok()?;
    let network_settings = NeuralNetworkSettings::decode_binary(r).ok()?;
    let creature_design = read_creature_design(r)?;
    let scene_description = SimulationSceneDescription::decode_binary(r).ok()??;
    let last_v2_simulated_generation = r.i32().ok()?;
    r.seek(main_end);

    let chromo_end = r.block_end().ok()?;
    let chromo_len = r.i32().ok()?.max(0) as usize;
    let mut current_chromosomes = Vec::new();
    for _ in 0..settings.population_size.max(0) {
        let mut row = Vec::with_capacity(chromo_len);
        for _ in 0..chromo_len {
            row.push(r.f32().ok()?);
        }
        current_chromosomes.push(row);
    }
    r.seek(chromo_end);

    let best_count = r.i32().ok()?.max(0) as usize;
    let mut best_creatures = Vec::with_capacity(best_count);
    for i in 0..best_count {
        if !load_all_best && i + 1 < best_count {
            r.skip(chromo_len * 4);
            CreatureStats::skip_binary(r).ok()?;
            best_creatures.push(None);
        } else {
            let mut chromosome = Vec::with_capacity(chromo_len);
            for _ in 0..chromo_len {
                chromosome.push(r.f32().ok()?);
            }
            let stats = CreatureStats::decode_binary(r).ok()?;
            best_creatures.push(Some(ChromosomeData { chromosome, stats }));
        }
    }

    Some(SimulationData {
        version: 3,
        settings,
        network_settings,
        creature_design,
        scene_description,
        best_creatures,
        current_chromosomes,
        last_v2_simulated_generation,
    })
}

pub fn decode_simulation_bytes(bytes: &[u8], load_all_best: bool) -> Option<SimulationData> {
    if bytes.first() == Some(&b'{') {
        let text = std::str::from_utf8(bytes).ok()?;
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        SimulationData::from_json(&value)
    } else {
        let mut r = Reader::new(bytes);
        read_simulation(&mut r, load_all_best)
    }
}

pub fn load_creature_file(path: &Path) -> Option<CreatureDesign> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.first() == Some(&b'{') {
        let text = std::str::from_utf8(&bytes).ok()?;
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        CreatureDesign::from_json(&value)
    } else {
        decode_creature_design_bytes(&bytes)
    }
}

pub fn load_simulation_file(path: &Path, load_all_best: bool) -> Option<SimulationData> {
    let bytes = std::fs::read(path).ok()?;
    decode_simulation_bytes(&bytes, load_all_best)
}

// A helper kept for symmetry with the original unknown-block skip logic.
#[allow(dead_code)]
fn skip_unknown(r: &mut Reader) -> Result<(), Truncated> {
    let end = r.block_end()?;
    r.seek(end);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_phystest4_legacy() {
        let path = Path::new("extracted/reference/saves/PHYSTEST2.creat");
        let Ok(mut design) = load_creature_file(path).ok_or(()) else {
            return;
        };
        for b in &mut design.bones {
            b.legacy = true;
        }
        for m in &mut design.muscles {
            m.strength = 0.0;
        }
        design.name = "PHYSTEST4".to_string();
        let bytes = encode_creature_design_bytes(&design);
        std::fs::write("extracted/reference/saves/PHYSTEST4.creat", bytes).unwrap();
        println!(
            "wrote PHYSTEST4: joints {} bones {} muscles {}",
            design.joints.len(),
            design.bones.len(),
            design.muscles.len()
        );
    }

    #[test]
    fn read_reference_creature_roundtrip() {
        let path = Path::new("extracted/reference/saves/CreatureSaves/FROGGER.creat");
        if !path.exists() {
            return;
        }
        let design = load_creature_file(path).expect("reference .creat should parse");
        assert_eq!(design.joints.len(), 7);
        assert_eq!(design.bones.len(), 6);
        assert_eq!(design.muscles.len(), 5);
    }

    #[test]
    fn read_reference_simulation() {
        let path = Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        if !path.exists() {
            return;
        }
        let data = load_simulation_file(path, true).expect("reference .evol should parse");
        assert_eq!(data.settings.population_size, 10);
        assert_eq!(data.best_creatures.len(), 39);
        assert_eq!(data.current_chromosomes.len(), 10);
        assert_eq!(data.current_chromosomes[0].len(), 170);
    }

    #[test]
    fn probe_frogger_simulation_details() {
        let path = Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        if !path.exists() {
            return;
        }
        let data = load_simulation_file(path, false).expect("reference .evol should parse");
        println!(
            "settings {:?}\nnetwork {:?}\nscene {:?}\ndesign {:?}",
            data.settings, data.network_settings, data.scene_description, data.creature_design
        );
        println!("best count {}", data.best_creatures.len());
        for (i, c) in data.best_creatures.iter().enumerate() {
            if let Some(c) = c {
                println!("best {} stats {:?} chromo {}", i, c.stats, c.chromosome.len());
            }
        }
    }

    #[test]
    fn reencode_reference_creatures_is_byte_identical() {
        let dir = Path::new("extracted/reference/saves/CreatureSaves");
        if !dir.exists() {
            return;
        }
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("creat") {
                continue;
            }
            let original = std::fs::read(&path).unwrap();
            let design = load_creature_file(&path).unwrap();
            let rewritten = encode_creature_design_bytes(&design);
            assert!(
                original == rewritten,
                "{} did not roundtrip byte-identically",
                path.display()
            );
        }
    }

    #[test]
    fn enhanced_simulation_roundtrips_strength_genes() {
        let path = Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        if !path.exists() {
            return;
        }
        let original = std::fs::read(path).unwrap();
        let mut data = decode_simulation_bytes(&original, true).unwrap();
        data.settings.evolve_muscle_strengths = true;
        let base_len = data.current_chromosomes[0].len();
        for chromosome in &mut data.current_chromosomes {
            chromosome.push(0.5);
        }
        for best in data.best_creatures.iter_mut().flatten() {
            best.chromosome.push(0.5);
        }
        let mut w = Writer::new();
        write_simulation(&data, &mut w);
        let decoded = decode_simulation_bytes(&w.into_bytes(), true).unwrap();
        assert!(decoded.settings.evolve_muscle_strengths);
        assert_eq!(decoded.current_chromosomes[0].len(), base_len + 1);
        assert_eq!(decoded.current_chromosomes[0][base_len], 0.5);
        assert!(decoded
            .best_creatures
            .iter()
            .flatten()
            .all(|c| c.chromosome.len() == base_len + 1));
    }

    #[test]
    fn reencode_reference_simulations_is_byte_identical() {
        let dir = Path::new("extracted/reference/saves/EvolutionSaves");
        if !dir.exists() {
            return;
        }
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("evol") {
                continue;
            }
            let original = std::fs::read(&path).unwrap();
            if original.first() == Some(&b'{') {
                continue;
            }
            let data = decode_simulation_bytes(&original, true).unwrap();
            let mut w = Writer::new();
            write_simulation(&data, &mut w);
            let rewritten = w.into_bytes();
            if original != rewritten {
                let first = original
                    .iter()
                    .zip(rewritten.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(original.len().min(rewritten.len()));
                panic!(
                    "{} did not roundtrip byte-identically: len {} -> {}, first diff at {} (orig {:?}, new {:?})\norig ctx {:?}\nnew  ctx {:?}",
                    path.display(),
                    original.len(),
                    rewritten.len(),
                    first,
                    original.get(first),
                    rewritten.get(first),
                    &original[first.saturating_sub(16)..(first + 16).min(original.len())],
                    &rewritten[first.saturating_sub(16)..(first + 16).min(rewritten.len())],
                );
            }
        }
    }
}


#[cfg(test)]
mod legacy_audit {
    use super::*;
    use std::path::PathBuf;

    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else {
                out.push(path);
            }
        }
    }

    #[test]
    #[ignore = "reference audit"]
    fn legacy_flag_audit() {
        let mut paths = Vec::new();
        walk(Path::new("extracted/reference/saves"), &mut paths);
        for path in paths {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            let design = match ext {
                "evol" => load_simulation_file(&path, true).map(|d| d.creature_design),
                "creat" => load_creature_file(&path),
                _ => None,
            };
            let Some(design) = design else { continue };
            let legacy = design.bones.iter().filter(|b| b.legacy).count();
            let mixed = legacy > 0 && legacy < design.bones.len();
            if mixed || legacy > 0 {
                println!(
                    "{:>2}/{:<2} bones legacy {}{}  {}",
                    legacy,
                    design.bones.len(),
                    if mixed { "MIXED " } else { "" },
                    design.name,
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("?")
                );
            }
        }
    }
}
