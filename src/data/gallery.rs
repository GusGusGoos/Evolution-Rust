//! `.evolutiongallery` recordings: a creature design + scene + sampled joint
//! positions and muscle forces from one recorded simulation.

use macroquad::prelude::Vec2;

use super::binary::{Reader, Truncated, Writer};
use super::creature::{CreatureDesign, Objective};
use super::scene::SimulationSceneDescription;
use super::settings::NeuralNetworkSettings;
use super::stats::CreatureStats;

pub const GALLERY_HEADER: &[u8; 8] = b"EVOLGALL";

#[derive(Debug, Clone, Default)]
pub struct MovementData {
    pub timestamps: Vec<f32>,
    /// Joint-major: `joint_positions[joint][sample]`.
    pub joint_positions: Vec<Vec<Vec2>>,
    /// Muscle-major: `muscle_forces[muscle][sample]`.
    pub muscle_forces: Vec<Vec<f32>>,
}

impl MovementData {
    pub fn sample_count(&self) -> usize {
        self.timestamps.len()
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        let block = w.begin_block();
        w.u16(0);
        w.i32(self.timestamps.len() as i32);
        for t in &self.timestamps {
            w.f32(*t);
        }
        w.i32(self.joint_positions.len() as i32);
        for joint in &self.joint_positions {
            for p in joint {
                w.f32(p.x);
                w.f32(p.y);
            }
        }
        w.i32(self.muscle_forces.len() as i32);
        for muscle in &self.muscle_forces {
            for f in muscle {
                w.f32(*f);
            }
        }
        w.end_block(block);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Self, Truncated> {
        let block = r.block_end()?;
        r.u16()?;
        let samples = r.i32()?.max(0) as usize;
        let mut timestamps = Vec::with_capacity(samples);
        for _ in 0..samples {
            timestamps.push(r.f32()?);
        }
        let joints = r.i32()?.max(0) as usize;
        let mut joint_positions = Vec::with_capacity(joints);
        for _ in 0..joints {
            let mut row = Vec::with_capacity(samples);
            for _ in 0..samples {
                row.push(Vec2::new(r.f32()?, r.f32()?));
            }
            joint_positions.push(row);
        }
        let muscles = r.i32()?.max(0) as usize;
        let mut muscle_forces = Vec::with_capacity(muscles);
        for _ in 0..muscles {
            let mut row = Vec::with_capacity(samples);
            for _ in 0..samples {
                row.push(r.f32()?);
            }
            muscle_forces.push(row);
        }
        r.seek(block);
        Ok(Self {
            timestamps,
            joint_positions,
            muscle_forces,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GalleryRecording {
    pub generation: i32,
    pub date_binary: i64,
    pub task: Objective,
    pub stats: CreatureStats,
    pub network_input_count: i32,
    pub network_output_count: i32,
    pub network_settings: NeuralNetworkSettings,
    pub design: CreatureDesign,
    pub scene: SimulationSceneDescription,
    pub movement: MovementData,
}

impl GalleryRecording {
    pub fn encode_binary(&self, w: &mut Writer) {
        w.raw(GALLERY_HEADER);
        w.u16(1);
        let block = w.begin_block();
        w.i32(self.generation);
        w.raw(&self.date_binary.to_le_bytes());
        w.u8(self.task as u8);
        self.stats.encode_binary(w);
        w.i32(self.network_input_count);
        w.i32(self.network_output_count);
        self.network_settings.encode_binary(w);
        w.end_block(block);
        crate::codec::write_creature_design(&self.design, w);
        self.scene.encode_binary(w);
        self.movement.encode_binary(w);
    }

    pub fn decode_binary(r: &mut Reader) -> Option<Self> {
        let mut header = [0u8; 8];
        for h in header.iter_mut() {
            *h = r.u8().ok()?;
        }
        if &header != GALLERY_HEADER {
            return None;
        }
        if r.u16().ok()? > 1 {
            return None;
        }
        let block = r.block_end().ok()?;
        let generation = r.i32().ok()?;
        let mut date = [0u8; 8];
        for b in date.iter_mut() {
            *b = r.u8().ok()?;
        }
        let date_binary = i64::from_le_bytes(date);
        let task = Objective::from_u8(r.u8().ok()?);
        let stats = CreatureStats::decode_binary(r).ok()?;
        let network_input_count = r.i32().ok()?;
        let network_output_count = r.i32().ok()?;
        let network_settings = NeuralNetworkSettings::decode_binary(r).ok()?;
        r.seek(block);
        let design = crate::codec::read_creature_design(r)?;
        let scene = SimulationSceneDescription::decode_binary(r)
            .ok()??
            ;
        let movement = MovementData::decode_binary(r).ok()?;
        Some(Self {
            generation,
            date_binary,
            task,
            stats,
            network_input_count,
            network_output_count,
            network_settings,
            design,
            scene,
            movement,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_phystest1() {
        for name in ["PHYSTEST1.evolutiongallery", "PHYSTEST2.evolutiongallery", "PHYSTEST3.evolutiongallery", "PHYSTEST4.evolutiongallery", "ZEROFORCE.evolutiongallery", "FROGGER_GEN61.evolutiongallery"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("extracted/reference/saves")
                .join(name);
            let Ok(bytes) = std::fs::read(&path) else {
                println!("missing {}", path.display());
                continue;
            };
            let mut r = Reader::new(&bytes);
            let g = GalleryRecording::decode_binary(&mut r).expect("decode");
            println!("=== {name}");
            println!(
                "gen {} task {:?} joints {} bones {} muscles {} samples {} t[{:.4}..{:.4}]",
                g.generation,
                g.task,
                g.design.joints.len(),
                g.design.bones.len(),
                g.design.muscles.len(),
                g.movement.sample_count(),
                g.movement.timestamps.first().copied().unwrap_or(0.0),
                g.movement.timestamps.last().copied().unwrap_or(0.0),
            );
            println!("design: {}", serde_json::to_string(&g.design.to_json()).unwrap());
            println!("stats: {:?}", g.stats);
            for (i, joint) in g.design.joints.iter().enumerate() {
                println!(
                    "joint {} design ({:.4},{:.4}) weight {:.4}",
                    i, joint.position.x, joint.position.y, joint.weight
                );
                let n = g.movement.sample_count();
                for s in [0, 1, 2, 5, 10, 20, 50, 100, n / 2, n - 1] {
                    if s < n {
                        println!(
                            "  s{:>3} t={:.4} ({:.4},{:.4})",
                            s,
                            g.movement.timestamps[s],
                            g.movement.joint_positions[i][s].x,
                            g.movement.joint_positions[i][s].y
                        );
                    }
                }
            }
            for (mi, force) in g.movement.muscle_forces.iter().enumerate() {
                let min = force.iter().copied().fold(f32::MAX, f32::min);
                let max = force.iter().copied().fold(f32::MIN, f32::max);
                println!(
                    "muscle {} force min {:.2} max {:.2} first {} last {}",
                    mi,
                    min,
                    max,
                    force.first().copied().unwrap_or(0.0),
                    force.last().copied().unwrap_or(0.0)
                );
                for s in [0, 1, 2, 5, 10, 20, 50, 100, force.len() / 2, force.len() - 1] {
                    if s < force.len() {
                        println!("  f{:>3} t={:.4} {:.2}", s, g.movement.timestamps[s], force[s]);
                    }
                }
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn decode_reference_galleries() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/GalleryRecordings");
        let mut count = 0;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("evolutiongallery") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let mut r = Reader::new(&bytes);
            let g = GalleryRecording::decode_binary(&mut r).expect("decode");
            assert_eq!(r.remaining(), 0);
            println!(
                "{}: gen {} task {:?} joints {} muscles {} samples {} t[{:.4}..{:.4}] net {}->{}",
                path.file_name().unwrap().to_string_lossy(),
                g.generation,
                g.task,
                g.design.joints.len(),
                g.design.muscles.len(),
                g.movement.sample_count(),
                g.movement.timestamps.first().copied().unwrap_or(0.0),
                g.movement.timestamps.last().copied().unwrap_or(0.0),
                g.network_input_count,
                g.network_output_count,
            );
            println!("  design: {}", serde_json::to_string(&g.design.to_json()).unwrap());
            println!(
                "  first timestamps: {:?}",
                &g.movement.timestamps[..10.min(g.movement.sample_count())]
            );
            for (m, force) in g.movement.muscle_forces.iter().enumerate() {
                println!(
                    "  muscle {} first forces: {:?}",
                    m,
                    &force[..10.min(force.len())]
                );
            }
            for (i, joint) in g.design.joints.iter().enumerate() {
                let p0 = g.movement.joint_positions[i][0];
                let pn = g.movement.joint_positions[i][g.movement.sample_count() - 1];
                println!(
                    "  joint {} design ({:.2},{:.2}) start ({:.2},{:.2}) end ({:.2},{:.2})",
                    i, joint.position.x, joint.position.y, p0.x, p0.y, pn.x, pn.y
                );
                if i < 2 {
                    println!(
                        "    first poses: {:?}",
                        &g.movement.joint_positions[i][..6.min(g.movement.sample_count())]
                    );
                }
            }
            println!("  scene: {}", serde_json::to_string(&g.scene.to_json()).unwrap());
            count += 1;
        }
        assert!(count > 0);
    }
}
