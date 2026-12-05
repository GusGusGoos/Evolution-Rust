use serde_json::{json, Value};

use super::binary::{Reader, Truncated, Writer};
use super::creature::CreatureDesign;
use super::scene::SimulationSceneDescription;
use super::settings::{NeuralNetworkSettings, SimulationSettings};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct CreatureStats {
    pub unclamped_fitness: f32,
    pub fitness: f32,
    pub simulation_time: i32,
    pub horizontal_distance_travelled: f32,
    pub vertical_distance_travelled: f32,
    pub max_jumping_height: f32,
    pub weight: f32,
    pub number_of_bones: i32,
    pub number_of_muscles: i32,
    pub average_speed: f32,
}

fn f(v: &Value, key: &str) -> f32 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32
}

fn i(v: &Value, key: &str) -> i32 {
    v.get(key).and_then(|x| x.as_i64()).unwrap_or(0) as i32
}

impl CreatureStats {
    pub fn to_json(&self) -> Value {
        json!({
            "unclampedFitness": self.unclamped_fitness,
            "fitness": self.fitness,
            "simulationTime": self.simulation_time,
            "horizontalDistanceTravelled": self.horizontal_distance_travelled,
            "verticalDistanceTravelled": self.vertical_distance_travelled,
            "maxJumpHeight": self.max_jumping_height,
            "weight": self.weight,
            "numberOfBones": self.number_of_bones,
            "numberOfMuscles": self.number_of_muscles,
            "averageSpeed": self.average_speed,
        })
    }

    pub fn from_json(v: &Value) -> Self {
        let fitness = f(v, "fitness");
        Self {
            unclamped_fitness: v
                .get("unclampedFitness")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(fitness),
            fitness,
            simulation_time: i(v, "simulationTime"),
            horizontal_distance_travelled: f(v, "horizontalDistanceTravelled"),
            vertical_distance_travelled: f(v, "verticalDistanceTravelled"),
            max_jumping_height: f(v, "maxJumpHeight"),
            weight: f(v, "weight"),
            number_of_bones: i(v, "numberOfBones"),
            number_of_muscles: i(v, "numberOfMuscles"),
            average_speed: f(v, "averageSpeed"),
        }
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        let block = w.begin_block();
        w.u16(0);
        w.f32(self.unclamped_fitness);
        w.f32(self.fitness);
        w.i32(self.simulation_time);
        w.f32(self.horizontal_distance_travelled);
        w.f32(self.vertical_distance_travelled);
        w.f32(self.max_jumping_height);
        w.f32(self.weight);
        w.i32(self.number_of_bones);
        w.i32(self.number_of_muscles);
        w.f32(self.average_speed);
        w.end_block(block);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Self, Truncated> {
        let end = r.block_end()?;
        r.u16()?;
        let s = Self {
            unclamped_fitness: r.f32()?,
            fitness: r.f32()?,
            simulation_time: r.i32()?,
            horizontal_distance_travelled: r.f32()?,
            vertical_distance_travelled: r.f32()?,
            max_jumping_height: r.f32()?,
            weight: r.f32()?,
            number_of_bones: r.i32()?,
            number_of_muscles: r.i32()?,
            average_speed: r.f32()?,
        };
        r.seek(end);
        Ok(s)
    }

    pub fn skip_binary(r: &mut Reader) -> Result<(), Truncated> {
        let end = r.block_end()?;
        r.seek(end);
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChromosomeData {
    pub chromosome: Vec<f32>,
    pub stats: CreatureStats,
}

impl ChromosomeData {
    pub fn to_json(&self) -> Value {
        json!({
            "chromosome": self.chromosome,
            "stats": self.stats.to_json(),
        })
    }

    pub fn from_json(v: &Value) -> Self {
        let chromosome = v
            .get("chromosome")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect()
            })
            .unwrap_or_default();
        let stats = v
            .get("stats")
            .map(CreatureStats::from_json)
            .unwrap_or_default();
        Self { chromosome, stats }
    }
}

#[derive(Debug, Clone)]
pub struct SimulationData {
    pub version: i32,
    pub settings: SimulationSettings,
    pub network_settings: NeuralNetworkSettings,
    pub creature_design: CreatureDesign,
    pub scene_description: SimulationSceneDescription,
    pub best_creatures: Vec<Option<ChromosomeData>>,
    pub current_chromosomes: Vec<Vec<f32>>,
    pub last_v2_simulated_generation: i32,
}

impl SimulationData {
    pub fn new(
        settings: SimulationSettings,
        network_settings: NeuralNetworkSettings,
        creature_design: CreatureDesign,
        scene_description: SimulationSceneDescription,
    ) -> Self {
        Self {
            version: 3,
            settings,
            network_settings,
            creature_design,
            scene_description,
            best_creatures: Vec::new(),
            current_chromosomes: Vec::new(),
            last_v2_simulated_generation: 0,
        }
    }

    pub fn to_json(&self) -> Value {
        // JSON encoding historically drops missing best-creature entries.
        let best: Vec<Value> = self
            .best_creatures
            .iter()
            .flatten()
            .map(ChromosomeData::to_json)
            .collect();
        json!({
            "version": self.version,
            "simulationSettings": self.settings.to_json(),
            "networkSettings": self.network_settings.to_json(),
            "creatureDesign": self.creature_design.to_json(),
            "scene": self.scene_description.to_json(),
            "bestCreatures": best,
            "currentChromosomes": self.current_chromosomes,
            "lastV2SimulationGeneration": self.last_v2_simulated_generation,
        })
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let settings = SimulationSettings::from_json(v.get("simulationSettings")?);
        let network_settings =
            NeuralNetworkSettings::from_json(v.get("networkSettings").unwrap_or(&Value::Null));
        let creature_design = CreatureDesign::from_json(v.get("creatureDesign")?)?;
        let scene_description = SimulationSceneDescription::from_json(v.get("scene")?)?;
        let best_creatures = v
            .get("bestCreatures")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .map(|c| Some(ChromosomeData::from_json(c)))
                    .collect()
            })
            .unwrap_or_default();
        let current_chromosomes = v
            .get("currentChromosomes")
            .and_then(|x| x.as_array())
            .map(|rows| {
                rows.iter()
                    .map(|row| {
                        row.as_array()
                            .map(|cells| {
                                cells
                                    .iter()
                                    .filter_map(|c| c.as_f64().map(|f| f as f32))
                                    .collect()
                            })
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            version: v.get("version").and_then(|x| x.as_i64()).unwrap_or(3) as i32,
            settings,
            network_settings,
            creature_design,
            scene_description,
            best_creatures,
            current_chromosomes,
            last_v2_simulated_generation: v
                .get("lastV2SimulationGeneration")
                .and_then(|x| x.as_i64())
                .unwrap_or(0) as i32,
        })
    }
}
