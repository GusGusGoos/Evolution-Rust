use serde_json::{json, Value};

use super::binary::{Reader, Truncated, Writer};
use super::creature::{
    MutationAlgorithm, Objective, RecombinationAlgorithm, SelectionAlgorithm,
};

/// `EditorSettings` (grid snapping). Persisted as JSON under
/// `Settings.EditorSettings`; defaults mirror `EditorSettings.Default`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EditorSettings {
    pub grid_enabled: bool,
    pub grid_size: f32,
}

impl Default for EditorSettings {
    fn default() -> Self {
        Self {
            grid_enabled: false,
            grid_size: 1.0,
        }
    }
}

impl EditorSettings {
    pub fn to_json(&self) -> Value {
        json!({
            "gridEnabled": self.grid_enabled,
            "gridSize": self.grid_size,
        })
    }

    pub fn from_json(v: &Value) -> Self {
        let d = Self::default();
        Self {
            grid_enabled: bool_field(v, "gridEnabled", d.grid_enabled),
            grid_size: float_field(v, "gridSize", d.grid_size).clamp(1.0, 3.0),
        }
    }

    pub fn encode(&self) -> String {
        self.to_json().to_string()
    }

    /// `EditorSettings.Decode`: an empty or malformed value falls back to the
    /// defaults (the original wraps this in a try/catch).
    pub fn decode(encoded: &str) -> Self {
        if encoded.is_empty() {
            return Self::default();
        }
        serde_json::from_str::<Value>(encoded)
            .ok()
            .map(|v| Self::from_json(&v))
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimulationSettings {
    pub keep_best_creatures: bool,
    pub simulation_time: i32,
    pub population_size: i32,
    pub simulate_in_batches: bool,
    pub batch_size: i32,
    pub objective: Objective,
    pub mutation_rate: f32,
    pub selection_algorithm: SelectionAlgorithm,
    pub recombination_algorithm: RecombinationAlgorithm,
    pub mutation_algorithm: MutationAlgorithm,
    /// Optional enhancement: append one inherited multiplier gene per muscle.
    /// Off by default, so the original chromosome layout and saves are
    /// unchanged. Stored in the unused settings flags field and JSON.
    pub evolve_muscle_strengths: bool,
    /// Optional ground friction override. 1.0 is the original PhysX material
    /// value; only serialized when it differs so default saves stay byte
    /// identical.
    pub ground_friction: f32,
}

impl Default for SimulationSettings {
    fn default() -> Self {
        Self {
            keep_best_creatures: true,
            simulation_time: 10,
            population_size: 10,
            simulate_in_batches: false,
            batch_size: 10,
            objective: Objective::Running,
            mutation_rate: 0.5,
            selection_algorithm: SelectionAlgorithm::RankProportional,
            recombination_algorithm: RecombinationAlgorithm::OnePointCrossover,
            mutation_algorithm: MutationAlgorithm::Global,
            evolve_muscle_strengths: false,
            ground_friction: 1.0,
        }
    }
}

fn int_field(v: &Value, key: &str, default: i32) -> i32 {
    v.get(key).and_then(|x| x.as_i64()).map(|x| x as i32).unwrap_or(default)
}

fn float_field(v: &Value, key: &str, default: f32) -> f32 {
    v.get(key)
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

fn bool_field(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}

impl SimulationSettings {
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "keepBestCreatures": self.keep_best_creatures,
            "simulationTime": self.simulation_time,
            "populationSize": self.population_size,
            "simulateInBatches": self.simulate_in_batches,
            "batchSize": self.batch_size,
            "objective": self.objective as u8,
            "mutationRate": self.mutation_rate,
            "selectionAlgorithm": self.selection_algorithm as u8,
            "recombinationAlgorithm": self.recombination_algorithm as u8,
            "mutationAlgorithm": self.mutation_algorithm as u8,
            "evolveMuscleStrengths": self.evolve_muscle_strengths,
        });
        if (self.ground_friction - 1.0).abs() > 1e-5 {
            v["groundFriction"] = json!(self.ground_friction);
        }
        v
    }

    pub fn from_json(v: &Value) -> Self {
        let d = Self::default();
        // The original reads "task" when present for old saves.
        let objective_key = if v.get("task").is_some() { "task" } else { "objective" };
        Self {
            keep_best_creatures: bool_field(v, "keepBestCreatures", d.keep_best_creatures),
            simulation_time: int_field(v, "simulationTime", d.simulation_time),
            population_size: int_field(v, "populationSize", d.population_size),
            simulate_in_batches: bool_field(v, "simulateInBatches", d.simulate_in_batches),
            batch_size: int_field(v, "batchSize", d.batch_size),
            objective: Objective::from_u8(int_field(v, objective_key, d.objective as i32) as u8),
            mutation_rate: float_field(v, "mutationRate", d.mutation_rate),
            selection_algorithm: SelectionAlgorithm::from_u8(
                int_field(v, "selectionAlgorithm", d.selection_algorithm as i32) as u8,
            ),
            recombination_algorithm: RecombinationAlgorithm::from_u8(
                int_field(v, "recombinationAlgorithm", d.recombination_algorithm as i32) as u8,
            ),
            mutation_algorithm: MutationAlgorithm::from_u8(
                int_field(v, "mutationAlgorithm", d.mutation_algorithm as i32) as u8,
            ),
            evolve_muscle_strengths: bool_field(
                v,
                "evolveMuscleStrengths",
                d.evolve_muscle_strengths,
            ),
            ground_friction: float_field(v, "groundFriction", d.ground_friction)
                .clamp(0.0, 2.0),
        }
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        let block = w.begin_block();
        // Bit 0 is the optional muscle-strength genome flag. Bit 1 marks an
        // optional trailing ground-friction override. The original writes 0
        // and its decoder seeks to the block end, so both stay byte-compatible.
        let flags = (if self.evolve_muscle_strengths { 1 } else { 0 })
            | (if (self.ground_friction - 1.0).abs() > 1e-5 {
                2
            } else {
                0
            });
        w.u16(flags);
        w.bool(self.keep_best_creatures);
        w.i32(self.simulation_time);
        w.i32(self.population_size);
        w.bool(self.simulate_in_batches);
        w.i32(self.batch_size);
        w.u8(self.objective as u8);
        w.f32(self.mutation_rate);
        w.u8(self.selection_algorithm as u8);
        w.u8(self.recombination_algorithm as u8);
        w.u8(self.mutation_algorithm as u8);
        if flags & 2 != 0 {
            w.f32(self.ground_friction);
        }
        w.end_block(block);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Self, Truncated> {
        let end = r.block_end()?;
        let flags = r.u16()?;
        let keep_best_creatures = r.bool()?;
        let simulation_time = r.i32()?;
        let population_size = r.i32()?;
        let simulate_in_batches = r.bool()?;
        let batch_size = r.i32()?;
        let objective = Objective::from_u8(r.u8()?);
        let mutation_rate = r.f32()?;
        let selection_algorithm = SelectionAlgorithm::from_u8(r.u8()?);
        let recombination_algorithm = RecombinationAlgorithm::from_u8(r.u8()?);
        let mutation_algorithm = MutationAlgorithm::from_u8(r.u8()?);
        let ground_friction = if flags & 2 != 0 {
            r.f32()?.clamp(0.0, 2.0)
        } else {
            1.0
        };
        r.seek(end);
        Ok(Self {
            keep_best_creatures,
            simulation_time,
            population_size,
            simulate_in_batches,
            batch_size,
            objective,
            mutation_rate,
            selection_algorithm,
            recombination_algorithm,
            mutation_algorithm,
            evolve_muscle_strengths: flags & 1 != 0,
            ground_friction,
        })
    }
}

/// Hidden-layer activation for the feed-forward network (experimental,
/// additive to 4.0.5). The output layer always stays on sigmoid so the
/// original 0..1 -> contract/expand muscle mapping is preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActivationFunction {
    /// The original 4.0.5 activation. Default, so a fresh install and every
    /// pre-existing save reproduce the original network exactly.
    #[default]
    Sigmoid = 0,
    Tanh = 1,
    Relu = 2,
    LeakyRelu = 3,
    Elu = 4,
    /// Swish / SiLU. Strong locomotion-control result in the TD3/MuJoCo
    /// comparison (Abdool & Dear, 2023).
    Silu = 5,
    /// GELU tanh approximation. Best final reward with ARS in the 2026
    /// neuroevolution activation study.
    Gelu = 6,
    /// Swim (k = 0.5): a smooth, non-monotonic activation designed
    /// specifically for locomotion control (`x/2 * (kx/sqrt(1+k^2x^2)+1)`).
    Swim = 7,
}

impl ActivationFunction {
    pub const ALL: [Self; 8] = [
        Self::Sigmoid,
        Self::Tanh,
        Self::Relu,
        Self::LeakyRelu,
        Self::Elu,
        Self::Silu,
        Self::Gelu,
        Self::Swim,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Sigmoid => "Sigmoid",
            Self::Tanh => "Tanh",
            Self::Relu => "ReLU",
            Self::LeakyRelu => "Leaky ReLU",
            Self::Elu => "ELU",
            Self::Silu => "Swish (SiLU)",
            Self::Gelu => "GELU",
            Self::Swim => "Swim",
        }
    }

    pub fn from_u8(value: u8) -> Self {
        Self::ALL.get(value as usize).copied().unwrap_or_default()
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// Applies the hidden-layer nonlinearity. Kept branch-predictable and
    /// allocation-free because this runs for every hidden node of every
    /// creature on every fixed step.
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Self::Tanh => x.tanh(),
            Self::Relu => x.max(0.0),
            Self::LeakyRelu => {
                if x >= 0.0 {
                    x
                } else {
                    0.01 * x
                }
            }
            Self::Elu => {
                if x >= 0.0 {
                    x
                } else {
                    x.exp() - 1.0
                }
            }
            Self::Silu => x / (1.0 + (-x).exp()),
            Self::Gelu => {
                0.5 * x * (1.0 + (0.797_884_56 * (x + 0.044_715 * x * x * x)).tanh())
            }
            Self::Swim => {
                const K: f32 = 0.5;
                let kx = K * x;
                0.5 * x * (kx / (1.0 + kx * kx).sqrt() + 1.0)
            }
        }
    }
}

/// Initial weight distribution for newly spawned random chromosomes
/// (experimental, additive to 4.0.5). Evolution can still mutate any weight
/// within the original `[-3, 3]` range, so this only changes the starting
/// point of a lineage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightInit {
    /// The original 4.0.5 uniform `[-3, 3]` distribution.
    #[default]
    Original = 0,
    /// Uniform Xavier/Glorot: `sqrt(6 / (fan_in + fan_out))`.
    Xavier = 1,
    /// Uniform He/Kaiming: `sqrt(6 / fan_in)`.
    He = 2,
}

impl WeightInit {
    pub const ALL: [Self; 3] = [Self::Original, Self::Xavier, Self::He];

    pub fn name(self) -> &'static str {
        match self {
            Self::Original => "Original",
            Self::Xavier => "Xavier",
            Self::He => "He",
        }
    }

    pub fn from_u8(value: u8) -> Self {
        Self::ALL.get(value as usize).copied().unwrap_or_default()
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// Half-width of the uniform initialisation interval.
    pub fn limit(self, fan_in: usize, fan_out: usize) -> f32 {
        let fan_in = fan_in.max(1) as f32;
        match self {
            Self::Original => 3.0,
            Self::Xavier => (6.0 / (fan_in + fan_out.max(1) as f32)).sqrt(),
            Self::He => (6.0 / fan_in).sqrt(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeuralNetworkSettings {
    pub nodes_per_intermediate_layer: Vec<i32>,
    /// Experimental hidden-layer activation; `Sigmoid` is the 4.0.5 default.
    pub activation_function: ActivationFunction,
    /// Experimental: run Sigmoid as a standard stateless feed-forward pass
    /// instead of the original accumulating layer buffers. Off by default.
    pub stateless_sigmoid: bool,
    /// Experimental: scale distance/velocity/rotation sensors to roughly
    /// `[-1, 1]` for non-default activations. On by default because the X08
    /// stateless activations otherwise saturate on the raw sensor ranges.
    pub scale_sensor_inputs: bool,
    /// Experimental initial weight distribution for random chromosomes.
    pub weight_init: WeightInit,
}

impl NeuralNetworkSettings {
    pub const MAX_LAYERS: usize = 10;
    pub const MAX_NODES_PER_LAYER: i32 = 100;

    pub fn default_layers() -> Self {
        Self {
            nodes_per_intermediate_layer: vec![10],
            activation_function: ActivationFunction::Sigmoid,
            stateless_sigmoid: false,
            scale_sensor_inputs: true,
            weight_init: WeightInit::Original,
        }
    }

    pub fn number_of_intermediate_layers(&self) -> usize {
        self.nodes_per_intermediate_layer.len()
    }

    pub fn to_json(&self) -> Value {
        let mut v = json!({ "NodesPerIntermediateLayer": self.nodes_per_intermediate_layer });
        if self.activation_function != ActivationFunction::Sigmoid {
            v["ActivationFunction"] = json!(self.activation_function as u8);
        }
        if self.stateless_sigmoid {
            v["StatelessSigmoid"] = json!(true);
        }
        if !self.scale_sensor_inputs {
            v["ScaleSensorInputs"] = json!(false);
        }
        if self.weight_init != WeightInit::Original {
            v["WeightInit"] = json!(self.weight_init as u8);
        }
        v
    }

    pub fn from_json(v: &Value) -> Self {
        let arr = v
            .get("NodesPerIntermediateLayer")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).map(|x| x as i32).collect())
            .unwrap_or_else(|| vec![10]);
        let activation = v
            .get("ActivationFunction")
            .and_then(|x| x.as_u64())
            .map(|x| ActivationFunction::from_u8(x as u8))
            .unwrap_or_default();
        let stateless_sigmoid = v
            .get("StatelessSigmoid")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let scale_sensor_inputs = v
            .get("ScaleSensorInputs")
            .and_then(|x| x.as_bool())
            .unwrap_or(true);
        let weight_init = v
            .get("WeightInit")
            .and_then(|x| x.as_u64())
            .map(|x| WeightInit::from_u8(x as u8))
            .unwrap_or_default();
        Self {
            nodes_per_intermediate_layer: arr,
            activation_function: activation,
            stateless_sigmoid,
            scale_sensor_inputs,
            weight_init,
        }
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        let block = w.begin_block();
        // Bit 0 marks an experimental activation byte after the node list,
        // bit 2 a disabled sensor-scaling flag, and bit 3 a weight-init byte.
        // The original decoder seeks to the block end and ignores them, and
        // default saves stay byte-identical because every flag is 0.
        let mut flags = 0u16;
        if self.activation_function != ActivationFunction::Sigmoid {
            flags |= 1;
        }
        if self.stateless_sigmoid {
            flags |= 2;
        }
        if !self.scale_sensor_inputs {
            flags |= 4;
        }
        if self.weight_init != WeightInit::Original {
            flags |= 8;
        }
        w.u16(flags);
        w.i32(self.nodes_per_intermediate_layer.len() as i32);
        for n in &self.nodes_per_intermediate_layer {
            w.i32(*n);
        }
        if flags & 1 != 0 {
            w.u8(self.activation_function as u8);
        }
        if flags & 8 != 0 {
            w.u8(self.weight_init as u8);
        }
        w.end_block(block);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Self, Truncated> {
        let end = r.block_end()?;
        let flags = r.u16()?;
        let count = r.i32()?;
        let mut nodes = Vec::new();
        for _ in 0..count.max(0) {
            nodes.push(r.i32()?);
        }
        let activation_function = if flags & 1 != 0 && r.pos() < end {
            r.u8().map(ActivationFunction::from_u8).unwrap_or_default()
        } else {
            ActivationFunction::Sigmoid
        };
        let weight_init = if flags & 8 != 0 && r.pos() < end {
            r.u8().map(WeightInit::from_u8).unwrap_or_default()
        } else {
            WeightInit::Original
        };
        r.seek(end);
        Ok(Self {
            nodes_per_intermediate_layer: nodes,
            activation_function,
            stateless_sigmoid: flags & 2 != 0,
            scale_sensor_inputs: flags & 4 == 0,
            weight_init,
        })
    }
}

impl Default for NeuralNetworkSettings {
    fn default() -> Self {
        Self::default_layers()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evolve_muscle_strengths_is_off_by_default() {
        assert!(!SimulationSettings::default().evolve_muscle_strengths);
    }

    #[test]
    fn activation_function_defaults_to_original_sigmoid() {
        assert_eq!(
            NeuralNetworkSettings::default().activation_function,
            ActivationFunction::Sigmoid
        );
        // Old JSON and old binary saves (flags bit 0 clear) must stay sigmoid.
        let from_json = NeuralNetworkSettings::from_json(&json!({
            "NodesPerIntermediateLayer": [10]
        }));
        assert_eq!(from_json.activation_function, ActivationFunction::Sigmoid);
        assert_eq!(ActivationFunction::from_u8(255), ActivationFunction::Sigmoid);
    }

    #[test]
    fn activation_function_json_roundtrip_is_opt_in() {
        let default = NeuralNetworkSettings::default();
        // The default registry JSON has no experimental key at all.
        assert!(default.to_json().get("ActivationFunction").is_none());
        for activation in ActivationFunction::ALL {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10, 5],
                activation_function: activation,
                ..Default::default()
            };
            let json = settings.to_json();
            if activation == ActivationFunction::Sigmoid {
                assert!(json.get("ActivationFunction").is_none());
            } else {
                assert_eq!(
                    json["ActivationFunction"].as_u64().unwrap(),
                    activation.index() as u64
                );
            }
            assert_eq!(NeuralNetworkSettings::from_json(&json), settings);
        }
    }

    #[test]
    fn activation_function_binary_is_backward_compatible() {
        // Default encoding is byte-identical to the original layout: flags 0,
        // no trailing activation byte.
        let mut w = Writer::new();
        NeuralNetworkSettings::default().encode_binary(&mut w);
        let default_bytes = w.into_bytes();
        assert_eq!(&default_bytes[4..6], &[0, 0]);
        assert_eq!(default_bytes.len(), 4 + 2 + 4 + 4);

        for activation in ActivationFunction::ALL {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10, 5],
                activation_function: activation,
                ..Default::default()
            };
            let mut w = Writer::new();
            settings.encode_binary(&mut w);
            let bytes = w.into_bytes();
            let flags = u16::from_le_bytes([bytes[4], bytes[5]]);
            assert_eq!(flags != 0, activation != ActivationFunction::Sigmoid);
            let mut r = Reader::new(&bytes);
            assert_eq!(NeuralNetworkSettings::decode_binary(&mut r).unwrap(), settings);
        }

        // An old Rust/Unity payload with no flag still decodes as sigmoid even
        // when trailing block bytes are present.
        let mut w = Writer::new();
        let block = w.begin_block();
        w.u16(0);
        w.i32(1);
        w.i32(10);
        w.u8(7); // ignored trailing byte
        w.end_block(block);
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes);
        assert_eq!(
            NeuralNetworkSettings::decode_binary(&mut r)
                .unwrap()
                .activation_function,
            ActivationFunction::Sigmoid
        );
    }

    #[test]
    fn network_experiment_options_are_opt_in_and_roundtrip() {
        let default = NeuralNetworkSettings::default();
        assert!(!default.stateless_sigmoid);
        assert!(default.scale_sensor_inputs);
        assert_eq!(default.weight_init, WeightInit::Original);
        let json = default.to_json();
        assert!(json.get("StatelessSigmoid").is_none());
        assert!(json.get("ScaleSensorInputs").is_none());
        assert!(json.get("WeightInit").is_none());
        let mut w = Writer::new();
        default.encode_binary(&mut w);
        let bytes = w.into_bytes();
        assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 0);

        for (stateless_sigmoid, scale_sensor_inputs, weight_init) in [
            (true, true, WeightInit::Original),
            (false, false, WeightInit::Original),
            (false, true, WeightInit::Xavier),
            (true, false, WeightInit::He),
        ] {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10, 5],
                activation_function: ActivationFunction::Sigmoid,
                stateless_sigmoid,
                scale_sensor_inputs,
                weight_init,
            };
            let encoded = settings.to_json();
            assert_eq!(
                encoded.get("StatelessSigmoid").and_then(|v| v.as_bool()),
                if stateless_sigmoid { Some(true) } else { None }
            );
            assert_eq!(
                encoded.get("ScaleSensorInputs").and_then(|v| v.as_bool()),
                if scale_sensor_inputs { None } else { Some(false) }
            );
            assert_eq!(
                encoded.get("WeightInit").and_then(|v| v.as_u64()),
                if weight_init == WeightInit::Original {
                    None
                } else {
                    Some(weight_init.index() as u64)
                }
            );
            assert_eq!(NeuralNetworkSettings::from_json(&encoded), settings);

            let mut w = Writer::new();
            settings.encode_binary(&mut w);
            let bytes = w.into_bytes();
            let flags = u16::from_le_bytes([bytes[4], bytes[5]]);
            assert_eq!(flags & 2 != 0, stateless_sigmoid);
            assert_eq!(flags & 4 != 0, !scale_sensor_inputs);
            assert_eq!(flags & 8 != 0, weight_init != WeightInit::Original);
            let mut r = Reader::new(&bytes);
            assert_eq!(
                NeuralNetworkSettings::decode_binary(&mut r).unwrap(),
                settings
            );
        }
    }

    #[test]
    fn weight_init_limits_use_standard_uniform_scaling() {
        assert_eq!(WeightInit::Original.limit(10, 5), 3.0);
        let xavier = WeightInit::Xavier.limit(10, 5);
        assert!((xavier - (6.0f32 / 15.0).sqrt()).abs() < 1e-6);
        let he = WeightInit::He.limit(10, 5);
        assert!((he - (6.0f32 / 10.0).sqrt()).abs() < 1e-6);
        for init in WeightInit::ALL {
            let value = init.limit(0, 0);
            assert!(value.is_finite() && value > 0.0);
        }
    }

    #[test]
    fn activation_function_math_matches_reference_values() {
        let sigmoid = ActivationFunction::Sigmoid;
        assert!((sigmoid.apply(0.0) - 0.5).abs() < 1e-6);
        assert!((ActivationFunction::Tanh.apply(1.0) - 1.0f32.tanh()).abs() < 1e-6);
        assert_eq!(ActivationFunction::Relu.apply(-2.0), 0.0);
        assert!((ActivationFunction::LeakyRelu.apply(-2.0) + 0.02).abs() < 1e-6);
        assert!((ActivationFunction::Elu.apply(-1.0) - ((-1.0f32).exp() - 1.0)).abs() < 1e-5);
        assert!((ActivationFunction::Silu.apply(1.0) - 0.731_058_6).abs() < 1e-5);
        assert!((ActivationFunction::Gelu.apply(1.0) - 0.841_192).abs() < 1e-4);
        // Swim (k=0.5): positive above zero, a small negative lobe below it.
        assert_eq!(ActivationFunction::Swim.apply(0.0), 0.0);
        assert!(ActivationFunction::Swim.apply(1.0) > 0.5);
        let swim_neg = ActivationFunction::Swim.apply(-1.0);
        assert!(swim_neg < 0.0 && swim_neg > -0.5);
    }

    #[test]
    fn editor_settings_match_unity_default_and_decode_json() {
        // EditorSettings.Default: grid off, size 1.
        let d = EditorSettings::default();
        assert!(!d.grid_enabled);
        assert_eq!(d.grid_size, 1.0);
        assert_eq!(EditorSettings::decode(""), d);
        // The 4.0.5 registry value observed on the reference install.
        let restored = EditorSettings::decode(r#"{"gridEnabled":true,"gridSize":1}"#);
        assert!(restored.grid_enabled);
        assert_eq!(restored.grid_size, 1.0);
        // Out-of-range sizes clamp to the settings slider range.
        assert_eq!(
            EditorSettings::decode(r#"{"gridEnabled":false,"gridSize":9}"#).grid_size,
            3.0
        );
        // Malformed JSON falls back to defaults.
        assert_eq!(EditorSettings::decode("not json"), d);
        // Round-trip.
        let custom = EditorSettings {
            grid_enabled: true,
            grid_size: 2.5,
        };
        assert_eq!(EditorSettings::decode(&custom.encode()), custom);
    }

    #[test]
    fn ground_friction_defaults_to_unity_material_and_roundtrips() {
        assert_eq!(SimulationSettings::default().ground_friction, 1.0);
        let settings = SimulationSettings {
            ground_friction: 0.42,
            ..Default::default()
        };
        let json = settings.to_json();
        assert!((json["groundFriction"].as_f64().unwrap() - 0.42).abs() < 1e-5);
        assert!(
            (SimulationSettings::from_json(&json).ground_friction - 0.42).abs() < 1e-5
        );
        // Older JSON without the key keeps the original friction.
        assert_eq!(
            SimulationSettings::from_json(&json!({})).ground_friction,
            1.0
        );
        // Out-of-range values are clamped to the slider's 0..=2 range.
        assert_eq!(
            SimulationSettings::from_json(&json!({"groundFriction": 9.0})).ground_friction,
            2.0
        );

        let mut w = Writer::new();
        settings.encode_binary(&mut w);
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes);
        let decoded = SimulationSettings::decode_binary(&mut r).unwrap();
        assert!((decoded.ground_friction - 0.42).abs() < 1e-6);
        assert_eq!(decoded, settings);

        // Default settings still write the original flags (offset 4 after the
        // block length) and no trailing friction field.
        let mut w = Writer::new();
        SimulationSettings::default().encode_binary(&mut w);
        let bytes = w.into_bytes();
        assert_eq!(&bytes[4..6], &[0, 0]);
        let mut r = Reader::new(&bytes);
        assert_eq!(
            SimulationSettings::decode_binary(&mut r)
                .unwrap()
                .ground_friction,
            1.0
        );
    }

    #[test]
    fn evolve_muscle_strengths_roundtrips_json_and_binary() {
        let settings = SimulationSettings {
            evolve_muscle_strengths: true,
            ..Default::default()
        };
        let json = settings.to_json();
        assert_eq!(json["evolveMuscleStrengths"], true);
        assert!(SimulationSettings::from_json(&json).evolve_muscle_strengths);
        // Older JSON without the key keeps the default.
        assert!(!SimulationSettings::from_json(&json!({})).evolve_muscle_strengths);

        let mut w = Writer::new();
        settings.encode_binary(&mut w);
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes);
        let decoded = SimulationSettings::decode_binary(&mut r).unwrap();
        assert!(decoded.evolve_muscle_strengths);
        assert_eq!(decoded, settings);

        // Unity always wrote flags = 0; that must keep the feature off.
        let mut w = Writer::new();
        SimulationSettings::default().encode_binary(&mut w);
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes);
        assert!(!SimulationSettings::decode_binary(&mut r)
            .unwrap()
            .evolve_muscle_strengths);
    }
}
