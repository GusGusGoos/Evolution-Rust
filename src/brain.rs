//! Feed-forward neural network and the UniversalBrain input/output mapping.

use macroquad::prelude::Vec2;

use crate::creature_runtime::{CreatureRuntime, MuscleAction};
use crate::data::creature::CreatureDesign;
use crate::data::settings::{ActivationFunction, NeuralNetworkSettings, WeightInit};
use crate::physics::PhysicsWorld;

pub const MIN_WEIGHT: f32 = -3.0;
pub const MAX_WEIGHT: f32 = 3.0;

#[derive(Debug, Clone)]
pub struct FeedForwardNetwork {
    layer_sizes: Vec<usize>,
    /// Flattened `weights[layer][input][output]`, input-major per layer. A
    /// single allocation per network instead of one Vec per input row.
    weights: Vec<f32>,
    /// Start index of each layer's weights in `weights`.
    layer_offsets: Vec<usize>,
    pub inputs: Vec<f32>,
    /// The original reuses a per-layer temp buffer and `MatrixProductTranspose`
    /// accumulates into it instead of clearing. That makes the network stateful
    /// across calls. This flag reproduces that behaviour for calibration.
    pub accumulate: bool,
    /// `values[0]` is the input copy; `values[k]` is layer k-1's output and
    /// doubles as that layer's persistent accumulator, exactly like the
    /// original's reused temp buffer. Reusing these removes per-step heap
    /// allocations for every creature.
    values: Vec<Vec<f32>>,
    /// Experimental hidden-layer activation. The output layer always uses
    /// sigmoid (the original muscle mapping expects 0..1).
    activation: ActivationFunction,
    /// Whether the experimental non-sigmoid input scaling is active.
    scale_sensor_inputs: bool,
}

impl FeedForwardNetwork {
    pub fn new(
        input_count: usize,
        output_count: usize,
        settings: &NeuralNetworkSettings,
        chromosome: Option<&[f32]>,
    ) -> Self {
        let mut layer_sizes = Vec::new();
        layer_sizes.push(input_count);
        for n in &settings.nodes_per_intermediate_layer {
            layer_sizes.push((*n).max(1) as usize);
        }
        layer_sizes.push(output_count);

        let mut weights = Vec::new();
        let mut layer_offsets = Vec::new();
        let mut index = 0usize;
        for pair in layer_sizes.windows(2) {
            let (prev, next) = (pair[0], pair[1]);
            layer_offsets.push(weights.len());
            for _ in 0..prev * next {
                let value = match chromosome {
                    Some(c) if index < c.len() => {
                        let v = c[index];
                        index += 1;
                        v
                    }
                    _ => random_weight(settings.weight_init.limit(prev, next)),
                };
                weights.push(value);
            }
        }
        layer_offsets.push(weights.len());
        if let Some(c) = chromosome {
            let needed: usize = layer_sizes.windows(2).map(|p| p[0] * p[1]).sum();
            debug_assert!(c.len() == needed, "chromosome length {} != {}", c.len(), needed);
        }
        let mut values = Vec::with_capacity(layer_sizes.len());
        for (i, size) in layer_sizes.iter().enumerate() {
            let len = if i == 0 { input_count } else { *size };
            values.push(vec![0.0f32; len]);
        }
        Self {
            layer_sizes,
            weights,
            layer_offsets,
            inputs: vec![0.0; input_count],
            // The original reuses its per-layer temp buffers without clearing
            // them, so outputs accumulate across FixedUpdate calls. That is
            // correct only for the bounded original sigmoid. Experimental
            // activations use a clean feed-forward pass; otherwise unbounded
            // activations integrate their own output every step and saturate
            // the output layer.
            accumulate: settings.activation_function == ActivationFunction::Sigmoid
                && !settings.stateless_sigmoid,
            values,
            activation: settings.activation_function,
            scale_sensor_inputs: settings.scale_sensor_inputs,
        }
    }

    pub fn number_of_inputs(&self) -> usize {
        self.layer_sizes[0]
    }

    pub fn number_of_outputs(&self) -> usize {
        *self.layer_sizes.last().unwrap()
    }

    /// Activation used for hidden layers; the output layer is always sigmoid.
    pub fn activation(&self) -> ActivationFunction {
        self.activation
    }

    /// Whether non-sigmoid sensor inputs are normalised to roughly `[-1, 1]`.
    pub fn scale_sensor_inputs(&self) -> bool {
        self.scale_sensor_inputs
    }

    pub fn set_inputs(&mut self, inputs: &[f32]) {
        let n = self.inputs.len().min(inputs.len());
        self.inputs[..n].copy_from_slice(&inputs[..n]);
    }

    pub fn calculate_outputs(&mut self) -> &[f32] {
        if self.values[0].len() != self.inputs.len() {
            self.values[0].resize(self.inputs.len(), 0.0);
        }
        self.values[0].copy_from_slice(&self.inputs);
        for li in 0..self.layer_sizes.len() - 1 {
            let prev_len = self.layer_sizes[li];
            let next_len = self.layer_sizes[li + 1];
            let start = self.layer_offsets[li];
            let matrix = &self.weights[start..start + prev_len * next_len];
            let (before, after) = self.values.split_at_mut(li + 1);
            let current = &before[li];
            let next = &mut after[0];
            if next.len() != next_len {
                next.resize(next_len, 0.0);
            }
            if !self.accumulate {
                next.fill(0.0);
            }
            for i in 0..prev_len {
                let x = current[i];
                let row = &matrix[i * next_len..(i + 1) * next_len];
                for (j, w) in row.iter().enumerate() {
                    next[j] += w * x;
                }
            }
            let output_layer = li + 2 == self.layer_sizes.len();
            if output_layer || self.activation == ActivationFunction::Sigmoid {
                // Bit-identical to the 4.0.5 default; keep this branch out of
                // the per-node loop so the 10k hot path is unchanged.
                for v in next.iter_mut() {
                    *v = sigmoid(*v);
                }
            } else {
                for v in next.iter_mut() {
                    *v = self.activation.apply(*v);
                }
            }
        }
        &self.values[self.values.len() - 1]
    }

    /// Flattened chromosome in the same order the game uses.
    pub fn to_chromosome(&self) -> Vec<f32> {
        self.weights.clone()
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn random_weight(limit: f32) -> f32 {
    use macroquad::rand::gen_range;
    gen_range(-limit, limit)
}

/// Fills a random chromosome in the same layer order as
/// `FeedForwardNetwork::to_chromosome`, using the selected initialisation
/// distribution. `layer_sizes` starts with the input layer and ends with the
/// output layer.
pub fn populate_random_weights(
    weights: &mut [f32],
    layer_sizes: &[usize],
    init: WeightInit,
) {
    let mut index = 0usize;
    for pair in layer_sizes.windows(2) {
        let (fan_in, fan_out) = (pair[0], pair[1]);
        let limit = init.limit(fan_in, fan_out);
        for _ in 0..fan_in * fan_out {
            if index >= weights.len() {
                return;
            }
            weights[index] = random_weight(limit);
            index += 1;
        }
    }
    // Defensive: keep unknown trailing genes inside the original range.
    for weight in &mut weights[index..] {
        *weight = random_weight(WeightInit::Original.limit(1, 1));
    }
}

#[derive(Debug, Clone)]
pub struct UniqueMusclesContext {
    pub number_of_unique_muscle_ids: usize,
    pub muscle_to_output_index: Vec<usize>,
}

pub fn calculate_unique_muscles_context(design: &CreatureDesign) -> UniqueMusclesContext {
    let mut number = 0usize;
    let mut map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut indices = Vec::with_capacity(design.muscles.len());
    for m in &design.muscles {
        if m.user_id.is_empty() {
            indices.push(number);
            number += 1;
        } else if let Some(&i) = map.get(&m.user_id) {
            indices.push(i);
        } else {
            let i = number;
            number += 1;
            map.insert(m.user_id.clone(), i);
            indices.push(i);
        }
    }
    UniqueMusclesContext {
        number_of_unique_muscle_ids: number,
        muscle_to_output_index: indices,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrainKind {
    Universal,
    LegacyRunning,
    LegacyJumping,
    LegacyObstacleJump,
    LegacyClimbing,
}

impl BrainKind {
    pub fn input_count(self) -> usize {
        match self {
            BrainKind::Universal => 11,
            BrainKind::LegacyRunning => 6,
            BrainKind::LegacyJumping => 6,
            BrainKind::LegacyObstacleJump => 7,
            BrainKind::LegacyClimbing => 6,
        }
    }

    /// `Evolution.GetBrainTypeForSimulation`: V1 saves (lastV2 <= 0) always
    /// use the universal brain; migrated saves use a legacy 6/7-input brain
    /// per objective (Flying has no legacy brain and stays universal).
    pub fn for_simulation(
        objective: crate::data::creature::Objective,
        last_v2_simulated_generation: i32,
    ) -> Self {
        if last_v2_simulated_generation <= 0 {
            return BrainKind::Universal;
        }
        match objective {
            crate::data::creature::Objective::Running => BrainKind::LegacyRunning,
            crate::data::creature::Objective::Jumping => BrainKind::LegacyJumping,
            crate::data::creature::Objective::ObstacleJump => BrainKind::LegacyObstacleJump,
            crate::data::creature::Objective::Climbing => BrainKind::LegacyClimbing,
            crate::data::creature::Objective::Flying => BrainKind::Universal,
        }
    }

    pub fn output_count(self, unique_muscles: usize) -> usize {
        match self {
            BrainKind::Universal => unique_muscles + 1,
            _ => unique_muscles,
        }
    }

    pub fn is_legacy(self) -> bool {
        !matches!(self, BrainKind::Universal)
    }
}

pub struct UniversalBrain {
    pub network: FeedForwardNetwork,
    pub muscle_to_output_index: Vec<usize>,
    pub custom_raycast_angle: f32,
    pub kind: BrainKind,
}

pub const UNIVERSAL_INPUTS: usize = 11;
pub const LEGACY_RUNNING_INPUTS: usize = 6;
pub const LEGACY_JUMPING_INPUTS: usize = 6;
pub const LEGACY_OBSTACLE_INPUTS: usize = 7;
pub const LEGACY_CLIMBING_INPUTS: usize = 6;

impl UniversalBrain {
    pub fn new(
        design: &CreatureDesign,
        settings: &NeuralNetworkSettings,
        chromosome: Option<&[f32]>,
    ) -> Self {
        Self::new_with_kind(design, settings, chromosome, BrainKind::Universal)
    }

    pub fn new_with_kind(
        design: &CreatureDesign,
        settings: &NeuralNetworkSettings,
        chromosome: Option<&[f32]>,
        kind: BrainKind,
    ) -> Self {
        let ctx = calculate_unique_muscles_context(design);
        let outputs = kind.output_count(ctx.number_of_unique_muscle_ids);
        Self {
            network: FeedForwardNetwork::new(
                kind.input_count(),
                outputs,
                settings,
                chromosome,
            ),
            muscle_to_output_index: ctx.muscle_to_output_index,
            custom_raycast_angle: 0.0,
            kind,
        }
    }

    pub fn update_inputs(&mut self, creature: &CreatureRuntime, world: &PhysicsWorld) {
        match self.kind {
            BrainKind::Universal => self.update_inputs_universal(creature, world),
            BrainKind::LegacyRunning => self.update_inputs_legacy_running(creature, world),
            BrainKind::LegacyJumping => self.update_inputs_legacy_jump(creature, world),
            BrainKind::LegacyObstacleJump => {
                self.update_inputs_legacy_obstacle(creature, world)
            }
            BrainKind::LegacyClimbing => self.update_inputs_legacy_jump(creature, world),
        }
    }

    fn update_inputs_universal(&mut self, creature: &CreatureRuntime, world: &PhysicsWorld) {
        let basic = creature.calculate_basic_inputs(world);
        let origin = Vec2::new(creature.get_x_position(world), creature.get_y_position(world));
        let d_right = creature.raycast_distance(world, origin, Vec2::new(1.0, 0.0), 20.0);
        let d_down_right = creature.raycast_distance(world, origin, Vec2::new(1.0, -1.0), 20.0);
        let d_down_left = creature.raycast_distance(world, origin, Vec2::new(-1.0, -1.0), 20.0);
        let d_left = creature.raycast_distance(world, origin, Vec2::new(-1.0, 0.0), 20.0);
        let direction = Vec2::new(self.custom_raycast_angle.cos(), self.custom_raycast_angle.sin());
        let d_custom = creature.raycast_distance(world, origin, direction, 20.0);
        let lowest = creature.lowest_point(world);
        let distance_ground = creature.distance_from_ground(world, lowest);
        self.network.inputs[0] = distance_ground;
        self.network.inputs[1] = d_right;
        self.network.inputs[2] = d_down_right;
        self.network.inputs[3] = d_down_left;
        self.network.inputs[4] = d_left;
        self.network.inputs[5] = d_custom;
        self.network.inputs[6] = basic.velocity_x;
        self.network.inputs[7] = basic.velocity_y;
        self.network.inputs[8] = basic.angular_velocity;
        self.network.inputs[9] = basic.points_touching_ground;
        self.network.inputs[10] = basic.rotation;
        if self.network.activation() != ActivationFunction::Sigmoid
            && self.network.scale_sensor_inputs()
        {
            self.scale_universal_inputs(creature.joints.len());
        }
    }

    /// Experimental activations use the same sensors as the original but in
    /// a roughly [-1, 1] range. The original sigmoid handles raw distances and
    /// velocities directly; unbounded rectifiers otherwise saturate the output
    /// sigmoid on the first step. Sigmoid keeps the raw, bit-identical path.
    fn scale_universal_inputs(&mut self, joints: usize) {
        let inputs = &mut self.network.inputs;
        for v in &mut inputs[0..6] {
            *v = (*v / 20.0).clamp(0.0, 1.0);
        }
        for v in &mut inputs[6..9] {
            *v = (*v / 20.0).clamp(-1.0, 1.0);
        }
        inputs[9] = (inputs[9] / joints.max(1) as f32).clamp(0.0, 1.0);
        inputs[10] = (inputs[10] * 2.0).clamp(-1.0, 1.0);
    }

    fn scale_legacy_inputs(&mut self, joints: usize) {
        let inputs = &mut self.network.inputs;
        if inputs.len() >= 6 {
            inputs[0] = (inputs[0] / 20.0).clamp(-1.0, 1.0);
            inputs[1] = (inputs[1] / 20.0).clamp(-1.0, 1.0);
            inputs[2] = (inputs[2] / 20.0).clamp(-1.0, 1.0);
            inputs[3] = (inputs[3] / 20.0).clamp(-1.0, 1.0);
            inputs[4] = (inputs[4] / joints.max(1) as f32).clamp(0.0, 1.0);
            inputs[5] = (inputs[5] * 2.0).clamp(-1.0, 1.0);
        }
    }

    /// `RunningBrain`: the six `CalculateBasicBrainInputs` fields. Note
    /// `DistanceFromFloor` is the lowest joint's world Y (not a raycast);
    /// the shared `calculate_basic_inputs` mirrors that exactly.
    fn update_inputs_legacy_running(&mut self, creature: &CreatureRuntime, world: &PhysicsWorld) {
        let basic = creature.calculate_basic_inputs(world);
        if self.network.inputs.len() >= 6 {
            self.network.inputs[0] = basic.distance_from_floor;
            self.network.inputs[1] = basic.velocity_x;
            self.network.inputs[2] = basic.velocity_y;
            self.network.inputs[3] = basic.angular_velocity;
            self.network.inputs[4] = basic.points_touching_ground;
            self.network.inputs[5] = basic.rotation;
        }
        if self.network.activation() != ActivationFunction::Sigmoid
            && self.network.scale_sensor_inputs()
        {
            self.scale_legacy_inputs(creature.joints.len());
        }
    }

    /// `JumpingBrain`/`ClimbingBrain`: raycast `DistanceFromGround`, averaged
    /// joint velocity, averaged bone angular velocity, ground-contact count,
    /// averaged bone rotation. Climbing shares the layout with different
    /// fitness/scene only.
    fn update_inputs_legacy_jump(&mut self, creature: &CreatureRuntime, world: &PhysicsWorld) {
        let lowest = creature.lowest_point(world);
        let dist = creature.distance_from_ground(world, lowest);
        let vel = creature.get_velocity(world);
        let av = creature.get_angular_velocity(world);
        let touching = creature.points_touching_ground();
        let rot = creature.average_rotation_in(world);
        if self.network.inputs.len() >= 6 {
            self.network.inputs[0] = dist;
            self.network.inputs[1] = vel.x;
            self.network.inputs[2] = vel.y;
            self.network.inputs[3] = av;
            self.network.inputs[4] = touching;
            self.network.inputs[5] = rot;
        }
        if self.network.activation() != ActivationFunction::Sigmoid
            && self.network.scale_sensor_inputs()
        {
            self.scale_legacy_inputs(creature.joints.len());
        }
    }

    /// `ObstacleJumpingBrain`: the six jumping inputs plus the minimum joint
    /// distance to the nearest rolling ball (`+inf` while no ball exists,
    /// matching `GetDistanceFromObstacle(null)`).
    fn update_inputs_legacy_obstacle(&mut self, creature: &CreatureRuntime, world: &PhysicsWorld) {
        self.update_inputs_legacy_jump(creature, world);
        let d = creature.distance_to_nearest_ball(world);
        if self.network.inputs.len() >= 7 {
            self.network.inputs[6] = if self.network.activation() != ActivationFunction::Sigmoid
                && self.network.scale_sensor_inputs()
            {
                (d / 40.0).clamp(0.0, 1.0)
            } else {
                d
            };
        }
    }

    /// Runs one FixedUpdate of the brain: returns None when the brain is not
    /// alive (the caller keeps muscle state unchanged in that case).
    pub fn update(&mut self, creature: &mut CreatureRuntime, world: &PhysicsWorld) -> bool {
        self.update_inputs(creature, world);
        let outputs = self.network.calculate_outputs();
        for (i, m) in creature.muscles.iter_mut().enumerate() {
            let idx = self
                .muscle_to_output_index
                .get(i)
                .copied()
                .unwrap_or(i);
            let out = outputs.get(idx).copied().unwrap_or(0.5);
            let out = if out.is_nan() { 0.0 } else { out };
            let v = 2.0 * out - 1.0;
            m.action = if v < 0.0 {
                MuscleAction::Contract
            } else {
                MuscleAction::Expand
            };
            let percent = v.abs();
            m.current_force = (percent * m.strength).max(0.01).min(m.strength.max(0.01));
            m.activation_percent = percent;
        }
        // Only the universal brain has the extra steering output; legacy
        // brains map every output to a muscle.
        if self.kind == BrainKind::Universal {
            if let Some(last) = outputs.last() {
                let angle = last * 2.0 * std::f32::consts::PI;
                self.custom_raycast_angle = 0.1 * angle + 0.9 * self.custom_raycast_angle;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature_runtime::{add_running_ground, CreatureRuntime, SpringModel};
    use crate::data::binary::Reader;
    use crate::data::gallery::GalleryRecording;

    fn load_gallery() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/GalleryRecordings/Unnamed - May 14, 2026 - Gen 14.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_save() -> crate::data::stats::SimulationData {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "extracted/reference/saves/EvolutionSaves/Unnamed - Running - May 14, 2026 - Gen 14.evol",
        );
        crate::codec::load_simulation_file(&path, true).unwrap()
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn recorded_muscle_forces_match_network() {
        let g = load_gallery();
        let save = load_save();
        for i in 9..13 {
            if let Some(c) = &save.best_creatures[i] {
                let mut hash = 0u64;
                for v in &c.chromosome {
                    hash = hash.wrapping_mul(1099511628211).wrapping_add(v.to_bits() as u64);
                }
                println!("gen {} chrom hash {:x} len {}", i + 1, hash, c.chromosome.len());
            }
        }
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        println!("gallery recorded sample1 forces {:?}", (0..3).map(|m| g.movement.muscle_forces[m][1]).collect::<Vec<_>>());

        for accumulate in [false, true] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                SpringModel::None,
            );
            creature.update_triggers(&world);
            let mut brain = UniversalBrain::new(&g.design, &g.network_settings, Some(&chromosome));
            brain.network.accumulate = accumulate;
            brain.update_inputs(&creature, &world);
            let out0 = brain.network.calculate_outputs();
            let forces0: Vec<f32> = creature
                .muscles
                .iter()
                .enumerate()
                .map(|(i, m)| (1.0 - 2.0 * out0[i]) * m.strength)
                .collect();
            println!("accumulate {} B0 outputs {:?} forces {:?}", accumulate, out0, forces0);

            // Reconstruct the state at recorded sample 1.
            let s = 1usize;
            let t0 = g.movement.timestamps[s - 1];
            let t2 = g.movement.timestamps[s + 1];
            for (i, j) in creature.joints.iter().enumerate() {
                let p0 = g.movement.joint_positions[i][s - 1];
                let p1 = g.movement.joint_positions[i][s];
                let p2 = g.movement.joint_positions[i][s + 1];
                let b = &mut world.bodies[j.body];
                b.pos = p1;
                b.vel = (p2 - p0) / (t2 - t0);
            }
            for bone in &creature.bones {
                let p0 = world.bodies[creature.joints[bone.start_joint].body].pos;
                let p1 = world.bodies[creature.joints[bone.end_joint].body].pos;
                let d = p1 - p0;
                let angle = f32::atan2(-d.x, d.y);
                let b = &mut world.bodies[bone.body];
                b.pos = (p0 + p1) * 0.5;
                b.angle = angle;
                b.ang_vel = 0.0;
            }
            creature.update_triggers(&world);
            brain.custom_raycast_angle = 0.1 * (out0[out0.len() - 1] * 2.0 * std::f32::consts::PI);
            brain.update_inputs(&creature, &world);
            let out1 = brain.network.calculate_outputs();
            let implied: Vec<f32> = g
                .design
                .muscles
                .iter()
                .enumerate()
                .map(|(i, m)| (1.0 - 2.0 * out1[i]) * m.strength)
                .collect();
            let rec: Vec<f32> = (0..3).map(|m| g.movement.muscle_forces[m][s]).collect();
            println!("accumulate {} B1 outputs {:?}", accumulate, out1);
            println!("  implied {:?}", implied);
            println!("  recorded {:?}", rec);
        }
    }
}

#[cfg(test)]
mod shape_tests {
    use super::*;

    #[test]
    fn network_shape_and_deterministic_chromosome() {
        let settings = NeuralNetworkSettings {
            nodes_per_intermediate_layer: vec![15, 5],
            activation_function: ActivationFunction::Sigmoid,
            ..Default::default()
        };
        let mut chrom = vec![0.0f32; 11 * 15 + 15 * 5 + 5 * 4];
        for (i, v) in chrom.iter_mut().enumerate() {
            *v = (i as f32 % 7.0) * 0.1 - 0.3;
        }
        let mut net = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
        net.inputs = (0..11).map(|i| i as f32 * 0.1 - 0.5).collect();
        let out = net.calculate_outputs();
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|v| *v >= 0.0 && *v <= 1.0));
        assert_eq!(net.to_chromosome(), chrom);
    }

    #[test]
    fn activation_only_changes_hidden_layers() {
        let chrom: Vec<f32> = (0..(2 * 3 + 3 * 2))
            .map(|i| (i as f32 % 5.0) * 0.4 - 0.8)
            .collect();
        let inputs = [0.3f32, -0.7f32];
        let mut reference = None;
        for activation in ActivationFunction::ALL {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![3],
                activation_function: activation,
                ..Default::default()
            };
            let mut net = FeedForwardNetwork::new(2, 2, &settings, Some(&chrom));
            net.inputs = inputs.to_vec();
            let out = net.calculate_outputs().to_vec();
            // The output layer is always sigmoid, so every configuration
            // stays inside the original 0..1 muscle range.
            assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
            if activation == ActivationFunction::Sigmoid {
                reference = Some(out);
            } else {
                assert_ne!(
                    out,
                    reference.clone().unwrap(),
                    "{activation:?} should change the hidden activations"
                );
            }
        }
    }

    #[test]
    fn default_network_uses_sigmoid_exactly() {
        let chrom: Vec<f32> = (0..(4 * 5 + 5 * 3))
            .map(|i| (i as f32 * 0.13) - 1.1)
            .collect();
        let inputs = [0.2f32, -0.4, 0.9, -1.3];
        let make = |activation| {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![5],
                activation_function: activation,
                ..Default::default()
            };
            let mut net = FeedForwardNetwork::new(4, 3, &settings, Some(&chrom));
            net.inputs = inputs.to_vec();
            net.calculate_outputs().to_vec()
        };
        assert_eq!(
            make(ActivationFunction::Sigmoid),
            make(ActivationFunction::default())
        );
    }

    fn deterministic_chrom(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 37) % 101) as f32 / 50.0) - 1.0)
            .collect()
    }

    #[test]
    fn sigmoid_default_keeps_unity_accumulation() {
        for activation in ActivationFunction::ALL {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![4],
                activation_function: activation,
                ..Default::default()
            };
            let chrom = vec![0.0; 3 * 4 + 4 * 2];
            let net = FeedForwardNetwork::new(3, 2, &settings, Some(&chrom));
            assert_eq!(
                net.accumulate,
                activation == ActivationFunction::Sigmoid,
                "{activation:?} must only accumulate on the original path"
            );
        }
    }

    #[test]
    fn sigmoid_accumulation_matches_unity_recurrence() {
        let settings = NeuralNetworkSettings {
            nodes_per_intermediate_layer: vec![2],
            activation_function: ActivationFunction::Sigmoid,
            ..Default::default()
        };
        // 2 inputs -> 2 hidden -> 2 outputs, input-major per layer.
        let chrom = vec![0.4f32, -0.2, 0.1, 0.3, -0.6, 0.2, 0.1, 0.7];
        let inputs = [0.3f32, -0.7];
        let mut net = FeedForwardNetwork::new(2, 2, &settings, Some(&chrom));
        net.inputs = inputs.to_vec();
        let mut hidden = [0.0f32; 2];
        let mut output = [0.0f32; 2];
        for _ in 0..5 {
            for j in 0..2 {
                hidden[j] = sigmoid(hidden[j] + chrom[j] * inputs[0] + chrom[2 + j] * inputs[1]);
            }
            for j in 0..2 {
                output[j] = sigmoid(
                    output[j] + chrom[4 + j] * hidden[0] + chrom[6 + j] * hidden[1],
                );
            }
            let got = net.calculate_outputs();
            for j in 0..2 {
                assert!(
                    (got[j] - output[j]).abs() < 1e-6,
                    "sigmoid default must match Unity's stateful recurrence"
                );
            }
        }
    }

    #[test]
    fn non_default_activations_are_stateless() {
        let chrom = deterministic_chrom(3 * 4 + 4 * 2);
        for activation in ActivationFunction::ALL {
            if activation == ActivationFunction::Sigmoid {
                continue;
            }
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![4],
                activation_function: activation,
                ..Default::default()
            };
            let mut net = FeedForwardNetwork::new(3, 2, &settings, Some(&chrom));
            net.inputs = vec![0.2, 0.4, 0.6];
            let first = net.calculate_outputs().to_vec();
            let second = net.calculate_outputs().to_vec();
            assert_eq!(first, second, "{activation:?} must not carry state");

            net.inputs = vec![-0.5, 0.1, 0.9];
            let after_b = net.calculate_outputs().to_vec();
            let mut fresh = FeedForwardNetwork::new(3, 2, &settings, Some(&chrom));
            fresh.inputs = vec![-0.5, 0.1, 0.9];
            assert_eq!(
                after_b,
                fresh.calculate_outputs(),
                "{activation:?} must evaluate from a clean buffer each call"
            );
        }
    }

    #[test]
    fn experimental_activations_do_not_grow_over_a_generation() {
        let chrom = deterministic_chrom(11 * 10 + 10 * 4);
        let inputs: Vec<f32> = (0..11).map(|i| 0.1 + (i % 3) as f32 * 0.05).collect();
        for activation in ActivationFunction::ALL {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10],
                activation_function: activation,
                ..Default::default()
            };
            let mut net = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
            net.inputs = inputs.clone();
            let mut first_hidden: Option<Vec<f32>> = None;
            for step in 0..500 {
                let out = net.calculate_outputs().to_vec();
                assert!(
                    out.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
                    "{activation:?} produced an invalid output at step {step}"
                );
                let hidden: Vec<f32> = net.values[1..net.values.len() - 1]
                    .iter()
                    .flat_map(|layer| layer.iter().copied())
                    .collect();
                if step == 0 {
                    first_hidden = Some(hidden.clone());
                }
                if activation == ActivationFunction::Sigmoid {
                    assert!(
                        hidden.iter().all(|v| v.abs() < 1.0),
                        "stateful sigmoid must stay bounded"
                    );
                } else {
                    assert_eq!(
                        hidden,
                        first_hidden.clone().unwrap(),
                        "{activation:?} must not integrate hidden state over time"
                    );
                }
            }
        }
    }

    #[test]
    fn activation_functions_are_mathematically_distinct() {
        let xs = [-3.0f32, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let signatures: Vec<(ActivationFunction, Vec<f32>)> = ActivationFunction::ALL
            .iter()
            .map(|activation| {
                (
                    *activation,
                    xs.iter().map(|x| activation.apply(*x)).collect(),
                )
            })
            .collect();
        for i in 0..signatures.len() {
            for j in i + 1..signatures.len() {
                let distance: f32 = signatures[i]
                    .1
                    .iter()
                    .zip(&signatures[j].1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(
                    distance > 1e-4,
                    "{:?} and {:?} have identical formulas",
                    signatures[i].0,
                    signatures[j].0
                );
            }
        }
    }

    #[test]
    fn stateful_activation_saturates_but_stateless_does_not() {
        let chrom = deterministic_chrom(11 * 10 + 10 * 4);
        let inputs = vec![5.0f32; 11];
        for activation in ActivationFunction::ALL {
            if activation == ActivationFunction::Sigmoid {
                continue;
            }
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10],
                activation_function: activation,
                ..Default::default()
            };
            let mut stateless = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
            stateless.inputs = inputs.clone();
            let mut stateful = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
            stateful.accumulate = true;
            stateful.inputs = inputs.clone();
            let mut stateless_out = Vec::new();
            let mut stateful_out = Vec::new();
            for _ in 0..500 {
                stateless_out = stateless.calculate_outputs().to_vec();
                stateful_out = stateful.calculate_outputs().to_vec();
            }
            let saturated = |out: &[f32]| {
                out.iter()
                    .filter(|v| **v <= 1e-6 || **v >= 1.0 - 1e-6)
                    .count()
            };
            let stateless_sat = saturated(&stateless_out);
            let stateful_sat = saturated(&stateful_out);
            assert!(
                stateful_sat >= stateless_sat,
                "{activation:?}: stateful should saturate at least as much as stateless"
            );
            assert!(
                stateless_sat < stateless_out.len(),
                "{activation:?}: stateless network should not pin every output"
            );
            let distance: f32 = stateless_out
                .iter()
                .zip(&stateful_out)
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(
                distance > 1e-6,
                "{activation:?}: stateful and stateless outputs should differ"
            );
        }
    }

    #[test]
    fn stateless_sigmoid_is_opt_in_and_does_not_accumulate() {
        let chrom = deterministic_chrom(11 * 10 + 10 * 4);
        let run = |stateless_sigmoid: bool| {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10],
                activation_function: ActivationFunction::Sigmoid,
                stateless_sigmoid,
                ..Default::default()
            };
            let mut net = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
            net.inputs = vec![0.0; 11];
            let first = net.calculate_outputs().to_vec();
            let second = net.calculate_outputs().to_vec();
            (first, second)
        };
        let (stateful_first, stateful_second) = run(false);
        let (stateless_first, stateless_second) = run(true);
        assert_ne!(
            stateful_first, stateful_second,
            "the original sigmoid network accumulates its reused layer buffers"
        );
        assert_eq!(
            stateless_first, stateless_second,
            "the experimental stateless sigmoid must start every pass clean"
        );
        assert!(stateless_first.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn scale_sensor_inputs_defaults_on_and_is_carried_by_the_network() {
        let chrom = [0.0f32; 4 * 4 + 4 * 2];
        let base = NeuralNetworkSettings {
            nodes_per_intermediate_layer: vec![4],
            activation_function: ActivationFunction::Silu,
            ..Default::default()
        };
        let enabled = FeedForwardNetwork::new(4, 2, &base, Some(&chrom));
        assert!(enabled.scale_sensor_inputs());

        let mut disabled_settings = base;
        disabled_settings.scale_sensor_inputs = false;
        let disabled = FeedForwardNetwork::new(4, 2, &disabled_settings, Some(&chrom));
        assert!(!disabled.scale_sensor_inputs());
    }

    #[test]
    fn random_weight_initialisation_stays_inside_the_selected_range() {
        for init in WeightInit::ALL {
            let mut weights = vec![0.0f32; 10 * 20 + 20 * 5];
            populate_random_weights(&mut weights, &[10, 20, 5], init);
            let limit = init.limit(10, 20).max(init.limit(20, 5));
            assert!(
                weights.iter().all(|w| w.is_finite() && w.abs() <= limit + 1e-6),
                "{init:?} produced a weight outside +/-{limit}"
            );
            assert!(weights.iter().any(|w| *w != 0.0));
        }
    }

    #[test]
    #[ignore = "experimental network option calibration"]
    fn experimental_network_options_probe() {
        println!("weight initialisation, 11-10-4 network:");
        for init in WeightInit::ALL {
            let mut weights = vec![0.0f32; 11 * 10 + 10 * 4];
            populate_random_weights(&mut weights, &[11, 10, 4], init);
            let mean_abs =
                weights.iter().map(|w| w.abs()).sum::<f32>() / weights.len() as f32;
            let max_abs = weights.iter().fold(0.0f32, |m, w| m.max(w.abs()));
            println!(
                "  {:<8} limit {:.3} mean|w| {:.3} max|w| {:.3}",
                init.name(),
                init.limit(11, 10).max(init.limit(10, 4)),
                mean_abs,
                max_abs
            );
        }

        let chrom = deterministic_chrom(11 * 10 + 10 * 4);
        let variants = [
            ("stateful sigmoid", false, true),
            ("stateless sigmoid", true, true),
        ];
        println!("sigmoid accumulation, 500 varying-input steps:");
        for (label, stateless_sigmoid, scale_sensor_inputs) in variants {
            let settings = NeuralNetworkSettings {
                nodes_per_intermediate_layer: vec![10],
                activation_function: ActivationFunction::Sigmoid,
                stateless_sigmoid,
                scale_sensor_inputs,
                ..Default::default()
            };
            let mut net = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
            let mut outputs = Vec::new();
            let mut saturated = 0usize;
            for step in 0..500 {
                let phase = step as f32 * 0.1;
                net.inputs = (0..11).map(|i| (phase + i as f32).sin() * 4.0).collect();
                outputs = net.calculate_outputs().to_vec();
                saturated += outputs
                    .iter()
                    .filter(|v| **v <= 1e-6 || **v >= 1.0 - 1e-6)
                    .count();
            }
            let mean = outputs.iter().sum::<f32>() / outputs.len() as f32;
            println!(
                "  {label:<18} final mean {mean:.3} saturated {}/{}",
                saturated,
                500 * outputs.len()
            );
        }
    }

    #[test]
    #[ignore = "activation accumulation diagnostic"]
    fn activation_accumulation_probe() {
        let chrom = deterministic_chrom(11 * 10 + 10 * 4);
        let inputs = vec![5.0f32; 11];
        for stateful in [false, true] {
            for activation in ActivationFunction::ALL {
                let settings = NeuralNetworkSettings {
                    nodes_per_intermediate_layer: vec![10],
                    activation_function: activation,
                    ..Default::default()
                };
                let mut net = FeedForwardNetwork::new(11, 4, &settings, Some(&chrom));
                net.accumulate = stateful;
                net.inputs = inputs.clone();
                for step in 1..=500 {
                    let out = net.calculate_outputs().to_vec();
                    if matches!(step, 1 | 2 | 10 | 50 | 100 | 250 | 500) {
                        let max_hidden = net.values[1..net.values.len() - 1]
                            .iter()
                            .flat_map(|layer| layer.iter())
                            .fold(0.0f32, |m, v| m.max(v.abs()));
                        let saturated = out
                            .iter()
                            .filter(|v| **v <= 1e-6 || **v >= 1.0 - 1e-6)
                            .count();
                        println!(
                            "stateful {stateful} {activation:?} step {step}: max|h| {max_hidden:.4} out {out:?} saturated {saturated}/{}",
                            out.len()
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod brain_kind_tests {
    use super::*;
    use crate::data::creature::Objective;

    #[test]
    fn legacy_input_counts_match_decompiled_tables() {
        assert_eq!(BrainKind::Universal.input_count(), 11);
        assert_eq!(BrainKind::LegacyRunning.input_count(), 6);
        assert_eq!(BrainKind::LegacyJumping.input_count(), 6);
        assert_eq!(BrainKind::LegacyObstacleJump.input_count(), 7);
        assert_eq!(BrainKind::LegacyClimbing.input_count(), 6);
        // Named constants stay in sync with the tables.
        assert_eq!(UNIVERSAL_INPUTS, 11);
        assert_eq!(LEGACY_RUNNING_INPUTS, 6);
        assert_eq!(LEGACY_JUMPING_INPUTS, 6);
        assert_eq!(LEGACY_OBSTACLE_INPUTS, 7);
        assert_eq!(LEGACY_CLIMBING_INPUTS, 6);
    }

    #[test]
    fn last_v2_routing_matches_evolution_getbraintype() {
        // V1 saves (LastV2 <= 0) always use the universal brain.
        for objective in [
            Objective::Running,
            Objective::Jumping,
            Objective::ObstacleJump,
            Objective::Climbing,
            Objective::Flying,
        ] {
            assert_eq!(
                BrainKind::for_simulation(objective, 0),
                BrainKind::Universal,
                "V1 {objective:?} must be universal"
            );
            assert_eq!(
                BrainKind::for_simulation(objective, -3),
                BrainKind::Universal,
                "negative LastV2 {objective:?} must be universal"
            );
        }
        // Migrated saves use one legacy brain per objective; Flying has none.
        assert_eq!(
            BrainKind::for_simulation(Objective::Running, 1),
            BrainKind::LegacyRunning
        );
        assert_eq!(
            BrainKind::for_simulation(Objective::Jumping, 40),
            BrainKind::LegacyJumping
        );
        assert_eq!(
            BrainKind::for_simulation(Objective::ObstacleJump, 61),
            BrainKind::LegacyObstacleJump
        );
        assert_eq!(
            BrainKind::for_simulation(Objective::Climbing, 7),
            BrainKind::LegacyClimbing
        );
        assert_eq!(
            BrainKind::for_simulation(Objective::Flying, 99),
            BrainKind::Universal
        );
    }

    #[test]
    fn output_counts_and_legacy_flag() {
        // Universal appends the steering output; legacy brains use one output
        // per unique muscle.
        assert_eq!(BrainKind::Universal.output_count(5), 6);
        assert_eq!(BrainKind::LegacyRunning.output_count(5), 5);
        assert_eq!(BrainKind::LegacyJumping.output_count(3), 3);
        assert_eq!(BrainKind::LegacyObstacleJump.output_count(4), 4);
        assert_eq!(BrainKind::LegacyClimbing.output_count(2), 2);
        assert!(!BrainKind::Universal.is_legacy());
        for kind in [
            BrainKind::LegacyRunning,
            BrainKind::LegacyJumping,
            BrainKind::LegacyObstacleJump,
            BrainKind::LegacyClimbing,
        ] {
            assert!(kind.is_legacy(), "{kind:?} must be legacy");
        }
    }
}
