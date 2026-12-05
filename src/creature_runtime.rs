//! Creature construction and per-tick behaviour, mirroring `CreatureBuilder`,
//! `Creature`, `Joint`, `Bone` and `Muscle` from the original.

use std::collections::HashSet;

use macroquad::prelude::Vec2;

use crate::data::creature::CreatureDesign;
use crate::physics::{Body, BodyKind, PhysicsWorld, Shape};

pub const JOINT_RADIUS: f32 = 0.5;
pub const BONE_RADIUS: f32 = 0.25;
pub const MUSCLE_SPRING: f32 = 1000.0;
pub const MUSCLE_DAMPER: f32 = 50.0;

/// Optional muscle-strength gene: `2^gene`, clamped to 0.25x..2.0x.
/// Gene 0 is neutral (1.0x). This is evaluated once when a creature spawns;
/// the per-step physics path only sees the resulting strength value.
pub fn muscle_strength_multiplier(gene: f32) -> f32 {
    let gene = if gene.is_finite() { gene } else { 0.0 };
    2.0f32.powf(gene.clamp(-2.0, 1.0))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuscleAction {
    Contract,
    Expand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpringModel {
    /// No passive spring at all.
    None,
    /// Spring between the two bone centres, rest length = initial distance.
    CentersRestInitial,
    /// Spring between the two bone centres, rest length 0.
    CentersRestZero,
    /// Raw `anchor = bone.Center` interpretation: both anchors are at the
    /// starting bone's world centre at creation, so they coincide and rest is 0.
    ManualCoincide,
    /// Raw anchor values interpreted independently, rest = initial distance
    /// between those anchor points.
    ManualRestInitial,
    /// Debug: treat the auto-configured far anchors as a rigid point
    /// constraint (upper bound for how strongly the spring can hold a pose).
    HardCoincide,
    /// Like `ManualCoincide`, but both anchor values are multiplied by their
    /// bone transform scales (0.5, length/2), matching Unity's
    /// TransformPoint behaviour. This is the literal reading when the
    /// connected anchor is auto-configured.
    ManualCoincideScaled,
    /// Both anchor values are scaled by their bone transforms, but the
    /// connected anchor is not auto-configured, so the spring keeps its
    /// initial anchor separation as the rest length.
    ManualRestInitialScaled,
}

#[derive(Debug, Clone)]
pub struct JointRuntime {
    pub body: usize,
    pub id: i32,
    pub weight: f32,
    pub penalty: f32,
    pub touching_ground: bool,
    pub touching_obstacle: bool,
}

#[derive(Debug, Clone)]
pub struct BoneRuntime {
    pub body: usize,
    /// The mass-1 legacy weight body when it is simulated separately; the
    /// spring joint is attached to this body in the original. Equals `body`
    /// when the child mass is folded into the bone body.
    pub spring_body: usize,
    pub start_joint: usize,
    pub end_joint: usize,
    pub half_len: f32,
    pub weight: f32,
    pub legacy: bool,
    pub is_wing: bool,
    pub inverted: bool,
}

#[derive(Debug, Clone)]
pub struct MuscleRuntime {
    pub id: i32,
    pub start_bone: usize,
    pub end_bone: usize,
    pub strength: f32,
    pub can_expand: bool,
    pub user_id: String,
    pub action: MuscleAction,
    pub current_force: f32,
    /// Absolute neural output [0, 1] before the strength multiplier. The
    /// experimental gait filter reads this directly instead of dividing
    /// `current_force` by `strength` on every fixed step.
    pub activation_percent: f32,
}

pub struct CreatureRuntime {
    pub joints: Vec<JointRuntime>,
    pub bones: Vec<BoneRuntime>,
    pub muscles: Vec<MuscleRuntime>,
    pub initial_joint_positions: Vec<Vec2>,
    pub initial_position: Vec2,
    pub spawn_shift: Vec2,
    pub max_jumping_height: f32,
    pub contains_penalty_joints: bool,
    pub joint_ids_with_penalty: HashSet<i32>,
    pub uses_legacy_rotation: bool,
    /// Set once at build time; skips the wing scan for ordinary creatures.
    pub has_wings: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct BasicBrainInputs {
    pub distance_from_floor: f32,
    pub velocity_x: f32,
    pub velocity_y: f32,
    pub angular_velocity: f32,
    pub points_touching_ground: f32,
    pub rotation: f32,
}

/// Ground collision surface used for spawn positioning and raycasts.
pub fn add_running_ground(world: &mut PhysicsWorld) {
    // Ground collider world pose: transform (0.476771,-4.8) scale (1e6,9.56),
    // box size (1,1.0052457) centre (0,0.002621931).
    let pos = Vec2::new(0.476771, -4.8 + 0.002621931 * 9.56);
    let half = Vec2::new(1e6 * 0.5, 1.0052457 * 9.56 * 0.5);
    let mut b = crate::physics::StaticBox::new(pos, 0.0, half, 9);
    b.ground_tag = true;
    world.add_box(b);
}

/// Build every static structure from a scene description. Running/Jumping/
/// Flying resolve to a single flat ground box (the original's 1e6-wide
/// collider); ObstacleJump adds two tall walls plus a rolling-ball spawner
/// (balls themselves are dynamic bodies owned by `SimCreature`); Climbing
/// builds the 45-degree ground plus a short run of 3x3 steps around the
/// spawn so 10k populations stay interactive (the original meshes 4000 steps
/// over +/-3000 units, far beyond any creature's reach in one generation).
pub fn add_scene_geometry(
    world: &mut PhysicsWorld,
    scene: &crate::data::scene::SimulationSceneDescription,
) {
    use crate::data::scene::Structure;
    use std::f32::consts::PI;
    let deg2rad = PI / 180.0;
    let mut has_static = false;
    for s in &scene.structures {
        match s {
            Structure::Ground(t) | Structure::Wall(t) => {
                let is_wall = matches!(s, Structure::Wall(_));
                let angle = t.rotation * deg2rad;
                // Original prefab is a unit cube (1,1.0052457); scale gives world size.
                let half = Vec2::new(t.scale.x * 0.5, t.scale.y * 0.5 * 1.0052457);
                // Ground transform z is -2.61; the collider centre is lifted by
                // 0.002621931 * scale.y so the top sits at ~0.03 for running.
                let pos = if is_wall {
                    t.position
                } else {
                    Vec2::new(t.position.x, t.position.y + 0.002621931 * t.scale.y)
                };
                let layer = if is_wall { 21 } else { 9 };
                let mut b = crate::physics::StaticBox::new(pos, angle, half, layer);
                // Wall.prefab overrides its GameObject tag to Untagged; only the
                // dynamic ObstacleBall is tagged Obstacle. Wall contacts must not
                // contribute to the ObstacleJump collision-duration tracker.
                if !is_wall {
                    b.ground_tag = true;
                }
                world.add_box(b);
                has_static = true;
            }
            Structure::Stairstep(t) => {
                let angle = t.rotation * deg2rad;
                let half = Vec2::new(1.5, 1.5);
                // Stairstep.prefab is Untagged: it is solid scenery, not ground.
                let b = crate::physics::StaticBox::new(t.position, angle, half, 9);
                world.add_box(b);
                has_static = true;
            }
            Structure::StepSpawner(t) => {
                // StepSpawnerBehaviour meshes 4000 overlapping 3x3 steps along
                // y = x at 1.5-unit spacing. `stepRotation` is not serialized
                // in StepSpawner.prefab, so it is 0: the steps are axis-aligned
                // cubes and the staircase emerges from their 1.5-unit offset.
                // Only a finite run is instantiated; -30..180 world units
                // covers a full generation plus the visible screen behind it
                // while avoiding 4000 colliders per creature world.
                let step_angle = 0.0;
                let half = Vec2::new(1.5, 1.5);
                for k in -20..121 {
                    let offset = k as f32 * 1.5;
                    let pos = Vec2::new(t.position.x + offset, t.position.y + offset);
                    let b = crate::physics::StaticBox::new(pos, step_angle, half, 9);
                    world.add_box(b);
                }
                has_static = true;
            }
            Structure::DistanceMarkerSpawner { .. }
            | Structure::RollingObstacleSpawner { .. } => {}
        }
    }
    if !has_static {
        add_running_ground(world);
    }
}

/// Does this scene contain climbable stairs (for spawn-shift selection)?
pub fn scene_contains_stairs(scene: &crate::data::scene::SimulationSceneDescription) -> bool {
    use crate::data::scene::Structure;
    scene.structures.iter().any(|s| {
        matches!(
            s,
            Structure::Stairstep(_) | Structure::StepSpawner(_)
        )
    })
}

impl CreatureRuntime {
    pub fn build(
        world: &mut PhysicsWorld,
        design: &CreatureDesign,
        spawn: bool,
        drop_height: f32,
        scene_contains_stairs: bool,
        spring_model: SpringModel,
    ) -> Self {
        let mut joint_bodies = Vec::new();
        for j in &design.joints {
            let mut b = Body::new(
                BodyKind::Joint,
                j.position,
                0.0,
                Shape::Circle {
                    radius: JOINT_RADIUS,
                },
                j.weight.max(0.0001),
                11,
                0,
            );
            b.is_trigger = true;
            b.angular_drag = 0.05;
            // Joint prefab constraints: FreezePositionZ | FreezeRotationX |
            // FreezeRotationY | FreezeRotationZ. The joint cannot spin, so the
            // hinge solver must see infinite rotational inertia on that side.
            b.inertia = 0.0;
            b.inv_inertia = 0.0;
            let idx = world.add_body(b);
            joint_bodies.push(idx);
        }

        let mut joints = Vec::new();
        for (i, j) in design.joints.iter().enumerate() {
            joints.push(JointRuntime {
                body: joint_bodies[i],
                id: j.id,
                weight: j.weight,
                penalty: j.penalty,
                touching_ground: false,
                touching_obstacle: false,
            });
        }

        let mut bones = Vec::new();
        let mut bone_bodies = Vec::new();
        for bd in &design.bones {
            let Some(si) = design.joints.iter().position(|j| j.id == bd.start_joint_id) else {
                continue;
            };
            let Some(ei) = design.joints.iter().position(|j| j.id == bd.end_joint_id) else {
                continue;
            };
            let p0 = design.joints[si].position;
            let p1 = design.joints[ei].position;
            let delta = p1 - p0;
            let len = delta.length();
            let mid = (p0 + p1) * 0.5;
            let angle = if len > 1e-6 {
                f32::atan2(-delta.x, delta.y)
            } else {
                0.0
            };
            let separate_child = bd.legacy && world.legacy_child_bodies;
            let main_mass = if bd.legacy {
                (2.0 * bd.weight - 1.0).max(0.0001)
            } else {
                bd.weight.max(0.0001)
            };
            let child_mass = world.legacy_child_mass.max(0.0);
            let total_mass = if bd.legacy && !separate_child {
                main_mass + child_mass
            } else {
                main_mass
            };
            // Unity CapsuleCollider: local height 2, radius 0.5. The bone
            // transform scales by (0.5, len/2, 0.5). PhysX bakes the x/z
            // scale into the radius, giving a world radius of 0.25 and a
            // total length of len, so the round cap centres sit 0.25 inside
            // the joint centres.
            let cyl_half = (len * 0.5 - BONE_RADIUS).max(0.0);
            let mut body = Body::new(
                BodyKind::Bone,
                mid,
                angle,
                Shape::Capsule {
                    half_len: cyl_half,
                    radius: BONE_RADIUS,
                },
                total_mass.max(0.0001),
                8,
                0,
            );
            // Legacy bones carry a mass-1 child body with no collider, welded
            // to the bone by a FixedJoint. In the compact model the child's
            // mass/inertia is folded in; the literal model keeps it separate
            // because the original attaches the muscle spring to the child.
            let inertia_shape = Shape::Capsule {
                half_len: cyl_half,
                radius: BONE_RADIUS,
            };
            body.inertia = inertia_shape.inertia(main_mass)
                + if bd.legacy && !separate_child {
                    world.legacy_child_inertia.max(0.0)
                } else {
                    0.0
                };
            body.inv_inertia = 1.0 / body.inertia;
            body.angular_drag = 0.05;
            let idx = world.add_body(body);
            bone_bodies.push(idx);

            let mut spring_body = idx;
            if separate_child {
                let mut child = Body::new(
                    BodyKind::Bone,
                    mid,
                    angle,
                    Shape::Circle { radius: 0.01 },
                    1.0,
                    0,
                    0,
                );
                child.is_trigger = true;
                child.inertia = 1.0;
                child.inv_inertia = 1.0;
                child.angular_drag = 0.05;
                let child_idx = world.add_body(child);
                // Two point constraints make a rigid weld without adding a
                // new constraint type.
                world.add_hinge(idx, child_idx, Vec2::new(0.0, -0.5), Vec2::new(0.0, -0.5));
                world.add_hinge(idx, child_idx, Vec2::new(0.0, 0.5), Vec2::new(0.0, 0.5));
                spring_body = child_idx;
            }

            world.add_hinge(
                joint_bodies[si],
                idx,
                Vec2::ZERO,
                Vec2::new(0.0, -len * 0.5),
            );
            world.add_hinge(
                joint_bodies[ei],
                idx,
                Vec2::ZERO,
                Vec2::new(0.0, len * 0.5),
            );

            bones.push(BoneRuntime {
                body: idx,
                spring_body,
                start_joint: si,
                end_joint: ei,
                half_len: len * 0.5,
                weight: bd.weight,
                legacy: bd.legacy,
                is_wing: bd.is_wing,
                inverted: bd.inverted,
            });
        }
        let has_wings = bones.iter().any(|b| b.is_wing);

        let mut muscles = Vec::new();
        for md in &design.muscles {
            let Some(sb) = design.bones.iter().position(|b| b.id == md.start_bone_id) else {
                continue;
            };
            let Some(eb) = design.bones.iter().position(|b| b.id == md.end_bone_id) else {
                continue;
            };
            if sb >= bones.len() || eb >= bones.len() {
                continue;
            }
            add_spring(world, design, &bones, sb, eb, spring_model);
            muscles.push(MuscleRuntime {
                id: md.id,
                start_bone: sb,
                end_bone: eb,
                strength: md.strength,
                can_expand: md.can_expand,
                user_id: md.user_id.clone(),
                action: MuscleAction::Contract,
                current_force: 0.0,
                activation_percent: 0.0,
            });
        }

        let mut creature = Self {
            joints,
            bones,
            muscles,
            initial_joint_positions: Vec::new(),
            initial_position: Vec2::ZERO,
            spawn_shift: Vec2::ZERO,
            max_jumping_height: 0.0,
            contains_penalty_joints: design.joints.iter().any(|j| j.penalty > 0.0),
            joint_ids_with_penalty: HashSet::new(),
            uses_legacy_rotation: false,
            has_wings,
        };

        if spawn {
            let shift = creature.calculate_spawn_shift(world, design, drop_height, scene_contains_stairs);
            creature.apply_shift(world, shift);
            creature.spawn_shift = shift;
        }

        creature.initial_joint_positions = creature
            .joints
            .iter()
            .map(|j| world.bodies[j.body].pos)
            .collect();
        creature.initial_position = creature.get_position(world);
        creature
    }

    pub fn calculate_spawn_shift(
        &self,
        world: &PhysicsWorld,
        design: &CreatureDesign,
        drop_height: f32,
        _scene_contains_stairs: bool,
    ) -> Vec2 {
        let mut sorted: Vec<Vec2> = design.joints.iter().map(|j| j.position).collect();
        sorted.sort_by(|a, b| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal));
        let count = 5.min(sorted.len());
        let mut semi_safe = f32::MAX;
        for p in sorted.iter().take(count) {
            let d = ray_ground(world, *p);
            semi_safe = semi_safe.min(d);
        }
        if semi_safe == f32::MAX {
            semi_safe = 0.0;
        }
        let lowest = sorted.first().map(|p| p.y).unwrap_or(0.0);
        let lift = if lowest < 0.0 { -lowest + 1.0 } else { 0.0 };
        Vec2::new(0.0, -semi_safe + lift + drop_height)
    }

    pub fn apply_shift(&mut self, world: &mut PhysicsWorld, shift: Vec2) {
        for j in &self.joints {
            world.bodies[j.body].pos += shift;
        }
        for b in &self.bones {
            world.bodies[b.body].pos += shift;
        }
    }

    pub fn set_kinematic(&self, world: &mut PhysicsWorld, enabled: bool) {
        for j in &self.joints {
            world.bodies[j.body].is_kinematic = enabled;
        }
        for b in &self.bones {
            world.bodies[b.body].is_kinematic = enabled;
        }
    }

    /// `Bone.FixedUpdate` aerodynamic force. A wing converts its local
    /// velocity into a force along the bone's local x axis, opposing the
    /// stroke. Unity uses `localScale.y = length / 2`, so the 30 N scale
    /// becomes `30 * half_len` here. Non-wings skip the loop entirely.
    pub fn apply_wing_forces(&self, world: &mut PhysicsWorld) {
        if !self.has_wings {
            return;
        }
        for wing in self.bones.iter().filter(|b| b.is_wing) {
            let body = &world.bodies[wing.body];
            if body.is_kinematic || body.inv_mass == 0.0 {
                continue;
            }
            let (sin, cos) = body.angle.sin_cos();
            // Local up is the bone direction; local right is perpendicular.
            let local_x = body.vel.x * cos + body.vel.y * sin;
            let local_y = -body.vel.x * sin + body.vel.y * cos;
            let speed = (local_x * local_x + local_y * local_y).sqrt();
            if speed < 1.0 {
                continue;
            }
            // SignedAngle(localVelocity, up, forward).
            let local_angle = local_x.atan2(local_y);
            if wing.inverted != (local_angle < 0.0) {
                continue;
            }
            let max_force = 30.0 * wing.half_len;
            let angle_factor = 1.0 - (local_angle.abs() - std::f32::consts::FRAC_PI_2).abs()
                / std::f32::consts::FRAC_PI_2;
            let force = speed * -local_angle.signum() * max_force * angle_factor;
            if force != 0.0 {
                let world_body = &mut world.bodies[wing.body];
                world_body.apply_force(Vec2::new(force * cos, force * sin));
            }
        }
    }

    /// Apply the optional per-muscle strength genes (X05). Genes are stored in
    /// design order; runtime muscles may skip invalid entries, so match by id.
    /// No-op when the gene slice is empty, which is the default path.
    pub fn apply_muscle_strength_genes(&mut self, design: &CreatureDesign, genes: &[f32]) {
        if genes.is_empty() {
            return;
        }
        for (index, md) in design.muscles.iter().enumerate() {
            let Some(gene) = genes.get(index) else {
                break;
            };
            let factor = muscle_strength_multiplier(*gene);
            if let Some(muscle) = self.muscles.iter_mut().find(|m| m.id == md.id) {
                muscle.strength = md.strength * factor;
            }
        }
    }

    pub fn apply_muscle_forces(&self, world: &mut PhysicsWorld) {
        for m in &self.muscles {
            if m.current_force <= 0.0 {
                continue;
            }
            if m.action == MuscleAction::Expand && !m.can_expand {
                continue;
            }
            let start = &self.bones[m.start_bone];
            let end = &self.bones[m.end_bone];
            let c1 = world.bodies[start.body].pos;
            let c2 = world.bodies[end.body].pos;
            let mid = (c1 + c2) * 0.5;
            let mut d_start = mid - c1;
            let mut d_end = mid - c2;
            if m.action == MuscleAction::Expand {
                // Contract pulls the two bone centres together; expand pushes
                // them apart.
                d_start = -d_start;
                d_end = -d_end;
            }
            if d_start.length_squared() > 1e-12 {
                d_start = d_start.normalize();
                let scale = if start.legacy { world.legacy_muscle_scale } else { 1.0 };
                let f = d_start * (m.current_force * scale);
                world.bodies[start.body].apply_force_at(f, c1);
            }
            if d_end.length_squared() > 1e-12 {
                d_end = d_end.normalize();
                let scale = if end.legacy { world.legacy_muscle_scale } else { 1.0 };
                let f = d_end * (m.current_force * scale);
                world.bodies[end.body].apply_force_at(f, c2);
            }
        }
    }

    pub fn update_triggers(&mut self, world: &PhysicsWorld) {
        // All joints are triggers. Ground is tagged, walls are not, balls are
        // tagged Obstacle.
        for j in self.joints.iter_mut() {
            let p = world.bodies[j.body].pos;
            let mut ground = false;
            let mut obstacle = false;
            for sb in &world.boxes {
                if !crate::physics::layers_collide(11, sb.layer) {
                    continue;
                }
                if !circle_overlaps_box(p, JOINT_RADIUS, sb) {
                    continue;
                }
                if sb.ground_tag {
                    ground = true;
                }
                if sb.obstacle_tag {
                    obstacle = true;
                }
            }
            for &i in world.trigger_targets() {
                let b = &world.bodies[i];
                if let Shape::Circle { radius } = b.shape {
                    if p.distance(b.pos) < JOINT_RADIUS + radius {
                        if b.kind == BodyKind::Ball {
                            obstacle = true;
                        }
                    }
                }
            }
            j.touching_ground = ground;
            j.touching_obstacle = obstacle;
        }
    }

    pub fn get_position(&self, world: &PhysicsWorld) -> Vec2 {
        if self.joints.is_empty() {
            return Vec2::ZERO;
        }
        let mut sum = Vec2::ZERO;
        for j in &self.joints {
            sum += world.bodies[j.body].pos;
        }
        sum / self.joints.len() as f32
    }

    pub fn get_x_position(&self, world: &PhysicsWorld) -> f32 {
        if self.joints.is_empty() {
            return 0.0;
        }
        self.joints
            .iter()
            .map(|j| world.bodies[j.body].pos.x)
            .sum::<f32>()
            / self.joints.len() as f32
    }

    pub fn get_y_position(&self, world: &PhysicsWorld) -> f32 {
        if self.joints.is_empty() {
            return 0.0;
        }
        self.joints
            .iter()
            .map(|j| world.bodies[j.body].pos.y)
            .sum::<f32>()
            / self.joints.len() as f32
    }

    pub fn lowest_point(&self, world: &PhysicsWorld) -> Vec2 {
        let mut result = Vec2::ZERO;
        let mut first = true;
        for j in &self.joints {
            let p = world.bodies[j.body].pos;
            if first || p.y < result.y {
                result = p;
                first = false;
            }
        }
        result
    }

    pub fn highest_point(&self, world: &PhysicsWorld) -> Vec2 {
        let mut result = Vec2::ZERO;
        let mut first = true;
        for j in &self.joints {
            let p = world.bodies[j.body].pos;
            if first || p.y > result.y {
                result = p;
                first = false;
            }
        }
        result
    }

    pub fn get_velocity(&self, world: &PhysicsWorld) -> Vec2 {
        if self.joints.is_empty() {
            return Vec2::ZERO;
        }
        let mut sum = Vec2::ZERO;
        for j in &self.joints {
            let b = &world.bodies[j.body];
            sum += b.vel;
        }
        sum / self.joints.len() as f32
    }

    pub fn get_angular_velocity(&self, world: &PhysicsWorld) -> f32 {
        if self.bones.is_empty() {
            return 0.0;
        }
        self.bones
            .iter()
            .map(|b| world.bodies[b.body].ang_vel)
            .sum::<f32>()
            / self.bones.len() as f32
    }

    pub fn points_touching_ground(&self) -> f32 {
        self.joints.iter().filter(|j| j.touching_ground).count() as f32
    }

    /// Mean bone rotation in the same units as `calculate_basic_inputs`:
    /// legacy `sin(angle)` when the save predates V2, otherwise the
    /// `(deg - 180) * 0.002778` mapping. Mirrors `Creature.GetRotation`.
    pub fn average_rotation(&self) -> f32 {
        if self.bones.is_empty() {
            return 0.0;
        }
        // Rotation needs body angles; without a world we cannot compute it.
        // Callers that own a world should use `average_rotation_in`.
        0.0
    }

    pub fn average_rotation_in(&self, world: &PhysicsWorld) -> f32 {
        if self.bones.is_empty() {
            return 0.0;
        }
        let mut rotation = 0.0;
        for bone in &self.bones {
            let b = &world.bodies[bone.body];
            if self.uses_legacy_rotation {
                rotation += b.angle.sin();
            } else {
                let deg = b.angle.to_degrees().rem_euclid(360.0);
                rotation += (deg - 180.0) * 0.002778;
            }
        }
        rotation / self.bones.len() as f32
    }

    /// Minimum joint-centre distance to any live rolling ball (layer-10
    /// `Ball` bodies). `+inf` when no ball exists, matching
    /// `GetDistanceFromObstacle(null)` for the obstacle brain.
    pub fn distance_to_nearest_ball(&self, world: &PhysicsWorld) -> f32 {
        let mut best = f32::INFINITY;
        let mut found = false;
        for b in &world.bodies {
            if b.kind != crate::physics::BodyKind::Ball || b.is_kinematic {
                continue;
            }
            // Expired balls are parked at y -1000; ignore them.
            if b.pos.y < -500.0 {
                continue;
            }
            found = true;
            for j in &self.joints {
                let p = world.bodies[j.body].pos;
                let d = p.distance(b.pos);
                if d < best {
                    best = d;
                }
            }
        }
        if found { best } else { f32::INFINITY }
    }

    pub fn calculate_basic_inputs(&self, world: &PhysicsWorld) -> BasicBrainInputs {
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;
        let mut vx = 0.0;
        let mut vy = 0.0;
        let mut av = 0.0;
        let mut touching = 0.0;
        let mut rotation = 0.0;
        for j in &self.joints {
            let b = &world.bodies[j.body];
            min_y = min_y.min(b.pos.y);
            max_y = max_y.max(b.pos.y);
            vx += b.vel.x;
            vy += b.vel.y;
            if j.touching_ground {
                touching += 1.0;
            }
        }
        let n = self.joints.len().max(1) as f32;
        for bone in &self.bones {
            let b = &world.bodies[bone.body];
            av += b.ang_vel;
            if self.uses_legacy_rotation {
                rotation += b.angle.sin();
            } else {
                let deg = b.angle.to_degrees().rem_euclid(360.0);
                rotation += (deg - 180.0) * 0.002778;
            }
        }
        let nb = self.bones.len().max(1) as f32;
        BasicBrainInputs {
            distance_from_floor: min_y,
            velocity_x: vx / n,
            velocity_y: vy / n,
            angular_velocity: av / nb,
            points_touching_ground: touching,
            rotation: rotation / nb,
        }
    }

    pub fn distance_from_ground(&self, world: &PhysicsWorld, point: Vec2) -> f32 {
        match world.raycast_boxes(point, Vec2::NEG_Y, 1 << 9, f32::INFINITY) {
            Some((d, _)) => d,
            None => 0.0,
        }
    }

    pub fn raycast_distance(&self, world: &PhysicsWorld, origin: Vec2, dir: Vec2, max: f32) -> f32 {
        let mask = (1 << 9) | (1 << 10);
        // Unity/PhysX raycasts use a normalized direction and report world-unit
        // distances; the game passes unnormalized diagonals like (1, -1).
        let len = dir.length();
        if len < 1e-6 {
            return 0.0;
        }
        match world.raycast(origin, dir / len, mask, max) {
            Some((d, _)) => d,
            None => 0.0,
        }
    }

    /// Sum of `fitnessPenaltyForTouchingGround` over joints that touched the
    /// ground at least once during the run (`Creature.GetStatistics` loop).
    pub fn penalty_total(&self) -> f32 {
        self.joints
            .iter()
            .filter(|j| self.joint_ids_with_penalty.contains(&j.id))
            .map(|j| j.penalty)
            .sum()
    }

    /// Fill the stats record from the final world state.
    ///
    /// `unclamped_fitness` must already include the ground-touch penalties
    /// (`Creature.GetStatistics` applies them before storing the value); this
    /// function only clamps it to `>= 0` and derives the displayed `[0, 1]`
    /// score. Distances and speed use absolute positions, exactly like
    /// Creature.cs:519-521.
    pub fn get_statistics(
        &self,
        world: &PhysicsWorld,
        simulation_time: i32,
        unclamped_fitness: f32,
    ) -> crate::data::stats::CreatureStats {
        let mut stats = crate::data::stats::CreatureStats::default();
        stats.unclamped_fitness = unclamped_fitness.max(0.0);
        stats.fitness = crate::simulation::clamped_fitness(stats.unclamped_fitness);
        stats.horizontal_distance_travelled = self.get_x_position(world);
        stats.vertical_distance_travelled = self.get_y_position(world);
        stats.average_speed = ((stats.horizontal_distance_travelled / simulation_time as f32).powi(2)
            + (stats.vertical_distance_travelled / simulation_time as f32).powi(2))
        .sqrt();
        stats.number_of_bones = self.bones.len() as i32;
        stats.number_of_muscles = self.muscles.len() as i32;
        stats.simulation_time = simulation_time;
        stats.weight = self.joints.iter().map(|j| j.weight).sum::<f32>()
            + self
                .bones
                .iter()
                .map(|b| b.weight + if b.legacy { 1.0 } else { 0.0 })
                .sum::<f32>();
        stats.max_jumping_height = self.max_jumping_height;
        stats
    }

    pub fn update_penalties(&mut self) {
        if !self.contains_penalty_joints {
            return;
        }
        for j in &self.joints {
            if j.penalty > 0.0 && j.touching_ground {
                self.joint_ids_with_penalty.insert(j.id);
            }
        }
    }
}

fn add_spring(
    world: &mut PhysicsWorld,
    design: &CreatureDesign,
    bones: &[BoneRuntime],
    sb: usize,
    eb: usize,
    model: SpringModel,
) {
    if model == SpringModel::None {
        return;
    }
    let ba = &bones[sb];
    let bb = &bones[eb];
    let body_a = ba.spring_body;
    let body_b = bb.spring_body;
    let a = world.bodies[body_a].pos;
    let b = world.bodies[body_b].pos;
    let angle_a = world.bodies[body_a].angle;
    let angle_b = world.bodies[body_b].angle;
    let initial_center_distance = a.distance(b);
    match model {
        SpringModel::None => {}
        SpringModel::CentersRestInitial => {
            world.add_spring(body_a, body_b, Vec2::ZERO, Vec2::ZERO, MUSCLE_SPRING, MUSCLE_DAMPER, initial_center_distance);
        }
        SpringModel::CentersRestZero => {
            world.add_spring(body_a, body_b, Vec2::ZERO, Vec2::ZERO, MUSCLE_SPRING, MUSCLE_DAMPER, 0.0);
        }
        SpringModel::ManualCoincide => {
            // anchor local = starting bone centre (world coordinate value);
            // auto-configured connected anchor makes the anchors coincide.
            let local_a = a;
            let ra = rotate(local_a, angle_a);
            let world_anchor = a + ra;
            let rb = rotate_inv(world_anchor - b, angle_b);
            world.add_spring(body_a, body_b, local_a, rb, MUSCLE_SPRING, MUSCLE_DAMPER, 0.0);
        }
        SpringModel::ManualRestInitial => {
            let local_a = a;
            let local_b = b;
            let wa = a + rotate(local_a, angle_a);
            let wb = b + rotate(local_b, angle_b);
            world.add_spring(body_a, body_b, local_a, local_b, MUSCLE_SPRING, MUSCLE_DAMPER, wa.distance(wb));
        }
        SpringModel::HardCoincide => {
            let local_a = a;
            let ra = rotate(local_a, angle_a);
            let world_anchor = a + ra;
            let rb = rotate_inv(world_anchor - b, angle_b);
            world.add_hinge(body_a, body_b, local_a, rb);
        }
        SpringModel::ManualCoincideScaled => {
            let scale_a = Vec2::new(0.5, ba.half_len);
            let local_a = Vec2::new(a.x * scale_a.x, a.y * scale_a.y);
            let ra = rotate(local_a, angle_a);
            let world_anchor = a + ra;
            let rb = rotate_inv(world_anchor - b, angle_b);
            world.add_spring(body_a, body_b, local_a, rb, MUSCLE_SPRING, MUSCLE_DAMPER, 0.0);
        }
        SpringModel::ManualRestInitialScaled => {
            let scale_a = Vec2::new(0.5, ba.half_len);
            let scale_b = Vec2::new(0.5, bb.half_len);
            let ra = Vec2::new(a.x * scale_a.x, a.y * scale_a.y);
            let rb = Vec2::new(b.x * scale_b.x, b.y * scale_b.y);
            let wa = a + rotate(ra, angle_a);
            let wb = b + rotate(rb, angle_b);
            world.add_spring(
                body_a,
                body_b,
                ra,
                rb,
                MUSCLE_SPRING,
                MUSCLE_DAMPER,
                wa.distance(wb),
            );
        }
    }
    let _ = design;
}

fn rotate(v: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(c * v.x - s * v.y, s * v.x + c * v.y)
}

fn rotate_inv(v: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(c * v.x + s * v.y, -s * v.x + c * v.y)
}

fn ray_ground(world: &PhysicsWorld, p: Vec2) -> f32 {
    match world.raycast_boxes(p, Vec2::NEG_Y, 1 << 9, f32::INFINITY) {
        Some((d, _)) => d,
        None => 0.0,
    }
}

fn circle_overlaps_box(p: Vec2, radius: f32, b: &crate::physics::StaticBox) -> bool {
    let local = b.inv_rot(p);
    let closest = Vec2::new(
        local.x.clamp(-b.half.x, b.half.x),
        local.y.clamp(-b.half.y, b.half.y),
    );
    (local - closest).length_squared() < radius * radius
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::gallery::GalleryRecording;
    use crate::data::binary::Reader;

    fn load_gen14() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/GalleryRecordings/Unnamed - May 14, 2026 - Gen 14.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_frogger_gen61() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_phystest1() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/PHYSTEST1.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_phystest3() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/PHYSTEST3.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_phystest2() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/PHYSTEST2.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_phystest4() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/PHYSTEST4.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    fn load_zeroforce() -> GalleryRecording {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/ZEROFORCE.evolutiongallery");
        let bytes = std::fs::read(path).unwrap();
        let mut r = Reader::new(&bytes);
        GalleryRecording::decode_binary(&mut r).unwrap()
    }

    /// Clean rigid-body calibration: two trigger joints connected by one
    /// capsule bone, no muscles. The recorded trajectory isolates gravity,
    /// capsule/ground contact, friction and hinge behaviour.
    /// Passive-spring calibration: PHYSTEST3 is the same V shape with a
    /// strength-0 muscle, so the recorded motion is dominated by the Unity
    /// SpringJoint (spring 1000, damper 50, min/max 0) and its anchor model.
    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest4_legacy_probe() {
        let g = load_phystest4();
        for model in [
            SpringModel::ManualCoincide,
            SpringModel::ManualCoincideScaled,
            SpringModel::ManualRestInitial,
            SpringModel::CentersRestInitial,
            SpringModel::CentersRestZero,
            SpringModel::HardCoincide,
            SpringModel::None,
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            let dt = 0.02f32;
            let samples = g.movement.sample_count();
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut max = 0.0f32;
            let mut count = 0usize;
            for tick in 0..(10.0 / dt) as usize {
                let t = (tick + 1) as f32 * dt;
                for m in creature.muscles.iter_mut() {
                    m.action = MuscleAction::Contract;
                    m.current_force = 0.01;
                }
                creature.apply_muscle_forces(&mut world);
                world.step(dt);
                creature.update_triggers(&world);
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= t + dt * 0.5
                {
                    let mut err = 0.0f32;
                    for i in 0..3 {
                        let p = world.bodies[creature.joints[i].body].pos;
                        err += p.distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= 3.0;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    if [0usize, 1, 2, 5, 10, 20, 50, 100, 200, 299].contains(&compare_sample)
                        && compare_sample != 0
                    {
                        let a = world.bodies[creature.joints[0].body].pos;
                        let b = world.bodies[creature.joints[1].body].pos;
                        let c = world.bodies[creature.joints[2].body].pos;
                        println!(
                            "{:?} s{:>3} sim ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) err {:.3}",
                            model, compare_sample, a.x, a.y, b.x, b.y, c.x, c.y, err
                        );
                    }
                    compare_sample += 1;
                }
            }
            let a = world.bodies[creature.joints[0].body].pos;
            let b = world.bodies[creature.joints[1].body].pos;
            let c = world.bodies[creature.joints[2].body].pos;
            println!(
                "{:?} final ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) mean {:.4} max {:.4}",
                model,
                a.x,
                a.y,
                b.x,
                b.y,
                c.x,
                c.y,
                sum / count.max(1) as f32,
                max
            );
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest4_mass_probe() {
        let g = load_phystest4();
        for (name, mass, inertia_mode) in [
            ("m2 I(m1)+1", 2.0f32, 0u8),
            ("m2 I(m2)", 2.0, 1),
            ("m1 I(m1)", 1.0, 2),
            ("m2 I(m1)", 2.0, 3),
            ("m2 I=2", 2.0, 4),
            ("m1 I(m1)+1", 1.0, 0),
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                SpringModel::ManualCoincide,
            );
            for b in &creature.bones {
                let body = &mut world.bodies[b.body];
                if !b.legacy {
                    continue;
                }
                body.mass = mass;
                body.inv_mass = 1.0 / mass;
                body.inertia = match inertia_mode {
                    0 => body.shape.inertia(mass - 1.0) + 1.0,
                    1 => body.shape.inertia(mass),
                    2 => body.shape.inertia(mass),
                    3 => body.shape.inertia(mass - 1.0),
                    4 => 2.0,
                    _ => body.inertia,
                };
                if mass == 1.0 && inertia_mode == 0 {
                    body.inertia = body.shape.inertia(1.0) + 1.0;
                }
                body.inv_inertia = 1.0 / body.inertia;
            }
            let dt = 0.02f32;
            let samples = g.movement.sample_count();
            let mut compare_sample = 0usize;
            let (mut sum, mut max, mut count) = (0.0f32, 0.0f32, 0usize);
            for tick in 0..(10.0 / dt) as usize {
                let t = (tick + 1) as f32 * dt;
                for m in creature.muscles.iter_mut() {
                    m.action = MuscleAction::Contract;
                    m.current_force = 0.01;
                }
                creature.apply_muscle_forces(&mut world);
                world.step(dt);
                creature.update_triggers(&world);
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= t + dt * 0.5
                {
                    let mut err = 0.0f32;
                    for i in 0..3 {
                        let p = world.bodies[creature.joints[i].body].pos;
                        err += p.distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= 3.0;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    compare_sample += 1;
                }
            }
            println!("{name} mean {:.4} max {:.4}", sum / count.max(1) as f32, max);
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn spring_geometry_sweep() {
        let z = load_zeroforce();
        let p4 = load_phystest4();
        let a = [0.0f32, 0.5, 1.0, 1.5];
        for alpha in a {
            for beta in a {
                for rest_initial in [false, true] {
                    let mut p4_err = 0.0f64;
                    {
                        let mut world = PhysicsWorld::new(-50.0);
                        add_running_ground(&mut world);
                        let mut creature = CreatureRuntime::build(
                            &mut world,
                            &p4.design,
                            true,
                            p4.scene.drop_height,
                            false,
                            SpringModel::None,
                        );
                        add_custom_springs(&mut world, &creature, alpha, beta, rest_initial);
                        p4_err = run_passive(&mut world, &mut creature, &p4, 0.01);
                    }
                    let mut z_err = 0.0f64;
                    {
                        let mut world = PhysicsWorld::new(-50.0);
                        add_running_ground(&mut world);
                        let mut creature = CreatureRuntime::build(
                            &mut world,
                            &z.design,
                            true,
                            z.scene.drop_height,
                            false,
                            SpringModel::None,
                        );
                        add_custom_springs(&mut world, &creature, alpha, beta, rest_initial);
                        z_err = run_active_zero(&mut world, &mut creature, &z, 1.0);
                    }
                    println!(
                        "alpha {:.1} beta {:.1} restinit {}: p4 {:.4} zero {:.4}",
                        alpha, beta, rest_initial, p4_err, z_err
                    );
                }
            }
        }
    }

    fn add_custom_springs(
        world: &mut PhysicsWorld,
        creature: &CreatureRuntime,
        alpha: f32,
        beta: f32,
        rest_initial: bool,
    ) {
        for m in &creature.muscles {
            let ba = &creature.bones[m.start_bone];
            let bb = &creature.bones[m.end_bone];
            let pa = world.bodies[ba.body].pos;
            let pb = world.bodies[bb.body].pos;
            let aa = world.bodies[ba.body].angle;
            let ab = world.bodies[bb.body].angle;
            let la = rotate(pa * alpha, aa);
            let lb = rotate(pb * beta, ab);
            let rest = if rest_initial {
                (pa + la).distance(pb + lb)
            } else {
                0.0
            };
            world.add_spring(ba.body, bb.body, la, lb, MUSCLE_SPRING, MUSCLE_DAMPER, rest);
        }
    }

    fn run_passive(
        world: &mut PhysicsWorld,
        creature: &mut CreatureRuntime,
        g: &crate::data::gallery::GalleryRecording,
        force: f32,
    ) -> f64 {
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let mut compare_sample = 0usize;
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for tick in 0..(10.0 / dt) as usize {
            let t = (tick + 1) as f32 * dt;
            for m in creature.muscles.iter_mut() {
                m.action = MuscleAction::Contract;
                m.current_force = force;
            }
            creature.apply_muscle_forces(world);
            world.step(dt);
            creature.update_triggers(world);
            while compare_sample < samples
                && g.movement.timestamps[compare_sample] <= t + dt * 0.5
            {
                let mut err = 0.0f64;
                for i in 0..3 {
                    let p = world.bodies[creature.joints[i].body].pos;
                    err += p.distance(g.movement.joint_positions[i][compare_sample]) as f64;
                }
                sum += err / 3.0;
                count += 1;
                compare_sample += 1;
            }
        }
        sum / count.max(1) as f64
    }

    fn run_active_zero(
        world: &mut PhysicsWorld,
        creature: &mut CreatureRuntime,
        g: &crate::data::gallery::GalleryRecording,
        force_scale: f32,
    ) -> f64 {
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let mut compare_sample = 0usize;
        let mut sum = 0.0f64;
        let mut count = 0usize;
        let mut brain = crate::brain::UniversalBrain::new(
            &g.design,
            &g.network_settings,
            Some(&vec![0.0f32; 130]),
        );
        for tick in 0..500usize {
            let t = (tick + 1) as f32 * dt;
            creature.apply_muscle_forces(world);
            world.step(dt);
            brain.update(creature, world);
            for m in &mut creature.muscles {
                m.current_force *= force_scale;
            }
            creature.update_triggers(world);
            while compare_sample < samples
                && g.movement.timestamps[compare_sample] <= t + dt * 0.5
            {
                let mut err = 0.0f64;
                for i in 0..3 {
                    let p = world.bodies[creature.joints[i].body].pos;
                    err += p.distance(g.movement.joint_positions[i][compare_sample]) as f64;
                }
                sum += err / 3.0;
                count += 1;
                compare_sample += 1;
            }
        }
        sum / count.max(1) as f64
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest4_early_probe() {
        let g = load_phystest4();
        let mut world = PhysicsWorld::new(-50.0);
        add_running_ground(&mut world);
        let mut creature = CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            SpringModel::ManualCoincide,
        );
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let mut cs = 0usize;
        for tick in 0..500 {
            let t = (tick + 1) as f32 * dt;
            for m in creature.muscles.iter_mut() {
                m.action = MuscleAction::Contract;
                m.current_force = 0.01;
            }
            creature.apply_muscle_forces(&mut world);
            world.step(dt);
            creature.update_triggers(&world);
            while cs < samples && g.movement.timestamps[cs] <= t + dt * 0.5 {
                if cs <= 12 || [20usize, 50, 100, 299].contains(&cs) {
                    let p = |i: usize| world.bodies[creature.joints[i].body].pos;
                    let r = |i: usize| g.movement.joint_positions[i][cs];
                    println!(
                        "s{:>3} t {:.3} sim ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) w {:.3} | rec ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) w {:.3}",
                        cs, g.movement.timestamps[cs],
                        p(0).x, p(0).y, p(1).x, p(1).y, p(2).x, p(2).y, p(2).x - p(0).x,
                        r(0).x, r(0).y, r(1).x, r(1).y, r(2).x, r(2).y, r(2).x - r(0).x
                    );
                }
                cs += 1;
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest_spring_scale_probe() {
        let p3 = load_phystest3();
        let p4 = load_phystest4();
        for (name, g) in [("p3", &p3), ("p4", &p4)] {
            for scale in [0.2f32, 0.35, 0.5, 0.65, 0.8, 1.0] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                world.spring_scale = scale;
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    SpringModel::ManualCoincide,
                );
                let dt = 0.02f32;
                let samples = g.movement.sample_count();
                let mut compare_sample = 0usize;
                let mut sum = 0.0f32;
                let mut count = 0usize;
                for tick in 0..(10.0 / dt) as usize {
                    let t = (tick + 1) as f32 * dt;
                    for m in creature.muscles.iter_mut() {
                        m.action = MuscleAction::Contract;
                        m.current_force = 0.01;
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(dt);
                    creature.update_triggers(&world);
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + dt * 0.5
                    {
                        let mut err = 0.0f32;
                        for i in 0..3 {
                            let p = world.bodies[creature.joints[i].body].pos;
                            err += p.distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        sum += err / 3.0;
                        count += 1;
                        compare_sample += 1;
                    }
                }
                let a = world.bodies[creature.joints[0].body].pos;
                let b = world.bodies[creature.joints[1].body].pos;
                let c = world.bodies[creature.joints[2].body].pos;
                println!(
                    "{name} scale {:.2} final ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) width {:.3} center_y {:.3} mean {:.4}",
                    scale, a.x, a.y, b.x, b.y, c.x, c.y, c.x - a.x, b.y, sum / count.max(1) as f32
                );
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest4_friction_probe() {
        let g = load_phystest4();
        for model in [SpringModel::None, SpringModel::ManualCoincide, SpringModel::CentersRestInitial] {
            for friction in [0.3f32, 0.5, 0.7, 0.85, 1.0] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                world.friction = friction;
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                let dt = 0.02f32;
                let samples = g.movement.sample_count();
                let mut compare_sample = 0usize;
                let mut sum = 0.0f32;
                let mut count = 0usize;
                for tick in 0..(10.0 / dt) as usize {
                    let t = (tick + 1) as f32 * dt;
                    for m in creature.muscles.iter_mut() {
                        m.action = MuscleAction::Contract;
                        m.current_force = 0.01;
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(dt);
                    creature.update_triggers(&world);
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + dt * 0.5
                    {
                        let mut err = 0.0f32;
                        for i in 0..3 {
                            let p = world.bodies[creature.joints[i].body].pos;
                            err += p.distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        sum += err / 3.0;
                        count += 1;
                        compare_sample += 1;
                    }
                }
                let a = world.bodies[creature.joints[0].body].pos;
                let b = world.bodies[creature.joints[1].body].pos;
                let c = world.bodies[creature.joints[2].body].pos;
                println!(
                    "{:?} mu {:.2} final ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) width {:.3} center_y {:.3} mean {:.4}",
                    model,
                    friction,
                    a.x,
                    a.y,
                    b.x,
                    b.y,
                    c.x,
                    c.y,
                    c.x - a.x,
                    b.y,
                    sum / count.max(1) as f32
                );
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest3_spring_probe() {
        let g = load_phystest3();
        for model in [
            SpringModel::ManualCoincide,
            SpringModel::ManualCoincideScaled,
            SpringModel::ManualRestInitial,
            SpringModel::CentersRestInitial,
            SpringModel::HardCoincide,
            SpringModel::None,
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            let dt = 0.02f32;
            let samples = g.movement.sample_count();
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut max = 0.0f32;
            let mut count = 0usize;
            let mut last_print = 0usize;
            for tick in 0..(10.0 / dt) as usize {
                for (mi, m) in creature.muscles.iter_mut().enumerate() {
                    let f = g.movement.muscle_forces[mi][last_print.min(samples - 1)];
                    m.action = if f < 0.0 { MuscleAction::Expand } else { MuscleAction::Contract };
                    m.current_force = f.abs();
                }
                creature.apply_muscle_forces(&mut world);
                world.step(dt);
                creature.update_triggers(&world);
                let t = (tick + 1) as f32 * dt;
                while last_print + 1 < samples && g.movement.timestamps[last_print + 1] <= t {
                    last_print += 1;
                }
                while compare_sample < samples && g.movement.timestamps[compare_sample] <= t + dt * 0.5 {
                    let mut err = 0.0f32;
                    for i in 0..3 {
                        let p = world.bodies[creature.joints[i].body].pos;
                        err += p.distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= 3.0;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    if [0usize, 1, 2, 5, 10, 20, 50, 100, 200, 299].contains(&compare_sample)
                        && compare_sample != 0
                    {
                        let a = world.bodies[creature.joints[0].body].pos;
                        let b = world.bodies[creature.joints[1].body].pos;
                        let c = world.bodies[creature.joints[2].body].pos;
                        println!(
                            "{:?} s{:>3} sim ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3})",
                            model, compare_sample, a.x, a.y, b.x, b.y, c.x, c.y
                        );
                    }
                    compare_sample += 1;
                }
            }
            let a = world.bodies[creature.joints[0].body].pos;
            let b = world.bodies[creature.joints[1].body].pos;
            let c = world.bodies[creature.joints[2].body].pos;
            println!(
                "{:?} final ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) mean {:.4} max {:.4}",
                model,
                a.x,
                a.y,
                b.x,
                b.y,
                c.x,
                c.y,
                sum / count.max(1) as f32,
                max
            );
        }
    }

    /// Active-muscle spring probe: PHYSTEST2 has one strength-1500 expandable
    /// muscle. Replaying the recorded (30 Hz, aliased) forces still shows which
    /// anchor interpretation is closer.
    #[test]
    #[ignore = "calibration against the original app"]
    fn phystest2_force_scale_probe() {
        let g = load_phystest2();
        println!(
            "design joints {} bones {} muscles {}",
            g.design.joints.len(),
            g.design.bones.len(),
            g.design.muscles.len()
        );
        for (bi, b) in g.design.bones.iter().enumerate() {
            println!(
                "bone {bi} legacy {} weight {} start {} end {}",
                b.legacy, b.weight, b.start_joint_id, b.end_joint_id
            );
        }
        for (mi, m) in g.design.muscles.iter().enumerate() {
            println!(
                "muscle {mi} strength {} expand {} start {} end {}",
                m.strength, m.can_expand, m.start_bone_id, m.end_bone_id
            );
        }
        for (i, j) in g.design.joints.iter().enumerate() {
            println!("joint {i} id {} weight {} pos {:?}", j.id, j.weight, j.position);
        }
        let f = &g.movement.muscle_forces[0];
        let samples = g.movement.sample_count();
        let mut vals = Vec::new();
        for s in 0..samples.min(40) {
            vals.push((g.movement.timestamps[s] * 100.0).round() / 100.0);
            vals.push((f[s] * 10.0).round() / 10.0);
        }
        println!("forces (t, f) first 40: {:?}", vals);
        let last = samples - 1;
        for (i, p) in g.movement.joint_positions.iter().enumerate() {
            println!("rec joint {i} final ({:.3},{:.3})", p[last].x, p[last].y);
        }
        for force_scale in [0.5f32, 1.0, 1.5, 2.0, 2.5] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                SpringModel::ManualCoincide,
            );
            let dt = 0.02f32;
            let mut sample = 0usize;
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut max = 0.0f32;
            let mut count = 0usize;
            for tick in 0..(10.0 / dt) as usize {
                let t = (tick + 1) as f32 * dt;
                while sample + 1 < samples && g.movement.timestamps[sample + 1] <= t {
                    sample += 1;
                }
                let f0 = g.movement.muscle_forces[0][sample];
                for m in creature.muscles.iter_mut() {
                    m.action = if f0 < 0.0 {
                        MuscleAction::Expand
                    } else {
                        MuscleAction::Contract
                    };
                    m.current_force = f0.abs() * force_scale;
                }
                creature.apply_muscle_forces(&mut world);
                world.step(dt);
                creature.update_triggers(&world);
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= t + dt * 0.5
                {
                    let mut err = 0.0f32;
                    for i in 0..3 {
                        let p = world.bodies[creature.joints[i].body].pos;
                        err += p.distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= 3.0;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    compare_sample += 1;
                }
            }
            let a = world.bodies[creature.joints[0].body].pos;
            let b = world.bodies[creature.joints[1].body].pos;
            let c = world.bodies[creature.joints[2].body].pos;
            println!(
                "scale {force_scale}: final ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) mean {:.4} max {:.4}",
                a.x, a.y, b.x, b.y, c.x, c.y, sum / count.max(1) as f32, max
            );
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest2_force_probe() {
        let g = load_phystest2();
        for model in [SpringModel::ManualCoincide, SpringModel::ManualCoincideScaled] {
            for linear in [false, true] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                let dt = 0.02f32;
                let samples = g.movement.sample_count();
                let mut sample = 0usize;
                let mut compare_sample = 0usize;
                let mut sum = 0.0f32;
                let mut max = 0.0f32;
                let mut count = 0usize;
                for tick in 0..(10.0 / dt) as usize {
                    let t = (tick + 1) as f32 * dt;
                    while sample + 1 < samples && g.movement.timestamps[sample + 1] <= t {
                        sample += 1;
                    }
                    let f = if linear && sample + 1 < samples {
                        let t0 = g.movement.timestamps[sample];
                        let t1 = g.movement.timestamps[sample + 1];
                        let a = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
                        g.movement.muscle_forces[0][sample]
                            + (g.movement.muscle_forces[0][sample + 1]
                                - g.movement.muscle_forces[0][sample])
                                * a
                    } else {
                        g.movement.muscle_forces[0][sample]
                    };
                    for m in creature.muscles.iter_mut() {
                        m.action = if f < 0.0 { MuscleAction::Expand } else { MuscleAction::Contract };
                        m.current_force = f.abs();
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(dt);
                    creature.update_triggers(&world);
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + dt * 0.5
                    {
                        let mut err = 0.0f32;
                        for i in 0..3 {
                            let p = world.bodies[creature.joints[i].body].pos;
                            err += p.distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        err /= 3.0;
                        sum += err;
                        max = max.max(err);
                        count += 1;
                        compare_sample += 1;
                    }
                }
                let a = world.bodies[creature.joints[0].body].pos;
                let b = world.bodies[creature.joints[1].body].pos;
                let c = world.bodies[creature.joints[2].body].pos;
                println!(
                    "{:?} linear={} final ({:.3},{:.3}) ({:.3},{:.3}) ({:.3},{:.3}) mean {:.4} max {:.4}",
                    model,
                    linear,
                    a.x,
                    a.y,
                    b.x,
                    b.y,
                    c.x,
                    c.y,
                    sum / count.max(1) as f32,
                    max
                );
            }
        }
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn phystest1_replay() {
        let g = load_phystest1();
        let mut world = PhysicsWorld::new(-50.0);
        add_running_ground(&mut world);
        let mut creature = CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            SpringModel::ManualCoincideScaled,
        );
        println!("spawn shift {:?}", creature.spawn_shift);
        for (i, j) in creature.joints.iter().enumerate() {
            println!(
                "j{} start ({:.4},{:.4}) rec ({:.4},{:.4})",
                i,
                world.bodies[j.body].pos.x,
                world.bodies[j.body].pos.y,
                g.movement.joint_positions[i][0].x,
                g.movement.joint_positions[i][0].y
            );
        }
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let mut compare_sample = 0usize;
        let report_at = [0usize, 1, 2, 5, 10, 20, 50, 100, 150, 200, 299];
        let mut next_report = 0usize;
        let mut sum_error = 0.0f32;
        let mut max_error = 0.0f32;
        let mut count = 0usize;
        if samples > 0 {
            let mut err = 0.0;
            for (i, j) in creature.joints.iter().enumerate() {
                err += world.bodies[j.body].pos.distance(g.movement.joint_positions[i][0]);
            }
            err /= creature.joints.len().max(1) as f32;
            sum_error += err;
            max_error = max_error.max(err);
            count += 1;
            println!("s  0 t=0 spawn err {:.4}", err);
            next_report = 1;
            compare_sample = 1;
        }
        for tick in 0..(10.0 / dt) as usize {
            world.step(dt);
            let t = (tick + 1) as f32 * dt;
            while compare_sample < samples && g.movement.timestamps[compare_sample] <= t + dt * 0.5 {
                let mut err = 0.0;
                for (i, j) in creature.joints.iter().enumerate() {
                    let p = world.bodies[j.body].pos;
                    let q = g.movement.joint_positions[i][compare_sample];
                    err += p.distance(q);
                }
                err /= creature.joints.len().max(1) as f32;
                sum_error += err;
                max_error = max_error.max(err);
                count += 1;
                if next_report < report_at.len() && compare_sample == report_at[next_report] {
                    let j0 = world.bodies[creature.joints[0].body].pos;
                    let j1 = world.bodies[creature.joints[1].body].pos;
                    let r0 = g.movement.joint_positions[0][compare_sample];
                    let r1 = g.movement.joint_positions[1][compare_sample];
                    println!(
                        "s{:>3} t={:.4} sim ({:.4},{:.4}) ({:.4},{:.4})  rec ({:.4},{:.4}) ({:.4},{:.4})",
                        compare_sample, t, j0.x, j0.y, j1.x, j1.y, r0.x, r0.y, r1.x, r1.y
                    );
                    next_report += 1;
                }
                compare_sample += 1;
            }
        }
        println!("mean err {:.4} max err {:.4} over {}", sum_error / count.max(1) as f32, max_error, count);
    }

    /// Drive the creature using the recorded muscle forces and report joint
    /// position error at each recorded sample.
    fn replay(g: &GalleryRecording, model: SpringModel) -> (f32, f32, Vec<f32>) {
        replay_verbose(g, model, false)
    }

    fn replay_verbose(g: &GalleryRecording, model: SpringModel, verbose: bool) -> (f32, f32, Vec<f32>) {
        replay_with(g, model, verbose, false)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ForceTiming {
        Linear,
        HoldCurrent,
        HoldNext,
        /// The force recorded at sample i was applied by the fixed step at or
        /// before that sample's timestamp, so a fixed tick t uses the first
        /// recorded sample whose timestamp is >= t.
        HoldUpcoming,
        /// Like `HoldUpcoming`, but the first fixed step applies the initial
        /// (zero) force; the brain starts acting on the second step.
        HoldUpcomingDelayed,
    }

    fn replay_with(g: &GalleryRecording, model: SpringModel, verbose: bool, invert: bool) -> (f32, f32, Vec<f32>) {
        replay_timed(g, model, verbose, invert, ForceTiming::Linear)
    }

    fn replay_scaled(g: &GalleryRecording, model: SpringModel, force_scale: f32) -> (f32, f32, Vec<f32>) {
        replay_scaled_timed(g, model, false, false, ForceTiming::Linear, force_scale, false, 10)
    }

    fn replay_warm(
        g: &GalleryRecording,
        model: SpringModel,
        force_scale: f32,
        warm_start: bool,
        velocity_iterations: usize,
    ) -> (f32, f32, Vec<f32>) {
        replay_scaled_timed(
            g,
            model,
            false,
            false,
            ForceTiming::Linear,
            force_scale,
            warm_start,
            velocity_iterations,
        )
    }

    fn replay_timed(
        g: &GalleryRecording,
        model: SpringModel,
        verbose: bool,
        invert: bool,
        timing: ForceTiming,
    ) -> (f32, f32, Vec<f32>) {
        replay_scaled_timed(g, model, verbose, invert, timing, 1.0, false, 10)
    }

    fn replay_scaled_timed(
        g: &GalleryRecording,
        model: SpringModel,
        verbose: bool,
        invert: bool,
        timing: ForceTiming,
        force_scale: f32,
        warm_start: bool,
        velocity_iterations: usize,
    ) -> (f32, f32, Vec<f32>) {
        let mut world = PhysicsWorld::new(-50.0);
        // Probes below pass the total muscle multiplier explicitly so the
        // legacy-bone calibration factor is not applied twice.
        world.legacy_muscle_scale = 1.0;
        world.warm_start_hinges = warm_start;
        world.velocity_iterations = velocity_iterations;
        add_running_ground(&mut world);
        let mut creature = CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            model,
        );
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let mut prev_sample = 0usize;
        let mut compare_sample = 0usize;
        let mut errors = Vec::new();
        let mut max_error = 0.0f32;
        let mut sum_error = 0.0f32;
        let mut count = 0usize;
        if samples > 0 {
            let mut err = 0.0;
            for (i, j) in creature.joints.iter().enumerate() {
                let p = world.bodies[j.body].pos;
                let q = g.movement.joint_positions[i][0];
                err += p.distance(q);
            }
            err /= creature.joints.len().max(1) as f32;
            errors.push(err);
            sum_error += err;
            max_error = max_error.max(err);
            count += 1;
            compare_sample = 1;
        }
        for tick in 0..(10.0 / dt) as usize {
            // Unity's first fixed step ends at t = 0.02; there is no physics
            // step at t = 0. The recorded sample at t = 0 is the spawn pose.
            let t = (tick + 1) as f32 * dt;
            // Force at this tick, linearly interpolated by recorded time.
            while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                prev_sample += 1;
            }
            let (f0, f1, alpha) = match timing {
                ForceTiming::Linear => {
                    if prev_sample + 1 < samples {
                        let t0 = g.movement.timestamps[prev_sample];
                        let t1 = g.movement.timestamps[prev_sample + 1];
                        let a = if t1 > t0 {
                            ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (prev_sample, prev_sample + 1, a)
                    } else {
                        (prev_sample, prev_sample, 0.0)
                    }
                }
                ForceTiming::HoldCurrent => (prev_sample, prev_sample, 0.0),
                ForceTiming::HoldNext => {
                    if prev_sample + 1 < samples {
                        (prev_sample + 1, prev_sample + 1, 0.0)
                    } else {
                        (prev_sample, prev_sample, 0.0)
                    }
                }
                ForceTiming::HoldUpcoming | ForceTiming::HoldUpcomingDelayed => {
                    let mut i = prev_sample;
                    while i + 1 < samples && g.movement.timestamps[i] < t {
                        i += 1;
                    }
                    if timing == ForceTiming::HoldUpcomingDelayed && tick == 0 {
                        i = 0;
                    }
                    (i, i, 0.0)
                }
            };
            for (mi, m) in creature.muscles.iter_mut().enumerate() {
                if mi >= g.movement.muscle_forces.len() {
                    break;
                }
                let a = g.movement.muscle_forces[mi][f0];
                let b = g.movement.muscle_forces[mi][f1];
                let v = a + (b - a) * alpha;
                let v = if invert { -v } else { v };
                m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                m.current_force = v.abs() * force_scale;
            }
            creature.apply_muscle_forces(&mut world);
            world.step(dt);
            creature.update_triggers(&world);
            creature.update_penalties();

            // Compare at every recorded sample whose nearest tick is this one.
            while compare_sample < samples
                && g.movement.timestamps[compare_sample] <= t + dt * 0.5
            {
                let mut err = 0.0;
                for (i, j) in creature.joints.iter().enumerate() {
                    let p = world.bodies[j.body].pos;
                    let q = g.movement.joint_positions[i][compare_sample];
                    err += p.distance(q);
                    if verbose && (compare_sample < 4 || compare_sample % 30 == 0) {
                        println!(
                            "  s={} t={:.3} j{} sim ({:.2},{:.2}) rec ({:.2},{:.2})",
                            compare_sample, g.movement.timestamps[compare_sample], i, p.x, p.y, q.x, q.y
                        );
                    }
                }
                err /= creature.joints.len().max(1) as f32;
                errors.push(err);
                max_error = max_error.max(err);
                sum_error += err;
                count += 1;
                if compare_sample == 30 || compare_sample == 150 || compare_sample == 270 {
                    let mut bone_err = 0.0;
                    for (bi, bone) in creature.bones.iter().enumerate() {
                        let a = world.bodies[creature.joints[bone.start_joint].body].pos;
                        let b = world.bodies[creature.joints[bone.end_joint].body].pos;
                        let d = a.distance(b);
                        let design = &g.design.bones[bi];
                        let si = g.design.joints.iter().position(|j| j.id == design.start_joint_id).unwrap();
                        let ei = g.design.joints.iter().position(|j| j.id == design.end_joint_id).unwrap();
                        let target = g.design.joints[si].position.distance(g.design.joints[ei].position);
                        bone_err += (d - target).abs();
                    }
                    println!("    {:?} bone length abs err sum {:.3}", model, bone_err);
                    for (mi, m) in g.design.muscles.iter().enumerate() {
                        let sb = g.design.bones.iter().position(|b| b.id == m.start_bone_id).unwrap();
                        let eb = g.design.bones.iter().position(|b| b.id == m.end_bone_id).unwrap();
                        let c1 = world.bodies[creature.bones[sb].body].pos;
                        let c2 = world.bodies[creature.bones[eb].body].pos;
                        let simd = c1.distance(c2);
                        let rs = (g.movement.joint_positions[g.design.joints.iter().position(|j| j.id == g.design.bones[sb].start_joint_id).unwrap()][compare_sample]
                            + g.movement.joint_positions[g.design.joints.iter().position(|j| j.id == g.design.bones[sb].end_joint_id).unwrap()][compare_sample]) * 0.5;
                        let re = (g.movement.joint_positions[g.design.joints.iter().position(|j| j.id == g.design.bones[eb].start_joint_id).unwrap()][compare_sample]
                            + g.movement.joint_positions[g.design.joints.iter().position(|j| j.id == g.design.bones[eb].end_joint_id).unwrap()][compare_sample]) * 0.5;
                        println!("      {:?} muscle {} dist sim {:.3} rec {:.3}", model, mi, simd, rs.distance(re));
                    }
                }
                compare_sample += 1;
            }
        }
        (sum_error / count.max(1) as f32, max_error, errors)
    }

    #[test]
    #[cfg_attr(not(feature = "reference-tests"), ignore = "requires extracted reference data; run with --features reference-tests")]
    fn match_gallery_to_evolution_save() {
        let g = load_gen14();
        let save_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("extracted/reference/saves/EvolutionSaves/Unnamed - Running - May 14, 2026 - Gen 14.evol");
        let data = crate::codec::load_simulation_file(&save_path, true).unwrap();
        println!(
            "save design {} joints, best {}, chromosomes {}",
            data.creature_design.joints.len(),
            data.best_creatures.len(),
            data.current_chromosomes.len()
        );
        println!("save design: {}", serde_json::to_string(&data.creature_design.to_json()).unwrap());
        println!("gallery stats: {:?}", g.stats);
        println!("gallery net settings {:?}", g.network_settings);
        println!(
            "gallery scene drop {} version {} structures {}",
            g.scene.drop_height,
            g.scene.version,
            g.scene.structures.len()
        );
        for mi in 0..g.design.muscles.len() {
            let vals: Vec<f32> = (0..10).map(|s| g.movement.muscle_forces[mi][s]).collect();
            println!("muscle {} first forces {:?}", mi, vals);
        }
        println!(
            "timestamps {:?}",
            &g.movement.timestamps[..10.min(g.movement.timestamps.len())]
        );
        let mut world = PhysicsWorld::new(-50.0);
        add_running_ground(&mut world);
        let c = CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            SpringModel::ManualCoincide,
        );
        println!("spawn shift {:?}", c.spawn_shift);
        for (i, c) in data.best_creatures.iter().enumerate() {
            let Some(c) = c else { continue };
            if (c.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs() < 0.001
                || (c.stats.fitness - g.stats.fitness).abs() < 0.001
            {
                println!("candidate gen {} stats {:?} len {}", i + 1, c.stats, c.chromosome.len());
            }
        }
        if let Some(Some(c)) = data.best_creatures.get((g.generation - 1) as usize) {
            println!("gen {} chrom len {} stats {:?}", g.generation, c.chromosome.len(), c.stats);
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_one_step_replay() {
        let g = load_gen14();
        let samples = g.movement.sample_count();
        for model in [SpringModel::None, SpringModel::ManualCoincideScaled, SpringModel::ManualCoincide] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            println!("=== {:?}", model);
            let report = |creature: &CreatureRuntime, world: &PhysicsWorld, label: &str| {
                for s in 1..=3usize {
                    let mut err = 0.0f32;
                    let mut parts = Vec::new();
                    for (i, j) in creature.joints.iter().enumerate() {
                        let p = world.bodies[j.body].pos;
                        let q = g.movement.joint_positions[i][s];
                        err += p.distance(q);
                        parts.push(format!(
                            "j{} ({:.2},{:.2})/({:.2},{:.2}) d{:.2}",
                            g.design.joints[i].id,
                            p.x,
                            p.y,
                            q.x,
                            q.y,
                            p.distance(q)
                        ));
                    }
                    println!("{} vs s{} t {:.3} meanerr {:.3} {}", label, s, g.movement.timestamps[s], err / creature.joints.len() as f32, parts.join(" | "));
                }
            };
            report(&creature, &world, "spawn");
            // Step with zero force (the brain's first output is zero and the
            // recorded force at t=0 is zero).
            for m in creature.muscles.iter_mut() {
                m.current_force = 0.0;
            }
            creature.apply_muscle_forces(&mut world);
            world.step(0.02);
            report(&creature, &world, "step1-zero");
            // Second step uses the force recorded at sample 1.
            for (mi, m) in creature.muscles.iter_mut().enumerate() {
                let v = g.movement.muscle_forces[mi][1];
                m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                m.current_force = v.abs();
            }
            creature.apply_muscle_forces(&mut world);
            world.step(0.02);
            report(&creature, &world, "step2-f1");
            let _ = samples;
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_first_force_scale() {
        let g = load_gen14();
        for model in [SpringModel::None, SpringModel::ManualCoincideScaled, SpringModel::ManualCoincide] {
            for k in [0.0f32, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                for m in creature.muscles.iter_mut() {
                    m.current_force = 0.0;
                }
                creature.apply_muscle_forces(&mut world);
                world.step(0.02);
                for (mi, m) in creature.muscles.iter_mut().enumerate() {
                    let v = g.movement.muscle_forces[mi][1] * k;
                    m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                    m.current_force = v.abs();
                }
                creature.apply_muscle_forces(&mut world);
                world.step(0.02);
                let mut err = 0.0f32;
                let mut ys = Vec::new();
                for (i, j) in creature.joints.iter().enumerate() {
                    let p = world.bodies[j.body].pos;
                    let q = g.movement.joint_positions[i][1];
                    err += p.distance(q);
                    ys.push(p.y);
                }
                println!(
                    "{:?} k {:.2} s1 meanerr {:.3} y {:?}",
                    model,
                    k,
                    err / creature.joints.len() as f32,
                    ys.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()
                );
            }
        }
    }

    fn load_gen14_save() -> crate::data::stats::SimulationData {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "extracted/reference/saves/EvolutionSaves/Unnamed - Running - May 14, 2026 - Gen 14.evol",
        );
        crate::codec::load_simulation_file(&path, true).unwrap()
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_extent_diagnostic() {
        let g = load_gen14();
        let samples = g.movement.sample_count();
        println!("scene json {}", serde_json::to_string(&g.scene.to_json()).unwrap());
        println!(
            "gallery gen {} samples {} duration {:.3}",
            g.generation,
            samples,
            g.movement.timestamps[samples - 1]
        );
        for s in [0usize, samples / 2, samples - 2] {
            let mut mean = Vec2::ZERO;
            for j in &g.movement.joint_positions {
                mean += j[s];
            }
            mean /= g.movement.joint_positions.len() as f32;
            println!(
                "sample {} t {:.3} mean x {:.3} y {:.3}",
                s, g.movement.timestamps[s], mean.x, mean.y
            );
        }
        for s in 0..4 {
            let mut mean = Vec2::ZERO;
            for j in &g.movement.joint_positions {
                mean += j[s];
            }
            mean /= g.movement.joint_positions.len() as f32;
            let mut prev = Vec2::ZERO;
            if s > 0 {
                for j in &g.movement.joint_positions {
                    prev += j[s - 1];
                }
                prev /= g.movement.joint_positions.len() as f32;
            }
            println!(
                "early s{} t {:.4} mean ({:.5},{:.5}) delta ({:.5},{:.5})",
                s,
                g.movement.timestamps[s],
                mean.x,
                mean.y,
                mean.x - prev.x,
                mean.y - prev.y
            );
        }
        let save = load_gen14_save();
        println!("save best entries {}", save.best_creatures.len());
        for b in &save.creature_design.bones {
            println!(
                "bone {} legacy {} weight {} inverted {} start {} end {}",
                b.id, b.legacy, b.weight, b.inverted, b.start_joint_id, b.end_joint_id
            );
        }
        println!("drop height {}", save.scene_description.drop_height);
        // Reconstruct the muscle spring anchor separation implied by the
        // recorded poses. Anchors are large local offsets (the spring is
        // created with anchor = world bone centre and auto-configured
        // connected anchor).
        let rot = |v: Vec2, a: f32| Vec2::new(a.cos() * v.x - a.sin() * v.y, a.sin() * v.x + a.cos() * v.y);
        let rot_inv = |v: Vec2, a: f32| Vec2::new(a.cos() * v.x + a.sin() * v.y, -a.sin() * v.x + a.cos() * v.y);
        let bone_pose = |bi: usize, s: usize| -> (Vec2, f32, f32) {
            let b = &g.design.bones[bi];
            let sj = g.design.joints.iter().position(|j| j.id == b.start_joint_id).unwrap();
            let ej = g.design.joints.iter().position(|j| j.id == b.end_joint_id).unwrap();
            let p0 = g.movement.joint_positions[sj][s];
            let p1 = g.movement.joint_positions[ej][s];
            let d = p1 - p0;
            ((p0 + p1) * 0.5, f32::atan2(-d.x, d.y), d.length() * 0.5)
        };
        for m in &g.design.muscles {
            let sb = g.design.bones.iter().position(|b| b.id == m.start_bone_id).unwrap();
            let eb = g.design.bones.iter().position(|b| b.id == m.end_bone_id).unwrap();
            let (a0, aa0, ah) = bone_pose(sb, 0);
            let (b0, ba0, bh) = bone_pose(eb, 0);
            let scale_a = Vec2::new(0.5, ah);
            let scale_b = Vec2::new(0.5, bh);
            let world_a0 = a0 + rot(scale_a * a0, aa0);
            let rb = rot_inv(world_a0 - b0, ba0) / scale_b;
            let mut seps = Vec::new();
            for s in [0usize, 1, 5, 30, 60, 150, 299] {
                let (a, aa, _) = bone_pose(sb, s);
                let (b, ba, _) = bone_pose(eb, s);
                let wa = a + rot(scale_a * a0, aa);
                let wb = b + rot(scale_b * rb, ba);
                seps.push((s, wa.distance(wb)));
            }
            let world_a0u = a0 + rot(a0, aa0);
            let rbu = rot_inv(world_a0u - b0, ba0);
            let mut sepsu = Vec::new();
            for s in [0usize, 1, 5, 30, 60, 150, 299] {
                let (a, aa, _) = bone_pose(sb, s);
                let (b, ba, _) = bone_pose(eb, s);
                let wa = a + rot(a0, aa);
                let wb = b + rot(rbu, ba);
                sepsu.push((s, wa.distance(wb)));
            }
            println!("muscle {} scaled {:?} unscaled {:?}", m.id, seps, sepsu);
        }
        for (i, b) in save.best_creatures.iter().enumerate() {
            if let Some(b) = b {
                println!(
                    "best for gen {}: x {:.3} y {:.3} fitness {:.4}",
                    i + 1,
                    b.stats.horizontal_distance_travelled,
                    b.stats.vertical_distance_travelled,
                    b.stats.fitness
                );
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_brain_replay() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let samples = g.movement.sample_count();
        for accumulate in [false, true] {
            for model in [
                SpringModel::None,
                SpringModel::ManualCoincide,
                SpringModel::ManualCoincideScaled,
                SpringModel::ManualRestInitial,
                SpringModel::HardCoincide,
                SpringModel::CentersRestInitial,
            ] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                let mut brain = crate::brain::UniversalBrain::new(
                    &g.design,
                    &g.network_settings,
                    Some(&chromosome),
                );
                brain.network.accumulate = accumulate;
                let mut errors = Vec::new();
                let mut snapshots: Vec<(usize, Vec2, f32, f32, Vec<f32>)> = Vec::new();
                let mut compare_sample = 0usize;
                let mut force_errors = 0.0f32;
                let mut force_count = 0usize;
                for step in 0..(10.0 / 0.02) as usize {
                    let t = (step + 1) as f32 * 0.02;
                    creature.apply_muscle_forces(&mut world);
                    brain.update(&mut creature, &world);
                    world.step(0.02);
                    creature.update_triggers(&world);
                    creature.update_penalties();
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + 0.01
                    {
                        let s = compare_sample;
                        let mut err = 0.0;
                        for (i, j) in creature.joints.iter().enumerate() {
                            err += world.bodies[j.body]
                                .pos
                                .distance(g.movement.joint_positions[i][s]);
                        }
                        errors.push(err / creature.joints.len() as f32);
                        if [0usize, 30, 60, 150, 299].contains(&s) {
                            let mut sim_mean = Vec2::ZERO;
                            let mut min_y = f32::MAX;
                            let mut max_y = f32::MIN;
                            for j in &creature.joints {
                                let p = world.bodies[j.body].pos;
                                sim_mean += p;
                                min_y = min_y.min(p.y);
                                max_y = max_y.max(p.y);
                            }
                            sim_mean /= creature.joints.len() as f32;
                            let lens = creature
                                .muscles
                                .iter()
                                .map(|m| {
                                    world.bodies[creature.bones[m.start_bone].body]
                                        .pos
                                        .distance(world.bodies[creature.bones[m.end_bone].body].pos)
                                })
                                .collect();
                            snapshots.push((s, sim_mean, min_y, max_y, lens));
                        }
                        // The force recorded at this render sample is the
                        // brain output from this step (which now drives the
                        // next step):
                        for (mi, m) in creature.muscles.iter().enumerate() {
                            let rec = g.movement.muscle_forces[mi][s];
                            let current = if m.action == MuscleAction::Expand {
                                -m.current_force
                            } else {
                                m.current_force
                            };
                            force_errors += (current - rec).abs();
                            force_count += 1;
                        }
                        compare_sample += 1;
                    }
                }
                let mean = errors.iter().sum::<f32>() / errors.len().max(1) as f32;
                let pick = |i: usize| errors.get(i).copied().unwrap_or(-1.0);
                println!(
                    "acc {} {:?}: mean {:.3} s10 {:.3} s30 {:.3} s60 {:.3} s150 {:.3} forceMAE {:.1}",
                    accumulate,
                    model,
                    mean,
                    pick(10),
                    pick(30),
                    pick(60),
                    pick(150),
                    force_errors / force_count.max(1) as f32
                );
                let mut rec_mean = Vec2::ZERO;
                for j in &g.movement.joint_positions {
                    rec_mean += j[299];
                }
                rec_mean /= g.movement.joint_positions.len() as f32;
                let end = creature.get_position(&world);
                println!(
                    "    end sim ({:.3},{:.3}) rec ({:.3},{:.3}) delta ({:.3},{:.3})",
                    end.x,
                    end.y,
                    rec_mean.x,
                    rec_mean.y,
                    end.x - rec_mean.x,
                    end.y - rec_mean.y
                );
                if accumulate && matches!(model, SpringModel::ManualCoincide | SpringModel::ManualCoincideScaled) {
                    for (s, sim_mean, min_y, max_y, lens) in &snapshots {
                        let mut rec_mean = Vec2::ZERO;
                        for j in &g.movement.joint_positions {
                            rec_mean += j[*s];
                        }
                        rec_mean /= g.movement.joint_positions.len() as f32;
                        let rec_lens: Vec<f32> = g
                            .design
                            .muscles
                            .iter()
                            .map(|m| {
                                let sb = g.design.bones.iter().position(|b| b.id == m.start_bone_id).unwrap();
                                let eb = g.design.bones.iter().position(|b| b.id == m.end_bone_id).unwrap();
                                let sj = g.design.joints.iter().position(|j| j.id == g.design.bones[sb].start_joint_id).unwrap();
                                let se = g.design.joints.iter().position(|j| j.id == g.design.bones[sb].end_joint_id).unwrap();
                                let ej = g.design.joints.iter().position(|j| j.id == g.design.bones[eb].start_joint_id).unwrap();
                                let ee = g.design.joints.iter().position(|j| j.id == g.design.bones[eb].end_joint_id).unwrap();
                                let a = (g.movement.joint_positions[sj][*s] + g.movement.joint_positions[se][*s]) * 0.5;
                                let b = (g.movement.joint_positions[ej][*s] + g.movement.joint_positions[ee][*s]) * 0.5;
                                a.distance(b)
                            })
                            .collect();
                        println!(
                            "    t~{:.2} sim mean ({:.2},{:.2}) y[{:.2},{:.2}] mus {:?} rec ({:.2},{:.2}) rec mus {:?}",
                            *s as f32 / 30.0,
                            sim_mean.x,
                            sim_mean.y,
                            min_y,
                            max_y,
                            lens.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
                            rec_mean.x,
                            rec_mean.y,
                            rec_lens.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_direction_diagnostic() {
        let g = load_gen14();
        let samples = g.movement.sample_count();
        for invert in [false, true] {
            for model in [
                SpringModel::None,
                SpringModel::ManualCoincide,
                SpringModel::ManualCoincideScaled,
                SpringModel::ManualRestInitial,
                SpringModel::CentersRestInitial,
            ] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                let mut prev_sample = 0usize;
                let mut compare_sample = 0usize;
                let mut marks: Vec<(usize, Vec2)> = Vec::new();
                for step in 0..(10.0 / 0.02) as usize {
                    let t = (step + 1) as f32 * 0.02;
                    while prev_sample + 1 < samples
                        && g.movement.timestamps[prev_sample + 1] <= t
                    {
                        prev_sample += 1;
                    }
                    let mut i = prev_sample;
                    while i + 1 < samples && g.movement.timestamps[i] < t {
                        i += 1;
                    }
                    for (mi, m) in creature.muscles.iter_mut().enumerate() {
                        let v = if step == 0 {
                            0.0
                        } else {
                            g.movement.muscle_forces[mi][i] * if invert { -1.0 } else { 1.0 }
                        };
                        m.action = if v >= 0.0 {
                            MuscleAction::Contract
                        } else {
                            MuscleAction::Expand
                        };
                        m.current_force = v.abs();
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(0.02);
                    creature.update_triggers(&world);
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + 0.01
                    {
                        if compare_sample % 30 == 0 {
                            marks.push((compare_sample, creature.get_position(&world)));
                        }
                        compare_sample += 1;
                    }
                }
                println!("invert {} {:?} centers {:?}", invert, model, marks);
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_brain_early_errors() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let samples = g.movement.sample_count();
        for model in [
            SpringModel::None,
            SpringModel::CentersRestInitial,
            SpringModel::ManualCoincide,
            SpringModel::ManualCoincideScaled,
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            let mut brain = crate::brain::UniversalBrain::new(
                &g.design,
                &g.network_settings,
                Some(&chromosome),
            );
            brain.network.accumulate = true;
            let mut compare_sample = 0usize;
            let mut errors = Vec::new();
            for step in 0..(1.0 / 0.02) as usize {
                creature.apply_muscle_forces(&mut world);
                brain.update(&mut creature, &world);
                world.step(0.02);
                creature.update_triggers(&world);
                creature.update_penalties();
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= (step + 1) as f32 * 0.02 + 0.01
                {
                    let mut err = 0.0;
                    for (i, j) in creature.joints.iter().enumerate() {
                        err += world.bodies[j.body]
                            .pos
                            .distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    errors.push(err / creature.joints.len() as f32);
                    compare_sample += 1;
                    if compare_sample >= 31 {
                        break;
                    }
                }
            }
            println!("{:?} early errors {:?}", model, errors);
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_spring_tuning() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let samples = g.movement.sample_count();
        for (model, k, d) in [
            (SpringModel::ManualCoincideScaled, 300.0f32, 15.0f32),
            (SpringModel::ManualCoincideScaled, 1000.0, 50.0),
            (SpringModel::ManualCoincideScaled, 3000.0, 150.0),
            (SpringModel::ManualCoincideScaled, 10000.0, 500.0),
            (SpringModel::ManualCoincideScaled, 30000.0, 1500.0),
            (SpringModel::ManualCoincide, 300.0, 15.0),
            (SpringModel::ManualCoincide, 1000.0, 50.0),
            (SpringModel::ManualCoincide, 3000.0, 150.0),
            (SpringModel::ManualCoincide, 10000.0, 500.0),
            (SpringModel::CentersRestInitial, 300.0, 15.0),
            (SpringModel::CentersRestInitial, 1000.0, 50.0),
            (SpringModel::CentersRestInitial, 3000.0, 150.0),
            (SpringModel::CentersRestInitial, 10000.0, 500.0),
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            for s in &mut world.springs {
                s.spring = k;
                s.damper = d;
            }
            let mut brain = crate::brain::UniversalBrain::new(
                &g.design,
                &g.network_settings,
                Some(&chromosome),
            );
            brain.network.accumulate = true;
            let mut compare_sample = 0usize;
            let mut errors = Vec::new();
            let mut com30 = Vec2::ZERO;
            for step in 0..(10.0 / 0.02) as usize {
                creature.apply_muscle_forces(&mut world);
                brain.update(&mut creature, &world);
                world.step(0.02);
                creature.update_triggers(&world);
                creature.update_penalties();
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= (step + 1) as f32 * 0.02 + 0.01
                {
                    let mut err = 0.0;
                    for (i, j) in creature.joints.iter().enumerate() {
                        err += world.bodies[j.body]
                            .pos
                            .distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    errors.push(err / creature.joints.len() as f32);
                    if compare_sample == 30 {
                        com30 = creature.get_position(&world);
                    }
                    compare_sample += 1;
                    if compare_sample >= 300 {
                        break;
                    }
                }
            }
            let pick = |i: usize| errors.get(i).copied().unwrap_or(-1.0);
            let end = creature.get_position(&world);
            println!(
                "{:?} k {} d {}: s30 {:.2} s60 {:.2} s150 {:.2} s299 {:.2} com30 {:?} end {:?}",
                model,
                k,
                d,
                pick(30),
                pick(60),
                pick(150),
                pick(299),
                com30,
                end
            );
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_brain_from_recording() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let samples = g.movement.sample_count();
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
            let mut brain = crate::brain::UniversalBrain::new(
                &g.design,
                &g.network_settings,
                Some(&chromosome),
            );
            brain.network.accumulate = accumulate;
            let mut next_compare = 1usize;
            let mut force_err = 0.0f32;
            let mut count = 0usize;
            let mut printed = 0usize;
            let mut prev_angles: Option<Vec<f32>> = None;
            for tick in 1..=(10.0 / 0.02) as usize {
                let t_tick = tick as f32 * 0.02;
                let t_state = (t_tick - 0.02).max(0.0);
                let mut seg = 0usize;
                while seg + 1 < samples && g.movement.timestamps[seg + 1] <= t_state {
                    seg += 1;
                }
                let t0 = g.movement.timestamps[seg];
                let t1 = g.movement
                    .timestamps
                    .get(seg + 1)
                    .copied()
                    .unwrap_or(t0 + 0.02);
                let a = if t1 > t0 {
                    ((t_state - t0) / (t1 - t0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let next = (seg + 1).min(samples - 1);
                let prev_seg = seg.saturating_sub(1);
                let span =
                    (g.movement.timestamps[next] - g.movement.timestamps[prev_seg]).max(1e-6);
                let velocity_scale = (t1 - t0).max(1e-6);
                for (i, j) in creature.joints.iter().enumerate() {
                    let p0 = g.movement.joint_positions[i][seg];
                    let p1 = g.movement.joint_positions[i][next];
                    let pos = p0 + (p1 - p0) * a;
                    let v = (g.movement.joint_positions[i][next]
                        - g.movement.joint_positions[i][prev_seg])
                        / span;
                    let b = &mut world.bodies[j.body];
                    b.pos = pos;
                    b.vel = v;
                    let _ = velocity_scale;
                }
                let mut angles = Vec::with_capacity(creature.bones.len());
                for bone in &creature.bones {
                    let p0 = world.bodies[creature.joints[bone.start_joint].body].pos;
                    let p1 = world.bodies[creature.joints[bone.end_joint].body].pos;
                    let d = p1 - p0;
                    let angle = f32::atan2(-d.x, d.y);
                    let b = &mut world.bodies[bone.body];
                    b.pos = (p0 + p1) * 0.5;
                    b.angle = angle;
                    angles.push(angle);
                }
                if let Some(prev_angles) = &prev_angles {
                    let span_t = g.movement.timestamps[next] - g.movement.timestamps[prev_seg];
                    for (bi, bone) in creature.bones.iter().enumerate() {
                        let mut da = angles[bi] - prev_angles[bi];
                        while da > std::f32::consts::PI {
                            da -= 2.0 * std::f32::consts::PI;
                        }
                        while da < -std::f32::consts::PI {
                            da += 2.0 * std::f32::consts::PI;
                        }
                        world.bodies[bone.body].ang_vel = da / span_t.max(1e-6);
                    }
                }
                prev_angles = Some(angles);
                creature.update_triggers(&world);
                brain.update_inputs(&creature, &world);
                let outputs = brain.network.calculate_outputs();
                while next_compare < samples
                    && g.movement.timestamps[next_compare] <= t_tick + 0.01
                {
                    let s = next_compare;
                    for (mi, m) in creature.muscles.iter().enumerate() {
                        let rec = g.movement.muscle_forces[mi][s];
                        let pred = (1.0 - 2.0 * outputs[mi]) * m.strength;
                        force_err += (pred - rec).abs();
                        count += 1;
                    }
                    if printed < 12 && (s % 30 == 0 || s == 1) {
                        let sim: Vec<f32> = (0..3)
                            .map(|mi| (1.0 - 2.0 * outputs[mi]) * g.design.muscles[mi].strength)
                            .collect();
                        let rec: Vec<f32> = (0..3).map(|m| g.movement.muscle_forces[m][s]).collect();
                        println!("rec-state acc {} s{} pred {:?} rec {:?}", accumulate, s, sim, rec);
                        printed += 1;
                    }
                    next_compare += 1;
                }
            }
            println!(
                "acc {} recorded-state force MAE {:.1}",
                accumulate,
                force_err / count.max(1) as f32
            );
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_brain_forces() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let samples = g.movement.sample_count();
        for accumulate in [false, true] {
            let model = SpringModel::ManualCoincideScaled;
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            let mut brain = crate::brain::UniversalBrain::new(
                &g.design,
                &g.network_settings,
                Some(&chromosome),
            );
            brain.network.accumulate = accumulate;
            let mut compare_sample = 0usize;
            for step in 0..(10.0 / 0.02) as usize {
                let t = (step + 1) as f32 * 0.02;
                creature.apply_muscle_forces(&mut world);
                brain.update(&mut creature, &world);
                world.step(0.02);
                creature.update_triggers(&world);
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= t + 0.01
                {
                    let s = compare_sample;
                    if s % 30 == 0 || s == 1 {
                        let sim: Vec<f32> = creature
                            .muscles
                            .iter()
                            .map(|m| {
                                if m.action == MuscleAction::Expand {
                                    -m.current_force
                                } else {
                                    m.current_force
                                }
                            })
                            .collect();
                        let rec: Vec<f32> =
                            (0..3).map(|m| g.movement.muscle_forces[m][s]).collect();
                        println!("acc {} s{} sim {:?} rec {:?}", accumulate, s, sim, rec);
                    }
                    compare_sample += 1;
                }
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_brain_trajectory() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let model = SpringModel::ManualCoincideScaled;
        let mut world = PhysicsWorld::new(-50.0);
        add_running_ground(&mut world);
        let mut creature = CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            model,
        );
        let mut brain =
            crate::brain::UniversalBrain::new(&g.design, &g.network_settings, Some(&chromosome));
        brain.network.accumulate = true;
        let samples = g.movement.sample_count();
        let mut compare_sample = 0usize;
        for step in 0..(10.0 / 0.02) as usize {
            let t = (step + 1) as f32 * 0.02;
            creature.apply_muscle_forces(&mut world);
            brain.update(&mut creature, &world);
            world.step(0.02);
            creature.update_triggers(&world);
            creature.update_penalties();
            while compare_sample < samples && g.movement.timestamps[compare_sample] <= t + 0.01 {
                let s = compare_sample;
                if s % 30 == 0 || s < 4 {
                    let sim: Vec<(f32, f32)> = creature
                        .joints
                        .iter()
                        .map(|j| {
                            let p = world.bodies[j.body].pos;
                            (p.x, p.y)
                        })
                        .collect();
                    let rec: Vec<(f32, f32)> = (0..g.design.joints.len())
                        .map(|i| {
                            let p = g.movement.joint_positions[i][s];
                            (p.x, p.y)
                        })
                        .collect();
                    println!("s{} t{:.2} sim {:?}\n   rec {:?}", s, t, sim, rec);
                }
                compare_sample += 1;
            }
        }
        println!("final center {:?}", creature.get_position(&world));
    }

    /// Identify which pair of material points the SpringJoint actually
    /// constrains by measuring candidate anchor distances over the recording.
    /// A stiff distance joint keeps its anchor-point distance near constant.
    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_anchor_model_probe() {
        let g = load_gen14();
        struct BoneFrame {
            center: Vec2,
            angle: f32,
            half_len: f32,
        }
        let frame = |bi: usize, s: usize| {
            let b = &g.design.bones[bi];
            let si = g.design.joints.iter().position(|j| j.id == b.start_joint_id).unwrap();
            let ei = g.design.joints.iter().position(|j| j.id == b.end_joint_id).unwrap();
            let p0 = g.movement.joint_positions[si][s];
            let p1 = g.movement.joint_positions[ei][s];
            let d = p1 - p0;
            BoneFrame {
                center: (p0 + p1) * 0.5,
                angle: f32::atan2(-d.x, d.y),
                half_len: d.length() * 0.5,
            }
        };
        let anchor = |f: &BoneFrame, scaled: bool| {
            let a = f.center;
            let local = if scaled {
                Vec2::new(a.x * 0.5, a.y * f.half_len)
            } else {
                a
            };
            f.center + rotate(local, f.angle)
        };
        for (mi, m) in g.design.muscles.iter().enumerate() {
            let sb = g.design.bones.iter().position(|b| b.id == m.start_bone_id).unwrap();
            let eb = g.design.bones.iter().position(|b| b.id == m.end_bone_id).unwrap();
            println!(
                "muscle {} bones {}/{} legacy {}/{} ids {}->{}",
                mi,
                sb,
                eb,
                g.design.bones[sb].legacy,
                g.design.bones[eb].legacy,
                g.design.bones[sb].id,
                g.design.bones[eb].id
            );
            for (name, scaled) in [("unscaled", false), ("scaled", true)] {
                let mut min = f32::MAX;
                let mut max = f32::MIN;
                let mut first = 0.0;
                for s in 0..g.movement.sample_count() {
                    let fa = frame(sb, s);
                    let fb = frame(eb, s);
                    let d = anchor(&fa, scaled).distance(anchor(&fb, scaled));
                    if s == 0 {
                        first = d;
                    }
                    min = min.min(d);
                    max = max.max(d);
                }
                println!(
                    "muscle {} {} anchor dist: first {:.3} min {:.3} max {:.3} range {:.3}",
                    mi,
                    name,
                    first,
                    min,
                    max,
                    max - min
                );
            }
            // Auto-configured connected anchor: the end body's material point
            // is chosen to coincide with the start anchor at creation.
            for (name, scaled) in [("zero-scaled", true), ("zero-unscaled", false)] {
                let fa0 = frame(sb, 0);
                let fb0 = frame(eb, 0);
                let wa0 = anchor(&fa0, scaled);
                let local_b = if scaled {
                    let d = wa0 - fb0.center;
                    let unrot = rotate_inv(d, fb0.angle);
                    Vec2::new(unrot.x / 0.5, unrot.y / fb0.half_len)
                } else {
                    rotate_inv(wa0 - fb0.center, fb0.angle)
                };
                let mut min = f32::MAX;
                let mut max = f32::MIN;
                for s in 0..g.movement.sample_count() {
                    let fa = frame(sb, s);
                    let fb = frame(eb, s);
                    let wa = anchor(&fa, scaled);
                    let local_scaled = if scaled {
                        Vec2::new(local_b.x * 0.5, local_b.y * fb.half_len)
                    } else {
                        local_b
                    };
                    let wb = fb.center + rotate(local_scaled, fb.angle);
                    let d = wa.distance(wb);
                    min = min.min(d);
                    max = max.max(d);
                }
                println!(
                    "muscle {} {} coincide dist: min {:.3} max {:.3} range {:.3}",
                    mi,
                    name,
                    min,
                    max,
                    max - min
                );
            }
            let mut min = f32::MAX;
            let mut max = f32::MIN;
            for s in 0..g.movement.sample_count() {
                let d = frame(sb, s).center.distance(frame(eb, s).center);
                min = min.min(d);
                max = max.max(d);
            }
            println!("muscle {} centers: min {:.3} max {:.3} range {:.3}", mi, min, max, max - min);
        }
    }

    /// Compare brain/physics scheduling orders against the recording over the
    /// first second. Unity's default FixedUpdate order is not documented, so
    /// this decides it from the recorded poses.
    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_schedule_probe() {
        let g = load_gen14();
        let save = load_gen14_save();
        let chromosome = save.best_creatures[12].as_ref().unwrap().chromosome.clone();
        let samples = g.movement.sample_count();
        for brain_first in [false, true] {
            for (model, k, d) in [
                (SpringModel::None, 1000.0f32, 50.0f32),
                (SpringModel::ManualCoincideScaled, 1000.0, 50.0),
                (SpringModel::ManualCoincideScaled, 50.0, 2.5),
                (SpringModel::CentersRestInitial, 1000.0, 50.0),
                (SpringModel::CentersRestInitial, 50.0, 2.5),
            ] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                for s in &mut world.springs {
                    s.spring = k;
                    s.damper = d;
                }
                let mut brain = crate::brain::UniversalBrain::new(
                    &g.design,
                    &g.network_settings,
                    Some(&chromosome),
                );
                brain.network.accumulate = true;
                let mut compare_sample = 1usize;
                let mut errors = Vec::new();
                for step in 0..(1.5 / 0.02) as usize {
                    if brain_first {
                        brain.update(&mut creature, &world);
                    }
                    creature.apply_muscle_forces(&mut world);
                    if !brain_first {
                        brain.update(&mut creature, &world);
                    }
                    world.step(0.02);
                    creature.update_triggers(&world);
                    creature.update_penalties();
                    let t = (step + 1) as f32 * 0.02;
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + 0.01
                    {
                        let mut err = 0.0;
                        for (i, j) in creature.joints.iter().enumerate() {
                            err += world.bodies[j.body]
                                .pos
                                .distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        errors.push(err / creature.joints.len() as f32);
                        compare_sample += 1;
                    }
                }
                let pick = |i: usize| errors.get(i).copied().unwrap_or(-1.0);
                println!(
                    "brain_first {} {:?} k {}: s1 {:.3} s2 {:.3} s5 {:.3} s15 {:.3} s30 {:.3} s45 {:.3}",
                    brain_first,
                    model,
                    k,
                    pick(0),
                    pick(1),
                    pick(4),
                    pick(14),
                    pick(29),
                    pick(44)
                );
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_first_step_force_variants() {
        let g = load_gen14();
        let b0 = [-4447.685f32, 1484.5969, 2269.7283];
        let b1 = [-4415.3975f32, 1497.3593, -1163.3728];
        let variants: [(&str, [f32; 3], [f32; 3]); 4] = [
            ("brain-first B0,B1", b0, b1),
            ("muscle-first 0,B0", [0.0; 3], b0),
            ("delay one 0,B1", [0.0; 3], b1),
            ("B0,B0", b0, b0),
        ];
        for model in [
            SpringModel::None,
            SpringModel::ManualCoincide,
            SpringModel::ManualCoincideScaled,
            SpringModel::CentersRestInitial,
        ] {
            for (name, first, second) in variants {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    model,
                );
                for forces in [first, second] {
                    for (mi, m) in creature.muscles.iter_mut().enumerate() {
                        let v = forces[mi];
                        m.action = if v >= 0.0 {
                            MuscleAction::Contract
                        } else {
                            MuscleAction::Expand
                        };
                        m.current_force = v.abs();
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(0.02);
                }
                let mut err = 0.0;
                for (i, j) in creature.joints.iter().enumerate() {
                    err += world.bodies[j.body]
                        .pos
                        .distance(g.movement.joint_positions[i][1]);
                }
                err /= creature.joints.len() as f32;
                println!("{:?} {} sample1 mean err {:.4}", model, name, err);
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_replay_force_timing() {
        let g = load_gen14();
        for timing in [
            ForceTiming::Linear,
            ForceTiming::HoldCurrent,
            ForceTiming::HoldNext,
            ForceTiming::HoldUpcoming,
            ForceTiming::HoldUpcomingDelayed,
        ] {
            for model in [SpringModel::None, SpringModel::ManualCoincide] {
                let (mean, max, errors) = replay_timed(&g, model, false, false, timing);
                println!(
                    "{:?} {:?}: mean {:.3} max {:.3} final {:.3} first10 {:?}",
                    timing,
                    model,
                    mean,
                    max,
                    errors.last().copied().unwrap_or(0.0),
                    &errors[..10.min(errors.len())]
                );
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_replay_inverted_forces() {
        let g = load_gen14();
        for invert in [false, true] {
            for model in [SpringModel::None, SpringModel::ManualCoincide] {
                let (mean, max, errors) = replay_with(&g, model, false, invert);
                println!(
                    "invert {} {:?}: mean {:.3} max {:.3} final {:.3} first10 {:?}",
                    invert,
                    model,
                    mean,
                    max,
                    errors.last().copied().unwrap_or(0.0),
                    &errors[..10.min(errors.len())]
                );
            }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_muscle_lengths() {
        let g = load_gen14();
        let bone_center = |bi: usize, s: usize| {
            let b = &g.design.bones[bi];
            let si = g.design.joints.iter().position(|j| j.id == b.start_joint_id).unwrap();
            let ei = g.design.joints.iter().position(|j| j.id == b.end_joint_id).unwrap();
            (g.movement.joint_positions[si][s] + g.movement.joint_positions[ei][s]) * 0.5
        };
        for (mi, m) in g.design.muscles.iter().enumerate() {
            let sb = g.design.bones.iter().position(|b| b.id == m.start_bone_id).unwrap();
            let eb = g.design.bones.iter().position(|b| b.id == m.end_bone_id).unwrap();
            let mut line = String::new();
            for s in [0usize, 30, 60, 90, 120, 150, 180, 210, 240, 270] {
                let d = bone_center(sb, s).distance(bone_center(eb, s));
                line.push_str(&format!(" {:.3}", d));
            }
            println!("muscle {} center distances:{}", mi, line);
        }
        // Joint pair distances should remain fixed by hinges.
        for (bi, b) in g.design.bones.iter().enumerate() {
            let si = g.design.joints.iter().position(|j| j.id == b.start_joint_id).unwrap();
            let ei = g.design.joints.iter().position(|j| j.id == b.end_joint_id).unwrap();
            let mut line = String::new();
            for s in [0usize, 30, 60, 90, 120, 150, 180, 210, 240, 270] {
                let d = g.movement.joint_positions[si][s].distance(g.movement.joint_positions[ei][s]);
                line.push_str(&format!(" {:.3}", d));
            }
            println!("bone {} joint distances:{}", bi, line);
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn frogger_gen61_recorded_forces() {
        let g = load_frogger_gen61();
        for model in [
            SpringModel::CentersRestInitial,
            SpringModel::ManualCoincide,
            SpringModel::ManualCoincideScaled,
            SpringModel::HardCoincide,
        ] {
            let (mean, max, errors) = replay_verbose(&g, model, false);
            println!(
                "{:?}: mean {:.3} max {:.3} final_err {:.3} s30 {:.3} s100 {:.3} s299 {:.3}",
                model,
                mean,
                max,
                errors.last().copied().unwrap_or(0.0),
                errors.get(30).copied().unwrap_or(-1.0),
                errors.get(100).copied().unwrap_or(-1.0),
                errors.get(299).copied().unwrap_or(-1.0)
            );
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn frogger_gen61_friction_sweep() {
        let g = load_frogger_gen61();
        let samples = g.movement.sample_count();
        for (friction, force_scale) in [
            (1.0f32, 1.0f32),
            (1.0, 1.25),
            (1.0, 1.5),
            (1.0, 1.75),
            (1.0, 2.0),
            (1.0, 2.5),
            (1.0, 3.0),
            (0.5, 2.0),
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            world.friction = friction;
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                SpringModel::ManualCoincide,
            );
            let mut prev_sample = 0usize;
            let mut max_y = f32::MIN;
            for tick in 0..(10.0 / 0.02) as usize {
                let t = (tick + 1) as f32 * 0.02;
                while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                    prev_sample += 1;
                }
                let (f0, f1, alpha) = if prev_sample + 1 < samples {
                    let t0 = g.movement.timestamps[prev_sample];
                    let t1 = g.movement.timestamps[prev_sample + 1];
                    let a = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
                    (prev_sample, prev_sample + 1, a)
                } else {
                    (prev_sample, prev_sample, 0.0)
                };
                for (mi, m) in creature.muscles.iter_mut().enumerate() {
                    let a = g.movement.muscle_forces[mi][f0];
                    let b = g.movement.muscle_forces[mi][f1];
                    let v = a + (b - a) * alpha;
                    m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                    m.current_force = v.abs() * force_scale;
                }
                creature.apply_muscle_forces(&mut world);
                world.step(0.02);
                creature.update_triggers(&world);
                creature.update_penalties();
                max_y = max_y.max(creature.get_position(&world).y);
            }
            let pos = creature.get_position(&world);
            println!(
                "friction {:.1} force {:.2}: final ({:.2},{:.2}) max_y {:.2}",
                friction, force_scale, pos.x, pos.y, max_y
            );
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn frogger_gen61_spring_sweep_recorded() {
        let g = load_frogger_gen61();
        let samples = g.movement.sample_count();
        for model in [
            SpringModel::CentersRestInitial,
            SpringModel::ManualCoincideScaled,
        ] {
        for (k, d) in [
            (10.0f32, 0.5f32),
            (25.0, 1.25),
            (50.0, 2.5),
            (75.0, 3.75),
            (100.0, 5.0),
            (150.0, 7.5),
            (200.0, 10.0),
            (300.0, 15.0),
            (500.0, 25.0),
            (1000.0, 50.0),
        ] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            for s in &mut world.springs {
                s.spring = k;
                s.damper = d;
            }
            let mut prev_sample = 0usize;
            let mut max_y = f32::MIN;
            for tick in 0..(10.0 / 0.02) as usize {
                let t = (tick + 1) as f32 * 0.02;
                while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                    prev_sample += 1;
                }
                let (f0, f1, alpha) = if prev_sample + 1 < samples {
                    let t0 = g.movement.timestamps[prev_sample];
                    let t1 = g.movement.timestamps[prev_sample + 1];
                    let a = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
                    (prev_sample, prev_sample + 1, a)
                } else {
                    (prev_sample, prev_sample, 0.0)
                };
                for (mi, m) in creature.muscles.iter_mut().enumerate() {
                    let a = g.movement.muscle_forces[mi][f0];
                    let b = g.movement.muscle_forces[mi][f1];
                    let v = a + (b - a) * alpha;
                    m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                    m.current_force = v.abs();
                }
                creature.apply_muscle_forces(&mut world);
                world.step(0.02);
                creature.update_triggers(&world);
                creature.update_penalties();
                max_y = max_y.max(creature.get_position(&world).y);
            }
            let pos = creature.get_position(&world);
            println!("{:?} k {:.0} d {:.1}: final ({:.2},{:.2}) max_y {:.2}", model, k, d, pos.x, pos.y, max_y);
        }
        }
    }

    #[test]
    #[ignore = "calibration against reference recording"]
    fn gallery_replay_spring_models() {
        let g = load_gen14();
        for model in [
            SpringModel::None,
            SpringModel::CentersRestInitial,
            SpringModel::ManualCoincide,
            SpringModel::ManualRestInitial,
            SpringModel::HardCoincide,
            SpringModel::ManualCoincideScaled,
        ] {
            let (mean, max, errors) = replay_verbose(&g, model, model == SpringModel::ManualCoincide);
            let final_err = errors.last().copied().unwrap_or(0.0);
            println!(
                "{:?}: mean {:.3} max {:.3} final {:.3} first10 {:?}",
                model,
                mean,
                max,
                final_err,
                &errors[..10.min(errors.len())]
            );
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn frogger_pose_scale_probe() {
        let g = load_frogger_gen61();
        let samples = g.movement.sample_count();
        for force_scale in [1.0f32, 2.0] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            let mut creature = CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                SpringModel::ManualCoincide,
            );
            for s in &mut world.springs {
                s.spring = 1000.0;
            }
            let mut prev_sample = 0usize;
            let mut next_report = 5usize;
            println!("=== force scale {force_scale}");
            for tick in 0..(10.0 / 0.02) as usize {
                let t = (tick + 1) as f32 * 0.02;
                while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                    prev_sample += 1;
                }
                let (f0, f1, alpha) = if prev_sample + 1 < samples {
                    let t0 = g.movement.timestamps[prev_sample];
                    let t1 = g.movement.timestamps[prev_sample + 1];
                    let a = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
                    (prev_sample, prev_sample + 1, a)
                } else {
                    (prev_sample, prev_sample, 0.0)
                };
                for (mi, m) in creature.muscles.iter_mut().enumerate() {
                    let a = g.movement.muscle_forces[mi][f0];
                    let b = g.movement.muscle_forces[mi][f1];
                    let v = (a + (b - a) * alpha) * force_scale;
                    m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                    m.current_force = v.abs();
                }
                creature.apply_muscle_forces(&mut world);
                world.step(0.02);
                if let Some(rec) = g.movement.timestamps.iter().position(|&ts| ts > t - 0.001) {
                    if rec >= next_report {
                        let mut line = String::new();
                        for (i, j) in creature.joints.iter().enumerate() {
                            let p = world.bodies[j.body].pos;
                            let q = g.movement.joint_positions[i][rec];
                            line.push_str(&format!(" ({:.1},{:.1})/", p.x, p.y));
                            line.push_str(&format!("({:.1},{:.1})", q.x, q.y));
                        }
                        let mut stretch = 0.0f32;
                        for bone in &creature.bones {
                            let a = world.bodies[creature.joints[bone.start_joint].body].pos;
                            let b = world.bodies[creature.joints[bone.end_joint].body].pos;
                            stretch = stretch.max((a.distance(b) - bone.half_len * 2.0).abs());
                        }
                        println!("t {t:.2} max_stretch {stretch:.3}{line}");
                        next_report = rec + 15;
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn frogger_iteration_sweep() {
        let g = load_frogger_gen61();
        let samples = g.movement.sample_count();
        for velocity_iterations in [1usize, 2, 3, 4, 5, 6, 7, 10] {
            for contact_corrections in [0usize, 4] {
                for hinge_corrections in [0usize, 3] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                world.velocity_iterations = velocity_iterations;
                world.contact_correction_steps = contact_corrections;
                world.hinge_correction_steps = hinge_corrections;
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    SpringModel::ManualCoincide,
                );
                let mut prev_sample = 0usize;
                let mut compare_sample = 1usize;
                let (mut sum, mut max) = (0.0f32, 0.0f32);
                let mut count = 0usize;
                for tick in 0..(10.0 / 0.02) as usize {
                    let t = (tick + 1) as f32 * 0.02;
                    while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                        prev_sample += 1;
                    }
                    let (f0, f1, alpha) = if prev_sample + 1 < samples {
                        let t0 = g.movement.timestamps[prev_sample];
                        let t1 = g.movement.timestamps[prev_sample + 1];
                        let a = if t1 > t0 {
                            ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (prev_sample, prev_sample + 1, a)
                    } else {
                        (prev_sample, prev_sample, 0.0)
                    };
                    for (mi, m) in creature.muscles.iter_mut().enumerate() {
                        let a = g.movement.muscle_forces[mi][f0];
                        let b = g.movement.muscle_forces[mi][f1];
                        let v = a + (b - a) * alpha;
                        m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                        m.current_force = v.abs();
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(0.02);
                    creature.update_triggers(&world);
                    creature.update_penalties();
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + 0.01
                    {
                        let mut err = 0.0;
                        for (i, j) in creature.joints.iter().enumerate() {
                            err += world.bodies[j.body]
                                .pos
                                .distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        err /= creature.joints.len() as f32;
                        sum += err;
                        max = max.max(err);
                        count += 1;
                        compare_sample += 1;
                    }
                }
                let pos = creature.get_position(&world);
                println!(
                    "iters {} corrections {} hinge_corr {} final ({:.2},{:.2}) mean {:.2} max {:.2}",
                    velocity_iterations,
                    contact_corrections,
                    hinge_corrections,
                    pos.x,
                    pos.y,
                    sum / count.max(1) as f32,
                    max
                );
                }
            }
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn warm_start_probe() {
        let frogger = load_frogger_gen61();
        let gen14 = load_gen14();
        for warm in [false, true] {
            for iterations in [10usize, 20] {
                for (name, g, scale) in [
                    ("frogger1", &frogger, 1.0f32),
                    ("frogger2", &frogger, 2.0),
                    ("gen14", &gen14, 1.0),
                ] {
                    let (mean, max, errors) =
                        replay_warm(g, SpringModel::ManualCoincide, scale, warm, iterations);
                    println!(
                        "warm {warm} iters {iterations} {name}: mean {mean:.3} max {max:.3} final {:.3}",
                        errors.last().copied().unwrap_or(-1.0)
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn frogger_force_scale_replay() {
        let passive_bytes =
            std::fs::read("extracted/reference/saves/PASSIVEFROGGER.evolutiongallery").unwrap();
        let mut pr = crate::data::binary::Reader::new(&passive_bytes);
        let passive = crate::data::gallery::GalleryRecording::decode_binary(&mut pr).unwrap();
        let frogger = load_frogger_gen61();
        let gen14 = load_gen14();
        let mut peak = 0.0f32;
        let mut active = 0usize;
        for (mi, m) in passive.movement.muscle_forces.iter().enumerate() {
            let mut local_peak = 0.0f32;
            for &v in m {
                local_peak = local_peak.max(v.abs());
                peak = peak.max(v.abs());
                if v.abs() > 1.0 {
                    active += 1;
                }
            }
            println!("passive muscle {mi} peak {local_peak:.2}");
        }
        println!(
            "passive joints {} bones {} muscles {} peak force {peak:.1} active samples {active}",
            passive.design.joints.len(),
            passive.design.bones.len(),
            passive.design.muscles.len()
        );
        for (name, g) in [("passive", &passive), ("frogger", &frogger), ("gen14", &gen14)] {
            println!(
                "{name} structures {} drop {:.2} physics {:?}",
                g.scene.structures.len(),
                g.scene.drop_height,
                g.scene.physics
            );
            for s in &g.scene.structures {
                println!("   {s:?}");
            }
            let legacy = g.design.bones.iter().filter(|b| b.legacy).count();
            println!(
                "{name} design: joints {:?} bones {:?} legacy {legacy}/{} muscles {:?}",
                g.design.joints.iter().map(|j| j.weight).collect::<Vec<_>>(),
                g.design.bones
                    .iter()
                    .map(|b| (b.weight, b.legacy, b.is_wing, b.inverted))
                    .collect::<Vec<_>>(),
                g.design.bones.len(),
                g.design
                    .muscles
                    .iter()
                    .map(|m| (m.strength, m.can_expand))
                    .collect::<Vec<_>>()
            );
            for model in [SpringModel::ManualCoincide, SpringModel::ManualCoincideScaled] {
                for scale in [0.25f32, 0.5, 0.75, 1.0, 1.5, 2.0] {
                    let (mean, max, errors) = replay_scaled(g, model, scale);
                    println!(
                        "{name} {model:?} scale {scale}: mean {mean:.3} max {max:.3} final {:.3}",
                        errors.last().copied().unwrap_or(-1.0)
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn frogger_legacy_mass_probe() {
        let g = load_frogger_gen61();
        let samples = g.movement.sample_count();
        for (child_mass, child_inertia) in [
            (1.0f32, 1.0f32),
            (1.0, 0.0),
            (1.0, 0.25),
            (0.0, 0.0),
            (0.25, 0.25),
        ] {
            for force_scale in [1.0f32, 2.0] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                world.legacy_child_mass = child_mass;
                world.legacy_child_inertia = child_inertia;
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    SpringModel::ManualCoincide,
                );
                let mut prev_sample = 0usize;
                let mut compare_sample = 1usize;
                let (mut sum, mut max) = (0.0f32, 0.0f32);
                let mut count = 0usize;
                for tick in 0..(10.0 / 0.02) as usize {
                    let t = (tick + 1) as f32 * 0.02;
                    while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                        prev_sample += 1;
                    }
                    let (f0, f1, alpha) = if prev_sample + 1 < samples {
                        let t0 = g.movement.timestamps[prev_sample];
                        let t1 = g.movement.timestamps[prev_sample + 1];
                        let a = if t1 > t0 {
                            ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (prev_sample, prev_sample + 1, a)
                    } else {
                        (prev_sample, prev_sample, 0.0)
                    };
                    for (mi, m) in creature.muscles.iter_mut().enumerate() {
                        let a = g.movement.muscle_forces[mi][f0];
                        let b = g.movement.muscle_forces[mi][f1];
                        let v = (a + (b - a) * alpha) * force_scale;
                        m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                        m.current_force = v.abs();
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(0.02);
                    creature.update_triggers(&world);
                    creature.update_penalties();
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + 0.01
                    {
                        let mut err = 0.0;
                        for (i, j) in creature.joints.iter().enumerate() {
                            err += world.bodies[j.body]
                                .pos
                                .distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        err /= creature.joints.len() as f32;
                        sum += err;
                        max = max.max(err);
                        count += 1;
                        compare_sample += 1;
                    }
                }
                let pos = creature.get_position(&world);
                println!(
                    "child_mass {child_mass} child_inertia {child_inertia} force {force_scale}: final ({:.2},{:.2}) mean {:.2} max {:.2}",
                    pos.x,
                    pos.y,
                    sum / count.max(1) as f32,
                    max
                );
            }
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn frogger_legacy_child_probe() {
        let g = load_frogger_gen61();
        let samples = g.movement.sample_count();
        for separate in [false, true] {
            for force_scale in [1.0f32, 2.0] {
                let mut world = PhysicsWorld::new(-50.0);
                add_running_ground(&mut world);
                world.legacy_child_bodies = separate;
                let mut creature = CreatureRuntime::build(
                    &mut world,
                    &g.design,
                    true,
                    g.scene.drop_height,
                    false,
                    SpringModel::ManualCoincide,
                );
                let mut prev_sample = 0usize;
                let mut compare_sample = 1usize;
                let (mut sum, mut max) = (0.0f32, 0.0f32);
                let mut count = 0usize;
                for tick in 0..(10.0 / 0.02) as usize {
                    let t = (tick + 1) as f32 * 0.02;
                    while prev_sample + 1 < samples && g.movement.timestamps[prev_sample + 1] <= t {
                        prev_sample += 1;
                    }
                    let (f0, f1, alpha) = if prev_sample + 1 < samples {
                        let t0 = g.movement.timestamps[prev_sample];
                        let t1 = g.movement.timestamps[prev_sample + 1];
                        let a = if t1 > t0 {
                            ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (prev_sample, prev_sample + 1, a)
                    } else {
                        (prev_sample, prev_sample, 0.0)
                    };
                    for (mi, m) in creature.muscles.iter_mut().enumerate() {
                        let a = g.movement.muscle_forces[mi][f0];
                        let b = g.movement.muscle_forces[mi][f1];
                        let v = a + (b - a) * alpha;
                        m.action = if v >= 0.0 { MuscleAction::Contract } else { MuscleAction::Expand };
                        m.current_force = v.abs() * force_scale;
                    }
                    creature.apply_muscle_forces(&mut world);
                    world.step(0.02);
                    creature.update_triggers(&world);
                    creature.update_penalties();
                    while compare_sample < samples
                        && g.movement.timestamps[compare_sample] <= t + 0.01
                    {
                        let mut err = 0.0;
                        for (i, j) in creature.joints.iter().enumerate() {
                            err += world.bodies[j.body]
                                .pos
                                .distance(g.movement.joint_positions[i][compare_sample]);
                        }
                        err /= creature.joints.len() as f32;
                        sum += err;
                        max = max.max(err);
                        count += 1;
                        compare_sample += 1;
                    }
                }
                let pos = creature.get_position(&world);
                println!(
                    "separate_child {separate} force {force_scale}: final ({:.2},{:.2}) mean {:.2} max {:.2}",
                    pos.x,
                    pos.y,
                    sum / count.max(1) as f32,
                    max
                );
            }
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn passivefrogger_spring_models() {
        let bytes = std::fs::read("extracted/reference/saves/PASSIVEFROGGER.evolutiongallery").unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        println!(
            "passive gallery x {:.1} y {:.1} samples {} zeros {}",
            g.stats.horizontal_distance_travelled,
            g.stats.vertical_distance_travelled,
            g.movement.sample_count(),
            g.movement.muscle_forces.iter().all(|m| m.iter().all(|v| v.abs() < 1e-6))
        );
        for s in [0usize, 10, 30, 50, 100, 150, 200, 250, 299] {
            let pose: Vec<(f32, f32)> = (0..g.movement.joint_positions.len())
                .map(|i| {
                    let p = g.movement.joint_positions[i][s];
                    ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                })
                .collect();
            println!("rec s{s:>3} {pose:?}");
        }
        for model in [
            SpringModel::None,
            SpringModel::CentersRestInitial,
            SpringModel::CentersRestZero,
            SpringModel::ManualCoincide,
            SpringModel::ManualCoincideScaled,
            SpringModel::ManualRestInitial,
            SpringModel::ManualRestInitialScaled,
            SpringModel::HardCoincide,
        ] {
            let (mean, max, errors) = replay_verbose(&g, model, false);
            println!(
                "{model:?} mean {mean:.3} max {max:.3} s30 {:.3} s100 {:.3} s200 {:.3} s299 {:.3}",
                errors.get(30).copied().unwrap_or(-1.0),
                errors.get(100).copied().unwrap_or(-1.0),
                errors.get(200).copied().unwrap_or(-1.0),
                errors.get(299).copied().unwrap_or(-1.0)
            );
        }
    }

    #[test]
    #[ignore = "calibration against the original app"]
    fn friction_triangle_probe() {
        let data = crate::codec::load_simulation_file(
            std::path::Path::new("extracted/reference/saves/EvolutionSaves/FRICTIONTEST.evol"),
            true,
        )
        .unwrap();
        println!(
            "design {} joints {} bones {} muscles; drop {}",
            data.creature_design.joints.len(),
            data.creature_design.bones.len(),
            data.creature_design.muscles.len(),
            data.scene_description.drop_height
        );
        let gbytes = std::fs::read("extracted/reference/saves/FRICTIONTEST.evolutiongallery").unwrap();
        let mut reader = crate::data::binary::Reader::new(&gbytes);
        let gallery = crate::data::gallery::GalleryRecording::decode_binary(&mut reader).unwrap();
        println!(
            "gallery x {:.2} y {:.2} samples {}",
            gallery.stats.horizontal_distance_travelled,
            gallery.stats.vertical_distance_travelled,
            gallery.movement.sample_count()
        );
        for s in [0usize, 1, 4, 7, 10, 20, 50, 100, 150, 200, 250, 299] {
            let pose: Vec<(f32, f32)> = (0..gallery.movement.joint_positions.len())
                .map(|i| {
                    let p = gallery.movement.joint_positions[i][s];
                    ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                })
                .collect();
            let lens: Vec<f32> = gallery
                .design
                .bones
                .iter()
                .map(|b| {
                    let si = gallery.design.joints.iter().position(|j| j.id == b.start_joint_id).unwrap();
                    let ei = gallery.design.joints.iter().position(|j| j.id == b.end_joint_id).unwrap();
                    gallery.movement.joint_positions[si][s].distance(gallery.movement.joint_positions[ei][s])
                })
                .collect();
            println!("rec s{:>3} pose {:?} lens {:?}", s, pose, lens);
        }
        for mu in [0.40f32, 0.38, 0.36, 0.35, 0.34, 0.33, 0.32, 0.31, 0.30] {
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            world.friction = mu;
            let creature = CreatureRuntime::build(
                &mut world,
                &data.creature_design,
                true,
                data.scene_description.drop_height,
                false,
                SpringModel::None,
            );
            let mut marks = Vec::new();
            for tick in 0..500 {
                world.step(0.02);
                if [100usize, 250, 499].contains(&tick) {
                    let top = world.bodies[creature.joints[1].body].pos;
                    marks.push((tick + 1, (top.y * 100.0).round() / 100.0));
                }
            }
            let jp = |i: usize| world.bodies[creature.joints[i].body].pos;
            println!(
                "mu {:.2} feet ({:.3},{:.3}) ({:.3},{:.3}) top ({:.3},{:.3}) marks {:?}",
                mu,
                jp(0).x,
                jp(0).y,
                jp(2).x,
                jp(2).y,
                jp(1).x,
                jp(1).y,
                marks
            );
        }
        let mut world = PhysicsWorld::new(-50.0);
        add_running_ground(&mut world);
        let creature = CreatureRuntime::build(
            &mut world,
            &data.creature_design,
            true,
            data.scene_description.drop_height,
            false,
            SpringModel::None,
        );
        for tick in 0..500 {
            world.step(0.02);
            if tick < 8 || tick % 25 == 0 {
                let jp = |i: usize| world.bodies[creature.joints[i].body].pos;
                let vp = |i: usize| world.bodies[creature.joints[i].body].vel;
                println!(
                    "t={:.2} feet ({:.3},{:.3}) ({:.3},{:.3}) top ({:.3},{:.3}) vfeet ({:.2},{:.2}) ({:.2},{:.2})",
                    (tick + 1) as f32 * 0.02,
                    jp(0).x,
                    jp(0).y,
                    jp(2).x,
                    jp(2).y,
                    jp(1).x,
                    jp(1).y,
                    vp(0).x,
                    vp(0).y,
                    vp(2).x,
                    vp(2).y,
                );
                for (body, point, normal, pen, ni, ti) in world.contact_snapshot() {
                    println!(
                        "  contact body {} p ({:.3},{:.3}) n ({:.2},{:.2}) pen {:.4} N {:.3} T {:.3}",
                        body, point.x, point.y, normal.x, normal.y, pen, ni, ti
                    );
                }
            }
        }
    }

    #[test]
    fn scene_geometry_builds_tagged_layers() {
        use crate::data::scene::{climbing_scene, obstacle_jump_scene, running_scene};
        // Running: single flat ground box, ground-tagged, layer 9.
        let mut w = PhysicsWorld::new(-50.0);
        add_scene_geometry(&mut w, &running_scene());
        assert!(!w.boxes.is_empty());
        assert!(w.boxes.iter().all(|b| b.ground_tag));
        assert!(w.boxes.iter().all(|b| b.layer == 9));
        // Obstacle: two tall walls (layer 21, Untagged) + ground.
        let mut w = PhysicsWorld::new(-50.0);
        add_scene_geometry(&mut w, &obstacle_jump_scene());
        let walls: Vec<_> = w.boxes.iter().filter(|b| b.layer == 21).collect();
        assert_eq!(walls.len(), 2);
        // Wall.prefab's tag override is Untagged: no obstacle tag, no ground.
        assert!(walls.iter().all(|b| !b.obstacle_tag));
        assert!(walls.iter().all(|b| !b.ground_tag));
        let grounds: Vec<_> = w.boxes.iter().filter(|b| b.ground_tag).collect();
        assert_eq!(grounds.len(), 1);
        // Climbing: 45-degree ground + the 4000-step 3x3 run around the
        // spawner, clipped to the reachable -20..=120 band (141 steps). The
        // steps are Untagged/non-ground, matching StepSpawnerBehaviour's mesh.
        let mut w = PhysicsWorld::new(-50.0);
        add_scene_geometry(&mut w, &climbing_scene());
        assert_eq!(w.boxes.len(), 1 + 141);
        assert_eq!(w.boxes.iter().filter(|b| b.ground_tag).count(), 1);
        assert!(w.boxes.iter().filter(|b| !b.ground_tag).all(|b| !b.obstacle_tag));
        // Step centres follow the original (-3000 + 1.5k, -3000 + 1.5k) run
        // around the spawner offset. `stepRotation` is not serialized, so the
        // 3x3 boxes are axis-aligned.
        for b in w.boxes.iter().filter(|b| !b.ground_tag) {
            let dx = b.pos.x - 0.46;
            let dy = b.pos.y - 0.99243;
            assert!((dx - dy).abs() < 1e-4);
            assert!((dx / 1.5).fract().abs() < 1e-4);
            assert_eq!(b.angle, 0.0);
        }
    }

    #[test]
    fn muscle_strength_genes_scale_runtime_strength() {
        use crate::data::creature::{BoneData, JointData, MuscleData};
        let mut design = CreatureDesign::default();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 10.0), 1.0, 0.0));
        design
            .joints
            .push(JointData::new(2, Vec2::new(1.0, 10.0), 1.0, 0.0));
        design.bones.push(BoneData {
            id: 3,
            start_joint_id: 1,
            end_joint_id: 2,
            weight: 1.0,
            is_wing: false,
            inverted: false,
            legacy: false,
        });
        design.muscles.push(MuscleData {
            id: 4,
            start_bone_id: 3,
            end_bone_id: 3,
            strength: 1500.0,
            can_expand: true,
            user_id: String::new(),
        });
        let mut world = PhysicsWorld::new(0.0);
        let mut creature = CreatureRuntime::build(
            &mut world,
            &design,
            false,
            0.0,
            false,
            SpringModel::None,
        );
        let base = creature.muscles[0].strength;
        creature.apply_muscle_strength_genes(&design, &[1.0]);
        assert!((creature.muscles[0].strength - base * 2.0).abs() < 1e-3);
        creature.apply_muscle_strength_genes(&design, &[-2.0]);
        assert!((creature.muscles[0].strength - base * 0.25).abs() < 1e-3);
        // Out-of-range genes clamp to the 0.25x..2.0x envelope.
        creature.apply_muscle_strength_genes(&design, &[99.0]);
        assert!((creature.muscles[0].strength - base * 2.0).abs() < 1e-3);
        // No genes is a no-op; the default path never scales the muscle.
        let mut fresh_world = PhysicsWorld::new(0.0);
        let mut fresh = CreatureRuntime::build(
            &mut fresh_world,
            &design,
            false,
            0.0,
            false,
            SpringModel::None,
        );
        fresh.apply_muscle_strength_genes(&design, &[]);
        assert_eq!(fresh.muscles[0].strength, base);
    }

    #[test]
    fn muscle_strength_multiplier_is_neutral_at_zero() {
        assert_eq!(muscle_strength_multiplier(0.0), 1.0);
        assert_eq!(muscle_strength_multiplier(-2.0), 0.25);
        assert_eq!(muscle_strength_multiplier(1.0), 2.0);
        assert_eq!(muscle_strength_multiplier(-9.0), 0.25);
        assert_eq!(muscle_strength_multiplier(9.0), 2.0);
        assert_eq!(muscle_strength_multiplier(f32::NAN), 1.0);
    }

    #[test]
    fn wing_force_matches_bone_fixed_update() {
        use crate::data::creature::{BoneData, JointData};
        let mut design = CreatureDesign::default();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 10.0), 1.0, 0.0));
        design
            .joints
            .push(JointData::new(2, Vec2::new(1.0, 10.0), 1.0, 0.0));
        design.bones.push(BoneData {
            id: 3,
            start_joint_id: 1,
            end_joint_id: 2,
            weight: 1.0,
            is_wing: true,
            inverted: false,
            legacy: false,
        });
        let mut world = PhysicsWorld::new(0.0);
        let creature = CreatureRuntime::build(
            &mut world,
            &design,
            false,
            0.0,
            false,
            SpringModel::None,
        );
        assert!(creature.has_wings);
        let body = creature.bones[0].body;
        // Horizontal bone, moving straight down at 5 m/s: local velocity is
        // +90 degrees from the bone, so the wing pushes up with
        // 5 * 30 * half_len(0.5) = 75 N.
        world.bodies[body].vel = Vec2::new(0.0, -5.0);
        creature.apply_wing_forces(&mut world);
        let force = world.bodies[body].force;
        assert!(force.x.abs() < 1e-3, "force.x = {}", force.x);
        assert!((force.y - 75.0).abs() < 1e-3, "force.y = {}", force.y);

        // Bone.FixedUpdate ignores velocities below 1 m/s.
        world.bodies[body].force = Vec2::ZERO;
        world.bodies[body].vel = Vec2::new(0.0, -0.5);
        creature.apply_wing_forces(&mut world);
        assert_eq!(world.bodies[body].force, Vec2::ZERO);

        // Moving the wing up is the easy direction: a non-inverted wing
        // generates no opposing force.
        world.bodies[body].vel = Vec2::new(0.0, 5.0);
        creature.apply_wing_forces(&mut world);
        assert_eq!(world.bodies[body].force, Vec2::ZERO);

        // The inverted flag flips which stroke generates force, so the same
        // upward motion now pushes down.
        let mut inverted = design.clone();
        inverted.bones[0].inverted = true;
        let mut world = PhysicsWorld::new(0.0);
        let inverted_creature = CreatureRuntime::build(
            &mut world,
            &inverted,
            false,
            0.0,
            false,
            SpringModel::None,
        );
        let body = inverted_creature.bones[0].body;
        world.bodies[body].vel = Vec2::new(0.0, 5.0);
        inverted_creature.apply_wing_forces(&mut world);
        let force = world.bodies[body].force;
        assert!(force.x.abs() < 1e-3, "inverted force.x = {}", force.x);
        assert!(
            (force.y + 75.0).abs() < 1e-3,
            "inverted force.y = {}",
            force.y
        );
    }
}
