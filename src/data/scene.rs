use macroquad::prelude::Vec2;
use serde_json::{Value, json};

use super::binary::{Reader, Truncated, Writer};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2 {
    pub position: Vec2,
    pub z: f32,
    pub rotation: f32,
    pub scale: Vec2,
    pub scale_z: f32,
}

impl Default for Transform2 {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            z: 0.0,
            rotation: 0.0,
            scale: Vec2::ONE,
            scale_z: 1.0,
        }
    }
}

impl Transform2 {
    pub fn new(position: Vec2, rotation: f32, scale: Vec2) -> Self {
        Self {
            position,
            z: 0.0,
            rotation,
            scale,
            scale_z: 1.0,
        }
    }
    pub fn with_z(mut self, z: f32, scale_z: f32) -> Self {
        self.z = z;
        self.scale_z = scale_z;
        self
    }
    pub fn to_json(&self) -> Value {
        json!({
            "x": self.position.x,
            "y": self.position.y,
            "z": self.z,
            "rotation": self.rotation,
            "sX": self.scale.x,
            "sY": self.scale.y,
            "sZ": self.scale_z,
        })
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            position: Vec2::new(
                v.get("x")?.as_f64()? as f32,
                v.get("y")?.as_f64()? as f32,
            ),
            z: v.get("z").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
            rotation: v.get("rotation")?.as_f64()? as f32,
            scale: Vec2::new(
                v.get("sX")?.as_f64()? as f32,
                v.get("sY")?.as_f64()? as f32,
            ),
            scale_z: v.get("sZ").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
        })
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        w.f32(self.position.x);
        w.f32(self.position.y);
        w.f32(self.z);
        w.f32(self.rotation);
        w.f32(self.scale.x);
        w.f32(self.scale.y);
        w.f32(self.scale_z);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Self, Truncated> {
        let x = r.f32()?;
        let y = r.f32()?;
        let z = r.f32()?;
        let rotation = r.f32()?;
        let sx = r.f32()?;
        let sy = r.f32()?;
        let sz = r.f32()?;
        Ok(Self {
            position: Vec2::new(x, y),
            z,
            rotation,
            scale: Vec2::new(sx, sy),
            scale_z: sz,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScenePhysicsConfiguration {
    pub gravity: f32,
    pub bounce_threshold: f32,
    pub sleep_threshold: f32,
    pub default_contact_offset: f32,
    pub default_solver_iterations: i32,
    pub default_solver_velocity_iterations: i32,
    pub queries_hit_backfaces: bool,
    pub queries_hit_triggers: bool,
    pub auto_sync_transforms: bool,
}

impl Default for ScenePhysicsConfiguration {
    fn default() -> Self {
        Self {
            gravity: -50.0,
            bounce_threshold: 2.0,
            sleep_threshold: 0.005,
            default_contact_offset: 0.01,
            default_solver_iterations: 7,
            default_solver_velocity_iterations: 10,
            queries_hit_backfaces: false,
            queries_hit_triggers: true,
            auto_sync_transforms: false,
        }
    }
}

impl ScenePhysicsConfiguration {
    pub fn to_json(&self) -> Value {
        json!({
            "gravity": self.gravity,
            "bounceThreshold": self.bounce_threshold,
            "sleepThreshold": self.sleep_threshold,
            "defaultContactOffset": self.default_contact_offset,
            "defaultSolverIterations": self.default_solver_iterations,
            "defaultSolverVelocityIterations": self.default_solver_velocity_iterations,
            "queriesHitBackfaces": self.queries_hit_backfaces,
            "queriesHitTriggers": self.queries_hit_triggers,
            "autoSyncTransforms": self.auto_sync_transforms,
        })
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            gravity: v.get("gravity")?.as_f64()? as f32,
            bounce_threshold: v.get("bounceThreshold")?.as_f64()? as f32,
            sleep_threshold: v.get("sleepThreshold")?.as_f64()? as f32,
            default_contact_offset: v.get("defaultContactOffset")?.as_f64()? as f32,
            default_solver_iterations: v.get("defaultSolverIterations")?.as_i64()? as i32,
            default_solver_velocity_iterations: v
                .get("defaultSolverVelocityIterations")?
                .as_i64()? as i32,
            queries_hit_backfaces: v.get("queriesHitBackfaces")?.as_bool()?,
            queries_hit_triggers: v.get("queriesHitTriggers")?.as_bool()?,
            auto_sync_transforms: v
                .get("autoSyncTransforms")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
        })
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        let block = w.begin_block();
        w.u16(0);
        w.f32(self.gravity);
        w.f32(self.bounce_threshold);
        w.f32(self.sleep_threshold);
        w.f32(self.default_contact_offset);
        w.i32(self.default_solver_iterations);
        w.i32(self.default_solver_velocity_iterations);
        w.bool(self.queries_hit_backfaces);
        w.bool(self.queries_hit_triggers);
        w.bool(self.auto_sync_transforms);
        w.end_block(block);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Self, Truncated> {
        let end = r.block_end()?;
        r.u16()?;
        let s = Self {
            gravity: r.f32()?,
            bounce_threshold: r.f32()?,
            sleep_threshold: r.f32()?,
            default_contact_offset: r.f32()?,
            default_solver_iterations: r.i32()?,
            default_solver_velocity_iterations: r.i32()?,
            queries_hit_backfaces: r.bool()?,
            queries_hit_triggers: r.bool()?,
            auto_sync_transforms: r.bool()?,
        };
        r.seek(end);
        Ok(s)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraControlPoint {
    pub x: f32,
    pub y: f32,
    pub pivot: f32,
}

impl CameraControlPoint {
    pub fn new(x: f32, y: f32, pivot: f32) -> Self {
        Self { x, y, pivot }
    }
    pub fn to_json(&self) -> Value {
        json!({"x": self.x, "y": self.y, "pivot": self.pivot})
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            x: v.get("x")?.as_f64()? as f32,
            y: v.get("y")?.as_f64()? as f32,
            pivot: v.get("pivot")?.as_f64()? as f32,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Structure {
    Ground(Transform2),
    Wall(Transform2),
    DistanceMarkerSpawner {
        transform: Transform2,
        marker_distance: f32,
        distance_angle_factor: f32,
        best_marker_rotation: f32,
    },
    RollingObstacleSpawner {
        transform: Transform2,
        spawn_interval: f32,
        obstacle_lifetime: f32,
        force_multiplier: f32,
    },
    Stairstep(Transform2),
    StepSpawner(Transform2),
}

impl Structure {
    pub fn transform(&self) -> &Transform2 {
        match self {
            Structure::Ground(t)
            | Structure::Wall(t)
            | Structure::Stairstep(t)
            | Structure::StepSpawner(t) => t,
            Structure::DistanceMarkerSpawner { transform, .. }
            | Structure::RollingObstacleSpawner { transform, .. } => transform,
        }
    }
    pub fn encoding_id(&self) -> &'static str {
        match self {
            Structure::Ground(_) => "evolution::structure::ground",
            Structure::Wall(_) => "evolution::structure::wall",
            Structure::DistanceMarkerSpawner { .. } => {
                "evolution::structure::distancemarkerspawner"
            }
            Structure::RollingObstacleSpawner { .. } => {
                "evolution::structure::rollingobstaclespawner"
            }
            Structure::Stairstep(_) => "evolution::structure::stairstep",
            Structure::StepSpawner(_) => "evolution::structure::stepspawner",
        }
    }
    pub fn to_json(&self) -> Value {
        let mut data = json!({"transform": self.transform().to_json()});
        match self {
            Structure::DistanceMarkerSpawner {
                marker_distance,
                distance_angle_factor,
                best_marker_rotation,
                ..
            } => {
                data["markerDistance"] = json!(marker_distance);
                data["distanceAngleFactor"] = json!(distance_angle_factor);
                data["bestMarkerRotation"] = json!(best_marker_rotation);
            }
            Structure::RollingObstacleSpawner {
                spawn_interval,
                obstacle_lifetime,
                force_multiplier,
                ..
            } => {
                data["spawnInterval"] = json!(spawn_interval);
                data["obstacleLifetime"] = json!(obstacle_lifetime);
                data["forceMultiplier"] = json!(force_multiplier);
            }
            _ => {}
        }
        json!({"encodingID": self.encoding_id(), "structureData": data})
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        let id = v.get("encodingID")?.as_str()?;
        let d = v.get("structureData")?;
        let t = Transform2::from_json(d.get("transform")?)?;
        // Replicates original decode quirks: RollingObstacleSpawner ignores encoded
        // intervals and uses the constructor defaults.
        Some(match id {
            "evolution::structure::ground" => Structure::Ground(t),
            "evolution::structure::wall" => Structure::Wall(t),
            "evolution::structure::distancemarkerspawner" => {
                Structure::DistanceMarkerSpawner {
                    transform: t,
                    marker_distance: d.get("markerDistance")?.as_f64()? as f32,
                    distance_angle_factor: d.get("distanceAngleFactor")?.as_f64()? as f32,
                    best_marker_rotation: d.get("bestMarkerRotation")?.as_f64()? as f32,
                }
            }
            "evolution::structure::rollingobstaclespawner" => {
                Structure::RollingObstacleSpawner {
                    transform: t,
                    spawn_interval: 5.0,
                    obstacle_lifetime: 5.0,
                    force_multiplier: 1.0,
                }
            }
            "evolution::structure::stairstep" => Structure::Stairstep(t),
            "evolution::structure::stepspawner" => Structure::StepSpawner(t),
            _ => return None,
        })
    }

    pub fn structure_type(&self) -> u16 {
        match self {
            Structure::Ground(_) => 0,
            Structure::Wall(_) => 1,
            Structure::DistanceMarkerSpawner { .. } => 2,
            Structure::RollingObstacleSpawner { .. } => 3,
            Structure::Stairstep(_) => 4,
            Structure::StepSpawner(_) => 5,
        }
    }

    /// Encodes one structure entry (without the outer block length).
    pub fn encode_binary(&self, w: &mut Writer) {
        w.u16(self.structure_type());
        self.transform().encode_binary(w);
        w.u16(0);
        match self {
            Structure::DistanceMarkerSpawner {
                marker_distance,
                distance_angle_factor,
                best_marker_rotation,
                ..
            } => {
                w.f32(*marker_distance);
                w.f32(*distance_angle_factor);
                w.f32(*best_marker_rotation);
            }
            Structure::RollingObstacleSpawner {
                spawn_interval,
                obstacle_lifetime,
                force_multiplier,
                ..
            } => {
                w.f32(*spawn_interval);
                w.f32(*obstacle_lifetime);
                w.f32(*force_multiplier);
            }
            _ => {}
        }
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Option<Self>, Truncated> {
        let ty = r.u16()?;
        let t = Transform2::decode_binary(r)?;
        r.u16()?;
        Ok(Some(match ty {
            0 => Structure::Ground(t),
            1 => Structure::Wall(t),
            2 => Structure::DistanceMarkerSpawner {
                transform: t,
                marker_distance: r.f32()?,
                distance_angle_factor: r.f32()?,
                best_marker_rotation: r.f32()?,
            },
            3 => Structure::RollingObstacleSpawner {
                transform: t,
                spawn_interval: r.f32()?,
                obstacle_lifetime: r.f32()?,
                force_multiplier: r.f32()?,
            },
            4 => Structure::Stairstep(t),
            5 => Structure::StepSpawner(t),
            _ => return Ok(None),
        }))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimulationSceneDescription {
    pub version: i32,
    pub structures: Vec<Structure>,
    pub drop_height: f32,
    pub physics: ScenePhysicsConfiguration,
    pub camera_control_points: [CameraControlPoint; 2],
}

impl Default for SimulationSceneDescription {
    fn default() -> Self {
        Self {
            version: 1,
            structures: Vec::new(),
            drop_height: 0.5,
            physics: ScenePhysicsConfiguration::default(),
            camera_control_points: [
                CameraControlPoint::new(0.0, 0.0, 0.5),
                CameraControlPoint::new(0.0, 0.0, 0.5),
            ],
        }
    }
}

impl SimulationSceneDescription {
    pub fn to_json(&self) -> Value {
        json!({
            "version": self.version,
            "cameraControlPoints": self.camera_control_points.iter().map(|c| c.to_json()).collect::<Vec<_>>(),
            "dropHeight": self.drop_height,
            "physicsConfiguration": self.physics.to_json(),
            "structures": self.structures.iter().map(|s| s.to_json()).collect::<Vec<_>>(),
        })
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        let arr = v.get("cameraControlPoints")?.as_array()?;
        let cp0 = CameraControlPoint::from_json(&arr[0])?;
        let cp1 = CameraControlPoint::from_json(arr.get(1).unwrap_or(&arr[0]))?;
        Some(Self {
            version: v.get("version")?.as_i64()? as i32,
            structures: v
                .get("structures")?
                .as_array()?
                .iter()
                .filter_map(Structure::from_json)
                .collect(),
            drop_height: v.get("dropHeight")?.as_f64()? as f32,
            physics: ScenePhysicsConfiguration::from_json(v.get("physicsConfiguration")?)?,
            camera_control_points: [cp0, cp1],
        })
    }

    pub fn encode_binary(&self, w: &mut Writer) {
        w.u16(1);
        let block = w.begin_block();
        w.i32(self.version);
        w.i32(self.camera_control_points.len() as i32);
        for cp in &self.camera_control_points {
            let cp_block = w.begin_block();
            w.u16(0);
            w.f32(cp.x);
            w.f32(cp.y);
            w.f32(cp.pivot);
            w.end_block(cp_block);
        }
        w.f32(self.drop_height);
        self.physics.encode_binary(w);
        w.i32(self.structures.len() as i32);
        for structure in &self.structures {
            let sblock = w.begin_block();
            structure.encode_binary(w);
            w.end_block(sblock);
        }
        w.end_block(block);
    }

    pub fn decode_binary(r: &mut Reader) -> Result<Option<Self>, Truncated> {
        if r.u16()? > 1 {
            return Ok(None);
        }
        let block = r.block_end()?;
        let version = r.i32()?;
        let count = r.i32()?;
        let mut cps = Vec::new();
        for _ in 0..count.max(0) {
            let cp_block = r.block_end()?;
            r.u16()?;
            cps.push(CameraControlPoint {
                x: r.f32()?,
                y: r.f32()?,
                pivot: r.f32()?,
            });
            r.seek(cp_block);
        }
        let drop_height = r.f32()?;
        let physics = ScenePhysicsConfiguration::decode_binary(r)?;
        let structure_count = r.i32()?;
        let mut structures = Vec::new();
        for _ in 0..structure_count.max(0) {
            let sblock = r.block_end()?;
            if let Some(s) = Structure::decode_binary(r)? {
                structures.push(s);
            }
            r.seek(sblock);
        }
        r.seek(block);
        let mut camera_control_points = [
            CameraControlPoint::new(0.0, 0.0, 0.5),
            CameraControlPoint::new(0.0, 0.0, 0.5),
        ];
        for (i, cp) in cps.into_iter().take(2).enumerate() {
            camera_control_points[i] = cp;
        }
        Ok(Some(Self {
            version,
            structures,
            drop_height,
            physics,
            camera_control_points,
        }))
    }
}

fn ground_transform() -> Transform2 {
    Transform2::new(Vec2::new(0.476771, -4.8), 0.0, Vec2::new(1_000_000.0, 9.56))
        .with_z(-2.61, 29.8)
}

pub fn running_scene() -> SimulationSceneDescription {
    SimulationSceneDescription {
        version: 1,
        structures: vec![
            Structure::Ground(ground_transform()),
            Structure::DistanceMarkerSpawner {
                transform: Transform2::new(Vec2::new(-0.45, 1.63), 0.0, Vec2::ONE),
                marker_distance: 5.0,
                distance_angle_factor: 1.0,
                best_marker_rotation: 0.0,
            },
        ],
        drop_height: 0.5,
        physics: ScenePhysicsConfiguration::default(),
        camera_control_points: [
            CameraControlPoint::new(0.0, 0.0, 0.11),
            CameraControlPoint::new(1.0, 0.0, 0.11),
        ],
    }
}

pub fn jumping_scene() -> SimulationSceneDescription {
    let mut s = running_scene();
    s.structures[1] = Structure::DistanceMarkerSpawner {
        transform: Transform2::new(Vec2::new(-0.45, 1.63), 90.0, Vec2::ONE),
        marker_distance: 5.0,
        distance_angle_factor: 1.0,
        best_marker_rotation: 90.0,
    };
    s
}

pub fn flying_scene() -> SimulationSceneDescription {
    jumping_scene()
}

pub fn obstacle_jump_scene() -> SimulationSceneDescription {
    let mut s = running_scene();
    s.structures = vec![
        Structure::Ground(ground_transform()),
        Structure::Wall(Transform2::new(
            Vec2::new(-41.73, -4.8),
            90.0,
            Vec2::new(10000.0, 35.78),
        )
        .with_z(-2.61, 29.8)),
        Structure::Wall(Transform2::new(
            Vec2::new(40.0, -4.8),
            90.0,
            Vec2::new(10000.0, 35.78),
        )
        .with_z(-2.61, 29.8)),
        Structure::RollingObstacleSpawner {
            transform: Transform2::new(Vec2::new(31.1, 4.41), 180.0, Vec2::ONE),
            spawn_interval: 5.0,
            obstacle_lifetime: 5.0,
            force_multiplier: 1.0,
        },
    ];
    s
}

pub fn climbing_scene() -> SimulationSceneDescription {
    SimulationSceneDescription {
        version: 1,
        structures: vec![
            Structure::Ground(Transform2::new(
                Vec2::new(14.6, -4.8),
                45.0,
                Vec2::new(1_000_000.0, 30.0),
            )
            .with_z(-2.61, 29.8)),
            Structure::DistanceMarkerSpawner {
                transform: Transform2::new(Vec2::new(-0.45, 5.5), 45.0, Vec2::ONE),
                marker_distance: 5.0 * std::f32::consts::FRAC_1_SQRT_2,
                distance_angle_factor: std::f32::consts::SQRT_2,
                best_marker_rotation: 0.0,
            },
            Structure::StepSpawner(Transform2::new(
                Vec2::new(0.46, 0.99243),
                0.0,
                Vec2::ONE,
            )
            .with_z(-1.8, 1.0)),
        ],
        drop_height: 1.0,
        physics: ScenePhysicsConfiguration::default(),
        camera_control_points: [
            CameraControlPoint::new(0.0, 9.0, 0.5),
            CameraControlPoint::new(1.0, 10.0, 0.5),
        ],
    }
}

pub fn default_scene(objective: ObjectiveLike) -> SimulationSceneDescription {
    match objective {
        ObjectiveLike::Running => running_scene(),
        ObjectiveLike::Jumping => jumping_scene(),
        ObjectiveLike::ObstacleJump => obstacle_jump_scene(),
        ObjectiveLike::Climbing => climbing_scene(),
        ObjectiveLike::Flying => flying_scene(),
    }
}

// Small local alias to avoid a data-layer dependency cycle.
pub use crate::data::creature::Objective as ObjectiveLike;

#[cfg(test)]
mod scene_geometry_tests {
    use super::*;

    #[test]
    fn obstacle_walls_match_reference_layout() {
        let s = obstacle_jump_scene();
        let walls: Vec<&Transform2> = s
            .structures
            .iter()
            .filter_map(|st| match st {
                Structure::Wall(t) => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(walls.len(), 2);
        // Decoded from DefaultSimulationScenes: 10k-wide walls at x -41.73 /
        // 40.0, rotated 90 deg, 35.78 tall.
        let xs: Vec<f32> = walls.iter().map(|t| t.position.x).collect();
        assert!(xs.contains(&-41.73));
        assert!(xs.contains(&40.0));
        for w in walls {
            assert!((w.rotation - 90.0).abs() < 1e-6);
            assert!((w.scale.x - 10000.0).abs() < 1e-3);
            assert!((w.scale.y - 35.78).abs() < 1e-6);
        }
    }

    #[test]
    fn rolling_spawner_constants_match_original() {
        let s = obstacle_jump_scene();
        let mut found = false;
        for st in &s.structures {
            if let Structure::RollingObstacleSpawner {
                transform,
                spawn_interval,
                obstacle_lifetime,
                force_multiplier,
            } = st
            {
                found = true;
                assert!((transform.position.x - 31.1).abs() < 1e-6);
                assert!((transform.position.y - 4.41).abs() < 1e-6);
                assert!((spawn_interval - 5.0).abs() < 1e-6);
                assert!((obstacle_lifetime - 5.0).abs() < 1e-6);
                assert!((force_multiplier - 1.0).abs() < 1e-6);
            }
        }
        assert!(found, "obstacle scene must contain a ball spawner");
        // Running has no spawner; climbing uses steps instead.
        assert!(!running_scene().structures.iter().any(|st| matches!(
            st,
            Structure::RollingObstacleSpawner { .. }
        )));
    }

    #[test]
    fn climbing_scene_has_45deg_ground_and_steps() {
        let s = climbing_scene();
        let grounds: Vec<&Transform2> = s
            .structures
            .iter()
            .filter_map(|st| match st {
                Structure::Ground(t) => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(grounds.len(), 1);
        assert!((grounds[0].rotation - 45.0).abs() < 1e-6);
        assert!((grounds[0].scale.x - 1_000_000.0).abs() < 1.0);
        let mut has_steps = false;
        for st in &s.structures {
            if let Structure::StepSpawner(t) = st {
                has_steps = true;
                assert!((t.position.x - 0.46).abs() < 1e-6);
                assert!((t.position.y - 0.99243).abs() < 1e-5);
            }
        }
        assert!(has_steps, "climbing scene must contain a StepSpawner");
        assert!((s.drop_height - 1.0).abs() < 1e-6);
        assert!((running_scene().drop_height - 0.5).abs() < 1e-6);
    }

    #[test]
    fn physics_and_camera_defaults_match_dynamics_manager() {
        let p = ScenePhysicsConfiguration::default();
        assert!((p.gravity - -50.0).abs() < 1e-6);
        assert!((p.default_contact_offset - 0.01).abs() < 1e-9);
        assert_eq!(p.default_solver_iterations, 7);
        assert_eq!(p.default_solver_velocity_iterations, 10);
        assert!((p.sleep_threshold - 0.005).abs() < 1e-9);
        // Camera control points are per-objective (R07).
        assert!((running_scene().camera_control_points[0].pivot - 0.11).abs() < 1e-6);
        assert!((climbing_scene().camera_control_points[0].y - 9.0).abs() < 1e-6);
        assert!((climbing_scene().camera_control_points[0].pivot - 0.5).abs() < 1e-6);
    }

    #[test]
    fn default_scene_dispatch_covers_all_objectives() {
        assert_eq!(
            default_scene(ObjectiveLike::Running).structures.len(),
            running_scene().structures.len()
        );
        assert!(default_scene(ObjectiveLike::ObstacleJump)
            .structures
            .iter()
            .any(|st| matches!(st, Structure::Wall(_))));
        assert!(default_scene(ObjectiveLike::Climbing)
            .structures
            .iter()
            .any(|st| matches!(st, Structure::StepSpawner(_))));
    }
}
