use macroquad::prelude::Vec2;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Objective {
    Running = 0,
    Jumping = 1,
    ObstacleJump = 2,
    Climbing = 3,
    Flying = 4,
}

impl Objective {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Jumping,
            2 => Self::ObstacleJump,
            3 => Self::Climbing,
            4 => Self::Flying,
            _ => Self::Running,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Running => "Running",
            Self::Jumping => "Jumping",
            Self::ObstacleJump => "Obstacle Jump",
            Self::Climbing => "Climbing",
            Self::Flying => "Flying",
        }
    }
    pub fn all() -> [Objective; 5] {
        [
            Objective::Running,
            Objective::Jumping,
            Objective::ObstacleJump,
            Objective::Climbing,
            Objective::Flying,
        ]
    }
    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "running" => Some(Self::Running),
            "jumping" => Some(Self::Jumping),
            "obstaclejump" | "obstacle jump" | "obstacle_jump" => Some(Self::ObstacleJump),
            "climbing" => Some(Self::Climbing),
            "flying" => Some(Self::Flying),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionAlgorithm {
    Uniform = 0,
    FitnessProportional = 1,
    TournamentSelection = 2,
    RankProportional = 3,
}

impl SelectionAlgorithm {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::FitnessProportional,
            2 => Self::TournamentSelection,
            3 => Self::RankProportional,
            _ => Self::Uniform,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "Uniform",
            Self::FitnessProportional => "Fitness Proportional",
            Self::TournamentSelection => "Tournament",
            Self::RankProportional => "Rank Proportional",
        }
    }
    pub fn all() -> [Self; 4] {
        [
            Self::Uniform,
            Self::FitnessProportional,
            Self::TournamentSelection,
            Self::RankProportional,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecombinationAlgorithm {
    OnePointCrossover = 0,
    MultiPointCrossover = 1,
    UniformCrossover = 2,
}

impl RecombinationAlgorithm {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::MultiPointCrossover,
            2 => Self::UniformCrossover,
            _ => Self::OnePointCrossover,
        }
    }
    pub fn all() -> [Self; 3] {
        [
            Self::OnePointCrossover,
            Self::MultiPointCrossover,
            Self::UniformCrossover,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationAlgorithm {
    Chunk = 0,
    Global = 1,
    Inversion = 2,
}

impl MutationAlgorithm {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Global,
            2 => Self::Inversion,
            _ => Self::Chunk,
        }
    }
    pub fn all() -> [Self; 3] {
        [Self::Chunk, Self::Global, Self::Inversion]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointData {
    pub id: i32,
    pub position: Vec2,
    pub weight: f32,
    pub penalty: f32,
}

impl JointData {
    pub fn new(id: i32, position: Vec2, weight: f32, penalty: f32) -> Self {
        Self {
            id,
            position,
            weight,
            penalty,
        }
    }
    pub fn to_json(&self) -> Value {
        let mut o = json!({
            "id": self.id,
            "x": self.position.x,
            "y": self.position.y,
            "weight": self.weight,
        });
        if self.penalty != 0.0 {
            o["penalty"] = json!(self.penalty);
        }
        o
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_i64()? as i32,
            position: Vec2::new(
                v.get("x")?.as_f64()? as f32,
                v.get("y")?.as_f64()? as f32,
            ),
            weight: v.get("weight")?.as_f64()? as f32,
            penalty: v.get("penalty").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoneData {
    pub id: i32,
    pub start_joint_id: i32,
    pub end_joint_id: i32,
    pub weight: f32,
    pub is_wing: bool,
    pub inverted: bool,
    pub legacy: bool,
}

impl BoneData {
    pub fn to_json(&self) -> Value {
        let mut o = json!({
            "id": self.id,
            "startJointID": self.start_joint_id,
            "endJointID": self.end_joint_id,
            "weight": self.weight,
            "legacy": self.legacy,
        });
        if self.is_wing {
            o["wing"] = json!(true);
        }
        if self.inverted {
            o["inverted"] = json!(true);
        }
        o
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_i64()? as i32,
            start_joint_id: v.get("startJointID")?.as_i64()? as i32,
            end_joint_id: v.get("endJointID")?.as_i64()? as i32,
            weight: v.get("weight")?.as_f64()? as f32,
            is_wing: v.get("wing").and_then(|x| x.as_bool()).unwrap_or(false),
            inverted: v.get("inverted").and_then(|x| x.as_bool()).unwrap_or(false),
            // The original defaults missing "legacy" to true.
            legacy: v
                .get("legacy")
                .map(|x| x.as_bool().unwrap_or(false))
                .unwrap_or(true),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MuscleData {
    pub id: i32,
    pub start_bone_id: i32,
    pub end_bone_id: i32,
    pub strength: f32,
    pub can_expand: bool,
    pub user_id: String,
}

impl MuscleData {
    pub fn to_json(&self) -> Value {
        let mut o = json!({
            "id": self.id,
            "startBoneID": self.start_bone_id,
            "endBoneID": self.end_bone_id,
            "strength": self.strength,
            "canExpand": self.can_expand,
        });
        if !self.user_id.is_empty() {
            o["userID"] = json!(self.user_id);
        }
        o
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_i64()? as i32,
            start_bone_id: v.get("startBoneID")?.as_i64()? as i32,
            end_bone_id: v.get("endBoneID")?.as_i64()? as i32,
            // Original bug: ToInt() truncates the float.
            strength: v.get("strength")?.as_f64()? as i32 as f32,
            can_expand: v.get("canExpand")?.as_bool()?,
            user_id: v
                .get("userID")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecorationData {
    pub id: i32,
    pub bone_id: i32,
    pub offset: Vec2,
    pub scale: f32,
    pub rotation: f32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub decoration_type: i32,
}

impl DecorationData {
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "boneID": self.bone_id,
            "x": self.offset.x,
            "y": self.offset.y,
            "s": self.scale,
            "r": self.rotation,
            "fX": self.flip_x,
            "fY": self.flip_y,
            "dT": self.decoration_type,
        })
    }
    pub fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_i64()? as i32,
            bone_id: v.get("boneID")?.as_i64()? as i32,
            offset: Vec2::new(
                v.get("x")?.as_f64()? as f32,
                v.get("y")?.as_f64()? as f32,
            ),
            scale: v.get("s")?.as_f64()? as f32,
            rotation: v.get("r")?.as_f64()? as f32,
            flip_x: v.get("fX")?.as_bool()?,
            flip_y: v.get("fY")?.as_bool()?,
            decoration_type: v.get("dT")?.as_i64()? as i32,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreatureDesign {
    pub name: String,
    pub joints: Vec<JointData>,
    pub bones: Vec<BoneData>,
    pub muscles: Vec<MuscleData>,
    pub decorations: Vec<DecorationData>,
}

impl Default for CreatureDesign {
    fn default() -> Self {
        Self {
            name: "Unnamed".into(),
            joints: Vec::new(),
            bones: Vec::new(),
            muscles: Vec::new(),
            decorations: Vec::new(),
        }
    }
}

impl CreatureDesign {
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "joints": self.joints.iter().map(|j| j.to_json()).collect::<Vec<_>>(),
            "bones": self.bones.iter().map(|b| b.to_json()).collect::<Vec<_>>(),
            "muscles": self.muscles.iter().map(|m| m.to_json()).collect::<Vec<_>>(),
            "decorations": self.decorations.iter().map(|d| d.to_json()).collect::<Vec<_>>(),
        })
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let arr = |k: &str| v.get(k).and_then(|x| x.as_array());
        let joints = arr("joints")
            .map(|a| a.iter().filter_map(JointData::from_json).collect())
            .unwrap_or_default();
        let bones = arr("bones")
            .map(|a| a.iter().filter_map(BoneData::from_json).collect())
            .unwrap_or_default();
        let muscles = arr("muscles")
            .map(|a| a.iter().filter_map(MuscleData::from_json).collect())
            .unwrap_or_default();
        let decorations = arr("decorations")
            .map(|a| a.iter().filter_map(DecorationData::from_json).collect())
            .unwrap_or_default();
        Some(Self {
            name: v.get("name")?.as_str()?.to_string(),
            joints,
            bones,
            muscles,
            decorations,
        })
    }

    pub fn next_id(&self) -> i32 {
        let a = self.joints.iter().map(|j| j.id).max().unwrap_or(0);
        let b = self.bones.iter().map(|b| b.id).max().unwrap_or(0);
        let c = self.muscles.iter().map(|m| m.id).max().unwrap_or(0);
        let d = self.decorations.iter().map(|d| d.id).max().unwrap_or(0);
        a.max(b).max(c).max(d) + 1
    }

    pub fn find_joint(&self, id: i32) -> Option<&JointData> {
        self.joints.iter().find(|j| j.id == id)
    }
    pub fn find_bone(&self, id: i32) -> Option<&BoneData> {
        self.bones.iter().find(|b| b.id == id)
    }
}
