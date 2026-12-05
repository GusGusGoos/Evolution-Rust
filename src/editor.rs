//! Creature editor scene (EditorScene).
//!
//! Evidence: EditorScene.unity camera (0, 12.6, -10), orthographic size 12.24;
//! tool buttons and top bar layout measured from the reference capture at
//! 1600x900; CreatureEditor.cs for joint/bone/muscle placement rules.

use macroquad::prelude::*;
use std::path::{Path, PathBuf};

use crate::assets::local_save_dir;
use crate::codec;
use crate::data::creature::{
    BoneData, CreatureDesign, DecorationData, JointData, MuscleData, MutationAlgorithm, Objective,
    RecombinationAlgorithm, SelectionAlgorithm,
};
use crate::data::scene::SimulationSceneDescription;
use crate::data::settings::{
    ActivationFunction, EditorSettings, NeuralNetworkSettings, SimulationSettings, WeightInit,
};
use crate::simulation::SimulationConfig;
use crate::ui::{
    self, SettingsLayout, TextAlign, Ui, BG, BORDER, BUTTON_BORDER, BUTTON_FILL, INK, MUTED, PANEL,
    TEAL,
};
use crate::ui::{draw_rectangle_rounded, draw_rectangle_rounded_lines};

const CAMERA_CENTER: Vec2 = Vec2::new(0.0, 12.6);
const CAMERA_ORTHO: f32 = 12.24;
/// EditorScene places the Grid object at (0, 12.6). Its lines are world-fixed:
/// x at multiples of the grid size, y at 12.6 + multiples (Grid.cs left/top).
const GRID_CENTER_Y: f32 = 12.6;
/// E21 enhancement clamps. Unity's wheel changes the orthographic size by one
/// unit per notch inside 5.24..22.24 (EditorScene: ortho 12.24, zoomInLength 7,
/// zoomOutLength 10); the enhanced editor uses a relative 0.5x..3.0x factor so
/// the gesture keeps the same feel at any window size.
pub(crate) const ZOOM_MIN: f32 = 0.5;
pub(crate) const ZOOM_MAX: f32 = 3.0;
pub(crate) const PAN_LIMIT: f32 = 40.0;
/// Macroquad/miniquad on Windows reports the raw `WM_MOUSEWHEEL` HIWORD:
/// 120 per notch (miniquad src/native/windows.rs).
pub(crate) const WHEEL_NOTCH: f32 = 120.0;
const JOINT_RADIUS: f32 = 0.5;
const JOINT_NON_OVERLAP: f32 = 0.6;
const CONNECTION_WIDTH: f32 = 0.5;
const BONE_HIT: f32 = 0.45;
const DEFAULT_MUSCLE_STRENGTH: f32 = 1500.0;
/// `EditorSelectionManager.TAP_THRESHOLD` (world units).
const TAP_THRESHOLD: f32 = 0.005;
/// `TransformGizmo.BASE_HANDLE_DISTANCE_FROM_ORIGIN`.
const GIZMO_HANDLE_DISTANCE: f32 = 2.0;

/// Multiplicative wheel zoom: one Windows notch is *1.1, ten notches exceed
/// the whole 0.5..3.0 range. Clamped like the original's orthographic clamp.
pub(crate) fn zoom_step(zoom: f32, wheel_delta: f32) -> f32 {
    (zoom * (1.0 + wheel_delta / (10.0 * WHEEL_NOTCH))).clamp(ZOOM_MIN, ZOOM_MAX)
}

pub(crate) fn clamp_camera_offset(offset: Vec2) -> Vec2 {
    offset.clamp(Vec2::splat(-PAN_LIMIT), Vec2::splat(PAN_LIMIT))
}

/// Grid.ClosestPointOnGrid: the grid object sits at (0, 12.6) and spans
/// 120x120, so vertical lines are multiples of the grid size and horizontal
/// lines are 12.6 plus multiples. The phase must not follow the camera.
pub(crate) fn grid_snap(p: Vec2, step: f32) -> Vec2 {
    let s = step.max(0.01);
    Vec2::new(
        (p.x / s).round() * s,
        GRID_CENTER_Y + ((p.y - GRID_CENTER_Y) / s).round() * s,
    )
}

/// Offset that keeps the world point under `screen_pos` fixed while the
/// pixels-per-world-unit scale changes. `screen_to_world` maps x with
/// `+d/ppu` and y with `-d/ppu`, hence the mixed sign.
pub(crate) fn zoom_anchor_offset(
    offset: Vec2,
    screen_pos: Vec2,
    screen_size: Vec2,
    ppu_before: f32,
    ppu_after: f32,
) -> Vec2 {
    let d = screen_pos - screen_size * 0.5;
    let k = 1.0 / ppu_before - 1.0 / ppu_after;
    Vec2::new(offset.x + d.x * k, offset.y - d.y * k)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    Joint,
    Bone,
    Muscle,
    Move,
    Delete,
    Select,
}

impl Tool {
    fn label(self) -> &'static str {
        match self {
            Tool::Joint => "JOINT",
            Tool::Bone => "BONE",
            Tool::Muscle => "MUSCLE",
            Tool::Move => "MOVE",
            Tool::Delete => "DELETE",
            Tool::Select => "SELECT",
        }
    }
    fn all() -> [Tool; 6] {
        [
            Tool::Joint,
            Tool::Bone,
            Tool::Muscle,
            Tool::Move,
            Tool::Delete,
            Tool::Select,
        ]
    }
}

/// `CreatureEditor.HandleKeyboardInput`: J/B/V/M/S/D select the six tools.
fn tool_shortcut(key: KeyCode) -> Option<Tool> {
    match key {
        KeyCode::J => Some(Tool::Joint),
        KeyCode::B => Some(Tool::Bone),
        KeyCode::V => Some(Tool::Move),
        KeyCode::M => Some(Tool::Muscle),
        KeyCode::S => Some(Tool::Select),
        KeyCode::D => Some(Tool::Delete),
        _ => None,
    }
}

/// `OnboardingScreen` demo figure. These are the six `Joints` child
/// RectTransform anchored positions from EditorScene, relative to the canvas
/// centre; the reference capture at 1600x900 scales them by 1.5. Keeping them
/// as data makes the tutorial layout testable and independent of the live
/// creature design (skipping onboarding still leaves an empty editor).
pub(crate) const ONBOARDING_JOINTS: [Vec2; 6] = [
    Vec2::new(-91.9, 52.400024),
    Vec2::new(107.2, 78.599976),
    Vec2::new(81.8, -27.599976),
    Vec2::new(202.2, -93.20001),
    Vec2::new(-48.5, -36.900024),
    Vec2::new(-181.8, -95.50003),
];

/// Onboarding bone children: (centre, length, angle in degrees) measured from
/// the RectTransform anchored position, sizeDelta.x and local z rotation.
pub(crate) const ONBOARDING_BONES: [(Vec2, f32, f32); 5] = [
    (Vec2::new(8.61, 66.30001), 200.77167, 6.953),
    (Vec2::new(-68.6, 4.0), 100.0, -64.56),
    (Vec2::new(93.3, 23.20001), 100.0, -103.85),
    (Vec2::new(141.2, -60.09999), 140.0, -28.50),
    (Vec2::new(-111.4, -65.29999), 140.0, 22.99),
];

/// Onboarding muscle children: (centre, length, angle in degrees).
pub(crate) const ONBOARDING_MUSCLES: [(Vec2, f32, f32); 4] = [
    (Vec2::new(-95.9, -25.99999), 100.0, 62.36),
    (Vec2::new(-30.1, 38.30001), 100.0, 34.29),
    (Vec2::new(49.799995, 41.4), 100.0, 152.36),
    (Vec2::new(120.4, -19.4), 100.0, 119.83),
];

/// Tutorial figure scale derived from the 1600x900 reference capture.
pub(crate) const ONBOARDING_SCALE: f32 = 1.5;

/// `OnboardingScreen.Refresh` visibility table for the six steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OnboardingVisibility {
    pub joints: bool,
    pub bones: bool,
    pub muscles: bool,
    pub wing: bool,
    pub next: bool,
    pub skip: bool,
    pub done: bool,
    pub help: bool,
    pub evolve: bool,
}

pub(crate) fn onboarding_visibility(step: usize) -> OnboardingVisibility {
    OnboardingVisibility {
        joints: step <= 2,
        bones: (1..=2).contains(&step),
        muscles: step == 2,
        wing: step == 3,
        next: step < 5,
        skip: step < 5,
        done: step == 5,
        help: step == 5,
        evolve: step == 4,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    Joint(i32),
    Bone(i32),
    Muscle(i32),
}

/// `EditorSelectionManager.CalculateCenterOfSelection(includeMuscles: false)`:
/// each selected component contributes its own transform position (a bone
/// contributes its centre, not both endpoints). Muscles are ignored.
pub(crate) fn selection_center(design: &CreatureDesign, selection: &[Selection]) -> Option<Vec2> {
    let mut sum = Vec2::ZERO;
    let mut count = 0usize;
    for item in selection {
        let p = match *item {
            Selection::Joint(id) => design.find_joint(id).map(|j| j.position),
            Selection::Bone(id) => design.find_bone(id).and_then(|b| bone_center_in(design, b)),
            Selection::Muscle(_) => None,
        };
        if let Some(p) = p {
            sum += p;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(sum / count as f32)
    }
}

/// `EditorSelectionManager.RefreshPartsToMoveFromSelection`: selected joints
/// move themselves; selected bones move both endpoint joints. Muscles have no
/// effect. Ids are deduplicated (a bone and its endpoint can both be selected).
pub(crate) fn selection_joint_ids(design: &CreatureDesign, selection: &[Selection]) -> Vec<i32> {
    let mut ids = Vec::new();
    for item in selection {
        match *item {
            Selection::Joint(id) => {
                if design.find_joint(id).is_some() && !ids.contains(&id) {
                    ids.push(id);
                }
            }
            Selection::Bone(id) => {
                if let Some(b) = design.find_bone(id) {
                    for joint in [b.start_joint_id, b.end_joint_id] {
                        if design.find_joint(joint).is_some() && !ids.contains(&joint) {
                            ids.push(joint);
                        }
                    }
                }
            }
            Selection::Muscle(_) => {}
        }
    }
    ids
}

/// `CreatureBuilder.GetNewPositionForScalingAroundPoint`.
pub(crate) fn scale_around(p: Vec2, origin: Vec2, factor: f32) -> Vec2 {
    origin + (p - origin) * factor
}

/// `CreatureBuilder.GetNewPositionForRotatingAroundPoint` (Unity's positive
/// z rotation is counter-clockwise in world space).
pub(crate) fn rotate_around(p: Vec2, origin: Vec2, degrees: f32) -> Vec2 {
    let (s, c) = degrees.to_radians().sin_cos();
    let o = p - origin;
    origin + Vec2::new(o.x * c - o.y * s, o.x * s + o.y * c)
}

/// Whether a segment (a bone's two endpoints) intersects an axis-aligned
/// rectangle, inflated by `radius`. Used by the Select tool's drag rectangle;
/// Unity uses `Physics.OverlapBox` against the component colliders.
fn segment_intersects_rect(a: Vec2, b: Vec2, min: Vec2, max: Vec2, radius: f32) -> bool {
    let min = min - Vec2::splat(radius);
    let max = max + Vec2::splat(radius);
    if (a.x < min.x && b.x < min.x)
        || (a.x > max.x && b.x > max.x)
        || (a.y < min.y && b.y < min.y)
        || (a.y > max.y && b.y > max.y)
    {
        return false;
    }
    // Endpoint inside the inflated box.
    if (a.x >= min.x && a.x <= max.x && a.y >= min.y && a.y <= max.y)
        || (b.x >= min.x && b.x <= max.x && b.y >= min.y && b.y <= max.y)
    {
        return true;
    }
    // Segment crosses one of the four edges.
    let edges = [
        (Vec2::new(min.x, min.y), Vec2::new(max.x, min.y)),
        (Vec2::new(max.x, min.y), Vec2::new(max.x, max.y)),
        (Vec2::new(max.x, max.y), Vec2::new(min.x, max.y)),
        (Vec2::new(min.x, max.y), Vec2::new(min.x, min.y)),
    ];
    edges
        .iter()
        .any(|(c, d)| segments_intersect(a, b, *c, *d))
}

fn segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let orient = |p: Vec2, q: Vec2, r: Vec2| {
        let v = (q - p).perp_dot(r - p);
        if v.abs() < 1e-6 {
            0
        } else if v > 0.0 {
            1
        } else {
            -1
        }
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    o1 != o2 && o3 != o4
}

/// `EditorSelectionManager.SelectInArea` for a dragged rectangle. Collider
/// radii approximate the Unity prefabs: joints 0.5, bones 0.5 wide, muscles
/// 0.3.
pub(crate) fn components_in_rect(
    design: &CreatureDesign,
    start: Vec2,
    end: Vec2,
) -> Vec<Selection> {
    let min = Vec2::new(start.x.min(end.x), start.y.min(end.y));
    let max = Vec2::new(start.x.max(end.x), start.y.max(end.y));
    let mut result = Vec::new();
    for j in &design.joints {
        let p = j.position;
        if p.x >= min.x - JOINT_RADIUS
            && p.x <= max.x + JOINT_RADIUS
            && p.y >= min.y - JOINT_RADIUS
            && p.y <= max.y + JOINT_RADIUS
        {
            result.push(Selection::Joint(j.id));
        }
    }
    for b in &design.bones {
        if let (Some(a), Some(e)) = (
            design.find_joint(b.start_joint_id),
            design.find_joint(b.end_joint_id),
        ) {
            if segment_intersects_rect(a.position, e.position, min, max, 0.5) {
                result.push(Selection::Bone(b.id));
            }
        }
    }
    for m in &design.muscles {
        if let (Some(a), Some(b)) = (
            design.find_bone(m.start_bone_id),
            design.find_bone(m.end_bone_id),
        ) {
            if let (Some(ac), Some(bc)) =
                (bone_center_in(design, a), bone_center_in(design, b))
            {
                if segment_intersects_rect(ac, bc, min, max, 0.3) {
                    result.push(Selection::Muscle(m.id));
                }
            }
        }
    }
    result
}

/// `CreatureBuilder.TryPlacingJoint`: a new joint is rejected when it lies
/// closer than 0.6 units to any existing joint. Exactly 0.6 is allowed
/// because the original comparison is `< jointNonOverlapRadius`.
fn joint_overlaps(design: &CreatureDesign, p: Vec2) -> bool {
    design
        .joints
        .iter()
        .any(|j| j.position.distance(p) < JOINT_NON_OVERLAP)
}

/// `CreatureBuilder.PlaceCurrentBone`: a bone needs two different joints, gets
/// weight 1.0 and plain flags. The Unity builder does not reject a second bone
/// between the same pair, so neither does this helper.
fn bone_between(design: &CreatureDesign, start: i32, end: i32) -> Option<BoneData> {
    if start == end {
        return None;
    }
    Some(BoneData {
        id: design.next_id(),
        start_joint_id: start,
        end_joint_id: end,
        weight: 1.0,
        is_wing: false,
        inverted: false,
        legacy: false,
    })
}

/// BoneSettingsManager: MIN_WEIGHT 0.5, MAX_WEIGHT 5.
fn bone_weight_from_slider(value: f32) -> f32 {
    (value * 4.5 + 0.5).clamp(0.5, 5.0)
}

fn bone_weight_to_slider(weight: f32) -> f32 {
    ((weight - 0.5) / 4.5).clamp(0.0, 1.0)
}

/// JointSettingsManager: MIN_WEIGHT 0.2, MAX_WEIGHT 5. The fitness penalty
/// slider stores its value directly in 0..1.
fn joint_weight_from_slider(value: f32) -> f32 {
    (value * 4.8 + 0.2).clamp(0.2, 5.0)
}

fn joint_weight_to_slider(weight: f32) -> f32 {
    ((weight - 0.2) / 4.8).clamp(0.0, 1.0)
}

/// `CreatureBuilder.PlaceCurrentMuscle`: reject self-connections and an
/// existing muscle between the same two bones in either order. New muscles use
/// `Muscle.Defaults.MaxForce` (1500), expand enabled, and an empty user id.
fn muscle_between(design: &CreatureDesign, start: i32, end: i32) -> Option<MuscleData> {
    if start == end {
        return None;
    }
    let duplicate = design.muscles.iter().any(|m| {
        (m.start_bone_id == start && m.end_bone_id == end)
            || (m.start_bone_id == end && m.end_bone_id == start)
    });
    if duplicate {
        return None;
    }
    Some(MuscleData {
        id: design.next_id(),
        start_bone_id: start,
        end_bone_id: end,
        strength: DEFAULT_MUSCLE_STRENGTH,
        can_expand: true,
        user_id: String::new(),
    })
}

/// MuscleSettingsManager: MIN_STRENGTH 0, MAX_STRENGTH 4500.
fn muscle_strength_from_slider(value: f32) -> f32 {
    (value * 4500.0).clamp(0.0, 4500.0)
}

fn muscle_strength_to_slider(strength: f32) -> f32 {
    (strength / 4500.0).clamp(0.0, 1.0)
}

/// MuscleSettingsManager caps the user id at 1000 characters.
fn clamp_muscle_user_id(value: &str) -> String {
    value.chars().take(1000).collect()
}

fn nearest_joint_in<'a>(
    design: &'a CreatureDesign,
    p: Vec2,
    max_dist: f32,
) -> Option<&'a JointData> {
    design
        .joints
        .iter()
        .map(|j| (j, j.position.distance(p)))
        .filter(|(_, d)| *d <= max_dist)
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(j, _)| j)
}

fn nearest_bone_in<'a>(
    design: &'a CreatureDesign,
    p: Vec2,
    max_dist: f32,
) -> Option<&'a BoneData> {
    design
        .bones
        .iter()
        .filter_map(|b| {
            let a = design.find_joint(b.start_joint_id)?.position;
            let e = design.find_joint(b.end_joint_id)?.position;
            Some((b, point_segment_distance(p, a, e)))
        })
        .filter(|(_, d)| *d <= max_dist)
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(b, _)| b)
}

fn nearest_component_in(design: &CreatureDesign, p: Vec2) -> Option<Selection> {
    let mut best: Option<(Selection, f32)> = None;
    for j in &design.joints {
        let d = j.position.distance(p);
        if d <= JOINT_RADIUS + 0.15 && best.as_ref().is_none_or(|(_, bd)| d < *bd) {
            best = Some((Selection::Joint(j.id), d));
        }
    }
    for m in &design.muscles {
        let (Some(a), Some(b)) = (
            design.find_bone(m.start_bone_id),
            design.find_bone(m.end_bone_id),
        ) else {
            continue;
        };
        let (Some(ac), Some(bc)) = (
            bone_center_in(design, a),
            bone_center_in(design, b),
        ) else {
            continue;
        };
        let d = point_segment_distance(p, ac, bc);
        if d <= 0.3 && best.as_ref().is_none_or(|(_, bd)| d + 0.2 < *bd) {
            best = Some((Selection::Muscle(m.id), d + 0.2));
        }
    }
    for b in &design.bones {
        if let (Some(a), Some(e)) = (
            design.find_joint(b.start_joint_id),
            design.find_joint(b.end_joint_id),
        ) {
            let d = point_segment_distance(p, a.position, e.position);
            if d <= BONE_HIT && best.as_ref().is_none_or(|(_, bd)| d + 0.1 < *bd) {
                best = Some((Selection::Bone(b.id), d + 0.1));
            }
        }
    }
    best.map(|(s, _)| s)
}

fn bone_center_in(design: &CreatureDesign, bone: &BoneData) -> Option<Vec2> {
    let a = design.find_joint(bone.start_joint_id)?.position;
    let b = design.find_joint(bone.end_joint_id)?.position;
    Some((a + b) * 0.5)
}

/// Hover differs by tool, mirroring `CreatureEditor.Update`: BONE highlights
/// the nearest joint, MUSCLE the nearest bone, MOVE the nearest joint then bone
/// (Unity checks decoration/joint/bone), SELECT/DELETE the nearest component,
/// and JOINT has no hover target.
fn hover_component_for(tool: Tool, design: &CreatureDesign, p: Vec2) -> Option<Selection> {
    match tool {
        Tool::Bone => nearest_joint_in(design, p, JOINT_NON_OVERLAP).map(|j| Selection::Joint(j.id)),
        Tool::Muscle => {
            nearest_bone_in(design, p, BONE_HIT + 0.2).map(|b| Selection::Bone(b.id))
        }
        Tool::Move => nearest_joint_in(design, p, JOINT_NON_OVERLAP)
            .map(|j| Selection::Joint(j.id))
            .or_else(|| nearest_bone_in(design, p, BONE_HIT).map(|b| Selection::Bone(b.id))),
        Tool::Select | Tool::Delete => nearest_component_in(design, p),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct LoadedSimulation {
    pub chromosomes: Vec<Vec<f32>>,
    pub best_creatures: Vec<Option<crate::data::stats::ChromosomeData>>,
    pub network_settings: NeuralNetworkSettings,
    pub settings: SimulationSettings,
    pub scene: SimulationSceneDescription,
    pub start_generation: i32,
    pub last_v2_simulated_generation: i32,
    /// File this simulation was loaded from (`SimulationOptions.
    /// loadedFromSimulationFilePath`). Saves update this file in place.
    pub save_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct LoadEntry {
    pub label: String,
    pub design: Option<CreatureDesign>,
    pub loaded: Option<LoadedSimulation>,
    pub path: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MenuKind {
    Simulations,
    Creatures,
}

impl MenuKind {
    fn title(self) -> &'static str {
        match self {
            MenuKind::Simulations => "CHOOSE A SAVED SIMULATION",
            MenuKind::Creatures => "CREATURE DESIGNS",
        }
    }

    fn empty(self) -> &'static str {
        match self {
            MenuKind::Simulations => "You haven't saved any simulations yet",
            MenuKind::Creatures => "You haven't saved any creature designs yet",
        }
    }
}

struct RenameState {
    buffer: String,
    /// Message shown in red under the title; disables the rename button.
    error: Option<String>,
}

struct LoadMenu {
    kind: MenuKind,
    entries: Vec<LoadEntry>,
    /// Absolute index into `entries`, mirroring `selectedIndex`.
    selected: usize,
    /// Text typed into the search box (case-insensitive substring match).
    search: String,
    /// Vertical scroll offset in screen pixels.
    scroll: f32,
    /// (mouse y at drag start, scroll at drag start).
    scroll_drag: Option<(f32, f32)>,
    rename: Option<RenameState>,
    delete_open: bool,
}

struct SaveDialog {
    buffer: String,
    error: Option<String>,
}

#[derive(Clone, Copy)]
enum Drag {
    Bone { start: i32 },
    Muscle { start: i32 },
    /// Move the current selection. `last` is the previous (grid-snapped) mouse
    /// world position, mirroring `CreatureEditor.lastDragPosition`.
    Move { last: Vec2, start: Vec2 },
    /// Transform gizmo scale handle. `origin` is the gizmo centre at press.
    Scale { origin: Vec2, current: f32 },
    /// Transform gizmo rotation handle, in degrees.
    Rotate { origin: Vec2, angle: f32 },
    /// Select-tool drag rectangle.
    Select { start: Vec2 },
}

pub struct Editor {
    pub design: CreatureDesign,
    pub tool: Tool,
    /// `EditorSelectionManager.selection`. Unity supports multi-selection; the
    /// advanced inspector only appears when exactly one part is selected.
    pub selection: Vec<Selection>,
    pub hover: Option<Selection>,
    pub loaded: Option<LoadedSimulation>,
    pub sim_settings: SimulationSettings,
    pub network_settings: NeuralNetworkSettings,
    pub grid_enabled: bool,
    pub grid_size: f32,
    pub fullscreen: bool,
    /// Additive EXPERIMENTAL tab; mirrors the pause-screen vibration pref.
    pub vibration_filter_enabled: bool,
    pub settings_open: bool,
    pub settings_tab: usize,
    pub settings_row: usize,
    pub network_input_layer: usize,
    pub objective_menu_open: bool,
    /// Set on the frame a dropdown row was clicked so the floating menu can
    /// swallow the release before the controls it covers react.
    dropdown_clicked: bool,
    pub input_focus: Option<InputFocus>,
    pub input_buffer: String,
    drag: DragState,
    /// Per-tool selection slide (`SelectableButton` moves the selected button
    /// +20 reference px to the right). Animated toward the target each frame.
    tool_offsets: [f32; 6],
    /// E08: the transform gizmo is shown after a click (not a drag) on the
    /// current selection, mirroring `CreatureEditor.Tool.Move` mouse-up.
    gizmo_armed: bool,
    /// `TransformGizmo.currentScaleFactor` (shared by both handles).
    gizmo_scale: f32,
    /// Gizmo rotation in world degrees (`TransformGizmo.transform.rotation`).
    gizmo_angle: f32,
    undo: Vec<CreatureDesign>,
    redo: Vec<CreatureDesign>,
    pub toast: Option<(String, f64)>,
    load_menu: Option<LoadMenu>,
    save_dialog: Option<SaveDialog>,
    pub modified: bool,
    /// Editor camera (E21): zoom factor + pan offset in world units. Defaults
    /// preserve the original framing (`CAMERA_CENTER`, ortho 12.24).
    pub camera_zoom: f32,
    pub camera_offset: Vec2,
    pan_anchor: Option<Vec2>,
    /// SKIN/decoration panel (E07): 42 ordered types from
    /// `DecorationSelectionView`; the selected type is placed on the selected
    /// bone. Sprites come from `skin_components.png` when the extracted
    /// fallback is present; clean checkouts use line-art vector fallbacks.
    pub skin_open: bool,
    pub selected_decoration: i32,
    pub decoration_selection: Option<i32>,
    /// E12 `Editor Actions Menu`: shown only while a decoration is selected.
    pub actions_menu_open: bool,
    pub skin_scroll: f32,
    /// Onboarding (E16): `None` = finished, `Some(step)` = showing step 0..6.
    pub onboarding_step: Option<usize>,
    /// Help (E18) + Credits (E20) overlays.
    pub help_open: bool,
    pub help_tab: usize,
    pub help_scroll: f32,
    pub help_language_open: bool,
    pub help: crate::help::HelpLibrary,
    pub credits_open: bool,
    pub language: crate::localization::Lang,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFocus {
    PopulationSize,
    SimulationTime,
    BatchSize,
    NumberOfLayers,
    NetworkLayerNodes,
    MuscleId,
}

enum DragState {
    None,
    Active(Drag),
}

pub enum EditorEvent {
    None,
    StartSimulation,
    /// `GalleryViewController.Show()` on the editor GALLERY button.
    OpenGallery,
}

/// `CreatureEditor.Update`: the gizmo is hidden for a single joint (scale
/// and rotation do nothing) and for muscle-only selections.
pub(crate) fn selection_can_transform(selection: &[Selection]) -> bool {
    if selection.is_empty() {
        return false;
    }
    let only_muscles = selection
        .iter()
        .all(|s| matches!(s, Selection::Muscle(_)));
    let single_joint = selection.len() == 1 && matches!(selection[0], Selection::Joint(_));
    !only_muscles && !single_joint
}

/// `TransformGizmo.IsPointerOverHandle`: handle lossy scale is `0.5 / zoom`,
/// and the hit radius is twice that (1 world unit at default zoom).
pub(crate) fn gizmo_hit_radius(camera_zoom: f32) -> f32 {
    1.0 / camera_zoom.max(0.01)
}

impl Editor {
    pub fn new() -> Self {
        ensure_default_creatures();
        // OnboardingScreen.Start: show only while Settings.ShowOnboarding is
        // true, then immediately persist false so later launches skip it.
        let show_onboarding = crate::prefs::show_onboarding();
        if show_onboarding {
            crate::prefs::set_show_onboarding(false);
        }
        // EditorStateManager restores the persisted editor/simulation/network
        // settings and the last simulated creature design. On a fresh install
        // the registry is empty, so the asset defaults apply (grid off, empty
        // canvas); a saved EvolutionRust profile restores exactly. The original
        // 4.0.5 registry profile is intentionally left untouched.
        let editor_settings = EditorSettings::decode(&crate::prefs::get_string(
            crate::prefs::keys::EDITOR_SETTINGS,
            "",
        ));
        let sim_settings = match serde_json::from_str::<serde_json::Value>(
            &crate::prefs::get_string(crate::prefs::keys::SIMULATION_SETTINGS, ""),
        ) {
            Ok(v) => SimulationSettings::from_json(&v),
            Err(_) => SimulationSettings::default(),
        };
        let network_settings = match serde_json::from_str::<serde_json::Value>(
            &crate::prefs::get_string(crate::prefs::keys::NETWORK_SETTINGS, ""),
        ) {
            Ok(v) => NeuralNetworkSettings::from_json(&v),
            Err(_) => NeuralNetworkSettings::default(),
        };
        let design = serde_json::from_str::<serde_json::Value>(&crate::prefs::get_string(
            crate::prefs::keys::LAST_CREATURE_DESIGN,
            "",
        ))
        .ok()
        .and_then(|v| CreatureDesign::from_json(&v))
        .unwrap_or_default();
        Self {
            design,
            tool: Tool::Joint,
            selection: Vec::new(),
            hover: None,
            loaded: None,
            sim_settings,
            network_settings,
            grid_enabled: editor_settings.grid_enabled,
            grid_size: editor_settings.grid_size,
            fullscreen: false,
            vibration_filter_enabled: crate::prefs::SimulationPrefs::load()
                .vibration_filter_enabled,
            settings_open: false,
            settings_tab: 0,
            settings_row: 0,
            network_input_layer: 0,
            objective_menu_open: false,
            dropdown_clicked: false,
            input_focus: None,
            input_buffer: String::new(),
            drag: DragState::None,
            tool_offsets: [0.0; 6],
            gizmo_armed: false,
            gizmo_scale: 1.0,
            gizmo_angle: 0.0,
            undo: Vec::new(),
            redo: Vec::new(),
            toast: None,
            load_menu: None,
            save_dialog: None,
            modified: false,
            camera_zoom: 1.0,
            camera_offset: Vec2::ZERO,
            pan_anchor: None,
            skin_open: false,
            selected_decoration: 0,
            decoration_selection: None,
            actions_menu_open: false,
            skin_scroll: 0.0,
            // First launch shows the 6-step onboarding; any key/click path can
            // skip it and it never blocks the editor canvas.
            onboarding_step: if show_onboarding { Some(0) } else { None },
            help_open: false,
            help_tab: 0,
            help_scroll: 0.0,
            help_language_open: false,
            help: crate::help::HelpLibrary::fallback(),
            credits_open: false,
            // Settings.Language defaults to "en"; the help dropdown persists
            // the selected id in LANGUAGE_KEY.
            language: crate::localization::Lang::from_code(&crate::prefs::get_string(
                crate::prefs::keys::LANGUAGE,
                "en",
            ))
            .unwrap_or(crate::localization::Lang::En),
        }
    }

    fn clear_selection(&mut self) {
        self.selection.clear();
        self.gizmo_armed = false;
    }

    fn select_only(&mut self, selection: Option<Selection>) {
        self.selection.clear();
        if let Some(item) = selection {
            self.selection.push(item);
        }
        self.gizmo_armed = false;
    }

    /// Unity shows the advanced body settings only for a single selection.
    fn selected_one(&self) -> Option<Selection> {
        if self.selection.len() == 1 {
            Some(self.selection[0])
        } else {
            None
        }
    }

    fn is_selected(&self, item: Selection) -> bool {
        self.selection.contains(&item)
    }

    /// `CreatureEditor.Update`: the gizmo is hidden for a single joint (scale
    /// and rotation do nothing) and for muscle-only selections.
    fn selection_can_transform(&self) -> bool {
        selection_can_transform(&self.selection)
    }

    fn gizmo_center(&self) -> Option<Vec2> {
        selection_center(&self.design, &self.selection)
    }

    pub fn set_design(&mut self, design: CreatureDesign, loaded: Option<LoadedSimulation>) {
        self.push_undo();
        self.design = design;
        self.loaded = loaded;
        self.clear_selection();
        self.modified = true;
    }

    /// Build the running-scene configuration from the current editor state.
    pub fn simulation_config(&self) -> SimulationConfig {
        let loaded = self.loaded.clone();
        // The settings panel always edits `sim_settings` (and loading a
        // simulation copies its settings into it), so use that live copy
        // rather than the snapshot taken when the file was loaded. Otherwise
        // toggles changed after returning to the editor would be ignored.
        let settings = self.sim_settings;
        let scene = match loaded.as_ref() {
            Some(l) if l.settings.objective == settings.objective => l.scene.clone(),
            _ => crate::data::scene::default_scene(settings.objective),
        };
        SimulationConfig {
            design: self.design.clone(),
            scene,
            settings,
            network_settings: loaded
                .as_ref()
                .map(|l| l.network_settings.clone())
                .unwrap_or_else(|| self.network_settings.clone()),
            chromosomes: loaded
                .as_ref()
                .map(|l| l.chromosomes.clone())
                .unwrap_or_default(),
            best_creatures: loaded
                .as_ref()
                .map(|l| l.best_creatures.clone())
                .unwrap_or_default(),
            start_generation: loaded
                .as_ref()
                .map(|l| l.start_generation)
                .unwrap_or(1)
                .max(1),
            last_v2_simulated_generation: loaded
                .as_ref()
                .map(|l| l.last_v2_simulated_generation)
                .unwrap_or(0),
            save_path: loaded.as_ref().and_then(|l| l.save_path.clone()),
        }
    }

    fn push_undo(&mut self) {
        self.undo.push(self.design.clone());
        if self.undo.len() > 100 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    fn undo(&mut self) {
        if let Some(prev) = self.undo.pop() {
            self.redo.push(self.design.clone());
            self.design = prev;
            self.clear_selection();
            self.loaded = None;
            self.modified = true;
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(self.design.clone());
            self.design = next;
            self.clear_selection();
            self.loaded = None;
            self.modified = true;
        }
    }

    pub fn toast(&mut self, message: impl Into<String>) {
        self.toast = Some((message.into(), 2.0));
    }

    fn ppu(&self) -> f32 {
        screen_height() / (2.0 * CAMERA_ORTHO) * self.camera_zoom
    }

    fn camera_center(&self) -> Vec2 {
        CAMERA_CENTER + self.camera_offset
    }

    fn world_to_screen(&self, p: Vec2) -> Vec2 {
        let ppu = self.ppu();
        let c = self.camera_center();
        Vec2::new(
            screen_width() * 0.5 + (p.x - c.x) * ppu,
            screen_height() * 0.5 - (p.y - c.y) * ppu,
        )
    }

    fn screen_to_world(&self, p: Vec2) -> Vec2 {
        let ppu = self.ppu();
        let c = self.camera_center();
        Vec2::new(
            c.x + (p.x - screen_width() * 0.5) / ppu,
            c.y - (p.y - screen_height() * 0.5) / ppu,
        )
    }

    /// Grid.ClosestPointOnGrid: the grid object sits at (0, 12.6) and spans
    /// 120x120, so vertical lines are multiples of the grid size and horizontal
    /// lines are 12.6 plus multiples. The phase must not follow the camera.
    fn snap_to_grid(&self, p: Vec2) -> Vec2 {
        grid_snap(p, self.grid_size)
    }

    fn bone_center(&self, bone: &BoneData) -> Option<Vec2> {
        bone_center_in(&self.design, bone)
    }

    fn muscle_center(&self, m: &MuscleData) -> Option<(Vec2, Vec2)> {
        let a = self.design.find_bone(m.start_bone_id)?;
        let b = self.design.find_bone(m.end_bone_id)?;
        Some((self.bone_center(a)?, self.bone_center(b)?))
    }

    fn nearest_joint(&self, p: Vec2, max_dist: f32) -> Option<&JointData> {
        nearest_joint_in(&self.design, p, max_dist)
    }

    fn nearest_bone(&self, p: Vec2, max_dist: f32) -> Option<&BoneData> {
        nearest_bone_in(&self.design, p, max_dist)
    }

    fn nearest_component(&self, p: Vec2) -> Option<Selection> {
        nearest_component_in(&self.design, p)
    }

    fn delete_joint(&mut self, id: i32) {
        let bone_ids: Vec<i32> = self
            .design
            .bones
            .iter()
            .filter(|b| b.start_joint_id == id || b.end_joint_id == id)
            .map(|b| b.id)
            .collect();
        for bid in bone_ids {
            self.delete_bone(bid);
        }
        self.design.joints.retain(|j| j.id != id);
    }

    fn delete_bone(&mut self, id: i32) {
        self.design.bones.retain(|b| b.id != id);
        self.design
            .muscles
            .retain(|m| m.start_bone_id != id && m.end_bone_id != id);
    }

    fn delete_selection(&mut self) {
        let selection = self.selection.clone();
        for item in selection {
            match item {
                Selection::Joint(id) => self.delete_joint(id),
                Selection::Bone(id) => self.delete_bone(id),
                Selection::Muscle(id) => self.design.muscles.retain(|m| m.id != id),
            }
        }
        self.clear_selection();
        self.loaded = None;
        self.modified = true;
    }

    /// `CreatureEditor.SaveCurrentDesign(name)`: the name is assigned to the
    /// design and the save file is written with overwrite semantics.
    /// `CreatureSerializer.SaveCreatureDesign` strips a trailing `.creat`
    /// before building the filename.
    fn save_as(&mut self, name: &str) {
        self.save_as_in(&local_save_dir().join("CreatureSaves"), name);
    }

    fn save_as_in(&mut self, dir: &Path, name: &str) {
        let mut design = self.design.clone();
        design.name = name.to_string();
        if save_creature_design_to(dir, &mut design).is_some() {
            self.design = design;
            self.modified = false;
        }
    }

    fn open_save_dialog(&mut self) {
        self.save_dialog = Some(SaveDialog {
            buffer: self.design.name.clone(),
            error: None,
        });
    }

    fn open_load_menu(&mut self, kind: MenuKind) {
        self.load_menu = Some(LoadMenu {
            kind,
            entries: load_menu_entries(kind),
            selected: 0,
            search: String::new(),
            scroll: 0.0,
            scroll_drag: None,
            rename: None,
            delete_open: false,
        });
    }

    fn focus_input(&mut self, focus: InputFocus) {
        self.input_focus = Some(focus);
        self.input_buffer = match focus {
            InputFocus::PopulationSize => self.sim_settings.population_size.to_string(),
            InputFocus::SimulationTime => self.sim_settings.simulation_time.to_string(),
            InputFocus::BatchSize => self.sim_settings.batch_size.to_string(),
            InputFocus::NumberOfLayers => {
                (self.network_settings.nodes_per_intermediate_layer.len() + 2).to_string()
            }
            InputFocus::NetworkLayerNodes => self
                .network_settings
                .nodes_per_intermediate_layer
                .get(self.network_input_layer)
                .copied()
                .unwrap_or(10)
                .to_string(),
            InputFocus::MuscleId => match self.selected_one() {
                Some(Selection::Muscle(id)) => self
                    .design
                    .muscles
                    .iter()
                    .find(|m| m.id == id)
                    .map(|m| m.user_id.clone())
                    .unwrap_or_default(),
                _ => String::new(),
            },
        };
    }

    fn apply_input_buffer(&mut self) {
        let focus = match self.input_focus {
            Some(f) => f,
            None => return,
        };
        let before_sim = self.sim_settings;
        let before_net = self.network_settings.clone();
        match focus {
            InputFocus::PopulationSize => {
                if let Ok(v) = self.input_buffer.parse::<i32>() {
                    self.sim_settings.population_size = v.clamp(2, 10_000);
                    self.sim_settings.batch_size = self
                        .sim_settings
                        .batch_size
                        .clamp(1, self.sim_settings.population_size);
                }
            }
            InputFocus::SimulationTime => {
                if let Ok(v) = self.input_buffer.parse::<i32>() {
                    self.sim_settings.simulation_time = v.clamp(1, 100_000);
                }
            }
            InputFocus::BatchSize => {
                if let Ok(v) = self.input_buffer.parse::<i32>() {
                    self.sim_settings.batch_size = v.clamp(1, self.sim_settings.population_size);
                }
            }
            InputFocus::NumberOfLayers => {
                if let Ok(v) = self.input_buffer.parse::<i32>() {
                    let total = v.clamp(3, NeuralNetworkSettings::MAX_LAYERS as i32) as usize;
                    let intermediate = total - 2;
                    while self.network_settings.nodes_per_intermediate_layer.len() > intermediate {
                        self.network_settings.nodes_per_intermediate_layer.pop();
                    }
                    while self.network_settings.nodes_per_intermediate_layer.len() < intermediate {
                        let last = self
                            .network_settings
                            .nodes_per_intermediate_layer
                            .last()
                            .copied()
                            .unwrap_or(10);
                        self.network_settings.nodes_per_intermediate_layer.push(last);
                    }
                }
            }
            InputFocus::NetworkLayerNodes => {
                if let Ok(v) = self.input_buffer.parse::<i32>() {
                    if let Some(n) = self
                        .network_settings
                        .nodes_per_intermediate_layer
                        .get_mut(self.network_input_layer)
                    {
                        *n = v.clamp(1, NeuralNetworkSettings::MAX_NODES_PER_LAYER);
                    }
                }
            }
            InputFocus::MuscleId => {
                if let Some(Selection::Muscle(id)) = self.selected_one() {
                    if let Some(m) = self.design.muscles.iter_mut().find(|m| m.id == id) {
                        m.user_id = clamp_muscle_user_id(&self.input_buffer);
                        self.modified = true;
                    }
                }
            }
        }
        // `EditorStateManager` setters persist after every change; the
        // settings inputs in SettingsManager write through on each keystroke.
        if self.sim_settings != before_sim {
            self.persist_sim_settings();
        }
        if self.network_settings != before_net {
            self.persist_network_settings();
        }
    }

    fn current_editor_settings(&self) -> EditorSettings {
        EditorSettings {
            grid_enabled: self.grid_enabled,
            grid_size: self.grid_size,
        }
    }

    fn persist_editor_settings(&self) {
        crate::prefs::set_string(
            crate::prefs::keys::EDITOR_SETTINGS,
            &self.current_editor_settings().encode(),
        );
    }

    fn persist_sim_settings(&self) {
        crate::prefs::set_string(
            crate::prefs::keys::SIMULATION_SETTINGS,
            &self.sim_settings.to_json().to_string(),
        );
    }

    fn persist_network_settings(&self) {
        crate::prefs::set_string(
            crate::prefs::keys::NETWORK_SETTINGS,
            &self.network_settings.to_json().to_string(),
        );
    }

    /// `CreatureEditor.StartSimulation`: the design is remembered only when a
    /// simulation starts (and when a simulation file is loaded).
    pub fn persist_last_design(&self) {
        crate::prefs::set_string(
            crate::prefs::keys::LAST_CREATURE_DESIGN,
            &self.design.to_json().to_string(),
        );
    }

    /// Persist the settings that the editor and pause screens share.
    pub fn persist_settings(&self) {
        self.persist_sim_settings();
        self.persist_network_settings();
    }

    fn update_text_input(&mut self) {
        if self.input_focus.is_none() {
            return;
        }
        let is_muscle_id = self.input_focus == Some(InputFocus::MuscleId);
        while let Some(c) = get_char_pressed() {
            if c.is_control() {
                continue;
            }
            if is_muscle_id || c.is_ascii_digit() {
                if self.input_buffer.len() < 1000 {
                    self.input_buffer.push(c);
                    self.apply_input_buffer();
                    if is_muscle_id {
                        // Commit live so the editor reflects the shared id.
                        self.apply_input_buffer();
                    }
                }
            }
        }
        if is_key_pressed(KeyCode::Backspace) {
            self.input_buffer.pop();
            self.apply_input_buffer();
        }
        if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::Escape) {
            self.apply_input_buffer();
            self.input_focus = None;
        }
    }

    pub fn update(&mut self, ui: &mut Ui, dt: f32) -> EditorEvent {
        self.dropdown_clicked = false;
        if let Some((_, ttl)) = &mut self.toast {
            *ttl -= dt as f64;
            if *ttl <= 0.0 {
                self.toast = None;
            }
        }
        // `SelectableButton.SmoothMove`: Vector3.Slerp(current, target, 0.5)
        // every frame with a 0.2-canvas-unit snap (0.383 design units). The
        // 20 px SelectionOffset is authored against a 1920-wide screen, so it
        // maps to `20 * virtualWidth / 1920` design units.
        // SelectableButton.SelectionOffset is authored as 20 px on the
        // 1920-wide reference; the editor's design canvas is 1600, so the
        // slide is a fixed 16.667 design units at every window size.
        let tool_slide = 20.0 * 1600.0 / 1920.0;
        let tools = Tool::all();
        for (index, offset) in self.tool_offsets.iter_mut().enumerate() {
            let target = if tools[index] == self.tool {
                tool_slide
            } else {
                0.0
            };
            *offset += (target - *offset) * 0.5;
            if (target - *offset).abs() < 0.383 {
                *offset = target;
            }
        }
        if self.onboarding_step.is_some() {
            self.update_onboarding(ui);
            return EditorEvent::None;
        }
        // Floating overlays consume all input before the editor chrome. They
        // sit above the immediate-mode toolbar, so no button behind them may
        // react (HelpViewController's full-screen canvas does the same).
        if self.help_open {
            if is_key_pressed(KeyCode::Escape) {
                if self.help_language_open {
                    self.help_language_open = false;
                } else {
                    self.help_open = false;
                }
            } else {
                let clicked = is_mouse_button_released(MouseButton::Left);
                if clicked && ui.hit(30.0, 830.0, 89.0, 50.0) {
                    self.help_open = false;
                    self.help_language_open = false;
                }
                if clicked && ui.hit(30.0, 44.0, 165.0, 45.0) {
                    self.help_language_open = !self.help_language_open;
                }
                if self.help_language_open {
                    let mut over_row = false;
                    for (slot, lang) in crate::localization::HELP_LANGUAGES.iter().enumerate() {
                        let y = 89.0 + slot as f32 * 45.0;
                        if ui.hit(30.0, y, 165.0, 45.0) {
                            over_row = true;
                            if clicked {
                                self.language = *lang;
                                crate::prefs::set_string(crate::prefs::keys::LANGUAGE, lang.code());
                                self.help_tab = 0;
                                self.help_scroll = 0.0;
                                self.help_language_open = false;
                            }
                        }
                    }
                    // Unity's Dropdown closes when clicking outside it.
                    if clicked && !over_row && !ui.hit(30.0, 44.0, 165.0, 45.0) {
                        self.help_language_open = false;
                    }
                } else {
                    let count = self.help.pages(self.language).len();
                    for i in 0..count {
                        let y = 160.0 + i as f32 * 40.0;
                        if clicked && ui.hit(30.0, y, 165.0, 30.0) {
                            self.help_tab = i;
                            self.help_scroll = 0.0;
                        }
                    }
                }
                let (_, wheel) = mouse_wheel();
                if wheel != 0.0 && ui.hit(205.0, 44.0, 1335.0, 856.0) {
                    self.help_scroll = (self.help_scroll - wheel * 0.5).max(0.0);
                }
                let pages = self.help.pages(self.language);
                if let Some(page) = pages.get(self.help_tab.min(pages.len().saturating_sub(1))) {
                    let russian = self.language == crate::localization::Lang::Ru;
                    let (_, height) = layout_help_page(ui, &page.text, russian);
                    self.help_scroll = self.help_scroll.min((height - HELP_VIEW_H).max(0.0));
                }
            }
            return EditorEvent::None;
        }
        if self.credits_open {
            if is_key_pressed(KeyCode::Escape)
                || (ui.hit(500.0, 250.0, 600.0, 400.0) == false
                    && is_mouse_button_released(MouseButton::Left))
            {
                self.credits_open = false;
            }
            return EditorEvent::None;
        }

        self.update_text_input();
        let typing = self.input_focus.is_some()
            || self.load_menu.is_some()
            || self.save_dialog.is_some();
        // Keyboard shortcuts are read with is_key_pressed; their character
        // events must not stay queued and leak into the next text field
        // (the original clears Input.inputString every frame).
        if !typing {
            while get_char_pressed().is_some() {}
        }
        if !typing && !self.settings_open {
            for key in [
                KeyCode::J,
                KeyCode::B,
                KeyCode::V,
                KeyCode::M,
                KeyCode::S,
                KeyCode::D,
            ] {
                if is_key_pressed(key) {
                    if let Some(tool) = tool_shortcut(key) {
                        self.tool = tool;
                    }
                }
            }
            // E starts the simulation, exactly like the original shortcut.
            if is_key_pressed(KeyCode::E) {
                return EditorEvent::StartSimulation;
            }
        }
        let ctrl = is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl);
        let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        if !typing && !self.settings_open && ctrl && is_key_pressed(KeyCode::Z) {
            if shift {
                self.redo();
            } else {
                self.undo();
            }
        }
        if !typing && !self.settings_open && ctrl && is_key_pressed(KeyCode::Y) {
            self.redo();
        }
        if !typing
            && !self.settings_open
            && (is_key_pressed(KeyCode::Delete) || is_key_pressed(KeyCode::Backspace))
        {
            self.delete_selection();
        }
        if is_key_pressed(KeyCode::Escape) && !typing {
            // CreatureEditor.Update: Escape only deselects the current tool
            // selection. It does not close editor panels or dialogs.
            self.clear_selection();
            self.drag = DragState::None;
        }

        if self.settings_open {
            return self.update_settings(ui);
        }
        if let Some(dialog) = &mut self.save_dialog {
            let _ = dialog;
            return self.update_save_dialog(ui);
        }
        if self.load_menu.is_some() {
            return self.update_load_menu(ui);
        }

        let mut event = EditorEvent::None;

        // Top bar ---------------------------------------------------------
        // The left action is pinned to the top-left; SAVE/name/CLEAR form a
        // centre group, and the simulation controls are pinned to the right
        // (EditorScene RectTransforms and the 1200x900 original capture).
        let cx = ui.center_x(0.0);
        let rx = ui.right(0.0);
        // Measured from the 1200x900 reference: SIMULATIONS 21..247,
        // SAVE 362..474, name 477..723, CLEAR 726..838, all clipped at the
        // top with their bottom border at y=81..82.
        if ui.nav_button("SIMULATIONS", 21.0, -18.0, 226.0, 101.0) {
            self.open_load_menu(MenuKind::Simulations);
        }
        if ui.button("SAVE", 562.0 + cx, -18.0, 112.0, 101.0, false) {
            self.open_save_dialog();
        }
        // The name button is the CreatureFileManager trigger; draw its frame
        // before the label so the name sits on top.
        if ui.button("", 677.0 + cx, -18.0, 246.0, 101.0, false) {
            self.open_load_menu(MenuKind::Creatures);
        }
        let name = if self.design.name.is_empty() {
            "UNNAMED".to_string()
        } else {
            self.design.name.to_uppercase()
        };
        ui.centered_heading(
            &name[..name.len().min(20)],
            800.0 + cx,
            54.0,
            40.0,
            crate::ui::TEAL_TEXT,
        );
        // Creature Label: legacy UI Text "Creature", BebasNeue 8 pt on the
        // 470-unit canvas (15.3 px at 900 high), pale teal.
        ui.centered_heading(
            "CREATURE",
            800.0 + cx,
            73.0,
            15.3,
            Color::new(0.62, 0.68, 0.70, 1.0),
        );
        if ui.button("CLEAR", 926.0 + cx, -18.0, 112.0, 101.0, false) {
            if !self.design.is_empty() || !self.design.bones.is_empty() {
                self.push_undo();
                self.design = CreatureDesign::default();
                self.loaded = None;
                self.sim_settings.objective = Objective::Running;
                self.persist_sim_settings();
                self.clear_selection();
                self.modified = true;
            }
        }

        if let Some(sel) = self.selected_one() {
            self.body_settings_panel(ui, sel);
        } else {
        ui.heading("POPULATION", 1347.0 + rx, 56.0, 33.0, INK);
        let pop_focus = self.input_focus == Some(InputFocus::PopulationSize);
        let pop_text = if pop_focus {
            self.input_buffer.clone()
        } else {
            self.sim_settings.population_size.to_string()
        };
        ui.text_input(1487.0 + rx, 29.0, 92.0, 40.0, &pop_text, pop_focus, true);
        if ui.hit(1487.0 + rx, 29.0, 92.0, 40.0) && is_mouse_button_pressed(MouseButton::Left) {
            self.focus_input(InputFocus::PopulationSize);
        }

        ui.heading("SECONDS PER GENERATION", 1210.0 + rx, 128.0, 33.0, INK);
        let sec_focus = self.input_focus == Some(InputFocus::SimulationTime);
        let sec_text = if sec_focus {
            self.input_buffer.clone()
        } else {
            self.sim_settings.simulation_time.to_string()
        };
        ui.text_input(1487.0 + rx, 96.0, 92.0, 40.0, &sec_text, sec_focus, true);
        if ui.hit(1487.0 + rx, 96.0, 92.0, 40.0) && is_mouse_button_pressed(MouseButton::Left) {
            self.focus_input(InputFocus::SimulationTime);
        }

        // Measured from the 1600x900 capture: 66 px high caption with a 33 px
        // Bebas label right-aligned at x=1544 and a flat 24x9 chevron.
        let run_rect = ui.rect(1300.0 + rx, 168.0, 279.0, 66.0);
        draw_rectangle_rounded(run_rect, 0.12, 8, BUTTON_FILL);
        draw_rectangle_rounded_lines(run_rect, 0.12, 8, 1.2, BUTTON_BORDER);
        ui.right_heading(
            self.sim_settings.objective.name().to_uppercase().as_str(),
            1546.0 + rx,
            214.0,
            35.0,
            INK,
        );
        // Dropdown chevron (182 grey in the reference).
        for (x1, y1, x2, y2) in [
            (1317.0, 201.0, 1327.0, 209.0),
            (1327.0, 209.0, 1338.0, 201.0),
        ] {
            draw_line(
                (x1 + rx) * ui.sx,
                y1 * ui.sy,
                (x2 + rx) * ui.sx,
                y2 * ui.sy,
                2.2,
                Color::new(182.0 / 255.0, 182.0 / 255.0, 182.0 / 255.0, 1.0),
            );
        }
        if ui.hit(1300.0 + rx, 168.0, 279.0, 66.0) && is_mouse_button_released(MouseButton::Left) {
            self.objective_menu_open = !self.objective_menu_open;
        }
        if self.objective_menu_open {
            let objectives = [
                Objective::Running,
                Objective::Jumping,
                Objective::ObstacleJump,
                Objective::Climbing,
                Objective::Flying,
            ];
            let in_panel = ui.hit(1300.0 + rx, 234.0, 279.0, 250.0);
            if is_mouse_button_released(MouseButton::Left) {
                // Unity's Dropdown blocker closes on an outside click and
                // swallows the release; rows are handled before the chrome.
                if !in_panel && !ui.hit(1300.0 + rx, 168.0, 279.0, 66.0) {
                    self.objective_menu_open = false;
                    self.dropdown_clicked = true;
                } else if in_panel {
                    self.dropdown_clicked = true;
                    for (i, o) in objectives.iter().enumerate() {
                        let y = 234.0 + i as f32 * 48.0;
                        if ui.hit(1300.0 + rx, y, 279.0, 48.0) {
                            self.sim_settings.objective = *o;
                            self.persist_sim_settings();
                            self.objective_menu_open = false;
                            self.loaded = None;
                            break;
                        }
                    }
                }
            }
        }
        // The list is painted in render_overlays so it covers the help and
        // settings buttons; those must not react beneath it.
        let dropdown_covers = self.dropdown_clicked
            || (self.objective_menu_open && ui.hit(1300.0 + rx, 234.0, 279.0, 250.0));

        // Both 36x36 UISprite buttons scale to 66 px in the 900-high canvas.
        // The help glyph is the 2048px question_mark texture, aspect-fitted
        // into the button and tinted #3A3B3D; the gear's 128px texture is
        // drawn at its native aspect with the button's 0.776 alpha.
        let help_rect = ui.rect(1425.0 + rx, 263.5, 65.0, 65.0);
        draw_rectangle_rounded(help_rect, 0.16, 10, BUTTON_FILL);
        draw_rectangle_rounded_lines(help_rect, 0.16, 10, 1.4, Color::new(0.38, 0.38, 0.38, 1.0));
        if ui.question_icon.is_some() {
            ui.texture_icon(
                &ui.question_icon,
                1429.7 + rx,
                268.4,
                56.5,
                56.5,
                Color::new(0.2275, 0.2314, 0.2392, 1.0),
                false,
            );
        } else {
            let size = 44.0;
            let tw = ui.heading_width("?", size);
            ui.heading(
                "?",
                1425.0 + (65.0 - tw) * 0.5 + rx,
                263.5 + 32.5 + size * 0.36,
                size,
                INK,
            );
        }
        if !dropdown_covers
            && ui.hit(1425.0 + rx, 263.5, 65.0, 65.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.help_open = true;
            self.help_tab = 0;
            self.help_scroll = 0.0;
            self.help_language_open = false;
        }
        let set_rect = ui.rect(1514.0 + rx, 263.5, 65.0, 65.0);
        draw_rectangle_rounded(set_rect, 0.16, 10, BUTTON_FILL);
        draw_rectangle_rounded_lines(set_rect, 0.16, 10, 1.4, Color::new(0.38, 0.38, 0.38, 1.0));
        if ui.settings_icon.is_some() {
            ui.texture_icon(
                &ui.settings_icon,
                1518.5 + rx,
                270.0,
                55.0,
                55.0,
                Color::new(1.0, 1.0, 1.0, 0.776),
                false,
            );
        } else {
            let cx = ui.px(1546.5 + rx);
            let cy = ui.py(296.0);
            let r = 16.0 * ui.sx.min(ui.sy);
            draw_circle(cx, cy, r, INK);
            draw_circle(cx, cy, r * 0.42, BUTTON_FILL);
        }
        if !dropdown_covers
            && ui.hit(1514.0 + rx, 263.5, 65.0, 65.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.settings_open = true;
            self.settings_tab = 0;
            self.settings_row = 0;
            self.objective_menu_open = false;
        }
        }

        // Side tools ------------------------------------------------------
        if self.skin_open {
            // Original skin mode replaces the tool list with the docked grid
            // and swaps SKIN for a BACK button in the same rect.
            if ui.button_with_size("BACK", 21.0, 806.0, 131.0, 73.0, 30.0, false) {
                self.skin_open = false;
            }
        } else {
            // Measured from the 1200x900 reference: visible border
            // 21..216 x 87 high, tops 174/272/368/463/560/660. The selected
            // tool slides right by the authored 20/1920 offset.
            const TOOL_CENTERS: [f32; 6] =
                [217.5, 315.5, 410.5, 506.5, 604.5, 704.5];
            for (index, tool) in Tool::all().iter().enumerate() {
                let active = self.tool == *tool;
                let cy = ui.center_y(TOOL_CENTERS[index]);
                let clicked = ui.tool_button(
                    tool.label(),
                    21.0 + self.tool_offsets[index],
                    cy - 43.5,
                    195.0,
                    87.0,
                    active,
                );
                if clicked {
                    self.tool = *tool;
                    self.drag = DragState::None;
                    self.gizmo_armed = false;
                    // CreatureEditor.OnToolChanged: construction tools clear
                    // the selection; Delete immediately deletes it; Move and
                    // Select preserve it (so a gizmo can be used).
                    if matches!(*tool, Tool::Joint | Tool::Bone | Tool::Muscle) {
                        self.clear_selection();
                    }
                    if *tool == Tool::Delete && !self.selection.is_empty() {
                        self.push_undo();
                        self.delete_selection();
                    }
                }
            }
            if ui.button_with_size("SKIN", 21.0, 806.0, 131.0, 73.0, 30.0, false) {
                self.skin_open = true;
                // Do not let the same release reach update_skin_panel below,
                // where a click outside the grid would close it immediately.
                return event;
            }
        }
        // HELP (?) and CREDITS buttons beside the objective dropdown (E18/E20).
        // The original shows tooltips; here they open real overlays.

        // Undo / redo -----------------------------------------------------
        let by = ui.bottom(0.0);
        for (i, enabled) in [self.undo.len() > 0, self.redo.len() > 0].iter().enumerate() {
            // Reference: 73x73 at x=515/611, y=806..878 (1200x900).
            let x = 715.0 + cx + i as f32 * 96.0;
            let y = 806.0 + by;
            let r = ui.rect(x, y, 73.0, 73.0);
            // Enabled undo keeps the normal 245 fill; the disabled redo uses
            // the 0.9224 ColorTint multiplier (226).
            draw_rectangle_rounded(
                r,
                0.16,
                8,
                if *enabled {
                    BUTTON_FILL
                } else {
                    Color::new(0.886, 0.886, 0.886, 1.0)
                },
            );
            draw_rectangle_rounded_lines(
                r,
                0.16,
                8,
                1.2,
                if *enabled { BUTTON_BORDER } else { BORDER },
            );
            ui.texture_icon(
                &ui.undo_icon,
                x + 13.0,
                y + 12.0,
                47.0,
                47.0,
                if *enabled {
                    Color::new(0.23, 0.23, 0.23, 1.0)
                } else {
                    Color::new(0.56, 0.56, 0.56, 1.0)
                },
                i == 1,
            );
            if *enabled
                && ui.hit(x, y, 73.0, 73.0)
                && is_mouse_button_released(MouseButton::Left)
            {
                if i == 0 {
                    self.undo();
                } else {
                    self.redo();
                }
            }
        }

        // Editor Actions Menu (E12): the original exposes Bring Forward /
        // Send Backward only while a decoration is selected.
        if self.decoration_selection.is_some() {
            let ax = 912.0 + cx;
            let ay = 802.0 + by;
            let button = ui.rect(ax, ay, 140.0, 62.0);
            draw_rectangle_rounded(button, 0.16, 8, Color::new(0.886, 0.886, 0.886, 1.0));
            let label = "ACTIONS";
            let lw = ui.heading_width(label, 26.0);
            ui.heading(label, ax + 70.0 - lw * 0.5, ay + 40.0, 26.0, INK);
            if ui.hit(ax, ay, 140.0, 62.0)
                && is_mouse_button_released(MouseButton::Left)
            {
                self.actions_menu_open = !self.actions_menu_open;
            }
            if self.actions_menu_open {
                draw_rectangle_rounded(
                    Rect::new(660.0 + cx, 700.0 + by, 420.0, 78.0),
                    0.1,
                    8,
                    Color::new(0.957, 0.957, 0.957, 1.0),
                );
                for (label, x, delta) in
                    [("BRING FORWARD", 670.0, 1), ("SEND BACKWARD", 870.0, -1)]
                {
                    let x = x + cx;
                    let y = 714.0 + by;
                    let hovered = ui.hit(x, y, 190.0, 50.0);
                    draw_rectangle_rounded(
                        Rect::new(x, y, 190.0, 50.0),
                        0.16,
                        6,
                        if hovered {
                            Color::new(0.82, 0.82, 0.82, 1.0)
                        } else {
                            Color::new(0.886, 0.886, 0.886, 1.0)
                        },
                    );
                    let lw = ui.heading_width(label, 22.0);
                    ui.heading(label, x + 95.0 - lw * 0.5, y + 33.0, 22.0, INK);
                    if hovered && is_mouse_button_released(MouseButton::Left) {
                        self.reorder_selected_decoration(delta);
                        self.actions_menu_open = false;
                    }
                }
            }
        } else {
            self.actions_menu_open = false;
        }

        // Gallery / evolve ------------------------------------------------
        // Reference: gallery frame 990..1179 x 591..727; its icon and title
        // keep their authored positions inside the taller frame.
        if ui.button("", 1390.0 + rx, 591.0 + by, 188.0, 136.0, false) {
            event = EditorEvent::OpenGallery;
        }
        // The gallery icon is a 5x2 grid of outlined cells in the reference.
        for row in 0..2 {
            for col in 0..5 {
                let cell = ui.rect(
                    1426.0 + rx + col as f32 * 23.0,
                    614.0 + by + row as f32 * 24.0,
                    19.0,
                    19.0,
                );
                draw_rectangle_rounded(cell, 0.25, 6, Color::new(0.86, 0.86, 0.86, 1.0));
                draw_rectangle_rounded_lines(cell, 0.25, 6, 2.0, crate::ui::TEAL);
            }
        }
        ui.centered_heading("GALLERY", 1484.0 + rx, 708.0 + by, 47.0, crate::ui::TEAL);

        let evolve_rect = ui.rect(1390.0 + rx, 746.0 + by, 188.0, 136.0);
        draw_rectangle_rounded(evolve_rect, 0.12, 8, TEAL);
        ui.texture_icon(&ui.brain_icon, 1441.0 + rx, 744.0 + by, 112.0, 112.0, WHITE, false);
        ui.centered_heading("EVOLVE", 1484.0 + rx, 872.0 + by, 48.0, WHITE);
        if ui.hit(1390.0 + rx, 746.0 + by, 188.0, 136.0) && is_mouse_button_released(MouseButton::Left) {
            if self.design.joints.len() >= 2
                && !self.design.bones.is_empty()
                && !self.design.muscles.is_empty()
            {
                event = EditorEvent::StartSimulation;
            } else {
                self.toast("ADD JOINTS, BONES AND MUSCLES");
            }
        }

        if self.skin_open {
            // Language row + close live at the panel bottom.
            if is_key_pressed(KeyCode::Escape) {
                self.skin_open = false;
                return event;
            }
            self.update_skin_panel(ui);
            // Still allow world hover behind the panel; clicks are consumed.
            return event;
        }

        // Editor camera zoom/pan (E21): wheel zooms 0.5x-3x around the cursor,
        // middle- or right-drag pans, +/- keys nudge zoom. Bounds keep the
        // origin creature visible (offset clamped to +/-40 world units).
        let over_ui_chrome = ui.hit(20.0, 0.0, 230.0, 100.0)
            || ui.hit(520.0 + cx, 0.0, 540.0, 100.0)
            || ui.hit(1200.0 + rx, 0.0, 400.0, 340.0)
            || ui.hit(0.0, 160.0, 230.0, 710.0)
            || ui.hit(1380.0 + rx, 580.0 + by, 220.0, 300.0)
            || ui.hit(700.0 + cx, 790.0 + by, 200.0, 90.0)
            // The advanced body panel includes its colour swatch below the
            // sliders; clicks there must not reach the canvas (CreatureEditor
            // checks isPointerOverUI before world actions).
            || (self.selected_one().is_some() && ui.hit(1240.0 + rx, 0.0, 360.0, 560.0))
            // The open objective dropdown extends below the top-right chrome.
            || (self.objective_menu_open && ui.hit(1300.0 + rx, 234.0, 279.0, 250.0))
            // Editor Actions menu (Bring Forward / Send Backward).
            || (self.actions_menu_open && ui.hit(660.0 + cx, 700.0 + by, 420.0, 78.0));
        {
            let (_, wheel) = mouse_wheel();
            if wheel != 0.0 && !over_ui_chrome {
                let new_zoom = zoom_step(self.camera_zoom, wheel);
                if new_zoom != self.camera_zoom {
                    let physical =
                        Vec2::new(ui.mouse.x * ui_scale_x(), ui.mouse.y * ui_scale_y());
                    let ppu_before = self.ppu();
                    let ppu_after = screen_height() / (2.0 * CAMERA_ORTHO) * new_zoom;
                    self.camera_offset = clamp_camera_offset(zoom_anchor_offset(
                        self.camera_offset,
                        physical,
                        Vec2::new(screen_width(), screen_height()),
                        ppu_before,
                        ppu_after,
                    ));
                    self.camera_zoom = new_zoom;
                }
            }
            if is_key_pressed(KeyCode::Equal) || is_key_pressed(KeyCode::KpAdd) {
                self.camera_zoom = zoom_step(self.camera_zoom, WHEEL_NOTCH);
            }
            if is_key_pressed(KeyCode::Minus) || is_key_pressed(KeyCode::KpSubtract) {
                self.camera_zoom = zoom_step(self.camera_zoom, -WHEEL_NOTCH);
            }
            if is_key_pressed(KeyCode::Key0) && (is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl)) {
                self.camera_zoom = 1.0;
                self.camera_offset = Vec2::ZERO;
            }
            let panning_button = is_mouse_button_down(MouseButton::Middle)
                || is_mouse_button_down(MouseButton::Right);
            if panning_button {
                let m = Vec2::new(ui.mouse.x, ui.mouse.y);
                if let Some(anchor) = self.pan_anchor {
                    let delta_px = m - anchor;
                    // Screen px -> world units at current zoom.
                    let ppu = self.ppu();
                    self.camera_offset -= Vec2::new(delta_px.x * ui_scale_x() / ppu, -delta_px.y * ui_scale_y() / ppu);
                    self.camera_offset = clamp_camera_offset(self.camera_offset);
                }
                self.pan_anchor = Some(m);
            } else {
                self.pan_anchor = None;
            }
        }

        // World interaction ----------------------------------------------
        let over_ui = over_ui_chrome || self.skin_open;
        if !over_ui {
            self.update_world(ui.mouse);
        } else {
            self.hover = None;
        }

        event
    }

    fn body_settings_panel(&mut self, ui: &mut Ui, sel: Selection) {
        // Body settings are pinned to the right edge (AdvancedBodyControls
        // RectTransform), so they follow a wider virtual canvas.
        let ox = ui.right(0.0);
        let x = 1256.0 + ox;
        let right = 1560.0 + ox;
        let title = match sel {
            Selection::Joint(_) => "JOINT SETTINGS",
            Selection::Bone(_) => "BONE SETTINGS",
            Selection::Muscle(_) => "MUSCLE SETTINGS",
        };
        ui.heading(title, x, 81.0, 48.0, INK);

        match sel {
            Selection::Joint(id) => {
                let Some(j) = self.design.joints.iter().find(|j| j.id == id) else {
                    return;
                };
                let weight = j.weight;
                let penalty = j.penalty;
                self.body_slider_row(
                    ui,
                    "WEIGHT",
                    154.0,
                    183.0,
                    joint_weight_to_slider(weight),
                    &format!("{weight:.1}X"),
                )
                .map(joint_weight_from_slider)
                .map(|v| {
                    if let Some(j) = self.design.joints.iter_mut().find(|j| j.id == id) {
                        j.weight = v.clamp(0.2, 5.0);
                        self.loaded = None;
                        self.modified = true;
                    }
                });
                let penalty_value = self.body_slider_row(
                    ui,
                    "FITNESS PENALTY",
                    269.0,
                    299.0,
                    penalty.clamp(0.0, 1.0),
                    &format!("{:.0}%", penalty * 100.0),
                );
                if let Some(v) = penalty_value {
                    if let Some(j) = self.design.joints.iter_mut().find(|j| j.id == id) {
                        j.penalty = v.clamp(0.0, 1.0);
                        self.loaded = None;
                        self.modified = true;
                    }
                }
            }
            Selection::Bone(id) => {
                let Some(b) = self.design.bones.iter().find(|b| b.id == id) else {
                    return;
                };
                let weight = b.weight;
                let is_wing = b.is_wing;
                let inverted = b.inverted;
                self.body_slider_row(
                    ui,
                    "WEIGHT",
                    154.0,
                    183.0,
                    bone_weight_to_slider(weight),
                    &format!("{weight:.1}X"),
                )
                .map(bone_weight_from_slider)
                .map(|v| {
                    if let Some(b) = self.design.bones.iter_mut().find(|b| b.id == id) {
                        b.weight = v.clamp(0.5, 5.0);
                        self.loaded = None;
                        self.modified = true;
                    }
                });
                if self.body_toggle_row(ui, "WING", 269.0, is_wing, 1452.0, WING_TOOLTIP) {
                    if let Some(b) = self.design.bones.iter_mut().find(|b| b.id == id) {
                        b.is_wing = !is_wing;
                        self.loaded = None;
                        self.modified = true;
                    }
                }
                if self.body_toggle_row(ui, "INVERT", 346.0, inverted, 1452.0, INVERT_TOOLTIP) {
                    if let Some(b) = self.design.bones.iter_mut().find(|b| b.id == id) {
                        b.inverted = !inverted;
                        self.loaded = None;
                        self.modified = true;
                    }
                }
            }
            Selection::Muscle(id) => {
                let Some(m) = self.design.muscles.iter().find(|m| m.id == id) else {
                    return;
                };
                let strength = m.strength;
                let can_expand = m.can_expand;
                let user_id = m.user_id.clone();
                self.body_slider_row(
                    ui,
                    "STRENGTH",
                    154.0,
                    183.0,
                    muscle_strength_to_slider(strength),
                    &format!("{:.1}X", strength / 1500.0),
                )
                .map(muscle_strength_from_slider)
                .map(|v| {
                    if let Some(m) = self.design.muscles.iter_mut().find(|m| m.id == id) {
                        m.strength = v.clamp(0.0, 4500.0);
                        self.loaded = None;
                        self.modified = true;
                    }
                });
                if self.body_toggle_row(ui, "CAN EXPAND", 269.0, can_expand, 1452.0, CAN_EXPAND_TOOLTIP) {
                    if let Some(m) = self.design.muscles.iter_mut().find(|m| m.id == id) {
                        m.can_expand = !can_expand;
                        self.loaded = None;
                        self.modified = true;
                    }
                }
                ui.heading("ID", x, 346.0, 33.0, INK);
                if ui.hit(1395.0 + ox, 328.0, 36.0, 36.0) && is_mouse_button_released(MouseButton::Left) {
                    self.toast(USER_ID_TOOLTIP);
                }
                ui.help_badge(1410.0 + ox, 337.0, 16.0);
                let focused = self.input_focus == Some(InputFocus::MuscleId);
                let text = if focused {
                    self.input_buffer.clone()
                } else {
                    user_id
                };
                ui.text_input(1432.0 + ox, 315.0, 127.0, 40.0, &text, focused, true);
                if ui.hit(1432.0 + ox, 315.0, 127.0, 40.0)
                    && is_mouse_button_pressed(MouseButton::Left)
                {
                    self.focus_input(InputFocus::MuscleId);
                }
            }
        }
        let _ = right;
    }

    fn body_slider_row(
        &mut self,
        ui: &mut Ui,
        label: &str,
        label_y: f32,
        slider_y: f32,
        fraction: f32,
        value_text: &str,
    ) -> Option<f32> {
        let ox = ui.right(0.0);
        ui.heading(label, 1256.0 + ox, label_y, 33.0, INK);
        let vw = ui.heading_width(value_text, 33.0);
        ui.heading(value_text, 1556.0 + ox - vw, label_y, 33.0, INK);
        if ui.hit(1240.0 + ox, slider_y - 22.0, 336.0, 44.0)
            && is_mouse_button_pressed(MouseButton::Left)
        {
            self.push_undo();
        }
        ui.body_slider(1256.0 + ox, slider_y, 304.0, fraction.clamp(0.0, 1.0), true)
    }

    fn body_toggle_row(
        &mut self,
        ui: &mut Ui,
        label: &str,
        label_y: f32,
        on: bool,
        help_x: f32,
        help: &str,
    ) -> bool {
        let ox = ui.right(0.0);
        ui.heading(label, 1256.0 + ox, label_y, 33.0, INK);
        ui.help_badge(help_x + ox, label_y - 9.0, 16.0);
        if ui.hit(help_x - 18.0 + ox, label_y - 27.0, 36.0, 36.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.toast(help);
        }
        let changed = ui.toggle(1484.0 + ox, label_y - 28.0, 76.0, 38.0, on, true);
        if changed {
            self.push_undo();
        }
        changed
    }

    fn update_settings(&mut self, ui: &mut Ui) -> EditorEvent {
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.0, 0.0, 0.0, 0.912),
        );
        ui.heading("SETTINGS", 60.0, 69.0, 45.0, WHITE);
        let close_hover = ui.hit(40.0, 830.0, 180.0, 55.0);
        ui.heading(
            "CLOSE",
            60.0,
            871.0,
            45.0,
            if close_hover {
                WHITE
            } else {
                Color::new(0.85, 0.85, 0.85, 1.0)
            },
        );
        if close_hover && is_mouse_button_released(MouseButton::Left) {
            self.settings_open = false;
            self.input_focus = None;
            return EditorEvent::None;
        }

        // Tabs: the prefab's equal thirds/fourths inside the centred 800-logical
        // column (1080 design units wide at 1200x900).
        let l = SettingsLayout::new(ui);
        let tabs = [
            "EDITOR",
            "SIMULATION",
            "NEURAL NETWORK",
            "GENERAL",
            "EXPERIMENTAL",
        ];
        for (i, tab) in tabs.iter().enumerate() {
            let (x, w) = l.tabs(i, tabs.len());
            let active = self.settings_tab == i;
            let bg = if active {
                Color::new(0.96, 0.96, 0.96, 1.0)
            } else {
                Color::new(0.212, 0.212, 0.212, 1.0)
            };
            draw_rectangle_rounded(ui.rect(x, l.y(90.0), w, l.s(60.0)), 0.14, 10, bg);
            ui.centered_heading(
                tab,
                x + w * 0.5,
                l.y(134.0),
                l.s(36.0),
                if active { INK } else { WHITE },
            );
            if ui.hit(x, l.y(90.0), w, l.s(60.0))
                && is_mouse_button_released(MouseButton::Left)
            {
                if self.settings_tab != i {
                    self.settings_tab = i;
                    self.settings_row = 0;
                    self.input_focus = None;
                }
            }
        }

        self.settings_tab_content(ui, l);

        EditorEvent::None
    }

    fn settings_tab_content(&mut self, ui: &mut Ui, l: SettingsLayout) {
        let before_editor = self.current_editor_settings();
        let before_sim = self.sim_settings;
        let before_net = self.network_settings.clone();
        let x = l.left;
        let top = l.y(165.0);
        // The optional strength-gene and ground-friction rows make the
        // simulation tab taller, so that tab uses 49 px rows to stay inside
        // the panel.
        let row_h = l.s(if self.settings_tab == 1 { 49.0 } else { 60.0 });
        let row_w = l.settings - l.s(18.0);
        let panel_bottom = l.y(810.0);
        let mut rows: Vec<(String, String)> = Vec::new();
        let mut tab_tooltips: Vec<&str> = Vec::new();
        let neural = self.settings_tab == 2;
        match self.settings_tab {
            0 => {
                rows = vec![
                    ("Grid".into(), String::new()),
                    ("Grid Size".into(), format!("{:.1}", self.grid_size)),
                    ("Reset".into(), String::new()),
                ];
                tab_tooltips = vec![GRID_TOOLTIP, GRID_SIZE_TOOLTIP, EDITOR_RESET_TOOLTIP];
            }
            1 => {
                rows = vec![
                    ("Population Size".into(), self.sim_settings.population_size.to_string()),
                    ("Simulation Time".into(), self.sim_settings.simulation_time.to_string()),
                    ("Task".into(), self.sim_settings.objective.name().into()),
                    ("Keep Best Creatures".into(), String::new()),
                    ("Simulate In Batches".into(), String::new()),
                    ("Batch Size".into(), self.sim_settings.batch_size.to_string()),
                    (
                        "Selection Algorithm".into(),
                        self.sim_settings.selection_algorithm.name().into(),
                    ),
                    (
                        "Recombination Algorithm".into(),
                        recombination_name(self.sim_settings.recombination_algorithm).into(),
                    ),
                    (
                        "Mutation Algorithm".into(),
                        mutation_name(self.sim_settings.mutation_algorithm).into(),
                    ),
                    (
                        "Mutation Rate".into(),
                        format!("{:.0}%", self.sim_settings.mutation_rate * 100.0),
                    ),
                    (
                        "Ground Friction".into(),
                        format!("{:.2}", self.sim_settings.ground_friction),
                    ),
                    ("Reset".into(), String::new()),
                ];
                tab_tooltips = vec![
                    POPULATION_SIZE_TOOLTIP,
                    SIMULATION_TIME_TOOLTIP,
                    TASK_TOOLTIP,
                    KEEP_BEST_TOOLTIP,
                    SIMULATE_IN_BATCHES_TOOLTIP,
                    BATCH_SIZE_TOOLTIP,
                    SELECTION_TOOLTIP,
                    RECOMBINATION_TOOLTIP,
                    MUTATION_TOOLTIP,
                    MUTATION_RATE_TOOLTIP,
                    GROUND_FRICTION_TOOLTIP,
                    SIMULATION_RESET_TOOLTIP,
                ];
            }
            2 => {
                rows = vec![
                    (
                        "Number of Layers".into(),
                        (self.network_settings.nodes_per_intermediate_layer.len() + 2).to_string(),
                    ),
                    ("Reset".into(), String::new()),
                ];
                tab_tooltips = vec![NETWORK_LAYERS_TOOLTIP, NETWORK_RESET_TOOLTIP];
            }
            3 => {
                rows = vec![
                    (
                        "Window Mode".into(),
                        if self.fullscreen { "Fullscreen" } else { "Windowed" }.into(),
                    ),
                    ("Credits".into(), String::new()),
                    ("Version".into(), String::new()),
                    ("Original Game".into(), String::new()),
                    ("Impressum".into(), String::new()),
                    ("Quit Game".into(), String::new()),
                ];
                tab_tooltips = vec!["", CREDITS_TOOLTIP, "0.1.0", "keiwando.com/evolution", IMPRESSUM, QUIT_TOOLTIP];
            }
            _ => {
                rows = vec![
                    ("Evolve Muscle Strengths".into(), String::new()),
                    ("Disable Vibration".into(), String::new()),
                    (
                        "Activation Function".into(),
                        self.network_settings.activation_function.name().into(),
                    ),
                    ("Stateless Sigmoid".into(), String::new()),
                    ("Scale Sensor Inputs".into(), String::new()),
                    (
                        "Weight Initialization".into(),
                        self.network_settings.weight_init.name().into(),
                    ),
                ];
                tab_tooltips = vec![
                    EVOLVE_MUSCLE_STRENGTHS_TOOLTIP,
                    VIBRATION_FILTER_TOOLTIP,
                    ACTIVATION_FUNCTION_TOOLTIP,
                    STATELESS_SIGMOID_TOOLTIP,
                    SCALE_SENSOR_INPUTS_TOOLTIP,
                    WEIGHT_INIT_TOOLTIP,
                ];
            }
        }

        // Backgrounds: the neural network tab uses the full-width visual
        // network container; the other tabs split into controls + tooltip.
        if neural {
            let r = ui.rect(l.left, l.y(150.0), l.content, l.s(660.0));
            draw_rectangle(
                r.x,
                r.y,
                r.w,
                r.h,
                Color::new(0.114, 0.114, 0.114, 1.0),
            );
        } else {
            let r = ui.rect(l.left, l.y(150.0), l.settings, l.s(660.0));
            draw_rectangle(
                r.x,
                r.y,
                r.w,
                r.h,
                Color::new(0.114, 0.114, 0.114, 1.0),
            );
            let t = ui.rect(l.tooltip_x(), l.y(150.0), l.tooltip_w(), l.s(660.0));
            draw_rectangle(
                t.x,
                t.y,
                t.w,
                t.h,
                Color::new(0.133, 0.133, 0.133, 1.0),
            );
        }

        let mut clicked_any: Option<usize> = None;
        for (i, (label, value)) in rows.iter().enumerate() {
            let y = top + i as f32 * row_h;
            if y >= panel_bottom {
                break;
            }
            if ui.hit(x + l.s(2.0), y, row_w, row_h)
                && is_mouse_button_released(MouseButton::Left)
            {
                clicked_any = Some(i);
            }
            if self.settings_row == i {
                let r = ui.rect(
                    l.left + l.s(4.0),
                    y,
                    l.settings - l.s(22.0),
                    row_h.min(panel_bottom - y),
                );
                draw_rectangle(
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    Color::new(0.231, 0.231, 0.231, 1.0),
                );
            }
            ui.heading(label, l.xl(215.0), y + l.s(42.0), l.s(33.0), WHITE);
            let cy = y + row_h * 0.5;
            match (self.settings_tab, i) {
                (0, 0) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.grid_enabled,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.grid_enabled = !self.grid_enabled;
                    }
                }
                (0, 1) => {
                    let vw = ui.heading_width(value, l.s(26.0));
                    ui.heading(
                        value,
                        l.xr(740.0) - vw,
                        cy + l.s(9.0),
                        l.s(26.0),
                        WHITE,
                    );
                    if let Some(v) =
                        ui.slider(l.xr(770.0), cy, l.s(176.0), (self.grid_size - 1.0) / 2.0, true)
                    {
                        self.grid_size = 1.0 + v.clamp(0.0, 1.0) * 2.0;
                    }
                }
                (0, 2) => {
                    if settings_button(ui, "Reset", l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(32.0)) {
                        self.grid_enabled = false;
                        self.grid_size = 1.0;
                    }
                }
                (1, 0) => {
                    let focused = self.input_focus == Some(InputFocus::PopulationSize);
                    let text = if focused {
                        self.input_buffer.clone()
                    } else {
                        value.clone()
                    };
                    ui.text_input_aligned(l.xr(832.0), cy - l.s(20.0), l.s(115.0), l.s(40.0), &text, focused, true, true);
                    if ui.hit(l.xr(832.0), cy - l.s(20.0), l.s(114.0), l.s(40.0))
                        && is_mouse_button_pressed(MouseButton::Left)
                    {
                        self.focus_input(InputFocus::PopulationSize);
                    }
                }
                (1, 1) => {
                    let focused = self.input_focus == Some(InputFocus::SimulationTime);
                    let text = if focused {
                        self.input_buffer.clone()
                    } else {
                        value.clone()
                    };
                    ui.text_input_aligned(l.xr(832.0), cy - l.s(20.0), l.s(115.0), l.s(40.0), &text, focused, true, true);
                    if ui.hit(l.xr(832.0), cy - l.s(20.0), l.s(114.0), l.s(40.0))
                        && is_mouse_button_pressed(MouseButton::Left)
                    {
                        self.focus_input(InputFocus::SimulationTime);
                    }
                }
                (1, 2) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        let all = Objective::all();
                        let idx = all
                            .iter()
                            .position(|o| *o == self.sim_settings.objective)
                            .unwrap_or(0);
                        let next = (idx as i32 + delta).rem_euclid(all.len() as i32) as usize;
                        self.sim_settings.objective = all[next];
                        self.loaded = None;
                    }
                }
                (1, 3) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.sim_settings.keep_best_creatures,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.sim_settings.keep_best_creatures =
                            !self.sim_settings.keep_best_creatures;
                    }
                }
                (1, 4) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.sim_settings.simulate_in_batches,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.sim_settings.simulate_in_batches =
                            !self.sim_settings.simulate_in_batches;
                    }
                }
                (1, 5) => {
                    let enabled = self.sim_settings.simulate_in_batches;
                    let focused = self.input_focus == Some(InputFocus::BatchSize);
                    let text = if focused {
                        self.input_buffer.clone()
                    } else {
                        value.clone()
                    };
                    ui.text_input_aligned(l.xr(832.0), cy - l.s(20.0), l.s(115.0), l.s(40.0), &text, focused, enabled, true);
                    if enabled
                        && ui.hit(l.xr(832.0), cy - l.s(20.0), l.s(114.0), l.s(40.0))
                        && is_mouse_button_pressed(MouseButton::Left)
                    {
                        self.focus_input(InputFocus::BatchSize);
                    }
                }
                (1, 6) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        const ORDER: [SelectionAlgorithm; 4] = [
                            SelectionAlgorithm::FitnessProportional,
                            SelectionAlgorithm::RankProportional,
                            SelectionAlgorithm::TournamentSelection,
                            SelectionAlgorithm::Uniform,
                        ];
                        let idx = ORDER
                            .iter()
                            .position(|a| *a == self.sim_settings.selection_algorithm)
                            .unwrap_or(0);
                        let next = (idx as i32 + delta).rem_euclid(ORDER.len() as i32) as usize;
                        self.sim_settings.selection_algorithm = ORDER[next];
                    }
                }
                (1, 7) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        let all = RecombinationAlgorithm::all();
                        let idx = all
                            .iter()
                            .position(|a| *a == self.sim_settings.recombination_algorithm)
                            .unwrap_or(0);
                        let next = (idx as i32 + delta).rem_euclid(all.len() as i32) as usize;
                        self.sim_settings.recombination_algorithm = all[next];
                    }
                }
                (1, 8) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        let all = MutationAlgorithm::all();
                        let idx = all
                            .iter()
                            .position(|a| *a == self.sim_settings.mutation_algorithm)
                            .unwrap_or(0);
                        let next = (idx as i32 + delta).rem_euclid(all.len() as i32) as usize;
                        self.sim_settings.mutation_algorithm = all[next];
                    }
                }
                (1, 9) => {
                    let vw = ui.heading_width(value, l.s(26.0));
                    ui.heading(
                        value,
                        l.xr(740.0) - vw,
                        cy + l.s(9.0),
                        l.s(26.0),
                        WHITE,
                    );
                    if let Some(v) = ui.slider(l.xr(770.0), cy, l.s(176.0), self.sim_settings.mutation_rate, true)
                    {
                        self.sim_settings.mutation_rate = v.clamp(0.0, 1.0);
                    }
                }
                (1, 10) => {
                    let vw = ui.heading_width(value, l.s(26.0));
                    ui.heading(
                        value,
                        l.xr(740.0) - vw,
                        cy + l.s(9.0),
                        l.s(26.0),
                        WHITE,
                    );
                    let normalized = (self.sim_settings.ground_friction / 2.0).clamp(0.0, 1.0);
                    if let Some(v) = ui.slider(l.xr(770.0), cy, l.s(176.0), normalized, true) {
                        self.sim_settings.ground_friction =
                            (v.clamp(0.0, 1.0) * 2.0 * 100.0).round() / 100.0;
                    }
                }
                (1, 11) => {
                    if settings_button(ui, "Reset", l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(32.0)) {
                        self.sim_settings = SimulationSettings::default();
                        self.loaded = None;
                    }
                }
                (2, 0) => {
                    let focused = self.input_focus == Some(InputFocus::NumberOfLayers);
                    let text = if focused {
                        self.input_buffer.clone()
                    } else {
                        value.clone()
                    };
                    ui.text_input_aligned(l.xr(832.0), cy - l.s(20.0), l.s(115.0), l.s(40.0), &text, focused, true, true);
                    if ui.hit(l.xr(832.0), cy - l.s(20.0), l.s(114.0), l.s(40.0))
                        && is_mouse_button_pressed(MouseButton::Left)
                    {
                        self.focus_input(InputFocus::NumberOfLayers);
                    }
                }
                (2, 1) => {
                    if settings_button(ui, "Reset", l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(32.0)) {
                        self.network_settings = NeuralNetworkSettings::default();
                    }
                }
                (3, 0) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        self.fullscreen = !self.fullscreen;
                        set_fullscreen(self.fullscreen);
                    }
                }
                (3, 3) => {
                    if settings_button(ui, "ORIGINAL GAME", l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(40.0)) {
                        open_source_code();
                    }
                }
                (3, 5) => {
                    if settings_button(ui, "QUIT GAME", l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(40.0)) {
                        std::process::exit(0);
                    }
                }
                (4, 0) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.sim_settings.evolve_muscle_strengths,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.sim_settings.evolve_muscle_strengths =
                            !self.sim_settings.evolve_muscle_strengths;
                    }
                }
                (4, 3) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.network_settings.stateless_sigmoid,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.network_settings.stateless_sigmoid =
                            !self.network_settings.stateless_sigmoid;
                    }
                }
                (4, 4) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.network_settings.scale_sensor_inputs,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.network_settings.scale_sensor_inputs =
                            !self.network_settings.scale_sensor_inputs;
                    }
                }
                (4, 5) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        let order = WeightInit::ALL;
                        let idx = self.network_settings.weight_init.index() as i32;
                        self.network_settings.weight_init =
                            order[(idx + delta).rem_euclid(order.len() as i32) as usize];
                    }
                }
                (4, 1) => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.vibration_filter_enabled,
                        true,
                        Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0),
                    ) {
                        self.vibration_filter_enabled = !self.vibration_filter_enabled;
                        crate::prefs::set_vibration_filter(self.vibration_filter_enabled);
                    }
                }
                (4, 2) => {
                    let delta = multiselect(ui, l.xr(654.0), y, l.s(292.0), row_h, value, l.xr(795.0));
                    if delta != 0 {
                        let order = ActivationFunction::ALL;
                        let idx = self.network_settings.activation_function.index() as i32;
                        self.network_settings.activation_function =
                            order[(idx + delta).rem_euclid(order.len() as i32) as usize];
                    }
                }
                _ => {}
            }
        }

        // Scroll bar at the right edge of the settings container. Only the
        // simulation tab has enough rows to overflow the viewport.
        if rows.len() as f32 * row_h > l.s(645.0) {
            draw_rectangle_rounded(
                ui.rect(l.xr(967.0), l.y(160.0), l.s(11.0), l.s(631.0)),
                0.5,
                8,
                Color::new(0.25, 0.25, 0.25, 1.0),
            );
        }

        if neural {
            self.draw_network_diagram(ui, l);
        }

        if let Some(i) = clicked_any {
            self.settings_row = i;
        }
        if self.settings_row >= rows.len() {
            self.settings_row = 0;
        }
        let tooltip = tab_tooltips.get(self.settings_row).copied().unwrap_or("");
        let tip_h = if neural { 150.0 } else { 660.0 };
        let t = ui.rect(l.tooltip_x(), l.y(150.0), l.tooltip_w(), l.s(tip_h));
        draw_rectangle(
            t.x,
            t.y,
            t.w,
            t.h,
            Color::new(0.133, 0.133, 0.133, 1.0),
        );
        draw_tooltip(
            ui,
            l.xt(995.0),
            l.y(184.0),
            l.tooltip_w() - l.s(30.0),
            tooltip,
        );
        // SettingsManager writes EditorStateManager on every toggle/slider/
        // input/reset; mirror that here so a crash or relaunch preserves it.
        if self.current_editor_settings() != before_editor {
            self.persist_editor_settings();
        }
        if self.sim_settings != before_sim {
            self.persist_sim_settings();
        }
        if self.network_settings != before_net {
            self.persist_network_settings();
        }
    }

    fn draw_network_diagram(&mut self, ui: &mut Ui, l: SettingsLayout) {
        let left = Vec2::new(l.xc(384.0), l.y(580.0));
        let right = Vec2::new(l.xc(1215.0), l.y(580.0));
        let col_x = l.xc(800.0);
        let center_y = l.y(581.0);
        let per_col = self.network_settings.nodes_per_intermediate_layer.clone();
        // Intermediate nodes for every layer share the centre column when a
        // single hidden layer exists (the default), which is what the
        // reference renderer shows. Extra layers are spread horizontally.
        let layer_count = per_col.len().max(1);
        let first_x = if layer_count == 1 { col_x } else { l.xc(700.0) };
        let last_x = if layer_count == 1 { col_x } else { l.xc(900.0) };
        let dx = if layer_count > 1 {
            (last_x - first_x) / (layer_count - 1) as f32
        } else {
            0.0
        };
        let mut columns: Vec<Vec<Vec2>> = Vec::new();
        for (li, n) in per_col.iter().enumerate() {
            let n = (*n).clamp(1, 100);
            let spacing = if n > 1 {
                (l.s(396.0) / (n - 1) as f32).min(l.s(44.0))
            } else {
                0.0
            };
            let total = spacing * (n - 1) as f32;
            let mut col = Vec::new();
            let cx = if layer_count == 1 {
                col_x
            } else {
                first_x + li as f32 * dx
            };
            for k in 0..n {
                col.push(Vec2::new(cx, center_y - total * 0.5 + k as f32 * spacing));
            }
            columns.push(col);
        }
        // The original pipes are 3D tubes: a dark red rim around a salmon
        // core. Approximate with a 14px outline and a 9px core.
        let rim = Color::new(132.0 / 255.0, 60.0 / 255.0, 62.0 / 255.0, 1.0);
        let salmon = Color::new(1.0, 166.0 / 255.0, 165.0 / 255.0, 1.0);
        let mut prev: Vec<Vec2> = vec![left];
        for col in &columns {
            for a in &prev {
                for b in col {
                    draw_line(
                        ui.px(a.x),
                        ui.py(a.y),
                        ui.px(b.x),
                        ui.py(b.y),
                        14.0 * l.k(),
                        rim,
                    );
                    draw_line(
                        ui.px(a.x),
                        ui.py(a.y),
                        ui.px(b.x),
                        ui.py(b.y),
                        9.0 * l.k(),
                        salmon,
                    );
                }
            }
            prev = col.clone();
        }
        for b in &prev {
            draw_line(
                ui.px(b.x),
                ui.py(b.y),
                ui.px(right.x),
                ui.py(right.y),
                14.0 * l.k(),
                rim,
            );
            draw_line(
                ui.px(b.x),
                ui.py(b.y),
                ui.px(right.x),
                ui.py(right.y),
                9.0 * l.k(),
                salmon,
            );
        }
        for col in &columns {
            for p in col {
                draw_circle(
                    ui.px(p.x),
                    ui.py(p.y),
                    20.0 * l.k() * ui.scale(),
                    WHITE,
                );
            }
        }
        draw_circle(
            ui.px(left.x),
            ui.py(left.y),
            20.0 * l.k() * ui.scale(),
            WHITE,
        );
        draw_circle(
            ui.px(right.x),
            ui.py(right.y),
            20.0 * l.k() * ui.scale(),
            WHITE,
        );
        ui.heading("ONE", l.xl(252.0), l.y(407.0), l.s(33.0), WHITE);
        ui.heading("PER INPUT", l.xl(252.0), l.y(447.0), l.s(33.0), WHITE);
        let one_w = ui.heading_width("ONE", l.s(33.0));
        let muscle_w = ui.heading_width("PER MUSCLE", l.s(33.0));
        let right_edge = l.left + l.content - l.s(50.0);
        ui.heading("ONE", right_edge - one_w, l.y(407.0), l.s(33.0), WHITE);
        ui.heading(
            "PER MUSCLE",
            right_edge - muscle_w,
            l.y(447.0),
            l.s(33.0),
            WHITE,
        );
        // Curved arrows mirror around the dialog's vertical centre (x=800).
        draw_arc_arrow(ui);
        // Per-layer node count inputs.
        for i in 0..per_col.len() {
            let cx = if layer_count == 1 {
                col_x
            } else {
                first_x + i as f32 * dx
            };
            let focused = self.input_focus == Some(InputFocus::NetworkLayerNodes)
                && self.network_input_layer == i;
            let value = if focused {
                self.input_buffer.clone()
            } else {
                per_col[i].to_string()
            };
            ui.text_input_ex(
                cx - l.s(43.0),
                l.y(301.0),
                l.s(85.0),
                l.s(39.0),
                &value,
                focused,
                true,
                TextAlign::Left,
                l.s(27.0),
            );
            if ui.hit(
                cx - l.s(43.0),
                l.y(301.0),
                l.s(85.0),
                l.s(39.0),
            ) && is_mouse_button_pressed(MouseButton::Left)
            {
                self.network_input_layer = i;
                self.focus_input(InputFocus::NetworkLayerNodes);
            }
        }
    }


    fn update_world(&mut self, mouse_virtual: Vec2) {
        // Convert the virtual mouse coordinate back to physical pixels.
        let physical = Vec2::new(mouse_virtual.x * ui_scale_x(), mouse_virtual.y * ui_scale_y());
        let mut world = self.screen_to_world(physical);
        if self.grid_enabled && matches!(self.tool, Tool::Joint | Tool::Move) {
            world = self.snap_to_grid(world);
        }
        let pressed = is_mouse_button_pressed(MouseButton::Left);
        let released = is_mouse_button_released(MouseButton::Left);
        let down = is_mouse_button_down(MouseButton::Left);

        match self.tool {
            Tool::Joint => {
                if pressed {
                    if joint_overlaps(&self.design, world) {
                        self.toast("JOINTS CANNOT OVERLAP");
                    } else {
                        self.push_undo();
                        let id = self.design.next_id();
                        self.design.joints.push(JointData::new(id, world, 1.0, 0.0));
                        self.loaded = None;
                        self.modified = true;
                        self.select_only(Some(Selection::Joint(id)));
                    }
                }
            }
            Tool::Bone => {
                if pressed {
                    if let Some(j) = self.nearest_joint(world, JOINT_NON_OVERLAP) {
                        self.drag = DragState::Active(Drag::Bone { start: j.id });
                    }
                }
                if released {
                    if let DragState::Active(Drag::Bone { start }) = self.drag {
                        if let Some(end) = self.nearest_joint(world, JOINT_NON_OVERLAP).map(|j| j.id) {
                            if let Some(bone) = bone_between(&self.design, start, end) {
                                self.push_undo();
                                self.design.bones.push(bone);
                                self.loaded = None;
                                self.modified = true;
                                self.select_only(
                                    self.design.bones.last().map(|b| Selection::Bone(b.id)),
                                );
                            }
                        }
                    }
                    self.drag = DragState::None;
                }
            }
            Tool::Muscle => {
                if pressed {
                    if let Some(b) = self.nearest_bone(world, BONE_HIT + 0.2) {
                        self.drag = DragState::Active(Drag::Muscle { start: b.id });
                    }
                }
                if released {
                    if let DragState::Active(Drag::Muscle { start }) = self.drag {
                        if let Some(end) = self.nearest_bone(world, BONE_HIT + 0.2).map(|b| b.id) {
                            if let Some(muscle) = muscle_between(&self.design, start, end) {
                                self.push_undo();
                                self.design.muscles.push(muscle);
                                self.loaded = None;
                                self.modified = true;
                                self.select_only(
                                    self.design.muscles.last().map(|m| Selection::Muscle(m.id)),
                                );
                            }
                        }
                    }
                    self.drag = DragState::None;
                }
            }
            Tool::Move => {
                if pressed {
                    // Handles take priority over body components, exactly like
                    // CreatureEditor.HandleClicks.
                    let gizmo = if self.gizmo_armed {
                        self.gizmo_handles()
                    } else {
                        None
                    };
                    if let Some((origin, scale_handle, rotation_handle)) = gizmo {
                        let radial = self.gizmo_handle_radius();
                        if world.distance(scale_handle) <= radial {
                            self.push_undo();
                            self.drag = DragState::Active(Drag::Scale {
                                origin,
                                current: self.gizmo_scale,
                            });
                        } else if world.distance(rotation_handle) <= radial {
                            self.push_undo();
                            self.drag = DragState::Active(Drag::Rotate {
                                origin,
                                angle: self.gizmo_angle,
                            });
                        } else {
                            self.begin_move_drag(world);
                        }
                    } else {
                        self.begin_move_drag(world);
                    }
                }
                if down {
                    match self.drag {
                        DragState::Active(Drag::Move { last, start }) => {
                            self.apply_move_to_selection(world - last);
                            self.drag = DragState::Active(Drag::Move {
                                last: world,
                                start,
                            });
                        }
                        DragState::Active(Drag::Scale { origin, current }) => {
                            let distance = origin.distance(world);
                            let scale = (distance / GIZMO_HANDLE_DISTANCE).clamp(0.1, 10.0);
                            let factor = scale / current.max(0.001);
                            self.apply_scale_to_selection(origin, factor);
                            self.gizmo_scale = scale;
                            self.drag = DragState::Active(Drag::Scale { origin, current: scale });
                        }
                        DragState::Active(Drag::Rotate { origin, angle }) => {
                            let new_angle = (world - origin).y.atan2((world - origin).x).to_degrees();
                            self.apply_rotate_to_selection(origin, new_angle - angle);
                            self.gizmo_angle = new_angle;
                            self.drag = DragState::Active(Drag::Rotate {
                                origin,
                                angle: new_angle,
                            });
                        }
                        _ => {}
                    }
                }
                if released {
                    match self.drag {
                        DragState::Active(Drag::Move { last: _, start }) => {
                            let click = start.distance(world) < TAP_THRESHOLD;
                            let over_selection = hover_component_for(
                                Tool::Move,
                                &self.design,
                                world,
                            )
                            .is_some_and(|s| self.is_selected(s));
                            if click
                                && over_selection
                                && self.selection_can_transform()
                            {
                                // Unity arms the gizmo on a click (and cancels
                                // any sub-threshold movement).
                                self.gizmo_armed = true;
                                self.gizmo_scale = 1.0;
                                self.gizmo_angle = 0.0;
                            } else {
                                // A real drag (or a click on empty space)
                                // deselects in Move mode.
                                self.clear_selection();
                            }
                        }
                        DragState::Active(Drag::Scale { .. })
                        | DragState::Active(Drag::Rotate { .. }) => {
                            // Transform-handle drags keep the selection and
                            // the gizmo visible.
                        }
                        _ => {}
                    }
                    self.drag = DragState::None;
                }
            }
            Tool::Delete => {
                if pressed {
                    if let Some(sel) = self.nearest_component(world) {
                        self.push_undo();
                        self.select_only(Some(sel));
                        self.delete_selection();
                        self.modified = true;
                    }
                }
            }
            Tool::Select => {
                if pressed {
                    self.clear_selection();
                    self.drag = DragState::Active(Drag::Select { start: world });
                }
                if down {
                    if let DragState::Active(Drag::Select { start }) = self.drag {
                        if start.distance(world) >= TAP_THRESHOLD {
                            self.selection = components_in_rect(&self.design, start, world);
                            self.gizmo_armed = false;
                        }
                    }
                }
                if released {
                    if let DragState::Active(Drag::Select { start }) = self.drag {
                        if start.distance(world) < TAP_THRESHOLD {
                            self.selection = self
                                .nearest_component(world)
                                .into_iter()
                                .collect();
                            self.gizmo_armed = false;
                        }
                    }
                    self.drag = DragState::None;
                }
            }
        }
        self.hover = if self.selection.is_empty() && matches!(self.drag, DragState::None) {
            self.hover_component(world)
        } else {
            None
        };
    }

    /// `CreatureEditor.Tool.Move` mouse-down. Replaces the selection unless the
    /// hovered part is already selected; then starts a whole-selection move.
    fn begin_move_drag(&mut self, world: Vec2) {
        let hovered = hover_component_for(Tool::Move, &self.design, world);
        let keep_selection = hovered.is_some_and(|s| self.is_selected(s));
        if !keep_selection {
            self.selection = hovered.into_iter().collect();
            self.gizmo_armed = false;
        }
        let joints = selection_joint_ids(&self.design, &self.selection);
        if joints.is_empty() {
            return;
        }
        self.push_undo();
        // Grid: anchor relative to the closest selected joint so movement
        // proceeds in grid increments (CreatureEditor.Tool.Move on mouse-down).
        let mut anchor = world;
        if self.grid_enabled {
            if let Some(closest) = joints
                .iter()
                .filter_map(|id| self.design.find_joint(*id))
                .min_by(|a, b| {
                    a.position
                        .distance(world)
                        .partial_cmp(&b.position.distance(world))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|j| j.position)
            {
                anchor = closest + (world - self.snap_to_grid(closest));
            }
        }
        self.drag = DragState::Active(Drag::Move {
            last: anchor,
            start: world,
        });
    }

    fn apply_move_to_selection(&mut self, delta: Vec2) {
        if delta == Vec2::ZERO {
            return;
        }
        let ids = selection_joint_ids(&self.design, &self.selection);
        for id in ids {
            if let Some(j) = self.design.joints.iter_mut().find(|j| j.id == id) {
                j.position += delta;
            }
        }
        self.loaded = None;
        self.modified = true;
    }

    fn apply_scale_to_selection(&mut self, origin: Vec2, factor: f32) {
        if (factor - 1.0).abs() < 1e-6 {
            return;
        }
        let ids = selection_joint_ids(&self.design, &self.selection);
        for id in ids {
            if let Some(j) = self.design.joints.iter_mut().find(|j| j.id == id) {
                j.position = scale_around(j.position, origin, factor);
            }
        }
        self.loaded = None;
        self.modified = true;
    }

    fn apply_rotate_to_selection(&mut self, origin: Vec2, degrees: f32) {
        if degrees.abs() < 1e-6 {
            return;
        }
        let ids = selection_joint_ids(&self.design, &self.selection);
        for id in ids {
            if let Some(j) = self.design.joints.iter_mut().find(|j| j.id == id) {
                j.position = rotate_around(j.position, origin, degrees);
            }
        }
        self.loaded = None;
        self.modified = true;
    }

    /// `(centre, scale handle, rotation handle)` in world space.
    fn gizmo_handles(&self) -> Option<(Vec2, Vec2, Vec2)> {
        let center = self.gizmo_center()?;
        let (s, c) = self.gizmo_angle.to_radians().sin_cos();
        let up = Vec2::new(-s, c);
        let right = Vec2::new(c, s);
        let distance = GIZMO_HANDLE_DISTANCE * self.gizmo_scale;
        Some((center, center + up * distance, center + right * distance))
    }

    fn gizmo_handle_radius(&self) -> f32 {
        gizmo_hit_radius(self.camera_zoom)
    }

    fn hover_component(&self, p: Vec2) -> Option<Selection> {
        hover_component_for(self.tool, &self.design, p)
    }

    fn filtered_entries(menu: &LoadMenu) -> Vec<usize> {
        let q = menu.search.to_lowercase();
        menu.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| q.is_empty() || e.label.to_lowercase().contains(&q))
            .map(|(i, _)| i)
            .collect()
    }

    /// FileSelectionViewController layout, measured from the reference capture
    /// at 1600x900 (canvas 500x500 at scale 1.8).
    fn update_load_menu(&mut self, ui: &mut Ui) -> EditorEvent {
        const LIST_TOP: f32 = 138.0;
        const LIST_HEIGHT: f32 = 540.0;
        const ROW_PITCH: f32 = 88.0;
        const ROW_HEIGHT: f32 = 75.0;
        const TRACK_TOP: f32 = 139.0;
        const TRACK_HEIGHT: f32 = 531.0;

        // Blur panel + 0.88 black overlay. The original blurs the editor
        // behind it; an opaque dark fill is the accepted approximation used by
        // the other modal overlays.
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.086, 0.086, 0.086, 0.96),
        );
        // Take the menu so the action handlers can mutate the editor state
        // without aliasing the borrow of `self.load_menu`.
        let mut menu = self.load_menu.take().unwrap();

        // File Selection View: 500x500 Expand canvas whose HStack is inset by
        // 50 logical units on each side. Content is a fixed 700-logical column
        // that shrinks to the HStack width on narrow screens.
        let file_scale = (screen_width() / 500.0).min(screen_height() / 500.0).max(0.001);
        let canvas_w = screen_width() / file_scale;
        let content_w = ((canvas_w - 100.0).clamp(0.0, 700.0) * file_scale) / ui.sx;
        let content_x = (ui.w - content_w) * 0.5;
        let center_x = ui.w * 0.5;

        ui.centered_heading(
            menu.kind.title(),
            content_x + content_w * 0.25,
            79.5,
            53.5,
            WHITE,
        );

        // Search box occupies the right half of the content column.
        let search_x = content_x + content_w * 0.5 + 5.0;
        let search_w = (content_w * 0.5 - 5.0).max(10.0);
        draw_rectangle_rounded(
            ui.rect(search_x, 29.0, search_w, 61.0),
            0.16,
            10,
            Color::new(16.0 / 255.0, 16.0 / 255.0, 16.0 / 255.0, 1.0),
        );
        if menu.search.is_empty() {
            ui.text("Search", search_x + 24.0, 73.0, 30.0, Color::new(50.0 / 255.0, 50.0 / 255.0, 50.0 / 255.0, 1.0));
        } else {
            ui.text(&menu.search, search_x + 24.0, 73.0, 30.0, Color::new(0.92, 0.92, 0.92, 1.0));
        }
        ui.texture_icon(
            &ui.search_icon,
            search_x + 142.5,
            43.5,
            37.0,
            37.0,
            Color::new(1.0, 1.0, 1.0, 0.141),
            false,
        );

        // Typing filters the item list. The search field is focused on show in
        // the original, so no clicking is required.
        if menu.rename.is_none() && !menu.delete_open {
            while let Some(c) = get_char_pressed() {
                if !c.is_control() && menu.search.len() < 60 {
                    menu.search.push(c);
                }
            }
        }
        if is_key_pressed(KeyCode::Backspace) && menu.rename.is_none() {
            menu.search.pop();
        }

        let visible = Self::filtered_entries(&menu);
        let content_height = (visible.len() as f32) * ROW_PITCH;
        let max_scroll = (content_height - LIST_HEIGHT).max(0.0);
        if menu.scroll_drag.is_none() {
            menu.scroll = menu.scroll.clamp(0.0, max_scroll);
        }
        if ui.hit(168.0, LIST_TOP, 1264.0, LIST_HEIGHT) {
            let (_, wheel) = mouse_wheel();
            if wheel != 0.0 {
                menu.scroll = (menu.scroll - wheel * 60.0).clamp(0.0, max_scroll);
            }
        }

        // Rows (clipped to the scroll viewport).
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(Some((
            ui.px(content_x) as i32,
            ui.py(LIST_TOP) as i32,
            ((content_w - 10.0) * ui.sx) as i32,
            (LIST_HEIGHT * ui.sy) as i32,
        )));
        for (slot, abs) in visible.iter().enumerate() {
            let y = LIST_TOP + slot as f32 * ROW_PITCH - menu.scroll;
            if y + ROW_HEIGHT < LIST_TOP || y > LIST_TOP + LIST_HEIGHT {
                continue;
            }
            let label = &menu.entries[*abs].label;
            let selected = menu.selected == *abs;
            let row = ui.rect(content_x, y, content_w - 10.0, ROW_HEIGHT);
            draw_rectangle_rounded(
                row,
                0.09,
                8,
                Color::new(22.0 / 255.0, 22.0 / 255.0, 22.0 / 255.0, 1.0),
            );
            draw_rectangle_rounded_lines(
                row,
                0.09,
                8,
                1.6,
                Color::new(80.0 / 255.0, 80.0 / 255.0, 80.0 / 255.0, 1.0),
            );
            if selected {
                let bar = ui.rect(content_x, y + 2.0, 12.0, ROW_HEIGHT - 4.0);
                draw_rectangle(
                    bar.x,
                    bar.y,
                    bar.w,
                    bar.h,
                    Color::new(0.478, 0.643, 0.259, 1.0),
                );
            }
            let w = ui.bold_width(label, 47.5);
            ui.bold_text(
                label,
                content_x + content_w * 0.5 - 6.0 - w * 0.5,
                y + 54.0,
                47.5,
                WHITE,
            );
        }
        gl.quad_gl.scissor(None);

        // Click selection. `ui.mouse` stays in unshifted virtual coordinates.
        if menu.rename.is_none()
            && !menu.delete_open
            && menu.scroll_drag.is_none()
            && is_mouse_button_released(MouseButton::Left)
            && ui.hit(content_x, LIST_TOP, content_w, LIST_HEIGHT)
        {
            let slot = ((ui.mouse.y - LIST_TOP + menu.scroll) / ROW_PITCH).floor() as usize;
            if slot < visible.len() {
                menu.selected = visible[slot];
            }
        }

        // Scrollbar.
        if content_height > LIST_HEIGHT {
            let thumb_h = (TRACK_HEIGHT * LIST_HEIGHT / content_height).clamp(40.0, TRACK_HEIGHT);
            let t = if max_scroll > 0.0 { menu.scroll / max_scroll } else { 0.0 };
            let thumb_y = TRACK_TOP + t * (TRACK_HEIGHT - thumb_h);
            let track = ui.rect(content_x + content_w - 9.0, TRACK_TOP, 10.0, TRACK_HEIGHT);
            draw_rectangle(
                track.x,
                track.y,
                track.w,
                track.h,
                Color::new(1.0, 1.0, 1.0, 0.06),
            );
            let thumb = ui.rect(content_x + content_w - 9.0, thumb_y, 10.0, thumb_h);
            draw_rectangle(thumb.x, thumb.y, thumb.w, thumb.h, WHITE);
        }
        // Dragging the scrollbar.
        if is_mouse_button_down(MouseButton::Left) {
            if menu
                .scroll_drag
                .is_none()
                && ui.hit(content_x + content_w - 16.0, TRACK_TOP, 20.0, TRACK_HEIGHT)
                && content_height > LIST_HEIGHT
            {
                menu.scroll_drag = Some((ui.mouse.y, menu.scroll));
            }
            if let Some((start_y, start_scroll)) = menu.scroll_drag {
                let thumb_h = (TRACK_HEIGHT * LIST_HEIGHT / content_height).clamp(40.0, TRACK_HEIGHT);
                let delta = (ui.mouse.y - start_y) / (TRACK_HEIGHT - thumb_h).max(1.0);
                menu.scroll = (start_scroll + delta * max_scroll).clamp(0.0, max_scroll);
            }
        } else {
            menu.scroll_drag = None;
        }

        // Selection bar.
        draw_rectangle_rounded(
            ui.rect(content_x, 678.0, content_w, 75.0),
            0.09,
            8,
            WHITE,
        );
        let sel_bar = ui.rect(content_x, 680.0, 12.0, 71.0);
        draw_rectangle(
            sel_bar.x,
            sel_bar.y,
            sel_bar.w,
            sel_bar.h,
            Color::new(0.478, 0.643, 0.259, 1.0),
        );
        if let Some(entry) = menu.entries.get(menu.selected) {
            let w = ui.bold_width(&entry.label, 47.5);
            ui.bold_text(
                &entry.label,
                content_x + content_w * 0.5 - 6.0 - w * 0.5,
                731.0,
                47.5,
                Color::new(50.0 / 255.0, 50.0 / 255.0, 50.0 / 255.0, 1.0),
            );
        }
        // Edit button.
        if menu.rename.is_none()
            && !menu.delete_open
            && ui.hit(content_x + content_w - 262.0, 690.0, 82.0, 51.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            if let Some(entry) = menu.entries.get(menu.selected) {
                menu.rename = Some(RenameState {
                    buffer: entry.label.clone(),
                    error: None,
                });
            }
        }
        ui.texture_icon(
            &ui.pencil_icon,
            content_x + content_w - 76.0,
            680.0,
            71.0,
            71.0,
            Color::new(0.14, 0.14, 0.14, 1.0),
            false,
        );

        // Action buttons.
        let labels = ["CANCEL", "IMPORT", "EXPORT", "DELETE", "LOAD"];
        let gap = 20.0;
        let button_w = ((content_w - gap * 4.0) / 5.0).max(1.0);
        let colors = [
            Color::new(41.0 / 255.0, 65.0 / 255.0, 72.0 / 255.0, 1.0),
            Color::new(72.0 / 255.0, 72.0 / 255.0, 72.0 / 255.0, 1.0),
            Color::new(72.0 / 255.0, 72.0 / 255.0, 72.0 / 255.0, 1.0),
            Color::new(200.0 / 255.0, 38.0 / 255.0, 34.0 / 255.0, 1.0),
            Color::new(122.0 / 255.0, 164.0 / 255.0, 66.0 / 255.0, 1.0),
        ];
        let mut clicked_button = None;
        for i in 0..5 {
            let x = content_x + i as f32 * (button_w + gap);
            let r = ui.rect(x, 801.0, button_w, 93.0);
            draw_rectangle_rounded(r, 0.1, 8, Color::new(0.957, 0.957, 0.957, 1.0));
            let w = ui.heading_width(labels[i], 67.0);
            ui.heading(
                labels[i],
                x + button_w * 0.5 - w * 0.5,
                878.0,
                67.0,
                colors[i],
            );
            if menu.rename.is_none()
                && !menu.delete_open
                && ui.hit(x, 801.0, button_w, 93.0)
                && is_mouse_button_released(MouseButton::Left)
            {
                clicked_button = Some(i);
            }
        }

        // Dialogs drawn above the list.
        if let Some(rename) = &mut menu.rename {
            draw_rectangle(
                0.0,
                0.0,
                screen_width(),
                screen_height(),
                Color::new(0.0, 0.0, 0.0, 0.93),
            );
            let heading = "RENAME";
            let w = ui.heading_width(heading, 48.0);
            ui.heading(heading, center_x - w * 0.5, 309.0, 48.0, WHITE);
            draw_rectangle_rounded(
                ui.rect(center_x - 538.0, 361.0, 1076.0, 79.0),
                0.08,
                8,
                WHITE,
            );
            while let Some(c) = get_char_pressed() {
                if !c.is_control() && !"\\/<>:\"|?*".contains(c) && rename.buffer.len() < 200 {
                    rename.buffer.push(c);
                    rename.error = None;
                }
            }
            if is_key_pressed(KeyCode::Backspace) {
                rename.buffer.pop();
                rename.error = None;
            }
            let tw = ui.bold_width(&rename.buffer, 44.0);
            ui.bold_text(
                &rename.buffer,
                center_x - tw * 0.5,
                414.0,
                44.0,
                Color::new(50.0 / 255.0, 50.0 / 255.0, 50.0 / 255.0, 1.0),
            );
            if let Some(error) = &rename.error {
                let ew = ui.text_width(error, 30.0);
                ui.text(error, center_x - ew * 0.5, 487.0, 30.0, Color::new(0.78, 0.23, 0.2, 1.0));
            }
            let rename_ok = rename.error.is_none();
            let mut confirm = false;
            let mut cancel = false;
            for (label, x, w, color, enabled) in [
                ("RENAME", center_x - 284.0, 263.0, Color::new(0.478, 0.643, 0.259, 1.0), rename_ok),
                ("CANCEL", center_x + 19.0, 265.0, Color::new(41.0 / 255.0, 65.0 / 255.0, 72.0 / 255.0, 1.0), true),
            ] {
                draw_rectangle_rounded(
                    ui.rect(x, 539.0, w, 103.0),
                    0.1,
                    8,
                    Color::new(0.957, 0.957, 0.957, if enabled { 1.0 } else { 0.2 }),
                );
                let lw = ui.heading_width(label, 66.0);
                ui.heading(
                    label,
                    x + w * 0.5 - lw * 0.5,
                    620.0,
                    66.0,
                    if enabled { color } else { Color::new(color.r, color.g, color.b, 0.2) },
                );
                if ui.hit(x, 539.0, w, 103.0) && is_mouse_button_released(MouseButton::Left) {
                    if label == "RENAME" && enabled {
                        confirm = true;
                    } else if label == "CANCEL" {
                        cancel = true;
                    }
                }
            }
            if is_key_pressed(KeyCode::Enter) && rename_ok {
                confirm = true;
            }
            if cancel {
                menu.rename = None;
            } else if confirm {
                let new_name = rename.buffer.clone();
                let kind = menu.kind;
                let exists = menu
                    .entries
                    .iter()
                    .enumerate()
                    .any(|(i, e)| i != menu.selected && e.label.eq_ignore_ascii_case(&new_name));
                if exists {
                    rename.error = Some("This name is already used.".to_string());
                } else if let Some(entry) = menu.entries.get(menu.selected) {
                    if let Some(path) = &entry.path {
                        let dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                        let ext = match kind {
                            MenuKind::Simulations => "evol",
                            MenuKind::Creatures => "creat",
                        };
                        let new_path = dir.join(format!("{new_name}.{ext}"));
                        if std::fs::rename(path, &new_path).is_ok() {
                            if let Some(loaded) = &mut self.loaded {
                                if loaded.save_path.as_deref() == Some(path.as_path()) {
                                    loaded.save_path = Some(new_path);
                                }
                            }
                        }
                    }
                    menu.rename = None;
                    menu.entries = load_menu_entries(kind);
                    menu.selected = menu.selected.min(menu.entries.len().saturating_sub(1));
                }
            }
        } else if menu.delete_open {
            draw_rectangle(
                0.0,
                0.0,
                screen_width(),
                screen_height(),
                Color::new(0.0, 0.0, 0.0, 0.93),
            );
            let name = menu
                .entries
                .get(menu.selected)
                .map(|e| e.label.clone())
                .unwrap_or_default();
            let lines = [
                "DO YOU REALLY WANT TO ",
                "DELETE THIS FILE?",
            ];
            for (i, line) in lines.iter().enumerate() {
                let w = ui.heading_width(line, 70.2);
                ui.heading(line, center_x - w * 0.5, 233.0 + 84.0 * i as f32, 70.2, WHITE);
            }
            // Name wraps at ~590 px in the reference dialog.
            const NAME_SIZE: f32 = 48.0;
            const NAME_ASPECT: f32 = 1.03;
            let mut name_lines: Vec<String> = Vec::new();
            let mut current = String::new();
            for word in name.split(' ') {
                let candidate = if current.is_empty() {
                    word.to_string()
                } else {
                    format!("{current} {word}")
                };
                if ui.bold_width(&candidate, NAME_SIZE) * NAME_ASPECT > 590.0 && !current.is_empty() {
                    name_lines.push(current);
                    current = word.to_string();
                } else {
                    current = candidate;
                }
            }
            if !current.is_empty() {
                name_lines.push(current);
            }
            for (i, line) in name_lines.iter().enumerate() {
                let w = ui.bold_width(line, NAME_SIZE) * NAME_ASPECT;
                ui.bold_text_aspect(
                    line,
                    center_x - w * 0.5,
                    411.0 + 54.0 * i as f32,
                    NAME_SIZE,
                    WHITE,
                    NAME_ASPECT,
                );
            }
            let red = "THIS CANNOT BE UNDONE!";
            let rw = ui.heading_width(red, 56.0);
            ui.heading(
                red,
                center_x - rw * 0.5,
                574.0,
                56.0,
                Color::new(200.0 / 255.0, 38.0 / 255.0, 34.0 / 255.0, 1.0),
            );
            let mut confirm = false;
            let mut cancel = false;
            for (label, x, w, color) in [
                ("DELETE", center_x - 322.0, 302.0, Color::new(200.0 / 255.0, 38.0 / 255.0, 34.0 / 255.0, 1.0)),
                ("CANCEL", center_x + 19.0, 303.0, Color::new(41.0 / 255.0, 65.0 / 255.0, 72.0 / 255.0, 1.0)),
            ] {
                draw_rectangle_rounded(ui.rect(x, 626.0, w, 99.0), 0.1, 8, Color::new(0.957, 0.957, 0.957, 1.0));
                let lw = ui.heading_width(label, 66.0);
                ui.heading(label, x + w * 0.5 - lw * 0.5, 703.0, 66.0, color);
                if ui.hit(x, 626.0, w, 99.0) && is_mouse_button_released(MouseButton::Left) {
                    if label == "DELETE" {
                        confirm = true;
                    } else {
                        cancel = true;
                    }
                }
            }
            if cancel {
                menu.delete_open = false;
            } else if confirm {
                if let Some(entry) = menu.entries.get(menu.selected) {
                    if let Some(path) = &entry.path {
                        let _ = std::fs::remove_file(path);
                    }
                }
                let kind = menu.kind;
                menu.delete_open = false;
                menu.entries = load_menu_entries(kind);
                menu.selected = menu.selected.min(menu.entries.len().saturating_sub(1));
                menu.scroll = 0.0;
            }
        } else {
            match clicked_button {
                Some(0) => {
                    self.load_menu = None;
                    return EditorEvent::None;
                }
                Some(3) => {
                    menu.delete_open = true;
                }
                Some(4) => {
                    let kind = menu.kind;
                    let entry = menu.entries.get(menu.selected).cloned();
                    if let Some(entry) = entry {
                        if let Some(path) = &entry.path {
                            match kind {
                                MenuKind::Simulations => {
                                    if let Some(data) = codec::load_simulation_file(path, true) {
                                        let generation = data.best_creatures.len() as i32 + 1;
                                        self.design = data.creature_design;
                                        self.sim_settings = data.settings;
                                        self.network_settings = data.network_settings.clone();
                                        self.loaded = Some(LoadedSimulation {
                                            chromosomes: data.current_chromosomes,
                                            best_creatures: data.best_creatures,
                                            network_settings: data.network_settings,
                                            settings: data.settings,
                                            scene: data.scene_description,
                                            start_generation: generation,
                                            last_v2_simulated_generation:
                                                data.last_v2_simulated_generation,
                                            save_path: Some(path.clone()),
                                        });
                                        self.clear_selection();
                                        self.load_menu = None;
                                        return EditorEvent::StartSimulation;
                                    }
                                    self.toast("CORRUPT SIMULATION FILE");
                                }
                                MenuKind::Creatures => {
                                    if let Some(design) = codec::load_creature_file(path) {
                                        self.set_design(design, None);
                                        // Return without re-inserting the menu at
                                        // the end of this function; loading closes
                                        // the browser immediately.
                                        return EditorEvent::None;
                                    }
                                    self.toast("CORRUPT CREATURE FILE");
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.load_menu = Some(menu);
        EditorEvent::None
    }

    fn update_save_dialog(&mut self, ui: &mut Ui) -> EditorEvent {
        let mut dialog = self.save_dialog.take().unwrap();
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.0, 0.0, 0.0, 0.93),
        );
        let heading = "CREATURE NAME:";
        let w = ui.heading_width(heading, 50.0);
        ui.heading(heading, 800.0 - w * 0.5, 266.0, 50.0, WHITE);
        draw_rectangle_rounded(
            Rect::new(536.0, 350.0, 527.0, 71.0),
            0.1,
            8,
            WHITE,
        );
        while let Some(c) = get_char_pressed() {
            if !c.is_control() && !"\\/<>:\"|?*".contains(c) && dialog.buffer.len() < 200 {
                dialog.buffer.push(c);
                let exists = local_save_dir()
                    .join("CreatureSaves")
                    .join(format!("{}.creat", dialog.buffer))
                    .exists();
                dialog.error = if exists {
                    Some(format!(
                        "The existing save for {} will be overwritten!",
                        dialog.buffer
                    ))
                } else {
                    None
                };
            }
        }
        if is_key_pressed(KeyCode::Backspace) {
            dialog.buffer.pop();
            dialog.error = None;
        }
        let tw = ui.bold_width(&dialog.buffer, 44.0);
        ui.bold_text(
            &dialog.buffer,
            800.0 - tw * 0.5,
            400.0,
            44.0,
            Color::new(50.0 / 255.0, 50.0 / 255.0, 50.0 / 255.0, 1.0),
        );
        if let Some(error) = &dialog.error {
            let ew = ui.text_width(error, 28.0);
            ui.text(error, 800.0 - ew * 0.5, 470.0, 28.0, Color::new(0.78, 0.23, 0.2, 1.0));
        }
        let mut cancel = false;
        let mut save = false;
        for (label, x, w, color) in [
            ("CANCEL", 540.0, 236.0, Color::new(41.0 / 255.0, 65.0 / 255.0, 72.0 / 255.0, 1.0)),
            ("SAVE", 824.0, 237.0, Color::new(0.478, 0.643, 0.259, 1.0)),
        ] {
            draw_rectangle_rounded(Rect::new(x, 516.0, w, 84.0), 0.1, 8, Color::new(0.957, 0.957, 0.957, 1.0));
            let lw = ui.heading_width(label, 64.0);
            ui.heading(label, x + w * 0.5 - lw * 0.5, 589.0, 64.0, color);
            if ui.hit(x, 516.0, w, 84.0) && is_mouse_button_released(MouseButton::Left) {
                if label == "CANCEL" {
                    cancel = true;
                } else {
                    save = true;
                }
            }
        }
        if is_key_pressed(KeyCode::Enter) {
            save = true;
        }
        if cancel {
            // closed
        } else if save {
            let name = dialog.buffer.clone();
            if name.is_empty() {
                dialog.error = Some("Please enter a name for your creature!".to_string());
                self.save_dialog = Some(dialog);
            } else {
                self.save_as(&name);
            }
        } else {
            self.save_dialog = Some(dialog);
        }
        EditorEvent::None
    }

    pub fn render(&self, ui: &Ui) {
        // Background is cleared once by the app shell before the canvas draws.

        if self.grid_enabled {
            let ppu = self.ppu();
            let step = self.grid_size.max(0.01);
            let top_left = self.screen_to_world(Vec2::new(0.0, 0.0));
            let bottom_right = self.screen_to_world(Vec2::new(screen_width(), screen_height()));
            let color = Color::new(0.0, 0.0, 0.0, 0.16);
            let x0 = (top_left.x / step).floor() as i32 - 1;
            let x1 = (bottom_right.x / step).ceil() as i32 + 1;
            for k in x0..=x1 {
                let x = k as f32 * step;
                let a = self.world_to_screen(Vec2::new(x, top_left.y));
                let b = self.world_to_screen(Vec2::new(x, bottom_right.y));
                draw_line(a.x, a.y, b.x, b.y, 0.11 * ppu, color);
            }
            let y0 = ((bottom_right.y - GRID_CENTER_Y) / step).floor() as i32 - 1;
            let y1 = ((top_left.y - GRID_CENTER_Y) / step).ceil() as i32 + 1;
            for k in y0..=y1 {
                let y = GRID_CENTER_Y + k as f32 * step;
                let a = self.world_to_screen(Vec2::new(top_left.x, y));
                let b = self.world_to_screen(Vec2::new(bottom_right.x, y));
                draw_line(a.x, a.y, b.x, b.y, 0.11 * ppu, color);
            }
        }

        // Bones first, then muscles, then joints (reference draw order).
        // Hovered/selected components swap to the "Selection Highlight"
        // material in the original (0.4476, 0.7964, 0.8868). Muscles use the
        // tapered MuscleMaterial2 lens; joints use radial shading.
        let ppu = self.ppu();
        let highlight = Color::new(0.4476, 0.7964, 0.8868, 1.0);
        let bone_color = crate::ui::BONE_BASE;
        for b in &self.design.bones {
            if let (Some(a), Some(e)) = (
                self.design.find_joint(b.start_joint_id),
                self.design.find_joint(b.end_joint_id),
            ) {
                let pa = self.world_to_screen(a.position);
                let pe = self.world_to_screen(e.position);
                let width = CONNECTION_WIDTH * ppu;
                // Sorting order -2: feathers render behind the bone body.
                if b.is_wing {
                    crate::ui::draw_wing(ui, pa, pe, ppu, b.inverted, 1.0);
                }
                let active = self.is_selected(Selection::Bone(b.id))
                    || self.hover == Some(Selection::Bone(b.id));
                if active {
                    crate::ui::draw_bone_flat(pa, pe, width, highlight);
                } else {
                    crate::ui::draw_bone_shaded(pa, pe, width, bone_color);
                }
            }
        }
        for m in &self.design.muscles {
            if let Some((a, b)) = self.muscle_center(m) {
                let pa = self.world_to_screen(a);
                let pb = self.world_to_screen(b);
                let active = self.is_selected(Selection::Muscle(m.id))
                    || self.hover == Some(Selection::Muscle(m.id));
                if active {
                    crate::ui::draw_capsule(pa, pb, 0.5 * ppu, highlight);
                } else {
                    crate::ui::draw_muscle_spindle(
                        pa,
                        pb,
                        0.5 * ppu,
                        crate::ui::MUSCLE_RED_CORE,
                        crate::ui::MUSCLE_RED_RIM,
                        0.96,
                    );
                }
            }
        }
        for j in &self.design.joints {
            let p = self.world_to_screen(j.position);
            let r = JOINT_RADIUS * ppu;
            let active = self.is_selected(Selection::Joint(j.id))
                || self.hover == Some(Selection::Joint(j.id));
            crate::ui::draw_joint_shaded(p, r, active, 1.0);
        }

        // Transform gizmo (E08): constant on-screen size, like
        // TransformGizmo.UpdateOrientation which divides by the camera zoom.
        if self.tool == Tool::Move && self.gizmo_armed {
            if let Some((center, scale_handle, rotation_handle)) = self.gizmo_handles() {
                let base_ppu = screen_height() / (2.0 * CAMERA_ORTHO);
                let c = self.world_to_screen(center);
                let sh = self.world_to_screen(scale_handle);
                let rh = self.world_to_screen(rotation_handle);
                let color = Color::new(0.55, 0.80, 0.88, 1.0);
                let line_width = (0.1 * base_ppu).max(1.5);
                draw_line(c.x, c.y, sh.x, sh.y, line_width, color);
                draw_line(c.x, c.y, rh.x, rh.y, line_width, color);
                let handle_r = 0.5 * base_ppu;
                draw_circle_lines(sh.x, sh.y, handle_r, line_width, color);
                draw_circle_lines(rh.x, rh.y, handle_r, line_width, color);
                // Scale = square, rotation = circle arc (reference sprites).
                let q = handle_r * 0.55;
                draw_rectangle_lines(
                    sh.x - q,
                    sh.y - q,
                    q * 2.0,
                    q * 2.0,
                    line_width,
                    color,
                );
                draw_arc(
                    rh.x,
                    rh.y,
                    18,
                    handle_r * 0.45,
                    0.0,
                    line_width,
                    300.0,
                    color,
                );
                draw_circle_lines(c.x, c.y, handle_r * 0.35, line_width * 0.8, color);
            }
        }

        // Drag previews.
        if let DragState::Active(drag) = self.drag {
            let mouse = ui.mouse;
            let physical = Vec2::new(mouse.x * ui_scale_x(), mouse.y * ui_scale_y());
            let cursor = physical;
            match drag {
                Drag::Bone { start } => {
                    if let Some(j) = self.design.joints.iter().find(|j| j.id == start) {
                        let a = self.world_to_screen(j.position);
                        crate::ui::draw_bone_shaded(a, cursor, 0.4 * ppu, Color::new(0.2, 0.2, 0.2, 0.6));
                    }
                }
                Drag::Muscle { start } => {
                    if let Some(b) = self.design.bones.iter().find(|b| b.id == start) {
                        if let Some(c) = self.bone_center(b) {
                            let a = self.world_to_screen(c);
                            crate::ui::draw_muscle_spindle(
                                a,
                                cursor,
                                0.5 * ppu,
                                crate::ui::MUSCLE_RED_CORE,
                                crate::ui::MUSCLE_RED_RIM,
                                0.5,
                            );
                        }
                    }
                }
                Drag::Select { start } => {
                    let world = self.screen_to_world(physical);
                    let a = self.world_to_screen(start);
                    let b = self.world_to_screen(world);
                    let min = Vec2::new(a.x.min(b.x), a.y.min(b.y));
                    let max = Vec2::new(a.x.max(b.x), a.y.max(b.y));
                    draw_rectangle(
                        min.x,
                        min.y,
                        max.x - min.x,
                        max.y - min.y,
                        Color::new(0.6384, 0.8494, 0.9044, 0.3569),
                    );
                }
                Drag::Move { .. } | Drag::Scale { .. } | Drag::Rotate { .. } => {}
            }
        }

        if let Some((message, _)) = &self.toast {
            let w = ui.heading_width(message, 22.0) + 50.0;
            let r = ui.rect(800.0 - w * 0.5, 700.0, w, 54.0);
            draw_rectangle_rounded(r, 0.2, 8, Color::new(0.1, 0.1, 0.1, 0.9));
            ui.centered_heading(message, 800.0, 735.0, 22.0, WHITE);
        }
        self.render_decorations(ui);
        if self.skin_open {
            self.render_skin_panel(ui);
        }
        if let Some(step) = self.onboarding_step {
            self.render_onboarding(ui, step);
        }
    }

    /// Overlays that must sit above the immediate-mode toolbar. `main` calls
    /// this after `update`, because the toolbar itself is drawn there.
    pub fn render_overlays(&self, ui: &Ui) {
        // The objective list is a floating dropdown: it covers the help and
        // settings buttons underneath, so it has to paint above the editor
        // chrome (but below the modal Help/Credits screens).
        if self.objective_menu_open
            && !self.help_open
            && !self.credits_open
            && !self.settings_open
            && !self.skin_open
            && self.onboarding_step.is_none()
        {
            self.render_objective_dropdown(ui);
        }
        if self.help_open {
            self.render_help(ui);
        }
        if self.credits_open {
            self.render_credits(ui);
        }
    }

    /// Measured 1600x900 reference: the list starts directly below the
    /// 66 px caption, is 250 px tall, uses 48 px rows and right-aligns every
    /// label at x=1546. The selected row is the pale-teal 178/201/205 band.
    fn render_objective_dropdown(&self, ui: &Ui) {
        let rx = ui.right(0.0);
        let x = 1300.0 + rx;
        draw_rectangle(
            x * ui.sx,
            234.0 * ui.sy,
            279.0 * ui.sx,
            250.0 * ui.sy,
            Color::new(239.0 / 255.0, 239.0 / 255.0, 239.0 / 255.0, 1.0),
        );
        let objectives = [
            Objective::Running,
            Objective::Jumping,
            Objective::ObstacleJump,
            Objective::Climbing,
            Objective::Flying,
        ];
        for (i, o) in objectives.iter().enumerate() {
            let y = 234.0 + i as f32 * 48.0;
            if *o == self.sim_settings.objective {
                draw_rectangle(
                    x * ui.sx,
                    y * ui.sy,
                    279.0 * ui.sx,
                    48.0 * ui.sy,
                    Color::new(178.0 / 255.0, 201.0 / 255.0, 205.0 / 255.0, 1.0),
                );
                // TextMeshPro's check glyph is not in BebasNeue; draw the
                // same 28x25 tick geometrically (reference bbox).
                let chx = (1314.0 + rx) * ui.sx;
                let chy = (y + 21.0) * ui.sy;
                draw_line(chx, chy, chx + 10.0 * ui.sx, chy + 12.0 * ui.sy, 3.0, INK);
                draw_line(
                    chx + 10.0 * ui.sx,
                    chy + 12.0 * ui.sy,
                    chx + 27.0 * ui.sx,
                    chy - 12.0 * ui.sy,
                    3.0,
                    INK,
                );
            }
            ui.right_heading(
                o.name().to_uppercase().as_str(),
                1546.0 + rx,
                y + 37.0,
                35.0,
                INK,
            );
        }
    }

    /// Ordered decoration grid (E07), exactly the 42 types from
    /// `DecorationSelectionView.orderedDecorationTypesForGrid`.
    pub fn decoration_names() -> [&'static str; 42] {
        [
            "GooglyEye", "ShiftyEyes", "EmptyEyeOval", "EmptyEyeCircle", "EmptyEyeRounded",
            "EmptyEyeSlanted", "EmptyEyeHappy", "PupilDot", "PupilTriangleCut", "PupilReflection",
            "EyebrowNormal", "EyebrowRaised", "EyebrowAngry", "MouthSmile", "MouthLaugh",
            "MouthLipSmile", "MouthWorried", "MouthLips", "MouthLipsSmall", "MouthTongue",
            "NoseBigFront", "NoseRaised", "NoseSmall", "NoseCrooked", "NoseDroopy",
            "Moustache1", "Moustache2", "Moustache3", "EarSide", "EarFront",
            "HandOpenPalm", "HandBack", "Fist", "Foot", "Shoe",
            "ShoeHighHeel", "ShoeCartoon", "Brain", "Bone", "CatEar",
            "CatWhiskers", "CatSnout",
        ]
    }

    fn decoration_bone_angle(&self, bone_id: i32) -> Option<f32> {
        let bone = self.design.find_bone(bone_id)?;
        let a = self.design.find_joint(bone.start_joint_id)?;
        let e = self.design.find_joint(bone.end_joint_id)?;
        Some((e.position.y - a.position.y).atan2(e.position.x - a.position.x))
    }

    fn decoration_world_pos(&self, d: &crate::data::creature::DecorationData) -> Option<Vec2> {
        let bone = self.design.find_bone(d.bone_id)?;
        let c = self.bone_center(bone)?;
        // Unity: position = bone.TransformPoint(offset) — offset rotates with
        // the bone, then the decoration adds its own rotation/scale.
        let bone_ang = self.decoration_bone_angle(d.bone_id).unwrap_or(0.0);
        let (s, co) = bone_ang.sin_cos();
        let off = Vec2::new(
            d.offset.x * if d.flip_x { -1.0 } else { 1.0 },
            d.offset.y * if d.flip_y { -1.0 } else { 1.0 },
        );
        Some(c + Vec2::new(co * off.x - s * off.y, s * off.x + co * off.y))
    }

    fn decoration_total_rotation(&self, d: &crate::data::creature::DecorationData) -> f32 {
        let bone_ang = self.decoration_bone_angle(d.bone_id).unwrap_or(0.0);
        bone_ang + d.rotation.to_radians()
    }

    fn render_decorations(&self, ui: &Ui) {
        for d in &self.design.decorations {
            let Some(w) = self.decoration_world_pos(d) else {
                continue;
            };
            let p = self.world_to_screen(w);
            let rot = self.decoration_total_rotation(d);
            // Screen y is flipped vs world: negate the rotation.
            let screen_rot = -rot;
            let scale = d.scale.max(0.1);
            let ppu = self.ppu();
            let selected = self.decoration_selection == Some(d.id);
            let mut tint = WHITE;
            if selected {
                tint = Color::new(0.62, 0.88, 0.95, 1.0);
            }
            let drawn = self.draw_decoration_sprite(ui, d.decoration_type, p, scale * ppu, screen_rot, d.flip_x, d.flip_y, tint);
            if !drawn {
                // Clean-checkout fallback (should be unreachable when the
                // atlas is present): line-art icon at the same transform.
                Self::draw_decoration_fallback(p, 28.0 * scale * ui.scale(), d.decoration_type, tint);
            }
            if selected {
                // Selection highlight ring + bone connection thread (the
                // original shows the link when VisualizeConnection is on).
                draw_circle_lines(p.x, p.y, 30.0 * scale * ui.scale(), 2.0, Color::new(0.4476, 0.7964, 0.8868, 1.0));
                if let Some(bone) = self.design.find_bone(d.bone_id) {
                    if let Some(c) = self.bone_center(bone) {
                        let bp = self.world_to_screen(c);
                        draw_line(p.x, p.y, bp.x, bp.y, 1.5, Color::new(0.4476, 0.7964, 0.8868, 0.7));
                    }
                }
            }
        }
    }

    /// Draw one decoration sprite; returns false when no atlas is loaded.
    fn draw_decoration_sprite(
        &self,
        ui: &Ui,
        decoration_type: i32,
        center_px: Vec2,
        ppu: f32,
        rotation: f32,
        flip_x: bool,
        flip_y: bool,
        tint: Color,
    ) -> bool {
        if decoration_type == 0 {
            if let Some(tex) = &ui.googly_eye {
                let world_d = 0.55 * 2.0;
                let s = world_d * ppu;
                draw_texture_ex(
                    tex,
                    center_px.x - s * 0.5,
                    center_px.y - s * 0.5,
                    tint,
                    DrawTextureParams {
                        dest_size: Some(Vec2::new(s, s)),
                        source: None,
                        rotation,
                        flip_x,
                        flip_y,
                        pivot: Some(center_px),
                    },
                );
                return true;
            }
            return false;
        }
        let (Some(atlas), Some(src)) = (&ui.skin_atlas, crate::ui::skin_src_rect(decoration_type)) else {
            return false;
        };
        // Sprite world size = pixels / 100 (PixelsToUnits) * decoration scale.
        // `ppu` here is already world->screen * decoration scale.
        let dw = src.w / 100.0 * ppu;
        let dh = src.h / 100.0 * ppu;
        draw_texture_ex(
            atlas,
            center_px.x - dw * 0.5,
            center_px.y - dh * 0.5,
            tint,
            DrawTextureParams {
                dest_size: Some(Vec2::new(dw, dh)),
                source: Some(Rect::new(src.x, src.y, src.w, src.h)),
                rotation,
                flip_x,
                flip_y,
                pivot: Some(center_px),
            },
        );
        true
    }

    /// Line-art fallback icons matching the reference cell art style (thin
    /// dark outlines on white). Used in the SKIN grid and on-canvas when
    /// `skin_components.png` is unavailable (clean checkout without assets).
    fn draw_decoration_fallback(center_px: Vec2, size_px: f32, decoration_type: i32, tint: Color) {
        let s = size_px.max(6.0);
        let line = Color::new(0.18, 0.18, 0.18, tint.a);
        let name = Self::decoration_names()
            .get(decoration_type.max(0) as usize)
            .copied()
            .unwrap_or("");
        // White chip behind the glyph so it reads on the grey canvas.
        draw_circle(center_px.x, center_px.y, s * 0.52, WHITE);
        if decoration_type == 0 || name.starts_with("EmptyEye") || name == "ShiftyEyes" {
            // Eye outline + pupil.
            draw_circle_lines(center_px.x, center_px.y, s * 0.38, 1.6, line);
            draw_circle(center_px.x + s * 0.06, center_px.y + s * 0.04, s * 0.13, line);
        } else if name.starts_with("Pupil") {
            draw_circle(center_px.x, center_px.y, s * 0.16, line);
            if name.contains("Triangle") {
                draw_triangle(
                    Vec2::new(center_px.x, center_px.y - s * 0.3),
                    Vec2::new(center_px.x - s * 0.2, center_px.y + s * 0.18),
                    Vec2::new(center_px.x + s * 0.2, center_px.y + s * 0.18),
                    line,
                );
            }
        } else if name.starts_with("Eyebrow") {
            let w = s * 0.7;
            draw_line(center_px.x - w * 0.5, center_px.y + s * (if name.contains("Angry") { 0.1 } else { -0.05 }), center_px.x + w * 0.5, center_px.y - s * 0.12, 2.2, line);
        } else if name.starts_with("Mouth") {
            // Smile / laugh arcs; lips get a second arc.
            draw_arc(center_px.x, center_px.y - s * 0.08, 10, s * 0.30, 20.0, 3.0, 140.0, line);
            if name.contains("Lip") || name.contains("Laugh") {
                draw_arc(center_px.x, center_px.y - s * 0.02, 10, s * 0.30, 200.0, 2.0, 140.0, line);
            }
        } else if name.starts_with("Nose") {
            draw_triangle(
                Vec2::new(center_px.x - s * 0.16, center_px.y + s * 0.2),
                Vec2::new(center_px.x + s * 0.16, center_px.y + s * 0.2),
                Vec2::new(center_px.x, center_px.y - s * 0.25),
                line,
            );
        } else if name.starts_with("Moustache") {
            draw_arc(center_px.x - s * 0.2, center_px.y, 8, s * 0.22, 200.0, 2.4, 140.0, line);
            draw_arc(center_px.x + s * 0.2, center_px.y, 8, s * 0.22, 340.0, 2.4, 140.0, line);
        } else if name.starts_with("Ear") || name.starts_with("CatEar") {
            draw_triangle(
                Vec2::new(center_px.x - s * 0.2, center_px.y + s * 0.25),
                Vec2::new(center_px.x + s * 0.2, center_px.y + s * 0.25),
                Vec2::new(center_px.x, center_px.y - s * 0.3),
                line,
            );
        } else if name.starts_with("Hand") || name == "Fist" {
            draw_circle_lines(center_px.x, center_px.y, s * 0.26, 1.8, line);
            draw_line(center_px.x - s * 0.26, center_px.y, center_px.x + s * 0.26, center_px.y, 1.4, line);
        } else if name.starts_with("Foot") || name.starts_with("Shoe") {
            draw_rectangle_lines(center_px.x - s * 0.3, center_px.y - s * 0.12, s * 0.6, s * 0.28, 1.8, line);
        } else if name == "Brain" {
            draw_circle_lines(center_px.x, center_px.y, s * 0.3, 1.8, line);
            draw_circle_lines(center_px.x - s * 0.12, center_px.y, s * 0.18, 1.2, line);
        } else if name == "Bone" {
            draw_line(center_px.x - s * 0.3, center_px.y + s * 0.2, center_px.x + s * 0.3, center_px.y - s * 0.2, 3.0, line);
            draw_circle(center_px.x - s * 0.3, center_px.y + s * 0.2, s * 0.1, line);
            draw_circle(center_px.x + s * 0.3, center_px.y - s * 0.2, s * 0.1, line);
        } else {
            // CatWhiskers / CatSnout / default: three whisker lines.
            for k in -1..=1 {
                draw_line(
                    center_px.x - s * 0.35,
                    center_px.y + k as f32 * s * 0.12,
                    center_px.x + s * 0.35,
                    center_px.y + k as f32 * s * 0.16,
                    1.6,
                    line,
                );
            }
        }
    }

    /// Left-docked SKIN grid matching `orig_skin_menu.png`: "SKIN" title,
    /// 3-column white cells with thin borders, teal 3px selection, scrollbar
    /// on the right. Icons are atlas sprites when available, line-art
    /// otherwise — never text labels.
    fn skin_layout() -> (f32, f32, f32, f32, f32) {
        // (panel_x, panel_y, panel_w, panel_h, cell_px)
        (20.0, 215.0, 285.0, 525.0, 80.0)
    }

    fn render_skin_panel(&self, ui: &Ui) {
        ui.heading("SKIN", 35.0, 195.0, 44.0, INK);
        let (px, py, pw, ph, cell) = Self::skin_layout();
        let gap = 10.0;
        let panel = ui.rect(px, py, pw, ph);
        draw_rectangle(panel.x, panel.y, panel.w, panel.h, WHITE);
        draw_rectangle_lines(panel.x, panel.y, panel.w, panel.h, 1.2, BUTTON_BORDER);
        // Scrollable 3-column grid; 14 rows for 42 types.
        let cols = 3_usize;
        let stride = cell + gap;
        let content_h = 14.0 * stride;
        let max_scroll = (content_h - (ph - 20.0)).max(0.0);
        let scroll = self.skin_scroll.clamp(0.0, max_scroll);
        for i in 0..42 {
            let col = (i % cols) as f32;
            let row = (i / cols) as f32;
            let x = px + 15.0 + col * stride;
            let y = py + 10.0 + row * stride - scroll;
            if y + cell < py || y > py + ph {
                continue;
            }
            let selected = self.selected_decoration as usize == i;
            let r = ui.rect(x, y, cell, cell);
            draw_rectangle(r.x, r.y, r.w, r.h, WHITE);
            // Cell icon: atlas sprite or line-art fallback.
            let cx = (x + cell * 0.5) * ui.sx;
            let cy = (y + cell * 0.5) * ui.sy;
            let mut drew_sprite = false;
            if (i as i32) == 0 {
                if let Some(tex) = &ui.googly_eye {
                    let s = cell * 0.72;
                    draw_texture_ex(
                        tex,
                        cx - s * ui.sx * 0.5,
                        cy - s * ui.sy * 0.5,
                        WHITE,
                        DrawTextureParams {
                            dest_size: Some(Vec2::new(s * ui.sx, s * ui.sy)),
                            ..Default::default()
                        },
                    );
                    drew_sprite = true;
                }
        } else if let (Some(atlas), Some(src)) = (&ui.skin_atlas, crate::ui::skin_src_rect(i as i32)) {
                // Fit sprite into the cell preserving aspect.
                let fit = (cell * 0.78) / src.w.max(src.h);
                let dw = src.w * fit;
                let dh = src.h * fit;
                draw_texture_ex(
                    atlas,
                    cx - dw * ui.sx * 0.5,
                    cy - dh * ui.sy * 0.5,
                    WHITE,
                    DrawTextureParams {
                        dest_size: Some(Vec2::new(dw * ui.sx, dh * ui.sy)),
                        source: Some(Rect::new(src.x, src.y, src.w, src.h)),
                        ..Default::default()
                    },
                );
                drew_sprite = true;
            }
            if !drew_sprite {
                Self::draw_decoration_fallback(
                    Vec2::new(cx, cy),
                    cell * 0.62 * ui.scale(),
                    i as i32,
                    WHITE,
                );
            }
            // Borders: teal 3px when selected, thin grey otherwise.
            if selected {
                draw_rectangle_lines(r.x, r.y, r.w, r.h, 3.0, TEAL);
            } else {
                draw_rectangle_lines(r.x, r.y, r.w, r.h, 1.2, Color::new(0.62, 0.62, 0.62, 1.0));
            }
        }
        // Scrollbar.
        if max_scroll > 0.0 {
            let track = ui.rect(px + pw - 14.0, py + 8.0, 6.0, ph - 16.0);
            draw_rectangle(track.x, track.y, track.w, track.h, Color::new(0.88, 0.88, 0.88, 1.0));
            let knob_h = ((ph - 16.0) * (ph - 20.0) / content_h).max(24.0 * ui.sy);
            let knob_y = track.y + (track.h - knob_h) * (scroll / max_scroll);
            draw_rectangle(track.x, knob_y, track.w, knob_h, Color::new(0.55, 0.55, 0.55, 1.0));
        }
    }

    fn update_skin_panel(&mut self, ui: &Ui) -> bool {
        // Returns true when the click was consumed by the panel.
        if !self.skin_open {
            return false;
        }
        // Wheel scrolls the grid when hovering the panel.
        let (px, py, pw, ph, cell) = Self::skin_layout();
        if ui.hit(px, py, pw, ph) {
            let (_, wheel) = mouse_wheel();
            if wheel != 0.0 {
                self.skin_scroll = (self.skin_scroll - wheel * 0.25).max(0.0);
            }
        }
        // BACK button (bottom-left, same rect as SKIN when closed).
        if is_mouse_button_released(MouseButton::Left) && ui.hit(25.0, 805.0, 127.0, 73.0) {
            self.skin_open = false;
            return true;
        }
        if is_mouse_button_released(MouseButton::Left) {
            let cols = 3_usize;
            let gap = 10.0;
            let stride = cell + gap;
            let content_h = 14.0 * stride;
            let max_scroll = (content_h - (ph - 20.0)).max(0.0);
            let scroll = self.skin_scroll.clamp(0.0, max_scroll);
            for i in 0..42 {
                let col = (i % cols) as f32;
                let row = (i / cols) as f32;
                let x = px + 15.0 + col * stride;
                let y = py + 10.0 + row * stride - scroll;
                if y + cell < py || y > py + ph {
                    continue;
                }
                if ui.hit(x, y, cell, cell) {
                    self.selected_decoration = i as i32;
                    // Single click places immediately on the selected bone,
                    // matching the fast original workflow.
                    self.place_selected_decoration();
                    return true;
                }
            }
            if ui.hit(px, py, pw, ph) {
                return true;
            }
            self.skin_open = false;
            return true;
        }
        // Keyboard: Delete removes the selected decoration, Esc closes.
        // R/F/V/+/- adjust the selected decoration without leaving the grid
        // (rotate 15 deg, flip X/Y, scale), matching the editor's transform
        // handles.
        if is_key_pressed(KeyCode::Escape) {
            self.skin_open = false;
            return true;
        }
        if self.decoration_selection.is_some() {
            if is_key_pressed(KeyCode::Delete) || is_key_pressed(KeyCode::Backspace) {
                self.delete_selected_decoration();
                return true;
            }
            if is_key_pressed(KeyCode::R) {
                self.rotate_selected_decoration(15.0);
                return true;
            }
            if is_key_pressed(KeyCode::F) {
                self.flip_selected_decoration(true, false);
                return true;
            }
            if is_key_pressed(KeyCode::V) {
                self.flip_selected_decoration(false, true);
                return true;
            }
            if is_key_pressed(KeyCode::Equal) || is_key_pressed(KeyCode::KpAdd) {
                self.scale_selected_decoration(1.2);
                return true;
            }
            if is_key_pressed(KeyCode::Minus) || is_key_pressed(KeyCode::KpSubtract) {
                self.scale_selected_decoration(1.0 / 1.2);
                return true;
            }
        }
        true
    }

    fn selected_bone_id(&self) -> Option<i32> {
        match self.selected_one() {
            Some(Selection::Bone(id)) => Some(id),
            _ => self.design.bones.first().map(|b| b.id),
        }
    }

    fn default_scale_for(decoration_type: i32) -> f32 {
        // Mirrors `DecorationUtils.DefaultScaleForDecoration`.
        match decoration_type {
            0 => 2.0, // GooglyEye
            1 => 1.2, // ShiftyEyes
            _ => {
                let name = Self::decoration_names()
                    .get(decoration_type.max(0) as usize)
                    .copied()
                    .unwrap_or("");
                if name.starts_with("Moustache") {
                    3.0
                } else if name.starts_with("Mouth")
                    || name.starts_with("Nose")
                    || name.starts_with("Ear")
                    || name.starts_with("Hand")
                    || name == "Fist"
                    || name.starts_with("Foot")
                    || name.starts_with("Shoe")
                    || name == "Brain"
                    || name == "Bone"
                {
                    2.0
                } else {
                    1.4
                }
            }
        }
    }

    fn place_selected_decoration(&mut self) {
        let Some(bone_id) = self.selected_bone_id() else {
            self.toast("SELECT A BONE FIRST");
            return;
        };
        self.push_undo();
        let id = self.design.next_id();
        let dtype = self.selected_decoration;
        self.design.decorations.push(crate::data::creature::DecorationData {
            id,
            bone_id,
            offset: Vec2::ZERO,
            scale: Self::default_scale_for(dtype),
            rotation: 0.0,
            flip_x: false,
            flip_y: false,
            decoration_type: dtype,
        });
        self.decoration_selection = Some(id);
        self.modified = true;
    }

    fn reorder_selected_decoration(&mut self, delta: i32) -> bool {
        let Some(sel) = self.decoration_selection else {
            return false;
        };
        let old = self.design.clone();
        let changed = change_decoration_order_by(&mut self.design.decorations, &[sel], delta);
        if changed {
            self.undo.push(old);
            if self.undo.len() > 100 {
                self.undo.remove(0);
            }
            self.redo.clear();
            self.modified = true;
        }
        changed
    }

    fn flip_selected_decoration(&mut self, fx: bool, fy: bool) {
        let Some(sel) = self.decoration_selection else {
            return;
        };
        let idx = self.design.decorations.iter().position(|d| d.id == sel);
        let Some(i) = idx else { return; };
        self.push_undo();
        if let Some(d) = self.design.decorations.get_mut(i) {
            if fx {
                d.flip_x = !d.flip_x;
            }
            if fy {
                d.flip_y = !d.flip_y;
            }
            self.modified = true;
        }
    }

    fn scale_selected_decoration(&mut self, factor: f32) {
        let Some(sel) = self.decoration_selection else {
            return;
        };
        let idx = self.design.decorations.iter().position(|d| d.id == sel);
        let Some(i) = idx else { return; };
        self.push_undo();
        if let Some(d) = self.design.decorations.get_mut(i) {
            d.scale = (d.scale * factor).clamp(0.1, 8.0);
            self.modified = true;
        }
    }

    fn rotate_selected_decoration(&mut self, degrees: f32) {
        let Some(sel) = self.decoration_selection else {
            return;
        };
        let idx = self.design.decorations.iter().position(|d| d.id == sel);
        let Some(i) = idx else { return; };
        self.push_undo();
        if let Some(d) = self.design.decorations.get_mut(i) {
            d.rotation = (d.rotation + degrees) % 360.0;
            self.modified = true;
        }
    }

    fn delete_selected_decoration(&mut self) {
        let Some(sel) = self.decoration_selection else {
            return;
        };
        self.push_undo();
        self.design.decorations.retain(|d| d.id != sel);
        self.decoration_selection = None;
        self.modified = true;
    }

    fn onboarding_text(step: usize) -> (&'static str, &'static str) {
        match step {
            0 => ("1. PLACE JOINTS", "Joints are the body points. Place them with the Joint tool."),
            1 => ("2. CONNECT THE JOINTS WITH BONES", "Drag from joint to joint with the Bone tool."),
            2 => ("3. CONNECT THE BONES WITH MUSCLES", "Drag from bone to bone with the Muscle tool."),
            3 => (
                "4. SELECT BONES AND TURN THEM INTO WINGS (OPTIONAL)",
                "Select a bone in the inspector and enable WING.",
            ),
            4 => (
                "CLICK ON \"EVOLVE\" AND WATCH YOUR CREATURE IMPROVE",
                "The selected task trains a population with basic machine learning.",
            ),
            _ => (
                "CLICK ON THE QUESTION MARK FOR MORE DETAILS",
                "The help screen explains every editor and simulation control.",
            ),
        }
    }

    fn render_onboarding(&self, ui: &Ui, step: usize) {
        let (title, body) = Self::onboarding_text(step);
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.0, 0.0, 0.0, 0.93),
        );
        self.render_onboarding_figure(ui, step);
        ui.centered_heading(title, 800.0, 82.0, 40.0, WHITE);
        ui.centered_heading(body, 800.0, 126.0, 22.0, Color::new(0.88, 0.88, 0.88, 1.0));
        // Buttons follow OnboardingScreen.Refresh: NEXT + SKIP before the last
        // step, HELP on the last step, and EVOLVE highlighted on step 4.
        let vis = onboarding_visibility(step);
        if vis.skip {
            let skip_rect = ui.rect(25.0, 805.0, 127.0, 73.0);
            draw_rectangle_rounded(skip_rect, 0.1, 8, Color::new(0.96, 0.96, 0.96, 1.0));
            ui.centered_heading("SKIP", 88.5, 854.0, 38.0, TEAL);
        }
        if vis.next {
            let next_rect = ui.rect(900.0, 805.0, 180.0, 64.0);
            draw_rectangle_rounded(next_rect, 0.1, 8, Color::new(0.96, 0.96, 0.96, 1.0));
            ui.centered_heading("NEXT", 990.0, 849.0, 34.0, TEAL);
        }
        if vis.evolve {
            let evolve_rect = ui.rect(1390.0, 746.0, 188.0, 136.0);
            draw_rectangle_rounded(evolve_rect, 0.12, 8, TEAL);
            ui.centered_heading("EVOLVE", 1484.0, 872.0, 48.0, WHITE);
        }
        if vis.done {
            let done_rect = ui.rect(900.0, 805.0, 180.0, 64.0);
            draw_rectangle_rounded(done_rect, 0.1, 8, Color::new(0.96, 0.96, 0.96, 1.0));
            ui.centered_heading("DONE", 990.0, 849.0, 34.0, TEAL);
        }
        if vis.help {
            let help_rect = ui.rect(1400.0, 805.0, 140.0, 64.0);
            draw_rectangle_rounded(help_rect, 0.1, 8, Color::new(0.96, 0.96, 0.96, 1.0));
            ui.centered_heading("HELP", 1470.0, 849.0, 30.0, TEAL);
        }
    }

    /// OnboardingScreen.Refresh: joints on steps 0-2, bones on 1-2, muscles on
    /// 2, wing on 3. The six joints also give E02 its default demo layout.
    fn render_onboarding_figure(&self, ui: &Ui, step: usize) {
        let vis = onboarding_visibility(step);
        let center = Vec2::new(
            ui::CANVAS_W * 0.5 * ui.sx,
            ui::CANVAS_H * 0.5 * ui.sy,
        );
        let to_screen = |p: Vec2| {
            center
                + Vec2::new(
                    p.x * ONBOARDING_SCALE * ui.sx,
                    -p.y * ONBOARDING_SCALE * ui.sy,
                )
        };

        if vis.bones {
            for (c, length, angle) in ONBOARDING_BONES {
                let (s, co) = angle.to_radians().sin_cos();
                let half = Vec2::new(co, s) * (length * 0.5);
                let a = to_screen(c - half);
                let b = to_screen(c + half);
                crate::ui::draw_bone_shaded(
                    a,
                    b,
                    (22.0 * ui.scale()).max(6.0),
                    Color::new(0.38, 0.72, 0.78, 1.0),
                );
            }
        }
        if vis.muscles {
            for (c, length, angle) in ONBOARDING_MUSCLES {
                let (s, co) = angle.to_radians().sin_cos();
                let half = Vec2::new(co, s) * (length * 0.5);
                let a = to_screen(c - half);
                let b = to_screen(c + half);
                crate::ui::draw_muscle_spindle(
                    a,
                    b,
                    (14.0 * ui.scale()).max(4.0),
                    crate::ui::MUSCLE_RED_CORE,
                    crate::ui::MUSCLE_RED_RIM,
                    1.0,
                );
            }
        }
        if vis.wing {
            // `Feathers 1` / `Feathers 2` are standalone Images on the 600x600
            // onboarding canvas (EditorScene), not parented to the bones.
            if let Some(texture) = &ui.feathers {
                for (pos, size, angle) in [
                    (Vec2::new(40.7, 17.5), Vec2::new(195.2, 33.5), 6.951_f32),
                    (Vec2::new(-129.7, 55.5), Vec2::new(140.9, 33.5), -40.044),
                ] {
                    let c = to_screen(pos);
                    let w = size.x * ONBOARDING_SCALE * ui.sx;
                    let h = size.y * ONBOARDING_SCALE * ui.sy;
                    draw_texture_ex(
                        texture,
                        c.x - w * 0.5,
                        c.y - h * 0.5,
                        Color::new(1.0, 0.70148605, 0.0, 1.0),
                        DrawTextureParams {
                            dest_size: Some(Vec2::new(w, h)),
                            source: Some(Rect::new(
                                12.001932,
                                4.00886,
                                875.92194,
                                190.91502,
                            )),
                            rotation: -angle.to_radians(),
                            ..Default::default()
                        },
                    );
                }
            }
        }
        if vis.joints {
            for p in ONBOARDING_JOINTS {
                crate::ui::draw_joint_shaded(
                    to_screen(p),
                    (17.0 * ui.scale()).max(5.0),
                    false,
                    1.0,
                );
            }
        }
    }

    fn update_onboarding(&mut self, ui: &Ui) -> bool {
        let Some(mut step) = self.onboarding_step else {
            return false;
        };
        let vis = onboarding_visibility(step);
        let next = vis.next
            && (is_key_pressed(KeyCode::N)
                || (ui.hit(900.0, 805.0, 180.0, 64.0)
                    && is_mouse_button_released(MouseButton::Left)));
        let skip = is_key_pressed(KeyCode::Escape)
            || (vis.skip
                && (is_key_pressed(KeyCode::S)
                    || (ui.hit(25.0, 805.0, 127.0, 73.0)
                        && is_mouse_button_released(MouseButton::Left))));
        let help = vis.help
            && (is_key_pressed(KeyCode::H)
                || (ui.hit(1400.0, 805.0, 140.0, 64.0)
                    && is_mouse_button_released(MouseButton::Left)));
        let done = vis.done
            && ui.hit(900.0, 805.0, 180.0, 64.0)
            && is_mouse_button_released(MouseButton::Left);
        if help {
            self.help_open = true;
            self.help_tab = 0;
            self.help_scroll = 0.0;
            self.help_language_open = false;
            self.onboarding_step = None;
            return true;
        }
        if done {
            self.onboarding_step = None;
            return true;
        }
        if skip {
            self.onboarding_step = None;
            return true;
        }
        if next {
            step += 1;
            if step >= 6 {
                self.onboarding_step = None;
            } else {
                self.onboarding_step = Some(step);
            }
            return true;
        }
        // Block world input while onboarding is visible.
        true
    }

    fn render_help(&self, ui: &Ui) {
        let pages = self.help.pages(self.language);
        let tab = self.help_tab.min(pages.len().saturating_sub(1));
        let russian = self.language == crate::localization::Lang::Ru;
        let text_color = Color::new(0.868, 0.868, 0.868, 1.0);

        // HelpViewController's panel is a full-screen dark surface; the
        // section list hugs the left edge and the page scrolls on the right.
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.12, 0.12, 0.12, 1.0),
        );

        for (i, page) in pages.iter().enumerate() {
            let y = HELP_SECTION_TOP + i as f32 * HELP_SECTION_STEP;
            let color = if i == tab {
                WHITE
            } else {
                Color::new(0.62, 0.62, 0.62, 1.0)
            };
            ui.help_bold_text(&page.title, HELP_SECTION_X, y + 22.0, 22.0, color, russian);
        }

        if let Some(page) = pages.get(tab) {
            let (lines, content_height) = layout_help_page(ui, &page.text, russian);
            let max_scroll = (content_height - HELP_VIEW_H).max(0.0);
            let scroll = self.help_scroll.min(max_scroll);
            for line in &lines {
                let top = HELP_VIEW_TOP - scroll + line.top;
                // The reference ScrollRect masks partially visible lines.
                if top < HELP_VIEW_TOP || top + line.height > HELP_VIEW_TOP + HELP_VIEW_H + 0.5 {
                    continue;
                }
                let baseline = top + line.text_size * 0.82;
                for item in &line.items {
                    if let Some(text) = &item.text {
                        if item.bold {
                            ui.help_bold_text(
                                text,
                                HELP_TEXT_X + item.x,
                                baseline,
                                item.size,
                                text_color,
                                russian,
                            );
                        } else {
                            ui.help_text(
                                text,
                                HELP_TEXT_X + item.x,
                                baseline,
                                item.size,
                                text_color,
                                russian,
                            );
                        }
                    } else if let Some(index) = item.sprite {
                        let sprite_top = top + (line.height - item.sprite_height) * 0.5;
                        ui.help_sprite(
                            index,
                            HELP_TEXT_X + item.x,
                            sprite_top,
                            item.sprite_height,
                            1.0,
                        );
                    }
                }
            }
        }

        // BACK button (HelpViewController.BackButtonClicked).
        let back = ui.rect(HELP_BACK_X, HELP_BACK_Y, HELP_BACK_W, HELP_BACK_H);
        draw_rectangle_lines(back.x, back.y, back.w, back.h, 2.0, WHITE);
        ui.help_bold_text("Back", HELP_BACK_X + 14.0, HELP_BACK_Y + 35.0, 30.0, WHITE, false);

        self.render_help_language_dropdown(ui, russian);
    }

    fn render_help_language_dropdown(&self, ui: &Ui, russian: bool) {
        let slot = self.language.help_slot();
        draw_rectangle(
            HELP_LANG_X * ui.sx,
            HELP_LANG_Y * ui.sy,
            HELP_LANG_W * ui.sx,
            HELP_LANG_H * ui.sy,
            WHITE,
        );
        draw_rectangle_lines(
            HELP_LANG_X * ui.sx,
            HELP_LANG_Y * ui.sy,
            HELP_LANG_W * ui.sx,
            HELP_LANG_H * ui.sy,
            1.0,
            Color::new(0.72, 0.72, 0.72, 1.0),
        );
        draw_help_flag(ui, slot, HELP_LANG_X + 30.6, HELP_LANG_Y + 8.0, 43.4, 28.7);
        ui.help_bold_text(
            self.language.name(),
            HELP_LANG_X + 78.0,
            HELP_LANG_Y + 28.0,
            18.0,
            Color::new(0.08, 0.08, 0.08, 1.0),
            russian,
        );
        let ax = HELP_LANG_X + HELP_LANG_W - 18.0;
        let ay = HELP_LANG_Y + HELP_LANG_H * 0.5;
        draw_triangle(
            Vec2::new((ax - 6.0) * ui.sx, (ay - 3.0) * ui.sy),
            Vec2::new((ax + 6.0) * ui.sx, (ay - 3.0) * ui.sy),
            Vec2::new(ax * ui.sx, (ay + 5.0) * ui.sy),
            Color::new(0.15, 0.15, 0.15, 1.0),
        );

        if !self.help_language_open {
            return;
        }
        for (row, lang) in crate::localization::HELP_LANGUAGES.iter().enumerate() {
            let y = HELP_LANG_Y + HELP_LANG_H + row as f32 * HELP_LANG_H;
            let hovered = ui.hit(HELP_LANG_X, y, HELP_LANG_W, HELP_LANG_H);
            draw_rectangle(
                HELP_LANG_X * ui.sx,
                y * ui.sy,
                HELP_LANG_W * ui.sx,
                HELP_LANG_H * ui.sy,
                if hovered {
                    Color::new(0.86, 0.86, 0.86, 1.0)
                } else {
                    WHITE
                },
            );
            draw_rectangle_lines(
                HELP_LANG_X * ui.sx,
                y * ui.sy,
                HELP_LANG_W * ui.sx,
                HELP_LANG_H * ui.sy,
                1.0,
                Color::new(0.72, 0.72, 0.72, 1.0),
            );
            draw_help_flag(ui, lang.help_slot(), HELP_LANG_X + 30.6, y + 8.0, 43.4, 28.7);
            ui.help_bold_text(
                lang.name(),
                HELP_LANG_X + 78.0,
                y + 28.0,
                18.0,
                Color::new(0.08, 0.08, 0.08, 1.0),
                russian,
            );
        }
    }

    fn render_credits(&self, ui: &Ui) {
        draw_rectangle(0.0, 0.0, screen_width(), screen_height(), Color::new(0.0, 0.0, 0.0, 0.5));
        let panel = ui.rect(500.0, 250.0, 600.0, 400.0);
        draw_rectangle(panel.x, panel.y, panel.w, panel.h, WHITE);
        draw_rectangle_lines(panel.x, panel.y, panel.w, panel.h, 2.0, TEAL);
        ui.centered_heading("CREDITS", 800.0, 300.0, 36.0, INK);
        ui.centered_heading("Evolution Rust (unofficial)", 800.0, 350.0, 24.0, INK);
        ui.centered_heading("Original Evolution by Keiwan Donyagard", 800.0, 385.0, 20.0, MUTED);
        ui.centered_heading("Unofficial fan port - no license granted", 800.0, 415.0, 20.0, MUTED);
        ui.centered_heading("Version 0.1.0 - macroquad + Rayon", 800.0, 445.0, 20.0, MUTED);
        ui.centered_heading("keiwando.com/evolution", 800.0, 490.0, 18.0, TEAL);
        ui.centered_heading("CLOSE (Esc)", 800.0, 600.0, 22.0, TEAL);
    }
}

fn ui_scale_x() -> f32 {
    ui::canvas_metrics(screen_width(), screen_height()).0
}
fn ui_scale_y() -> f32 {
    ui::canvas_metrics(screen_width(), screen_height()).0
}

fn point_segment_distance(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-9 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

pub(crate) fn recombination_name(a: RecombinationAlgorithm) -> &'static str {
    match a {
        RecombinationAlgorithm::OnePointCrossover => "One Point",
        RecombinationAlgorithm::MultiPointCrossover => "Multi Point",
        RecombinationAlgorithm::UniformCrossover => "Uniform",
    }
}

pub(crate) fn mutation_name(a: MutationAlgorithm) -> &'static str {
    match a {
        MutationAlgorithm::Chunk => "Chunk",
        MutationAlgorithm::Global => "Global",
        MutationAlgorithm::Inversion => "Inversion",
    }
}

pub(crate) fn settings_button(ui: &Ui, label: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
    let r = ui.rect(x, y, w, h);
    draw_rectangle_rounded(r, 0.22, 8, Color::new(0.36, 0.36, 0.36, 1.0));
    ui.centered_heading(label, x + w * 0.5, y + 31.0, 30.0, WHITE);
    ui.hit(x, y, w, h) && is_mouse_button_released(MouseButton::Left)
}

fn arrow_triangle(ui: &Ui, cx: f32, cy: f32, dir: f32, color: Color) {
    let s = 11.0;
    let a = Vec2::new(cx + dir * s, cy);
    let b = Vec2::new(cx - dir * s * 0.55, cy - s);
    let c = Vec2::new(cx - dir * s * 0.55, cy + s);
    draw_triangle(
        Vec2::new(a.x * ui.sx, a.y * ui.sy),
        Vec2::new(b.x * ui.sx, b.y * ui.sy),
        Vec2::new(c.x * ui.sx, c.y * ui.sy),
        color,
    );
}

pub(crate) fn multiselect(ui: &Ui, x: f32, y: f32, w: f32, h: f32, value: &str, center_x: f32) -> i32 {
    let mut delta = 0;
    let cy = y + h * 0.5;
    let left_cx = x + 12.0;
    let right_cx = x + w - 12.0;
    if ui.hit(left_cx - 20.0, y, 40.0, h) && is_mouse_button_released(MouseButton::Left) {
        delta = -1;
    }
    if ui.hit(right_cx - 20.0, y, 40.0, h) && is_mouse_button_released(MouseButton::Left) {
        delta = 1;
    }
    arrow_triangle(ui, left_cx, cy, -1.0, WHITE);
    arrow_triangle(ui, right_cx, cy, 1.0, WHITE);
    ui.centered_heading(value, center_x, cy + 9.0, 26.0, WHITE);
    delta
}

pub(crate) fn draw_arc_arrow(ui: &Ui) {
    // Left arrow, mirrored around x=800 for the right one. The original is a
    // quadratic curve from the label down to a filled triangular head.
    for mirror in [false, true] {
        let mx = |x: f32| if mirror { 1600.0 - x } else { x };
        let start = Vec2::new(mx(266.0), 492.0);
        let control = Vec2::new(mx(238.0), 556.0);
        let end = Vec2::new(mx(311.0), 590.0);
        let mut prev = start;
        let steps = 24;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let inv = 1.0 - t;
            let p = start * (inv * inv) + control * (2.0 * inv * t) + end * (t * t);
            draw_line(
                prev.x * ui.sx,
                prev.y * ui.sy,
                p.x * ui.sx,
                p.y * ui.sy,
                6.0,
                WHITE,
            );
            prev = p;
        }
        let tangent = (end - control).normalize();
        let normal = Vec2::new(-tangent.y, tangent.x);
        let back = end - tangent * 22.0;
        let tip = end + tangent * 4.0;
        draw_triangle(
            Vec2::new(tip.x * ui.sx, tip.y * ui.sy),
            Vec2::new((back.x + normal.x * 13.0) * ui.sx, (back.y + normal.y * 13.0) * ui.sy),
            Vec2::new((back.x - normal.x * 13.0) * ui.sx, (back.y - normal.y * 13.0) * ui.sy),
            WHITE,
        );
    }
}

// HelpPagesView geometry from EditorScene (1600x900): section column at
// x=30 (165 wide, 30+10 rows starting at y=160), scroll view x=205..1540 with
// a 22px inset and the TMP right margin of 150 (text width 1141).
const HELP_SECTION_X: f32 = 30.0;
const HELP_SECTION_TOP: f32 = 160.0;
const HELP_SECTION_STEP: f32 = 40.0;
const HELP_TEXT_X: f32 = 227.0;
const HELP_TEXT_W: f32 = 1141.0;
const HELP_VIEW_TOP: f32 = 44.0;
const HELP_VIEW_H: f32 = 856.0;
const HELP_BACK_X: f32 = 30.0;
const HELP_BACK_Y: f32 = 830.0;
const HELP_BACK_W: f32 = 89.0;
const HELP_BACK_H: f32 = 50.0;
const HELP_LANG_X: f32 = 30.0;
const HELP_LANG_Y: f32 = 44.0;
const HELP_LANG_W: f32 = 165.0;
const HELP_LANG_H: f32 = 45.0;

struct HelpItem {
    x: f32,
    text: Option<String>,
    sprite: Option<usize>,
    bold: bool,
    size: f32,
    sprite_height: f32,
}

struct HelpLine {
    top: f32,
    height: f32,
    text_size: f32,
    items: Vec<HelpItem>,
}

fn draw_help_flag(ui: &Ui, slot: usize, x: f32, y: f32, w: f32, h: f32) {
    if let Some(flag) = ui.help_flags.get(slot).and_then(|f| f.as_ref()) {
        draw_texture_ex(
            flag,
            x * ui.sx,
            y * ui.sy,
            WHITE,
            DrawTextureParams {
                dest_size: Some(Vec2::new(w * ui.sx, h * ui.sy)),
                ..Default::default()
            },
        );
    }
}

/// Split a text run into words and whitespace so it can wrap at spaces.
fn help_tokens(text: &str) -> Vec<(&str, bool)> {
    let mut tokens = Vec::new();
    let mut start = 0;
    let mut kind: Option<bool> = None;
    for (i, c) in text.char_indices() {
        let is_space = c.is_whitespace();
        if let Some(previous) = kind {
            if previous != is_space {
                tokens.push((&text[start..i], previous));
                start = i;
            }
        }
        kind = Some(is_space);
    }
    if start < text.len() {
        tokens.push((&text[start..], kind.unwrap_or(false)));
    }
    tokens
}

fn flush_help_line(
    lines: &mut Vec<HelpLine>,
    y: &mut f32,
    items: &mut Vec<HelpItem>,
    cx: &mut f32,
    text_size: &mut f32,
    sprite_height: &mut f32,
) {
    if items.is_empty() {
        return;
    }
    let height = (*text_size * 1.18)
        .max(*sprite_height * 1.08)
        .max(crate::help::BASE_SIZE * 1.18);
    lines.push(HelpLine {
        top: *y,
        height,
        text_size: *text_size,
        items: std::mem::take(items),
    });
    *y += height;
    *cx = 0.0;
    *text_size = crate::help::BASE_SIZE;
    *sprite_height = 0.0;
}

fn layout_help_page(ui: &Ui, text: &str, russian: bool) -> (Vec<HelpLine>, f32) {
    let mut lines = Vec::new();
    let mut y = 0.0;
    for raw_line in text.split('\n') {
        let spans = crate::help::parse_line(raw_line, crate::help::BASE_SIZE);
        if spans.is_empty() {
            y += crate::help::BASE_SIZE * 1.18;
            continue;
        }
        let mut items = Vec::new();
        let mut cx = 0.0;
        let mut text_size = crate::help::BASE_SIZE;
        let mut sprite_height = 0.0;

        for span in spans {
            match span.kind {
                crate::help::HelpSpanKind::Text(run) => {
                    for (token, is_space) in help_tokens(&run) {
                        let width = if is_space {
                            ui.help_text_width(" ", span.size, russian)
                        } else if span.bold {
                            ui.help_bold_width(token, span.size, russian)
                        } else {
                            ui.help_text_width(token, span.size, russian)
                        };
                        if is_space {
                            if cx <= 0.0 || cx + width > HELP_TEXT_W {
                                continue;
                            }
                        } else if cx > 0.0 && cx + width > HELP_TEXT_W {
                            flush_help_line(
                                &mut lines,
                                &mut y,
                                &mut items,
                                &mut cx,
                                &mut text_size,
                                &mut sprite_height,
                            );
                        }
                        items.push(HelpItem {
                            x: cx,
                            text: Some(token.to_string()),
                            sprite: None,
                            bold: span.bold,
                            size: span.size,
                            sprite_height: 0.0,
                        });
                        cx += width;
                        if !is_space {
                            text_size = text_size.max(span.size);
                        }
                    }
                }
                crate::help::HelpSpanKind::Sprite(index) => {
                    let height = span.size * 0.9;
                    let width = ui::help_sprite_size(index, height);
                    if cx > 0.0 && cx + width > HELP_TEXT_W {
                        flush_help_line(
                            &mut lines,
                            &mut y,
                            &mut items,
                            &mut cx,
                            &mut text_size,
                            &mut sprite_height,
                        );
                    }
                    items.push(HelpItem {
                        x: cx,
                        text: None,
                        sprite: Some(index),
                        bold: false,
                        size: span.size,
                        sprite_height: height,
                    });
                    cx += width;
                    sprite_height = sprite_height.max(height);
                }
            }
        }
        if items.is_empty() {
            y += crate::help::BASE_SIZE * 1.18;
        } else {
            flush_help_line(
                &mut lines,
                &mut y,
                &mut items,
                &mut cx,
                &mut text_size,
                &mut sprite_height,
            );
        }
    }
    (lines, y)
}

fn strip_tags(text: &str) -> String {
    let mut out = String::new();
    let mut depth = 0;
    for c in text.chars() {
        match c {
            '<' => depth += 1,
            '>' => depth = (depth - 1).max(0),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out.replace("\\n", "\n")
}

pub(crate) fn draw_tooltip(ui: &Ui, x: f32, y: f32, w: f32, text: &str) {
    let plain = strip_tags(text);
    let mut lines: Vec<String> = Vec::new();
    for raw_line in plain.split('\n') {
        let mut line = String::new();
        for word in raw_line.split_whitespace() {
            let candidate = if line.is_empty() {
                word.to_string()
            } else {
                format!("{line} {word}")
            };
            if ui.bold_width(&candidate, 21.0) > w && !line.is_empty() {
                lines.push(line);
                line = word.to_string();
            } else {
                line = candidate;
            }
        }
        lines.push(line);
    }
    let mut ly = y;
    for line in lines.iter().take(26) {
        ui.bold_text(line, x, ly, 21.0, Color::new(0.94, 0.94, 0.94, 1.0));
        ly += 25.0;
    }
}

pub(crate) fn open_source_code() {
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", "https://keiwando.com/evolution"])
        .spawn();
}

const GRID_TOOLTIP: &str =
    "When enabled, joints can only be placed on a fixed grid in the creature.";
const GRID_SIZE_TOOLTIP: &str = "Controls how fine the grid in the creature editor should be.";
const EDITOR_RESET_TOOLTIP: &str = "Resets all editor settings.";
pub(crate) const POPULATION_SIZE_TOOLTIP: &str = "The number of creatures to simulate in each generation.";
pub(crate) const SIMULATION_TIME_TOOLTIP: &str = "The number of seconds to simulate each creature.";
pub(crate) const TASK_TOOLTIP: &str = "The task that the creatures are trying to learn. This objective determines how the fitness score of each creature is calculated.";
pub(crate) const KEEP_BEST_TOOLTIP: &str = "When this option is enabled, the two best creatures of a simulation run are copied to the next generation without any modifications (no recombination or mutation).";
pub(crate) const SIMULATE_IN_BATCHES_TOOLTIP: &str = "Instead of simulating all of the creatures of one generation at once, you have the option to simulate them in smaller batches. This will be easier on the CPU but it will also take a longer amount of time to finish simulating each generation.";
pub(crate) const BATCH_SIZE_TOOLTIP: &str = "The number of creatures of the same generation to simulate at once.\nEnable \"Simulate in Batches\" to edit this value.";
pub(crate) const SELECTION_TOOLTIP: &str = "Defines how creatures are selected for survival and reproduction.\n\nUniform: Every creature has the same chances of being selected.\n\nFitness Proportional: The selection probability is proportional to the fitness of the creature.\n\nRank Proportional: The selection probability is proportional to the rank of the fitness of the creature.\n\nTournament: Chooses a group of creatures uniformly at random and then selects the best one of that group.";
pub(crate) const RECOMBINATION_TOOLTIP: &str = "Defines how two parent chromosomes are recombined into one offspring.\n\nOne Point: Cuts the parent chromosomes at the same random index and uses one part from each parent.\n\nMulti Point: Cuts the parent chromosomes at multiple random indices and alternatingly chooses parts from the parent chromosomes.\n\nUniform: Chooses each bit at random from either parent chromosome.";
pub(crate) const MUTATION_TOOLTIP: &str = "Defines how random changes are applied to offspring chromosomes.\n\nChunk: Changes a random number of consecutive values in the chromosome.\n\nGlobal: Changes the value at each index with a random probability.\n\nInversion: Chooses a random start and end index and inverts the order of values inbetween.";
pub(crate) const MUTATION_RATE_TOOLTIP: &str = "The probability for each offspring to receive any amount of random mutation.";
pub(crate) const EVOLVE_MUSCLE_STRENGTHS_TOOLTIP: &str = "Adds one gene per muscle to the chromosome. Each gene multiplies that muscle's authored strength between 0.25x and 2.0x; 0 is neutral (1.0x). Strength genes are inherited, recombined and mutated together with the neural network weights. Off by default; enabling it changes the genome length for new creatures.";
pub(crate) const GROUND_FRICTION_TOOLTIP: &str = "Sliding friction between bones and the ground. 1.00 is the original PhysX material; lower values are slippery, higher values grip more (0.00-2.00).";
pub(crate) const SIMULATION_RESET_TOOLTIP: &str = "Resets all simulation settings to their default values.";
pub(crate) const NETWORK_LAYERS_TOOLTIP: &str = "The total number of layers in the neural network that controls the creature's muscles.";
pub(crate) const NETWORK_RESET_TOOLTIP: &str = "Resets the neural network to its default state.";
pub(crate) const VIBRATION_FILTER_TOOLTIP: &str = "Favours clean runners and climbers over vibrating or ratcheting gaits. After a 0.5 s warm-up, each window measures how often joints and muscles reverse direction versus how far the creature advances per reversal. Confirmed vibrators are removed from the parent pool when at least two clean creatures exist; clean fitness and ordering are unchanged. Uniform selection also uses the filtered pool. The fastest overall genome stays available as an elite.";
pub(crate) const ACTIVATION_FUNCTION_TOOLTIP: &str = "Hidden-layer activation for newly spawned creatures. Sigmoid is the original 4.0.5 network and the default. Tanh and ReLU are classic neuroevolution choices; Swish (SiLU), GELU and Swim are smooth, non-monotonic functions with strong locomotion-control results. The output layer always stays sigmoid so muscle forces keep the original 0..1 mapping. Existing creatures keep the activation they spawned with.";
pub(crate) const STATELESS_SIGMOID_TOOLTIP: &str = "Runs the original sigmoid network as a standard stateless feed-forward pass instead of 4.0.5's accumulating layer buffers. Each fixed step starts from clean hidden values rather than adding to the previous step's outputs. Off by default; only newly spawned creatures change, and each generation winner replays with the mode it actually ran with.";
pub(crate) const SCALE_SENSOR_INPUTS_TOOLTIP: &str = "Normalises distance, velocity and rotation sensors to roughly -1..1 for the experimental non-sigmoid activations. Off uses the original raw sensor ranges, which usually saturates unbounded activations such as ReLU. The original sigmoid network always keeps raw sensors, so this has no effect on the default.";
pub(crate) const WEIGHT_INIT_TOOLTIP: &str = "Initial weight distribution for the first random neural network of each new creature. Original uses the 4.0.5 uniform -3..3 range. Xavier scales by fan-in plus fan-out and He by fan-in, both uniform, which often gives faster early training with the experimental activations. Evolution can still mutate every weight within +/-3.";
pub(crate) const CREDITS_TOOLTIP: &str = "Made by\nKeiwan Donyagard\n\nWebsite:\nkeiwando.com\n\nEvolution Website:\nkeiwando.com/evolution\n\nContact:\nkeiwando.com/contact";
pub(crate) const IMPRESSUM: &str = "UNOFFICIAL FAN PROJECT\n\nEvolution Rust is an independent recreation and is not affiliated with, endorsed by, or supported by Keiwan Donyagard.\n\nOriginal Evolution by Keiwan Donyagard:\nkeiwando.com/evolution\n\nNo original game assets are distributed with this project.";
pub(crate) const QUIT_TOOLTIP: &str = "Quits the game. Unsaved changes are lost.";
const WING_TOOLTIP: &str = "These wings generate force when they are moved in the direction of their feathers.\nTip: Reduce the weight of wing bones and increase their connected muscle strengths for better results.";
const INVERT_TOOLTIP: &str =
    "Flips the wing and therefore the direction of the force that it generates.";
const CAN_EXPAND_TOOLTIP: &str =
    "Whether the muscle should be able to expand or only contract.";
const USER_ID_TOOLTIP: &str = "All muscles with the same id expand and contract at the same time.";

/// `CreatureSerializer`'s static constructor copies every built-in default
/// creature into the persistent CreatureSaves folder when it is missing.
fn ensure_default_creatures() {
    let dir = local_save_dir().join("CreatureSaves");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(include_str!(
        "../data/default_creatures.json"
    )) else {
        return;
    };
    let Some(obj) = v.as_object() else {
        return;
    };
    for (name, value) in obj {
        let path = dir.join(format!("{name}.creat"));
        if path.exists() {
            continue;
        }
        if let Some(mut design) = CreatureDesign::from_json(value) {
            design.name = name.clone();
            let bytes = codec::encode_creature_design_bytes(&design);
            let _ = std::fs::write(&path, bytes);
        }
    }
}

/// `CreatureSerializer.SaveCreatureDesign`: strip a trailing `.creat`, write
/// the binary design and return the final path.
fn save_creature_design_to(dir: &Path, design: &mut CreatureDesign) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).ok()?;
    let name = design
        .name
        .strip_suffix(".creat")
        .unwrap_or(&design.name)
        .to_string();
    design.name = name.clone();
    let bytes = codec::encode_creature_design_bytes(design);
    let path = dir.join(format!("{name}.creat"));
    std::fs::write(&path, bytes).ok()?;
    Some(path)
}

/// `CreatureBuilder.ChangeDecorationsOrderBy`: move every selected decoration
/// by `order_change` slots in the render list, scanning from the moving edge
/// so selected decorations keep their relative order and cannot overtake each
/// other. Returns whether anything moved.
pub(crate) fn change_decoration_order_by(
    decorations: &mut Vec<DecorationData>,
    selected_ids: &[i32],
    order_change: i32,
) -> bool {
    if order_change == 0 || decorations.is_empty() || selected_ids.is_empty() {
        return false;
    }
    let mut edited = false;
    let len = decorations.len() as i32;
    let mut next_limit = if order_change > 0 { len - 1 } else { 0 };
    let mut i = if order_change > 0 { len - 1 } else { 0 };
    while (order_change > 0 && i >= 0) || (order_change < 0 && i < len) {
        if selected_ids.contains(&decorations[i as usize].id) {
            let target = i + order_change;
            let allowed = if order_change > 0 {
                target <= next_limit
            } else {
                target >= next_limit
            };
            if allowed && target >= 0 && target < len {
                let item = decorations.remove(i as usize);
                decorations.insert(target as usize, item);
                edited = true;
                next_limit = if order_change > 0 { target - 1 } else { target + 1 };
            } else {
                next_limit = if order_change > 0 { i - 1 } else { i + 1 };
            }
        }
        i += if order_change > 0 { -1 } else { 1 };
    }
    edited
}

/// `FileUtil.GetFilenamesInDirectory` with the ordering used by the two file
/// browsers: simulations are ordered by last access time descending, creature
/// designs are sorted alphabetically (`CreatureSerializer.GetCreatureNames`).
fn load_menu_entries(kind: MenuKind) -> Vec<LoadEntry> {
    match kind {
        MenuKind::Simulations => {
            let dir = local_save_dir().join("EvolutionSaves");
            let _ = std::fs::create_dir_all(&dir);
            let mut files: Vec<(std::time::SystemTime, String, PathBuf)> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) != Some("evol") {
                        continue;
                    }
                    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    let meta = std::fs::metadata(&path).ok();
                    let time = meta
                        .as_ref()
                        .and_then(|m| m.accessed().or_else(|_| m.modified()).ok())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    files.push((time, stem.to_string(), path));
                }
            }
            files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            files
                .into_iter()
                .map(|(_, label, path)| LoadEntry {
                    label,
                    design: None,
                    loaded: None,
                    path: Some(path),
                })
                .collect()
        }
        MenuKind::Creatures => {
            let dir = local_save_dir().join("CreatureSaves");
            let _ = std::fs::create_dir_all(&dir);
            let mut files: Vec<(String, PathBuf)> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) != Some("creat") {
                        continue;
                    }
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        files.push((stem.to_string(), path));
                    }
                }
            }
            files.sort_by(|a, b| a.0.cmp(&b.0));
            files
                .into_iter()
                .map(|(label, path)| LoadEntry {
                    label,
                    design: None,
                    loaded: None,
                    path: Some(path),
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod decoration_tests {
    use super::*;

    #[test]
    fn decoration_grid_has_exact_42_ordered_types() {
        let names = Editor::decoration_names();
        assert_eq!(names.len(), 42);
        // Spot-check the order against DecorationSelectionView.
        assert_eq!(names[0], "GooglyEye");
        assert_eq!(names[1], "ShiftyEyes");
        assert_eq!(names[25], "Moustache1");
        assert_eq!(names[27], "Moustache3");
        assert_eq!(names[41], "CatSnout");
        // No duplicates, no empty names.
        let mut seen = std::collections::HashSet::new();
        for n in names {
            assert!(!n.is_empty());
            assert!(seen.insert(n), "duplicate decoration {n}");
        }
    }

    #[test]
    fn decoration_default_scales_match_utils() {
        // Mirrors DecorationUtils.DefaultScaleForDecoration.
        assert!((Editor::default_scale_for(0) - 2.0).abs() < 1e-6); // GooglyEye
        assert!((Editor::default_scale_for(1) - 1.2).abs() < 1e-6); // ShiftyEyes
        for m in [25, 26, 27] {
            assert!(
                (Editor::default_scale_for(m) - 3.0).abs() < 1e-6,
                "moustache index {m}"
            );
        }
        // Mouths/noses/ears/hands/feet/shoes/brain/bone default to 2.0.
        for t in [13, 20, 28, 30, 33, 37, 38] {
            assert!(
                (Editor::default_scale_for(t) - 2.0).abs() < 1e-6,
                "type {t} should default to 2.0"
            );
        }
        // Plain eyes/pupils/brows fall back to 1.4.
        for t in [2, 7, 10] {
            assert!(
                (Editor::default_scale_for(t) - 1.4).abs() < 1e-6,
                "type {t} should default to 1.4"
            );
        }
    }

    #[test]
    fn skin_panel_layout_is_left_docked_three_column() {
        let (px, py, pw, ph, cell) = Editor::skin_layout();
        assert!((px - 20.0).abs() < 1e-6);
        assert!((py - 215.0).abs() < 1e-6);
        assert!((pw - 285.0).abs() < 1e-6);
        assert!((ph - 525.0).abs() < 1e-6);
        // Three 80px cells + 10px gaps: left margin 15, right margin 10.
        assert!((cell - 80.0).abs() < 1e-6);
        let left = px + 15.0;
        let stride = cell + 10.0;
        let right_edge = left + 2.0 * stride + cell;
        assert!((right_edge - (px + pw - 10.0)).abs() < 1e-6);
    }
}

#[cfg(test)]
mod camera_tests {
    use super::*;

    /// Serializes tests that construct `Editor::new`, because it consumes the
    /// process-wide first-launch PlayerPrefs flag.
    fn editor_prefs_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn zoom_step_clamps_and_scales_by_wheel_notches() {
        // One Windows notch is 120 units and a 10% relative step.
        assert!((zoom_step(1.0, WHEEL_NOTCH) - 1.1).abs() < 1e-6);
        assert!((zoom_step(1.1, -WHEEL_NOTCH) - 0.99).abs() < 1e-6);
        // Large single deltas clamp to the full 0.5x..3.0x range.
        assert_eq!(zoom_step(1.0, 100.0 * WHEEL_NOTCH), ZOOM_MAX);
        assert_eq!(zoom_step(1.0, -100.0 * WHEEL_NOTCH), ZOOM_MIN);
        assert_eq!(zoom_step(1.7, 0.0), 1.7);
        // Values outside the usable range are clamped even without a wheel.
        assert_eq!(zoom_step(10.0, 0.0), ZOOM_MAX);
        assert_eq!(zoom_step(0.01, 0.0), ZOOM_MIN);
    }

    #[test]
    fn zoom_anchor_keeps_world_point_under_cursor() {
        let screen = Vec2::new(1600.0, 900.0);
        let offset = Vec2::new(3.0, -2.0);
        let ppu_before = 900.0 / (2.0 * CAMERA_ORTHO);
        let ppu_after = ppu_before * 1.5;
        let cursor = Vec2::new(1234.0, 210.0);
        let d = cursor - screen * 0.5;

        let center_before = CAMERA_CENTER + offset;
        let world_before = Vec2::new(
            center_before.x + d.x / ppu_before,
            center_before.y - d.y / ppu_before,
        );

        let new_offset = zoom_anchor_offset(offset, cursor, screen, ppu_before, ppu_after);
        assert!(
            new_offset.x.abs() <= PAN_LIMIT && new_offset.y.abs() <= PAN_LIMIT,
            "anchor offset stays inside the pan clamp"
        );
        let center_after = CAMERA_CENTER + new_offset;
        let world_after = Vec2::new(
            center_after.x + d.x / ppu_after,
            center_after.y - d.y / ppu_after,
        );
        assert!((world_after - world_before).length() < 1e-3);

        // Zooming at the screen centre must not move the camera.
        let centred = zoom_anchor_offset(offset, screen * 0.5, screen, ppu_before, ppu_after);
        assert!((centred - offset).length() < 1e-6);
    }

    #[test]
    fn pan_offset_is_clamped_to_forty_world_units() {
        assert_eq!(clamp_camera_offset(Vec2::ZERO), Vec2::ZERO);
        assert_eq!(
            clamp_camera_offset(Vec2::new(12.0, -7.0)),
            Vec2::new(12.0, -7.0)
        );
        assert_eq!(
            clamp_camera_offset(Vec2::new(100.0, -100.0)),
            Vec2::new(PAN_LIMIT, -PAN_LIMIT)
        );
    }

    #[test]
    fn grid_snap_uses_fixed_grid_origin_not_camera() {
        // Grid.cs: left/top derive from the Grid object at (0, 12.6), so the
        // y phase stays 12.6 + k*size regardless of camera pan or zoom.
        assert_eq!(grid_snap(Vec2::new(0.49, 15.29), 1.0), Vec2::new(0.0, 15.6));
        assert_eq!(grid_snap(Vec2::new(0.51, 15.31), 1.0), Vec2::new(1.0, 15.6));
        assert_eq!(grid_snap(Vec2::new(2.9, 14.2), 2.0), Vec2::new(2.0, 14.6));
        assert_eq!(grid_snap(Vec2::new(-1.4, 12.9), 1.0), Vec2::new(-1.0, 12.6));
    }

    #[test]
    fn place_joint_non_overlap_radius_is_six_tenths() {
        // CreatureBuilder.jointNonOverlapRadius = 0.6f.
        assert_eq!(JOINT_NON_OVERLAP, 0.6);
        let mut design = CreatureDesign::default();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 12.6), 1.0, 0.0));
        assert!(joint_overlaps(&design, Vec2::new(0.0, 12.6)));
        assert!(joint_overlaps(&design, Vec2::new(0.599, 12.6)));
        assert!(!joint_overlaps(&design, Vec2::new(0.601, 12.6)));
        assert!(!joint_overlaps(&design, Vec2::new(0.0, 13.201)));
    }

    #[test]
    fn place_joint_snaps_before_overlap_check() {
        let mut design = CreatureDesign::default();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 12.6), 1.0, 0.0));
        // This raw click is ~0.69 units from the joint, so an unsnapped place
        // would be accepted. It snaps to the occupied grid point and is
        // rejected, proving the original order (snap, then TryPlacingJoint).
        let raw = Vec2::new(0.49, 13.09);
        assert!(!joint_overlaps(&design, raw));
        let snapped = grid_snap(raw, 1.0);
        assert_eq!(snapped, Vec2::new(0.0, 12.6));
        assert!(joint_overlaps(&design, snapped));
    }

    #[test]
    fn place_joint_hover_and_selection_pick_nearest_component() {
        let mut design = CreatureDesign::default();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 12.6), 1.0, 0.0));
        design
            .joints
            .push(JointData::new(2, Vec2::new(2.0, 12.6), 1.0, 0.0));
        design.bones.push(BoneData {
            id: 10,
            start_joint_id: 1,
            end_joint_id: 2,
            weight: 1.0,
            is_wing: false,
            inverted: false,
            legacy: false,
        });

        // Select/delete hit joints inside JOINT_RADIUS + 0.15, otherwise the
        // bone line, and a joint wins over a bone at the same spot.
        assert_eq!(
            nearest_component_in(&design, Vec2::new(0.0, 12.6)),
            Some(Selection::Joint(1))
        );
        assert_eq!(
            nearest_component_in(&design, Vec2::new(0.7, 12.6)),
            Some(Selection::Bone(10))
        );
        assert_eq!(
            nearest_component_in(&design, Vec2::new(1.0, 12.6)),
            Some(Selection::Bone(10))
        );

        // Tool-specific hover: bone/move highlight joints within 0.6, select
        // and delete use the full component test, joint has no hover.
        assert_eq!(
            hover_component_for(Tool::Bone, &design, Vec2::new(0.4, 12.6)),
            Some(Selection::Joint(1))
        );
        assert_eq!(
            hover_component_for(Tool::Bone, &design, Vec2::new(0.7, 12.6)),
            None
        );
        assert_eq!(
            hover_component_for(Tool::Move, &design, Vec2::new(1.9, 12.6)),
            Some(Selection::Joint(2))
        );
        assert_eq!(
            hover_component_for(Tool::Select, &design, Vec2::new(1.0, 12.6)),
            Some(Selection::Bone(10))
        );
        assert_eq!(
            hover_component_for(Tool::Delete, &design, Vec2::new(1.0, 12.6)),
            Some(Selection::Bone(10))
        );
        assert_eq!(
            hover_component_for(Tool::Joint, &design, Vec2::new(0.0, 12.6)),
            None
        );
    }

    #[test]
    fn bone_creation_matches_builder_defaults_and_allows_duplicates() {
        let mut design = CreatureDesign::default();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 12.6), 1.0, 0.0));
        design
            .joints
            .push(JointData::new(2, Vec2::new(1.0, 12.6), 1.0, 0.0));

        // A bone needs two different joints.
        assert!(bone_between(&design, 1, 1).is_none());

        let bone = bone_between(&design, 1, 2).expect("valid bone");
        assert_eq!(bone.id, 3);
        assert_eq!(bone.start_joint_id, 1);
        assert_eq!(bone.end_joint_id, 2);
        assert_eq!(bone.weight, 1.0);
        assert!(!bone.is_wing);
        assert!(!bone.inverted);
        assert!(!bone.legacy);
        design.bones.push(bone);

        // CreatureBuilder.PlaceCurrentBone has no duplicate guard: a second
        // bone (including the reversed direction) is allowed.
        let reversed = bone_between(&design, 2, 1).expect("original allows duplicates");
        assert_eq!(reversed.id, 4);
        assert_eq!(reversed.start_joint_id, 2);
        assert_eq!(reversed.end_joint_id, 1);
    }

    #[test]
    fn bone_weight_slider_matches_manager_range() {
        // BoneSettingsManager: MIN_WEIGHT = 0.5, MAX_WEIGHT = 5.
        assert_eq!(bone_weight_from_slider(0.0), 0.5);
        assert_eq!(bone_weight_from_slider(1.0), 5.0);
        assert_eq!(bone_weight_from_slider(-1.0), 0.5);
        assert_eq!(bone_weight_from_slider(2.0), 5.0);
        assert!((bone_weight_to_slider(0.5) - 0.0).abs() < 1e-6);
        assert!((bone_weight_to_slider(5.0) - 1.0).abs() < 1e-6);
        assert!((bone_weight_to_slider(2.75) - 0.5).abs() < 1e-6);
        assert_eq!(bone_weight_to_slider(0.0), 0.0);
        assert_eq!(bone_weight_to_slider(6.0), 1.0);
    }

    /// E10: JointSettingsManager weight slider range 0.2-5.0 and the 0..1
    /// fitness-penalty slider.
    #[test]
    fn joint_weight_slider_matches_manager_range() {
        assert!((joint_weight_from_slider(0.0) - 0.2).abs() < 1e-6);
        assert_eq!(joint_weight_from_slider(1.0), 5.0);
        assert_eq!(joint_weight_from_slider(-1.0), 0.2);
        assert_eq!(joint_weight_from_slider(2.0), 5.0);
        assert!((joint_weight_from_slider(0.5) - 2.6).abs() < 1e-6);
        assert!((joint_weight_to_slider(0.2) - 0.0).abs() < 1e-6);
        assert!((joint_weight_to_slider(5.0) - 1.0).abs() < 1e-6);
        assert!((joint_weight_to_slider(2.6) - 0.5).abs() < 1e-6);
        assert_eq!(joint_weight_to_slider(0.0), 0.0);
        assert_eq!(joint_weight_to_slider(6.0), 1.0);
    }

    #[test]
    fn muscle_creation_matches_builder_defaults_and_rejects_duplicates() {
        let mut design = CreatureDesign::default();
        for id in [1, 2] {
            design.bones.push(BoneData {
                id,
                start_joint_id: id,
                end_joint_id: id + 10,
                weight: 1.0,
                is_wing: false,
                inverted: false,
                legacy: false,
            });
        }
        assert!(muscle_between(&design, 1, 1).is_none());

        let muscle = muscle_between(&design, 1, 2).expect("valid muscle");
        assert_eq!(muscle.id, 3);
        assert_eq!(muscle.start_bone_id, 1);
        assert_eq!(muscle.end_bone_id, 2);
        assert_eq!(muscle.strength, DEFAULT_MUSCLE_STRENGTH);
        assert!(muscle.can_expand);
        assert!(muscle.user_id.is_empty());
        design.muscles.push(muscle);

        // Muscle.Equals rejects the same pair in either direction.
        assert!(muscle_between(&design, 1, 2).is_none());
        assert!(muscle_between(&design, 2, 1).is_none());
    }

    #[test]
    fn muscle_strength_slider_and_user_id_match_manager() {
        // MuscleSettingsManager: MIN_STRENGTH 0, MAX_STRENGTH 4500.
        assert_eq!(muscle_strength_from_slider(0.0), 0.0);
        assert_eq!(muscle_strength_from_slider(1.0), 4500.0);
        assert_eq!(muscle_strength_from_slider(0.5), 2250.0);
        assert_eq!(muscle_strength_from_slider(-1.0), 0.0);
        assert_eq!(muscle_strength_from_slider(2.0), 4500.0);
        assert_eq!(muscle_strength_to_slider(0.0), 0.0);
        assert_eq!(muscle_strength_to_slider(4500.0), 1.0);
        assert!((muscle_strength_to_slider(1500.0) - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(muscle_strength_to_slider(9000.0), 1.0);

        // MAX_USER_ID_STR_LENGTH = 1000 characters, not bytes.
        let ascii = "a".repeat(1005);
        assert_eq!(clamp_muscle_user_id(&ascii).chars().count(), 1000);
        let unicode = "é".repeat(1005);
        let clamped = clamp_muscle_user_id(&unicode);
        assert_eq!(clamped.chars().count(), 1000);
        assert_eq!(clamped.len(), 2000);
    }

    fn transform_test_design() -> CreatureDesign {
        let mut design = CreatureDesign::default();
        for (id, x) in [(1, 0.0), (2, 2.0)] {
            design
                .joints
                .push(JointData::new(id, Vec2::new(x, 12.6), 1.0, 0.0));
        }
        design.bones.push(BoneData {
            id: 3,
            start_joint_id: 1,
            end_joint_id: 2,
            weight: 1.0,
            is_wing: false,
            inverted: false,
            legacy: false,
        });
        design.joints.push(JointData::new(4, Vec2::new(2.0, 15.0), 1.0, 0.0));
        design.bones.push(BoneData {
            id: 5,
            start_joint_id: 2,
            end_joint_id: 4,
            weight: 1.0,
            is_wing: false,
            inverted: false,
            legacy: false,
        });
        design.muscles.push(MuscleData {
            id: 6,
            start_bone_id: 3,
            end_bone_id: 5,
            strength: 1500.0,
            can_expand: true,
            user_id: String::new(),
        });
        design
    }

    #[test]
    fn selection_center_uses_component_positions_and_ignores_muscles() {
        let design = transform_test_design();
        // The selected bone contributes its centre (1.0, 12.6), not both
        // endpoints; the muscle is ignored for the gizmo position.
        let center = selection_center(
            &design,
            &[Selection::Bone(3), Selection::Muscle(6)],
        )
        .unwrap();
        assert!((center.x - 1.0).abs() < 1e-6);
        assert!((center.y - 12.6).abs() < 1e-6);
        // Joint + bone centre average.
        let center = selection_center(&design, &[Selection::Joint(1), Selection::Bone(3)])
            .unwrap();
        assert!((center.x - 0.5).abs() < 1e-6);
        assert!((center.y - 12.6).abs() < 1e-6);
        assert!(selection_center(&design, &[Selection::Muscle(6)]).is_none());
    }

    #[test]
    fn selected_bone_moves_both_endpoints_and_deduplicates() {
        let design = transform_test_design();
        let ids = selection_joint_ids(&design, &[Selection::Bone(3), Selection::Joint(1)]);
        assert_eq!(ids, vec![1, 2]);
        let ids = selection_joint_ids(&design, &[Selection::Muscle(6)]);
        assert!(ids.is_empty());
    }

    #[test]
    fn scale_and_rotation_helpers_match_unity_transform_math() {
        let origin = Vec2::new(1.0, 12.6);
        let p = Vec2::new(3.0, 12.6);
        assert_eq!(scale_around(p, origin, 2.0), Vec2::new(5.0, 12.6));
        assert_eq!(scale_around(p, origin, 1.0), p);

        let r = rotate_around(Vec2::new(1.0, 0.0), Vec2::ZERO, 90.0);
        assert!(r.x.abs() < 1e-5 && (r.y - 1.0).abs() < 1e-5);
        let r = rotate_around(Vec2::new(1.0, 0.0), Vec2::ZERO, -90.0);
        assert!(r.x.abs() < 1e-5 && (r.y + 1.0).abs() < 1e-5);
    }

    #[test]
    fn gizmo_visibility_and_hit_radius_match_transform_gizmo() {
        assert!(!selection_can_transform(&[]));
        assert!(!selection_can_transform(&[Selection::Joint(1)]));
        assert!(!selection_can_transform(&[
            Selection::Muscle(6),
            Selection::Muscle(7)
        ]));
        assert!(selection_can_transform(&[Selection::Bone(3)]));
        assert!(selection_can_transform(&[
            Selection::Joint(1),
            Selection::Joint(2)
        ]));
        assert!(selection_can_transform(&[
            Selection::Bone(3),
            Selection::Muscle(6)
        ]));

        // TransformGizmo: BASE_HANDLE_SCALE 0.5, hit radius 2 * lossyScale.
        assert_eq!(gizmo_hit_radius(1.0), 1.0);
        assert_eq!(gizmo_hit_radius(2.0), 0.5);
        assert_eq!(gizmo_hit_radius(0.5), 2.0);
        assert_eq!(gizmo_hit_radius(0.0), 100.0);
    }

    #[test]
    fn onboarding_visibility_matches_six_step_refresh() {
        for step in 0..6 {
            let v = onboarding_visibility(step);
            assert_eq!(v.joints, step <= 2, "joints step {step}");
            assert_eq!(v.bones, (1..=2).contains(&step), "bones step {step}");
            assert_eq!(v.muscles, step == 2, "muscles step {step}");
            assert_eq!(v.wing, step == 3, "wing step {step}");
            assert_eq!(v.next, step < 5, "next step {step}");
            assert_eq!(v.skip, step < 5, "skip step {step}");
            assert_eq!(v.done, step == 5, "done step {step}");
            assert_eq!(v.help, step == 5, "help step {step}");
            assert_eq!(v.evolve, step == 4, "evolve step {step}");
        }
    }

    #[test]
    fn onboarding_first_launch_is_persisted_through_prefs() {
        let _lock = editor_prefs_lock();
        // OnboardingScreen.Start: Show() only while Settings.ShowOnboarding is
        // true, then write false immediately so the next launch skips it.
        let previous = crate::prefs::show_onboarding();
        crate::prefs::set_show_onboarding(true);
        let first = Editor::new();
        assert_eq!(first.onboarding_step, Some(0));
        assert!(!crate::prefs::show_onboarding());
        let second = Editor::new();
        assert_eq!(second.onboarding_step, None);
        crate::prefs::set_show_onboarding(previous);
    }

    #[test]
    fn onboarding_default_figure_has_six_joints_at_scene_positions() {
        // E02: the tutorial demo is the six `Joints` children of
        // OnboardingScreen. These are the scene anchored positions converted to
        // the 1600x900 canvas (1.5x, y up). The live editor design stays empty.
        assert_eq!(ONBOARDING_JOINTS.len(), 6);
        let expected_screen_offsets = [
            Vec2::new(-140.3, -80.7), // 660, 369 from (800, 450)
            Vec2::new(158.7, -119.5), // 959, 331
            Vec2::new(120.3, 39.2),   // 920, 489
            Vec2::new(300.9, 137.5),  // 1101, 588
            Vec2::new(-75.2, 53.2),   // 725, 503
            Vec2::new(-275.2, 141.2), // 525, 591
        ];
        for (i, p) in ONBOARDING_JOINTS.iter().enumerate() {
            let screen = Vec2::new(p.x * ONBOARDING_SCALE, -p.y * ONBOARDING_SCALE);
            assert!(
                (screen.x - expected_screen_offsets[i].x).abs() < 4.0
                    && (screen.y - expected_screen_offsets[i].y).abs() < 4.0,
                "joint {i} at {screen:?}, expected {:?}",
                expected_screen_offsets[i]
            );
        }
        for i in 0..6 {
            for j in (i + 1)..6 {
                assert!(ONBOARDING_JOINTS[i].distance(ONBOARDING_JOINTS[j]) > 0.6);
            }
        }
        assert_eq!(ONBOARDING_BONES.len(), 5);
        assert_eq!(ONBOARDING_MUSCLES.len(), 4);
    }

    #[test]
    fn rectangle_selection_includes_overlapping_components() {
        let design = transform_test_design();
        // A box around the left joint also intersects the horizontal bone.
        let hits = components_in_rect(
            &design,
            Vec2::new(-0.4, 12.2),
            Vec2::new(0.4, 13.0),
        );
        assert!(hits.contains(&Selection::Joint(1)));
        assert!(hits.contains(&Selection::Bone(3)));
        assert!(!hits.contains(&Selection::Joint(2)));
        assert!(!hits.contains(&Selection::Muscle(6)));

        // Box around the whole body picks all joints and both bones; the
        // muscle lies between the two bone centres and is included too.
        let all = components_in_rect(
            &design,
            Vec2::new(-1.0, 12.0),
            Vec2::new(3.0, 16.0),
        );
        for item in [
            Selection::Joint(1),
            Selection::Joint(2),
            Selection::Joint(4),
            Selection::Bone(3),
            Selection::Bone(5),
        ] {
            assert!(all.contains(&item), "missing {item:?}");
        }

        // Far away selects nothing.
        assert!(components_in_rect(
            &design,
            Vec2::new(20.0, 20.0),
            Vec2::new(21.0, 21.0)
        )
        .is_empty());
    }

    /// S03: CreatureEditor.HandleKeyboardInput tool shortcuts.
    #[test]
    fn tool_shortcuts_match_creature_editor_keys() {
        assert_eq!(tool_shortcut(KeyCode::J), Some(Tool::Joint));
        assert_eq!(tool_shortcut(KeyCode::B), Some(Tool::Bone));
        assert_eq!(tool_shortcut(KeyCode::M), Some(Tool::Muscle));
        assert_eq!(tool_shortcut(KeyCode::V), Some(Tool::Move));
        assert_eq!(tool_shortcut(KeyCode::S), Some(Tool::Select));
        assert_eq!(tool_shortcut(KeyCode::D), Some(Tool::Delete));
        assert_eq!(tool_shortcut(KeyCode::E), None);
        assert_eq!(tool_shortcut(KeyCode::Z), None);
    }

    /// E12: each undo entry restores the whole design snapshot and redo puts
    /// the edited snapshot back.
    #[test]
    fn undo_redo_restores_design_snapshots() {
        let _lock = editor_prefs_lock();
        let mut editor = Editor::new();
        editor.onboarding_step = None;
        editor.design = CreatureDesign::default();
        editor
            .design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 12.6), 1.0, 0.0));

        editor.push_undo();
        editor.design.joints[0].weight = 0.4;
        editor.undo();
        assert_eq!(editor.design.joints[0].weight, 1.0);
        editor.redo();
        assert_eq!(editor.design.joints[0].weight, 0.4);
        assert_eq!(editor.undo.len(), 1);
        assert!(editor.redo.is_empty());
    }

    /// E13: SaveCreatureDesign strips `.creat` and writes the binary design
    /// header, and the file round-trips through the codec.
    #[test]
    fn creature_writer_strips_extension_and_roundtrips() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "evolution_creat_test_{}_{}",
            std::process::id(),
            stamp
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let mut design = CreatureDesign::default();
        design.name = "TESTER.creat".to_string();
        design
            .joints
            .push(JointData::new(1, Vec2::new(0.0, 12.6), 1.0, 0.0));
        let path = save_creature_design_to(&dir, &mut design).expect("saved creature");

        assert_eq!(design.name, "TESTER");
        assert_eq!(path, dir.join("TESTER.creat"));
        let bytes = std::fs::read(&path).expect("saved creature");
        assert_eq!(&bytes[..8], crate::codec::CREATURE_HEADER);
        let loaded = crate::codec::decode_creature_design_bytes(&bytes).expect("decode");
        assert_eq!(loaded.name, "TESTER");
        assert_eq!(loaded.joints.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Public build: the Impressum carries the non-affiliation notice instead
    /// of the original author's private contact details.
    #[test]
    fn impressum_is_sanitized() {
        assert!(IMPRESSUM.contains("UNOFFICIAL FAN PROJECT"));
        assert!(IMPRESSUM.contains("not affiliated"));
        assert!(!IMPRESSUM.contains('@'));
        assert!(!IMPRESSUM.contains("Dortmund"));
    }

    /// E12: CreatureBuilder.ChangeDecorationsOrderBy moves every selected
    /// decoration one slot, preserves their relative order, clamps at the
    /// edges and reports whether anything changed.
    #[test]
    fn decoration_actions_reorder_matches_builder() {
        fn deco(id: i32) -> DecorationData {
            DecorationData {
                id,
                bone_id: 1,
                offset: Vec2::ZERO,
                scale: 1.0,
                rotation: 0.0,
                flip_x: false,
                flip_y: false,
                decoration_type: 0,
            }
        }
        let ids = |v: &[DecorationData]| v.iter().map(|d| d.id).collect::<Vec<_>>();

        let mut forward: Vec<DecorationData> = (1..=5).map(deco).collect();
        assert!(change_decoration_order_by(&mut forward, &[1, 3], 1));
        assert_eq!(ids(&forward), vec![2, 1, 4, 3, 5]);

        let mut backward: Vec<DecorationData> = (1..=5).map(deco).collect();
        assert!(change_decoration_order_by(&mut backward, &[1, 3], -1));
        assert_eq!(ids(&backward), vec![1, 3, 2, 4, 5]);

        let mut edge: Vec<DecorationData> = (1..=5).map(deco).collect();
        assert!(!change_decoration_order_by(&mut edge, &[1], -1));
        assert_eq!(ids(&edge), vec![1, 2, 3, 4, 5]);
        assert!(!change_decoration_order_by(&mut edge, &[1], 0));
        assert!(!change_decoration_order_by(&mut edge, &[], 1));
    }
}
