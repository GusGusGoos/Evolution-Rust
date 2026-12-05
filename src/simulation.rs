//! Running simulation scene.
//!
//! Evidence: SimulationContainerScene camera (orthographic size 12.24),
//! TrackedCamera control points ((0,0,0.11), (1,0,0.11)) with vertical follow
//! between 25% and 40% of the viewport, CameraFollowController (the camera
//! follows batch[0]; the other population members are drawn on the hidden
//! layers with Settings.HiddenCreatureOpacity = 0.225), DistanceMarkerSpawner
//! (a marker every 25 units labelled 5, 10, 15...), and the reference capture
//! at 1600x900.

use macroquad::prelude::*;
use rayon::prelude::*;

use crate::best::BestView;
use crate::brain::UniversalBrain;
use crate::creature_runtime::{add_running_ground, CreatureRuntime, SpringModel};
use crate::data::creature::{CreatureDesign, Objective};
use crate::data::gallery::GalleryRecording;
use crate::data::scene::{CameraControlPoint, SimulationSceneDescription, Structure};
use crate::data::settings::{
    ActivationFunction, NeuralNetworkSettings, SimulationSettings,
};
use crate::data::stats::{ChromosomeData, SimulationData};
use crate::genetics::{next_generation_with_gait, Solution};
use crate::pause::PauseState;
use crate::physics::PhysicsWorld;
use crate::recorder::Recorder;
use crate::ui::{self, Ui, BG, INK, TEAL};
use crate::ui::draw_rectangle_rounded;

const ORTHO: f32 = 12.24;
/// SimulationContainerScene's TrackedCamera serialized zoom range:
/// `zoomInLength: 0`, `zoomOutLength: 15`. The camera can therefore only
/// zoom out, from the initial 12.24 up to 27.24.
const CAMERA_ZOOM_OUT: f32 = 15.0;
/// Unity's `Input.mouseScrollDelta.y` is 1 per notch; macroquad reports the
/// raw Win32 delta of 120. One notch changes the orthographic size by one
/// unit (`ZoomableCamera.SetZoom`).
const SCROLL_NOTCH: f32 = 120.0;

/// `ZoomableCamera.SetZoom`: `orthographicSize - scrollDelta.y`, clamped to
/// `[minZoom, minZoom + zoomInLength + zoomOutLength]`; the simulation camera
/// has `zoomInLength = 0`, so the initial size is also the minimum.
pub(crate) fn camera_ortho_after_scroll(current: f32, wheel_delta: f32) -> f32 {
    (current - wheel_delta / SCROLL_NOTCH).clamp(ORTHO, ORTHO + CAMERA_ZOOM_OUT)
}
const FIXED_DT: f32 = 0.02;
const GROUND_TOP: f32 = 0.03013;
/// DistanceMarkerSpawnerBehaviour.STAT_ADJUSTMENT_FACTOR.
const MARKER_STAT_ADJUSTMENT_FACTOR: f32 = 5.0;

/// Runtime view of the scene's DistanceMarkerSpawner. The spawner emits one
/// marker per `markerDistance * 5` world units along its local right axis;
/// each label is `i * markerDistance * distanceAngleFactor`.
#[derive(Clone, Copy)]
struct MarkerLayout {
    origin: macroquad::prelude::Vec2,
    right: macroquad::prelude::Vec2,
    spacing: f32,
    label_factor: f32,
    best_rotation: f32,
}

fn marker_layout_for(scene: &SimulationSceneDescription) -> Option<MarkerLayout> {
    for s in &scene.structures {
        if let Structure::DistanceMarkerSpawner {
            transform,
            marker_distance,
            distance_angle_factor,
            best_marker_rotation,
        } = s
        {
            let angle = transform.rotation.to_radians();
            return Some(MarkerLayout {
                origin: transform.position,
                right: Vec2::new(angle.cos(), angle.sin()),
                spacing: marker_distance * MARKER_STAT_ADJUSTMENT_FACTOR,
                label_factor: marker_distance * distance_angle_factor,
                best_rotation: *best_marker_rotation,
            });
        }
    }
    None
}

/// `RollingObstacleSpawnerBehaviour`: (position, initial velocity, interval,
/// lifetime). The forced 5000 N applied to the 5 kg ball over one 0.02 s
/// FixedUpdate is a 20 m/s impulse along the spawner's right axis;
/// ForceMultiplier is serialized by the original but never read at runtime.
fn rolling_spawner(scene: &SimulationSceneDescription) -> Option<(Vec2, Vec2, f32, f32)> {
    for s in &scene.structures {
        if let Structure::RollingObstacleSpawner {
            transform,
            spawn_interval,
            obstacle_lifetime,
            force_multiplier: _,
        } = s
        {
            let angle = transform.rotation.to_radians();
            return Some((
                transform.position,
                Vec2::new(angle.cos(), angle.sin()) * 20.0,
                *spawn_interval,
                *obstacle_lifetime,
            ));
        }
    }
    None
}
/// Maximum number of hidden creatures drawn behind the watched one. The
/// original renders the whole batch into an offscreen mask; with very large
/// populations the extra overlaid ghosts are visually indistinguishable and
/// cost O(population) draw calls every frame.
const GHOST_RENDER_LIMIT: usize = 63;

/// Extra (non-original) simulation speed dial. Values multiply the fixed
/// physics step rate while rendering stays at the display refresh rate.
pub const SPEED_STEPS: [f32; 7] = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0];

/// Wall-clock budget spent on catch-up physics per frame at >1x. Keeps the UI
/// responsive while still using idle CPU for evolution.
const SPEED_STEP_BUDGET: std::time::Duration = std::time::Duration::from_millis(13);

/// Extra feature: gait-aware vibration filter (V4). It applies only to
/// Running and Climbing. A vibrator is high-frequency *and* short-stride:
/// it reverses joint or muscle direction many times per second while
/// advancing little per reversal. Measurement starts 0.5 s after spawn;
/// windows are weighted by the objective progress they produced, so a walker
/// that stops is not punished, while a ratchet that produces distance is.
const GAIT_SMOOTHSTEP_START: f32 = 0.20;
const GAIT_SMOOTHSTEP_END: f32 = 0.65;
const GAIT_WARMUP_STEPS: u32 = 25;
const GAIT_WINDOWS: usize = 8;
const GAIT_JOINT_SAMPLE_LIMIT: usize = 3;
const GAIT_MUSCLE_SAMPLE_LIMIT: usize = 4;
const GAIT_SAMPLE_LIMIT: usize = 4;
/// Reversals per second: 5 Hz starts registering, 10 Hz is a vibrator.
const GAIT_REVERSALS_LO: f32 = 10.0;
const GAIT_REVERSALS_HI: f32 = 20.0;
/// Body lengths advanced per reversal: below `OK` is buzz-like, above `GOOD`
/// is a real stride. A gait cycle has two reversals, so `0.12` is about a
/// quarter body length per step.
const GAIT_STRIDE_OK: f32 = 0.03;
const GAIT_STRIDE_GOOD: f32 = 0.12;
const GAIT_MUSCLE_HYSTERESIS: f32 = 0.10;
const GAIT_JOINT_SPEED_FRAC: f32 = 0.05;
/// Share of productive distance that must come from high-severity windows
/// before the creature is treated as a confirmed vibrator.
const GAIT_PRODUCTIVE_SHARE: f32 = 0.20;
/// A creature must advance at least this many body lengths before it can be
/// confirmed; zero-progress buzzing is left to the raw fitness.
const GAIT_CONFIRMED_PROGRESS_FRAC: f32 = 0.05;
/// Fitness multiplier for a confirmed vibrator that remains in a fallback
/// pool (no clean creatures) or the optional elite slot.
const GAIT_CONFIRMED_FACTOR: f32 = 0.25;

fn smoothstep01(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Soft penalty for borderline gaits. Clean gaits below `START` keep factor
/// 1.0 exactly, so an all-clean generation's ordering is unchanged.
pub(crate) fn gait_severity_factor(severity: f32) -> f32 {
    1.0 - (1.0 - GAIT_CONFIRMED_FACTOR)
        * smoothstep01(GAIT_SMOOTHSTEP_START, GAIT_SMOOTHSTEP_END, severity)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct GaitWindow {
    /// Non-negative objective progress from the window start.
    pub progress: f32,
    /// High-frequency, short-stride severity in [0, 1].
    pub severity: f32,
    /// Reversals per second in this window.
    pub reversals: f32,
    /// Body lengths advanced per reversal.
    pub stride: f32,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct GaitMetrics {
    /// Progress-weighted severity in [0, 1].
    pub severity: f32,
    /// Fitness multiplier: 1.0 for clean gaits, `GAIT_CONFIRMED_FACTOR` for
    /// confirmed vibrators, smooth in between.
    pub factor: f32,
    /// A productive gait with a high-frequency, short-stride component.
    pub confirmed: bool,
    pub progress: f32,
    pub reversals: f32,
    pub stride: f32,
}

impl GaitMetrics {
    fn inactive() -> Self {
        Self {
            factor: 1.0,
            ..Default::default()
        }
    }
}

fn p75(values: &[u16]) -> f32 {
    let n = values.len().min(GAIT_SAMPLE_LIMIT);
    if n == 0 {
        return 0.0;
    }
    let mut buf = [0u16; GAIT_SAMPLE_LIMIT];
    buf[..n].copy_from_slice(&values[..n]);
    let slice = &mut buf[..n];
    slice.sort_unstable();
    let index = ((n - 1) as f32 * 0.75).round() as usize;
    slice[index] as f32
}

/// Scale only the gait-sensitive part of the score. Other objectives keep
/// their raw fitness; Climbing keeps its +0.5 survival baseline.
pub(crate) fn apply_vibration_filter(objective: Objective, unclamped: f32, factor: f32) -> f32 {
    match objective {
        Objective::Running => unclamped * factor,
        Objective::Climbing => {
            let progress = unclamped - 0.5;
            if progress > 0.0 {
                0.5 + progress * factor
            } else {
                unclamped
            }
        }
        Objective::Jumping | Objective::ObstacleJump | Objective::Flying => unclamped,
    }
}

/// Per-creature gait measurement. Fixed-size so it is allocation-free in the
/// hot loop and cheap to keep on every creature.
#[derive(Clone)]
pub(crate) struct VibrationTrack {
    axis_y: bool,
    body_len: f32,
    joint_deadband: f32,
    steps: u32,
    steps_in_window: u32,
    /// Steps left in the current window. Countdown avoids a division on every
    /// creature every fixed step.
    steps_to_window: u32,
    window_len_steps: u32,
    closed_windows: usize,
    windows: [GaitWindow; GAIT_WINDOWS],
    total_start: Vec2,
    window_start: Vec2,
    active: bool,
    activating: bool,
    prev: [Vec2; GAIT_SAMPLE_LIMIT],
    dir_x: [i8; GAIT_SAMPLE_LIMIT],
    dir_y: [i8; GAIT_SAMPLE_LIMIT],
    rev_x: [u16; GAIT_SAMPLE_LIMIT],
    rev_y: [u16; GAIT_SAMPLE_LIMIT],
    muscle_sign: [i8; GAIT_SAMPLE_LIMIT],
    muscle_flips: [u16; GAIT_SAMPLE_LIMIT],
    joint_samples: usize,
    muscle_samples: usize,
}

impl VibrationTrack {
    pub(crate) fn new(duration: f32, objective: Objective, body_len: f32) -> Self {
        let post_seconds =
            (duration - GAIT_WARMUP_STEPS as f32 * FIXED_DT).max(0.0);
        let window_seconds = (post_seconds / GAIT_WINDOWS as f32).max(0.1);
        let window_len_steps = (window_seconds / FIXED_DT).round().max(1.0) as u32;
        Self {
            axis_y: objective == Objective::Climbing,
            body_len: body_len.max(0.5),
            joint_deadband: GAIT_JOINT_SPEED_FRAC * body_len.max(0.5) * FIXED_DT,
            steps: 0,
            steps_in_window: 0,
            steps_to_window: window_len_steps,
            window_len_steps,
            closed_windows: 0,
            windows: [GaitWindow::default(); GAIT_WINDOWS],
            total_start: Vec2::ZERO,
            window_start: Vec2::ZERO,
            active: false,
            activating: false,
            prev: [Vec2::ZERO; GAIT_SAMPLE_LIMIT],
            dir_x: [0; GAIT_SAMPLE_LIMIT],
            dir_y: [0; GAIT_SAMPLE_LIMIT],
            rev_x: [0; GAIT_SAMPLE_LIMIT],
            rev_y: [0; GAIT_SAMPLE_LIMIT],
            muscle_sign: [0; GAIT_SAMPLE_LIMIT],
            muscle_flips: [0; GAIT_SAMPLE_LIMIT],
            joint_samples: 0,
            muscle_samples: 0,
        }
    }

    fn axis(&self, p: Vec2) -> f32 {
        if self.axis_y {
            p.y
        } else {
            p.x
        }
    }

    /// Start a fixed step. Returns true on the activation step and while the
    /// tracker is active. The caller feeds joints in the loop it already runs,
    /// so V4 adds no second joint pass.
    #[inline]
    pub(crate) fn begin_step(&mut self, joint_count: usize, muscle_count: usize) -> bool {
        self.joint_samples = joint_count.min(GAIT_JOINT_SAMPLE_LIMIT);
        self.muscle_samples = muscle_count.min(GAIT_MUSCLE_SAMPLE_LIMIT);
        if !self.active {
            self.steps += 1;
            if self.steps == GAIT_WARMUP_STEPS {
                self.activating = true;
                return true;
            }
            return false;
        }
        true
    }

    #[inline]
    pub(crate) fn observe_joint(&mut self, index: usize, p: Vec2) {
        if index >= self.joint_samples {
            return;
        }
        if !self.active {
            if self.activating {
                self.prev[index] = p;
            }
            return;
        }
        let vmin = self.joint_deadband;
        let d = p - self.prev[index];
        if d.x > vmin {
            if self.dir_x[index] < 0 {
                self.rev_x[index] += 1;
            }
            self.dir_x[index] = 1;
        } else if d.x < -vmin {
            if self.dir_x[index] > 0 {
                self.rev_x[index] += 1;
            }
            self.dir_x[index] = -1;
        }
        if d.y > vmin {
            if self.dir_y[index] < 0 {
                self.rev_y[index] += 1;
            }
            self.dir_y[index] = 1;
        } else if d.y < -vmin {
            if self.dir_y[index] > 0 {
                self.rev_y[index] += 1;
            }
            self.dir_y[index] = -1;
        }
        self.prev[index] = p;
    }

    #[inline]
    pub(crate) fn observe_muscle(&mut self, index: usize, signal: f32) {
        if !self.active || self.activating || index >= self.muscle_samples {
            return;
        }
        if signal > GAIT_MUSCLE_HYSTERESIS {
            if self.muscle_sign[index] < 0 {
                self.muscle_flips[index] += 1;
            }
            self.muscle_sign[index] = 1;
        } else if signal < -GAIT_MUSCLE_HYSTERESIS {
            if self.muscle_sign[index] > 0 {
                self.muscle_flips[index] += 1;
            }
            self.muscle_sign[index] = -1;
        }
    }

    /// Finish a fixed step. On the activation step this records the start
    /// pose; afterwards it advances the window countdown.
    #[inline]
    pub(crate) fn end_step(&mut self, pos: Vec2) {
        if self.activating {
            self.activating = false;
            self.active = true;
            self.total_start = pos;
            self.window_start = pos;
            self.steps_to_window = self.window_len_steps;
            self.steps_in_window = 0;
            return;
        }
        if !self.active {
            return;
        }
        self.steps_in_window += 1;
        // Keep the last slot open so any remainder joins the final window.
        if self.closed_windows + 1 < GAIT_WINDOWS {
            self.steps_to_window -= 1;
            if self.steps_to_window == 0 {
                self.close_window(pos);
                self.steps_to_window = self.window_len_steps;
            }
        }
    }

    /// Convenience wrapper for unit tests.
    #[cfg(test)]
    pub(crate) fn observe(
        &mut self,
        pos: Vec2,
        joints: &[Vec2],
        muscle_signals: &[f32],
    ) {
        let sampling = self.begin_step(joints.len(), muscle_signals.len());
        if sampling {
            for (index, p) in joints.iter().take(GAIT_JOINT_SAMPLE_LIMIT).enumerate() {
                self.observe_joint(index, *p);
            }
            for (index, signal) in muscle_signals
                .iter()
                .take(GAIT_MUSCLE_SAMPLE_LIMIT)
                .enumerate()
            {
                self.observe_muscle(index, *signal);
            }
        }
        self.end_step(pos);
    }

    fn score_window(&self, pos: Vec2, steps: u32) -> GaitWindow {
        let progress = (self.axis(pos) - self.axis(self.window_start)).max(0.0);
        let seconds = steps as f32 * FIXED_DT;
        if seconds <= 0.0 {
            return GaitWindow {
                progress,
                ..Default::default()
            };
        }
        let mut joint_reversals = [0u16; GAIT_SAMPLE_LIMIT];
        for k in 0..self.joint_samples {
            joint_reversals[k] = self.rev_x[k].max(self.rev_y[k]);
        }
        let joint_rate = p75(&joint_reversals[..self.joint_samples]) / seconds;
        let muscle_rate = p75(&self.muscle_flips[..self.muscle_samples]) / seconds;
        let reversals = joint_rate.max(muscle_rate);
        let stride = if reversals > 1e-6 {
            progress / (reversals * seconds * self.body_len)
        } else {
            0.0
        };
        let frequency = smoothstep01(GAIT_REVERSALS_LO, GAIT_REVERSALS_HI, reversals);
        let amplitude = 1.0 - smoothstep01(GAIT_STRIDE_OK, GAIT_STRIDE_GOOD, stride);
        GaitWindow {
            progress,
            severity: frequency * amplitude,
            reversals,
            stride,
        }
    }

    fn close_window(&mut self, pos: Vec2) {
        self.windows[self.closed_windows] = self.score_window(pos, self.steps_in_window);
        self.closed_windows += 1;
        self.window_start = pos;
        self.steps_in_window = 0;
        self.rev_x = [0; GAIT_SAMPLE_LIMIT];
        self.rev_y = [0; GAIT_SAMPLE_LIMIT];
        self.muscle_flips = [0; GAIT_SAMPLE_LIMIT];
    }

    pub(crate) fn metrics(&self, end: Vec2) -> GaitMetrics {
        if !self.active {
            return GaitMetrics::inactive();
        }
        let mut windows = self.windows;
        let mut count = self.closed_windows;
        let mut last = GaitWindow::default();
        if count < GAIT_WINDOWS && self.steps_in_window > 0 {
            last = self.score_window(end, self.steps_in_window);
            windows[count] = last;
            count += 1;
        }

        let mut sum_progress = 0.0;
        let mut weighted = 0.0;
        let mut productive_progress = 0.0;
        for window in &windows[..count] {
            sum_progress += window.progress;
            weighted += window.progress * window.severity;
            if window.severity >= GAIT_SMOOTHSTEP_END {
                productive_progress += window.progress;
            }
        }
        let severity = if sum_progress > 1e-6 {
            weighted / sum_progress
        } else {
            let k = count.min(2);
            if k == 0 {
                0.0
            } else {
                windows[count - k..count]
                    .iter()
                    .map(|w| w.severity)
                    .sum::<f32>()
                    / k as f32
            }
        };
        let productive_share = if sum_progress > 1e-6 {
            productive_progress / sum_progress
        } else {
            0.0
        };
        let productive = sum_progress > GAIT_CONFIRMED_PROGRESS_FRAC * self.body_len;
        let confirmed = productive && productive_share >= GAIT_PRODUCTIVE_SHARE;
        let factor = if confirmed {
            GAIT_CONFIRMED_FACTOR
        } else {
            gait_severity_factor(severity)
        };
        GaitMetrics {
            severity,
            factor,
            confirmed,
            progress: (self.axis(end) - self.axis(self.total_start)).max(0.0),
            reversals: last.reversals,
            stride: last.stride,
        }
    }

    #[cfg(test)]
    pub(crate) fn seed(
        &mut self,
        start: Vec2,
        end: Vec2,
        body_len: f32,
        windows: &[GaitWindow],
    ) {
        self.active = true;
        self.body_len = body_len.max(0.5);
        self.joint_deadband = GAIT_JOINT_SPEED_FRAC * self.body_len * FIXED_DT;
        self.total_start = start;
        self.window_start = start;
        self.steps_in_window = 0;
        self.closed_windows = windows.len().min(GAIT_WINDOWS);
        self.windows[..self.closed_windows]
            .copy_from_slice(&windows[..self.closed_windows]);
        let _ = end;
    }
}

/// Raw fitness formulas transcribed from the five `ObjectiveTracker`
/// subclasses. They return the tracker value before ground-touch penalties;
/// `Creature.GetStatistics` applies those and clamps to `>= 0` before storing
/// `unclampedFitness` (Creature.cs:506-518).
///
/// RunningObjectiveTracker.cs:16: `(x - initial.x) / (55 * simulationTime)`.
pub(crate) fn raw_running_fitness(dx: f32, simulation_time: f32) -> f32 {
    dx / (55.0 * simulation_time)
}

/// JumpingObjectiveTracker.cs:28: `maxWeightedAverageHeight / 20`.
pub(crate) fn raw_jumping_fitness(max_weighted_height: f32) -> f32 {
    max_weighted_height / 20.0
}

/// ObstacleJumpObjectiveTracker.cs:34-44. The average collision duration is
/// divided by the total number of joints, not by the number of joints that
/// collided.
pub(crate) fn raw_obstacle_jump_fitness(
    max_distance_from_ground: f32,
    collision_durations: &[f32],
    joint_count: usize,
) -> f32 {
    let height = (max_distance_from_ground / 20.0).clamp(0.0, 1.0);
    let total: f32 = collision_durations.iter().sum();
    let joints = joint_count.max(1) as f32;
    let average = total / joints;
    let collision = 1.0 - (average / 0.4).clamp(0.0, 1.0);
    (0.5 * collision).max(0.3 * height + 0.7 * collision)
}

/// ClimbingObjectiveTracker.cs:12-15:
/// `dy / (100 * simulationTime / 10) + 0.5`.
pub(crate) fn raw_climbing_fitness(dy: f32, simulation_time: f32) -> f32 {
    dy / (10.0 * simulation_time) + 0.5
}

/// FlyingObjectiveTracker.cs:30-33:
/// `(min(1, simulationTime/10 * maxHeight/40) + airtime ratio) / 2`.
pub(crate) fn raw_flying_fitness(
    max_distance_from_ground: f32,
    air_frames: u32,
    total_frames: u32,
    simulation_time: f32,
) -> f32 {
    let height = (simulation_time / 10.0 * max_distance_from_ground / 40.0).min(1.0);
    let air = if total_frames > 0 {
        air_frames as f32 / total_frames as f32
    } else {
        0.0
    };
    (height.max(0.0) + air) / 2.0
}

/// `Creature.GetStatistics`: subtract every penalised joint's ground-touch
/// penalty, then clamp to `>= 0`. This value is what `unclampedFitness` stores
/// and what `Evolution.SortGenerationByFitness` sorts on.
pub(crate) fn unclamped_fitness(raw: f32, penalty_total: f32) -> f32 {
    (raw - penalty_total).max(0.0)
}

/// `CreatureStats.fitness`: `unclampedFitness` clamped to [0, 1] for display.
pub(crate) fn clamped_fitness(unclamped: f32) -> f32 {
    unclamped.clamp(0.0, 1.0)
}

/// `Creature.Update`: `maxJumpingHeight = max(maxJumpingHeight,
/// lowestPoint.y - initialPosition.y)`, with the field starting at 0 so a body
/// sinking below its spawn height cannot produce a negative maximum.
pub(crate) fn tracked_max_jumping_height(previous: f32, lowest_y: f32, initial_y: f32) -> f32 {
    previous.max(lowest_y - initial_y)
}

/// The dial value survives returning to the editor and starting a new run.
static SIM_SPEED_INDEX: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// `EvolutionOverlayView.RefreshGenerationLabel`: the batch suffix is appended
/// whenever `SimulateInBatches` is enabled, even if the population fits in a
/// single batch. Unity does not gate this on `totalBatches > 1`.
pub(crate) fn generation_label(
    generation: i32,
    simulate_in_batches: bool,
    batch_number: i32,
    total_batches: i32,
) -> String {
    if simulate_in_batches {
        format!("GENERATION {generation} ({batch_number}/{total_batches})")
    } else {
        format!("GENERATION {generation}")
    }
}

/// `WaitForSeconds(Settings.SimulationTime)` at the fixed 0.02 s timestep.
/// Unity's fixed clock advances by exact multiples of the timestep; accumulating
/// `self.time` in f32 drifts and would add an extra step at 1/2/5 s. Integer
/// seconds are 50 steps each.
pub(crate) fn generation_step_count(simulation_time: i32) -> u32 {
    (simulation_time.max(0) as f32 / FIXED_DT).round() as u32
}

/// `AutoSaver.Update`: `Enabled && generation >= 2 && generation % distance == 0`.
/// The original divides by the configured distance; the UI and defaults keep it
/// positive, and `max(1)` is defensive against corrupt saves.
pub(crate) fn autosave_due(enabled: bool, generation: i32, distance: i32) -> bool {
    enabled && generation >= 2 && generation % distance.max(1) == 0
}

/// f32.ToString() for the values shown in the stats panel: whole floats print
/// without a decimal point.
pub(crate) fn format_number(value: f32) -> String {
    if (value - value.round()).abs() < 1e-5 {
        format!("{}", value.round() as i64)
    } else {
        format!("{}", value)
    }
}

/// `BaseSceneContext.GetDistanceForObjective`: the distance marker is placed
/// along +x at this many world units regardless of the task.
pub(crate) fn objective_distance(stats: &crate::data::stats::CreatureStats, objective: Objective) -> f32 {
    match objective {
        Objective::Running => stats.horizontal_distance_travelled,
        Objective::ObstacleJump | Objective::Climbing => stats.vertical_distance_travelled,
        Objective::Jumping | Objective::Flying => stats.max_jumping_height,
    }
}

pub struct SimulationConfig {
    pub design: CreatureDesign,
    pub scene: SimulationSceneDescription,
    pub settings: SimulationSettings,
    pub network_settings: NeuralNetworkSettings,
    /// Chromosomes carried over from a loaded save. Missing entries are filled
    /// with random weights, mirroring Evolution.SimulateGeneration.
    pub chromosomes: Vec<Vec<f32>>,
    pub best_creatures: Vec<Option<ChromosomeData>>,
    pub start_generation: i32,
    /// `SimulationData.LastV2SimulatedGeneration`: >0 selects the legacy
    /// 6/7-input brains per objective (D: GetBrainTypeForSimulation).
    pub last_v2_simulated_generation: i32,
    /// `SimulationOptions.loadedFromSimulationFilePath`.
    pub save_path: Option<std::path::PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SimScreen {
    Simulation,
    BestCreatures,
}

/// Experimental network switches captured per creature. Keeping the whole
/// mode together means a pause-menu change cannot mix stateful and stateless
/// passes, or scaled and raw sensors, inside one generation or replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NetworkMode {
    pub activation: ActivationFunction,
    pub stateless_sigmoid: bool,
    pub scale_sensor_inputs: bool,
}

impl NetworkMode {
    fn from_settings(settings: &NeuralNetworkSettings) -> Self {
        Self {
            activation: settings.activation_function,
            stateless_sigmoid: settings.stateless_sigmoid,
            scale_sensor_inputs: settings.scale_sensor_inputs,
        }
    }

    fn apply(self, settings: &mut NeuralNetworkSettings) {
        settings.activation_function = self.activation;
        settings.stateless_sigmoid = self.stateless_sigmoid;
        settings.scale_sensor_inputs = self.scale_sensor_inputs;
    }
}

pub struct SimCreature {
    /// One independent physics world per creature. Creatures never collide with
    /// each other, so splitting the shared scene preserves the original results
    /// exactly while letting each creature step independently on a worker
    /// thread.
    pub world: PhysicsWorld,
    pub runtime: CreatureRuntime,
    pub brain: UniversalBrain,
    /// Network mode captured when this creature was built, so a selector or
    /// toggle change while paused cannot relabel a winner that ran with the
    /// previous settings.
    pub network_mode: NetworkMode,
    pub chromosome: Vec<f32>,
    pub start_x: f32,
    pub start_pos: macroquad::prelude::Vec2,
    /// Total joint travel (Manhattan) over the whole generation. Kept for the
    /// calibration probe and legacy tests; the V3 filter uses its own
    /// post-warm-up tracker below.
    pub joint_path: f32,
    prev_joints: Vec<macroquad::prelude::Vec2>,
    /// Horizontal distance travelled by the body centre (legacy metric, kept
    /// for the calibration probe and for backwards-compatible tests).
    pub path_x: f32,
    last_center_x: f32,
    /// V3 gait measurement. Observed only while the optional filter is on.
    pub vibration: VibrationTrack,
    /// Per-objective tracker state (mirrors the original ObjectiveTrackers).
    pub max_dist_ground: f32,
    pub max_weighted_height: f32,
    pub collision_durations: Vec<f32>,
    pub total_frames: u32,
    pub air_frames: u32,
    /// Rolling-obstacle spawner state for ObstacleJump (one timer per creature,
    /// balls live inside the creature's own world).
    pub spawner_timer: f32,
    pub spawner_pos: Option<macroquad::prelude::Vec2>,
    pub spawner_interval: f32,
    pub spawner_lifetime: f32,
    /// Initial velocity from `AddForce(transform.right * 5000 N)` integrated
    /// over one 0.02 s FixedUpdate on the 5 kg ball: 20 m/s along the
    /// spawner's right axis.
    pub spawner_vel: macroquad::prelude::Vec2,
    pub ball_ages: Vec<(usize, f32)>,
    pub recorder: Recorder,
}

impl SimCreature {
    /// V4 gait metrics for the current end pose. Callers apply them only to
    /// Running/Climbing; other objectives ignore the tracker.
    pub(crate) fn vibration_metrics(&self, end: Vec2) -> GaitMetrics {
        self.vibration.metrics(end)
    }
}

pub struct Simulation {
    pub design: CreatureDesign,
    pub scene: SimulationSceneDescription,
    pub creatures: Vec<SimCreature>,
    pub network_settings: NeuralNetworkSettings,
    pub settings: SimulationSettings,
    pub generation: i32,
    pub best_generation: i32,
    pub best_distance: f32,
    pub best_pose: Option<Vec<Vec2>>,
    pub time: f32,
    pub duration: f32,
    pub paused: bool,
    pub accumulator: f32,
    /// Index into `SPEED_STEPS` (extra feature, not in the original).
    pub speed_index: usize,
    pub show_ghosts: bool,
    pub population: i32,
    /// Total fixed steps executed since launch. Used by `EVOLUTION_PERF_LOG`
    /// to measure effective simulation speed independently of frame timing.
    pub total_steps: u64,
    /// Fixed steps executed in the current batch. The generation timeout is
    /// decided from this exact count, not from the drifting f32 clock.
    pub batch_steps: u32,
    pub remaining: f32,
    pub spring_model: crate::creature_runtime::SpringModel,
    /// Calibration multiplier applied to brain muscle outputs before the next
    /// physics step. 1.0 in normal operation.
    pub muscle_force_scale: f32,
    // Simulation overlay state. Geometry and behaviour evidence:
    // SimulationVisibilityOptionsView (0.3 s slide), SharedSimulationOverlayView
    // (save menu + autosave toggle) and the 1600x900 reference captures.
    pub visibility_open: bool,
    pub visibility_anim: f32,
    pub save_menu_open: bool,
    pub about_saving_open: bool,
    pub about_scroll: f32,
    pub show_muscles: bool,
    pub show_muscle_contraction: bool,
    pub hidden_opacity: f32,
    pub grid_visibility: f32,
    /// TrackedCamera orthographic size; scrolling zooms out up to 27.24.
    pub camera_ortho: f32,
    pub autosave_enabled: bool,
    pub autosave_distance: i32,
    pub saved_flash: f32,
    pub pause: PauseState,
    pub current_chromosomes: Vec<Vec<f32>>,
    pub best_creatures: Vec<Option<ChromosomeData>>,
    /// Network mode active when each best creature was recorded, so changing
    /// the experimental selector or toggles does not rewrite past replays.
    best_modes: Vec<NetworkMode>,
    pub last_v2_simulated_generation: i32,
    /// Batch-mode state (`Settings.SimulateInBatches`): the generation's
    /// chromosomes are split into sequential batches of `batch_size`.
    /// Solutions accumulate across batches; the next generation starts after
    /// the last batch finishes. `batch_number` is 1-based while a batch runs.
    pub batch_number: i32,
    pub total_batches: i32,
    pending_chromosomes: Vec<Vec<f32>>,
    batch_solutions: Vec<crate::genetics::Solution>,
    /// Network mode used by each accumulated batch solution; parallel to
    /// `batch_solutions` so a winner from an earlier batch is replayed with
    /// the settings it actually ran with.
    batch_modes: Vec<NetworkMode>,
    /// Recording of the best creature of the last completed generation, used
    /// by SAVE TO GALLERY (`Evolution.BestCreatureRecording`).
    pub best_recording: Option<GalleryRecording>,
    pub record_clock: f32,
    pub screen: SimScreen,
    pub best_view: BestView,
    /// Diagnostics for the optional EVOLUTION_PERF_LOG frame log.
    pub last_physics_ms: f32,
    pub last_steps: usize,
    save_path: Option<std::path::PathBuf>,
}

fn effective_score(
    objective: crate::data::creature::Objective,
    raw: f32,
    factor: f32,
    duration: f32,
) -> f32 {
    match objective {
        crate::data::creature::Objective::Climbing => {
            let progress = raw - 0.5;
            if progress > 0.0 {
                0.5 + progress * factor
            } else {
                raw
            }
        }
        _ => {
            if raw > 0.0 {
                let e = raw * factor;
                if objective == crate::data::creature::Objective::Running {
                    e * 55.0 * duration
                } else {
                    e
                }
            } else {
                raw
            }
        }
    }
}

impl Simulation {
    pub fn brain_kind(&self) -> crate::brain::BrainKind {
        crate::brain::BrainKind::for_simulation(
            self.settings.objective,
            self.last_v2_simulated_generation,
        )
    }
}

pub enum SimulationEvent {
    None,
    Back,
}

fn brain_layer_sizes_for_kind(
    design: &CreatureDesign,
    settings: &NeuralNetworkSettings,
    kind: crate::brain::BrainKind,
) -> Vec<usize> {
    let ctx = crate::brain::calculate_unique_muscles_context(design);
    let mut layers = vec![kind.input_count()];
    layers.extend(
        settings
            .nodes_per_intermediate_layer
            .iter()
            .map(|n| (*n).max(0) as usize),
    );
    layers.push(kind.output_count(ctx.number_of_unique_muscle_ids));
    layers
}

fn brain_chromosome_length_for_kind(
    design: &CreatureDesign,
    settings: &NeuralNetworkSettings,
    kind: crate::brain::BrainKind,
) -> usize {
    brain_layer_sizes_for_kind(design, settings, kind)
        .windows(2)
        .map(|w| w[0] * w[1])
        .sum()
}

/// X05: one strength multiplier gene per design muscle.
fn strength_gene_count(design: &CreatureDesign) -> usize {
    design.muscles.len()
}

fn total_chromosome_length_for_kind(
    design: &CreatureDesign,
    settings: &NeuralNetworkSettings,
    kind: crate::brain::BrainKind,
    evolve_muscle_strengths: bool,
) -> usize {
    brain_chromosome_length_for_kind(design, settings, kind)
        + if evolve_muscle_strengths {
            strength_gene_count(design)
        } else {
            0
        }
}

fn random_strength_gene() -> f32 {
    // Start within 0.5x..2.0x; mutation can explore down to 0.25x.
    macroquad::rand::gen_range(-1.0f32, 1.0f32)
}

fn random_chromosome_for_kind(
    design: &CreatureDesign,
    settings: &NeuralNetworkSettings,
    kind: crate::brain::BrainKind,
    evolve_muscle_strengths: bool,
) -> Vec<f32> {
    let layers = brain_layer_sizes_for_kind(design, settings, kind);
    let mut v = vec![0.0; layers.windows(2).map(|w| w[0] * w[1]).sum()];
    crate::brain::populate_random_weights(&mut v, &layers, settings.weight_init);
    if evolve_muscle_strengths {
        v.extend((0..strength_gene_count(design)).map(|_| random_strength_gene()));
    }
    v
}

impl Simulation {
    pub fn new(config: SimulationConfig) -> Self {
        Self::new_with_spring(config, SpringModel::ManualCoincide)
    }

    pub fn new_with_spring(mut config: SimulationConfig, spring_model: SpringModel) -> Self {
        let population = config.settings.population_size.max(1) as usize;
        let kind = crate::brain::BrainKind::for_simulation(
            config.settings.objective,
            config.last_v2_simulated_generation,
        );
        // X05 is opt-in. A save that already carries one gene per muscle is
        // upgraded automatically so its evolved strengths keep working even if
        // the flag is absent from older files.
        let brain_len =
            brain_chromosome_length_for_kind(&config.design, &config.network_settings, kind);
        let muscle_genes = strength_gene_count(&config.design);
        let saved_strength_genes = muscle_genes > 0
            && !config.chromosomes.is_empty()
            && config
                .chromosomes
                .iter()
                .all(|c| c.len() == brain_len + muscle_genes);
        let evolve_muscle_strengths =
            config.settings.evolve_muscle_strengths || saved_strength_genes;
        config.settings.evolve_muscle_strengths = evolve_muscle_strengths;
        let mut chromosomes = config.chromosomes;
        chromosomes.truncate(population);
        while chromosomes.len() < population {
            chromosomes.push(random_chromosome_for_kind(
                &config.design,
                &config.network_settings,
                kind,
                evolve_muscle_strengths,
            ));
        }
        // Legacy saves carry shorter chromosomes (6/7 inputs, no steering
        // output); pad/truncate defensively so old files still load.
        let want = total_chromosome_length_for_kind(
            &config.design,
            &config.network_settings,
            kind,
            evolve_muscle_strengths,
        );
        for c in chromosomes.iter_mut() {
            if c.len() != want {
                c.resize(want, 0.0);
            }
        }
        let duration = config.settings.simulation_time.max(1) as f32;
        let initial_save_path = config.save_path.clone();
        let prefs = crate::prefs::SimulationPrefs::load();
        let initial_mode = NetworkMode::from_settings(&config.network_settings);
        let loaded_best_count = config.best_creatures.len();
        let flying = config.settings.objective == Objective::Flying;
        let batch_on = config.settings.simulate_in_batches;
        let batch_size = config.settings.batch_size.max(1) as usize;
        let total_batches = if batch_on {
            ((population + batch_size - 1) / batch_size).max(1) as i32
        } else {
            1
        };
        let mut sim = Self {
            design: config.design,
            scene: config.scene,
            creatures: Vec::new(),
            network_settings: config.network_settings,
            settings: config.settings,
            generation: config.start_generation.max(1),
            best_generation: 0,
            best_distance: f32::NEG_INFINITY,
            best_pose: None,
            time: 0.0,
            duration,
            paused: false,
            accumulator: 0.0,
            speed_index: SIM_SPEED_INDEX
                .load(std::sync::atomic::Ordering::Relaxed)
                .min(SPEED_STEPS.len() - 1),
            show_ghosts: true,
            population: population as i32,
            total_steps: 0,
            batch_steps: 0,
            remaining: duration,
            spring_model,
            muscle_force_scale: 1.0,
            // SimulationVisibilityOptionsView.Start() slides the panel Up
            // (hidden) immediately; it opens only when VISIBILITY is clicked.
            visibility_open: false,
            visibility_anim: 0.0,
            save_menu_open: false,
            about_saving_open: false,
            about_scroll: 0.0,
            show_muscles: prefs.show_muscles,
            show_muscle_contraction: prefs.show_muscle_contraction,
            hidden_opacity: prefs.hidden_creature_opacity,
            grid_visibility: if flying {
                prefs.flying_grid_visibility
            } else {
                prefs.default_grid_visibility
            },
            camera_ortho: ORTHO,
            autosave_enabled: prefs.auto_save_enabled,
            autosave_distance: prefs.auto_save_distance,
            saved_flash: 0.0,
            pause: PauseState::with_vibration_filter(prefs.vibration_filter_enabled),
            current_chromosomes: Vec::new(),
            best_creatures: config.best_creatures,
            best_modes: vec![initial_mode; loaded_best_count],
            last_v2_simulated_generation: config.last_v2_simulated_generation,
            batch_number: 1,
            total_batches,
            pending_chromosomes: Vec::new(),
            batch_solutions: Vec::new(),
            batch_modes: Vec::new(),
            best_recording: None,
            record_clock: 0.0,
            last_physics_ms: 0.0,
            last_steps: 0,
            screen: SimScreen::Simulation,
            best_view: BestView::default(),
            save_path: initial_save_path,
        };
        sim.best_distance = sim.global_best_distance();
        sim.current_chromosomes = chromosomes.clone();
        sim.spawn_batch(chromosomes);
        // BestCreaturesController shows the latest simulated generation when
        // the first generation begins (Evolution.NewGenerationDidBegin).
        let count = sim.best_creatures.len() as i32;
        if count > 0 {
            sim.show_best_creature(count);
        }
        sim
    }

    /// `DistanceMarkerSpawnerBehaviour`: markers exist only when the scene has
    /// a DistanceMarkerSpawner (ObstacleJump deliberately has none).
    fn marker_layout(&self) -> Option<MarkerLayout> {
        marker_layout_for(&self.scene)
    }

    /// `BaseSceneContext.GetDistanceOfBest`: the largest distance achieved by
    /// any simulated generation so far.
    fn global_best_distance(&self) -> f32 {
        self.best_creatures
            .iter()
            .flatten()
            .map(|data| objective_distance(&data.stats, self.settings.objective))
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// `PlaybackSceneContext.GetDistanceOfBest`: the distance of the currently
    /// played generation itself.
    fn playback_marker_distance(&self) -> Option<f32> {
        let index = self.best_view.playback.as_ref()?.generation - 1;
        let data = self.best_creatures.get(index.max(0) as usize)?.as_ref()?;
        Some(objective_distance(&data.stats, self.settings.objective))
    }

    /// Starts a fresh playback scene for `generation`.
    fn show_best_creature(&mut self, generation: i32) {
        let index = (generation - 1).max(0) as usize;
        let Some(Some(data)) = self.best_creatures.get(index).cloned() else {
            return;
        };
        let kind = self.brain_kind();
        let brain_len =
            brain_chromosome_length_for_kind(&self.design, &self.network_settings, kind);
        let strength_genes = data.chromosome.len().saturating_sub(brain_len);
        let mut replay_network = self.network_settings.clone();
        if let Some(mode) = self.best_modes.get(index) {
            mode.apply(&mut replay_network);
        }
        self.best_view.start_with_kind(
            generation,
            &self.design,
            &data.chromosome,
            &replay_network,
            &self.scene,
            self.spring_model,
            self.duration,
            kind,
            strength_genes,
        );
    }

    /// `BestCreaturesOverlayView.SelectedGeneration` validation.
    fn select_best_creature(&mut self, generation: i32) {
        let generation = generation.max(1);
        let count = self.best_creatures.len() as i32;
        if generation > count {
            self.best_view.show_error(generation, count);
            return;
        }
        self.best_view.hide_error();
        self.show_best_creature(generation);
    }

    fn build_creature(&self, chromosome: Vec<f32>, recording_seconds: i32) -> SimCreature {
        self.build_creature_with_mode(
            chromosome,
            recording_seconds,
            NetworkMode::from_settings(&self.network_settings),
        )
    }

    /// Build one creature with an explicit network mode. The spawn path
    /// captures the mode per creature, so changing a toggle while paused cannot
    /// affect creatures that were already spawned.
    fn build_creature_with_mode(
        &self,
        chromosome: Vec<f32>,
        recording_seconds: i32,
        mode: NetworkMode,
    ) -> SimCreature {
        use crate::creature_runtime::{add_scene_geometry, scene_contains_stairs};
        use crate::data::scene::Structure;
        let mut network_settings = self.network_settings.clone();
        mode.apply(&mut network_settings);
        let mut world = PhysicsWorld::new(self.scene.physics.gravity);
        world.friction = self.settings.ground_friction.clamp(0.0, 2.0);
        world.contact_offset = self.scene.physics.default_contact_offset;
        world.solver_iterations = self.scene.physics.default_solver_iterations.max(1) as usize;
        world.velocity_iterations = self
            .scene
            .physics
            .default_solver_velocity_iterations
            .max(1) as usize;
        add_scene_geometry(&mut world, &self.scene);
        let kind = self.brain_kind();
        let mut runtime = CreatureRuntime::build(
            &mut world,
            &self.design,
            true,
            self.scene.drop_height,
            scene_contains_stairs(&self.scene),
            self.spring_model,
        );
        // `LegacySimulationOptions.LegacyRotationCalculation` (migrated V1
        // saves): bone rotation uses sin(angle) instead of the V2 mapping.
        runtime.uses_legacy_rotation = self.last_v2_simulated_generation > 0;
        let start_x = runtime.get_x_position(&world);
        let start_pos = runtime.get_position(&world);
        let prev_joints: Vec<Vec2> = runtime
            .joints
            .iter()
            .map(|j| world.bodies[j.body].pos)
            .collect();
        // Fixed spawn-time body length for stride normalisation. Using the
        // live pose would let a creature stretch its own denominator.
        let body_len = {
            let mut min = Vec2::splat(f32::MAX);
            let mut max = Vec2::splat(f32::MIN);
            for p in &prev_joints {
                min = min.min(*p);
                max = max.max(*p);
            }
            (max.x - min.x).max(max.y - min.y).max(0.5)
        };
        // Rolling-obstacle spawner (ObstacleJump only, at most one per scene).
        let (spawner_pos, spawner_vel, spawner_interval, spawner_lifetime) =
            match rolling_spawner(&self.scene) {
                Some((pos, vel, interval, lifetime)) => {
                    (Some(pos), vel, interval, lifetime)
                }
                None => (
                    None,
                    macroquad::prelude::Vec2::ZERO,
                    5.0,
                    5.0,
                ),
            };
        let joints = runtime.joints.len();
        let brain_len =
            brain_chromosome_length_for_kind(&self.design, &network_settings, kind);
        let brain_chromosome = &chromosome[..brain_len.min(chromosome.len())];
        if self.settings.evolve_muscle_strengths && chromosome.len() > brain_len {
            runtime.apply_muscle_strength_genes(&self.design, &chromosome[brain_len..]);
        }
        let mut brain = UniversalBrain::new_with_kind(
            &self.design,
            &network_settings,
            Some(brain_chromosome),
            kind,
        );
        let recorder = Recorder::new(
            recording_seconds,
            self.design.joints.len(),
            self.design.muscles.len(),
        );
        SimCreature {
            world,
            runtime,
            brain,
            network_mode: mode,
            chromosome,
            start_x,
            start_pos,
            joint_path: 0.0,
            prev_joints,
            path_x: 0.0,
            last_center_x: start_x,
            vibration: VibrationTrack::new(
                self.settings.simulation_time.max(1) as f32,
                self.settings.objective,
                body_len,
            ),
            max_dist_ground: 0.0,
            max_weighted_height: 0.0,
            collision_durations: vec![0.0; joints],
            total_frames: 0,
            air_frames: 0,
            // The coroutine runs its body before yielding, so the first ball
            // spawns on the first fixed step.
            spawner_timer: spawner_interval,
            spawner_pos,
            spawner_interval,
            spawner_lifetime,
            spawner_vel,
            ball_ages: Vec::new(),
            recorder,
        }
    }

    fn spawn_batch(&mut self, chromosomes: Vec<Vec<f32>>) {
        // `SimulateInBatches`: only the first `batch_size` creatures run at
        // once; the rest wait in `pending_chromosomes` and each finished batch
        // appends its solutions before the next batch spawns. The default
        // all-at-once path keeps the previous behaviour exactly.
        if self.settings.simulate_in_batches {
            let batch_size = self.settings.batch_size.max(1) as usize;
            let total = chromosomes.len();
            self.total_batches = ((total + batch_size - 1) / batch_size.max(1)).max(1) as i32;
            self.batch_number = 1;
            self.batch_solutions.clear();
            self.batch_modes.clear();
            let mut iter = chromosomes.into_iter();
            let first: Vec<Vec<f32>> = iter.by_ref().take(batch_size).collect();
            self.pending_chromosomes = iter.collect();
            self.spawn_batch_inner(first);
            // `population` stays the full generation size for the HUD; the
            // running batch length is `creatures.len()`.
            self.population = total as i32;
        } else {
            self.total_batches = 1;
            self.batch_number = 1;
            self.batch_solutions.clear();
            self.batch_modes.clear();
            self.pending_chromosomes.clear();
            let total = chromosomes.len();
            self.spawn_batch_inner(chromosomes);
            self.population = total as i32;
        }
    }

    fn spawn_batch_inner(&mut self, chromosomes: Vec<Vec<f32>>) {
        // Only the generation winner's recording is ever saved, so per-creature
        // recording buffers are not allocated here. The winner is replayed once
        // at the end of the generation to produce the gallery recording.
        // Creatures are independent, so build them in parallel; `collect`
        // preserves chromosome order. Small batches are quicker to build
        // serially than to fan out through Rayon.
        let creatures: Vec<SimCreature> = if chromosomes.len() >= 512 {
            chromosomes
                .into_par_iter()
                .map(|chromosome| self.build_creature(chromosome, 0))
                .collect()
        } else {
            chromosomes
                .into_iter()
                .map(|chromosome| self.build_creature(chromosome, 0))
                .collect()
        };
        self.creatures = creatures;
        self.time = 0.0;
        self.batch_steps = 0;
        self.accumulator = 0.0;
        self.remaining = self.duration;
        self.record_clock = 0.0;
    }

    /// Re-run one creature to its final state without recording. Used for
    /// batch-mode winner stats: the winner may belong to an earlier batch
    /// whose live world is gone, so the final pose/fitness inputs are
    /// recomputed deterministically from the winning chromosome.
    fn replay_final_state(
        &self,
        chromosome: &[f32],
        mode: NetworkMode,
    ) -> SimCreature {
        let mut creature = self.build_creature_with_mode(chromosome.to_vec(), 0, mode);
        let force_scale = self.muscle_force_scale;
        let mut time = 0.0f32;
        while time < self.duration {
            creature.brain.update(&mut creature.runtime, &creature.world);
            if force_scale != 1.0 {
                for m in &mut creature.runtime.muscles {
                    m.current_force *= force_scale;
                }
            }
            // Keep the per-objective trackers in sync with `fixed_step`.
            if let Some(spawn) = creature.spawner_pos {
                creature.spawner_timer += FIXED_DT;
                for (idx, age) in creature.ball_ages.iter_mut() {
                    *age += FIXED_DT;
                    if *age > creature.spawner_lifetime {
                        if let Some(b) = creature.world.bodies.get_mut(*idx) {
                            b.pos = macroquad::prelude::Vec2::new(0.0, -1000.0);
                            b.vel = macroquad::prelude::Vec2::ZERO;
                            b.is_kinematic = true;
                            b.inv_mass = 0.0;
                        }
                    }
                }
                if creature.spawner_timer >= creature.spawner_interval
                    && creature.ball_ages.len() < 6
                {
                    creature.spawner_timer = 0.0;
                    let mut b = crate::physics::Body::new(
                        crate::physics::BodyKind::Ball,
                        spawn,
                        0.0,
                        crate::physics::Shape::Circle { radius: 2.5 },
                        5.0,
                        10,
                        0,
                    );
                    b.vel = creature.spawner_vel;
                    b.angular_drag = 0.05;
                    let idx = creature.world.add_body(b);
                    creature.ball_ages.push((idx, 0.0));
                }
            }
            creature.runtime.apply_muscle_forces(&mut creature.world);
            creature.runtime.apply_wing_forces(&mut creature.world);
            creature.world.step(FIXED_DT);
            creature.runtime.update_triggers(&creature.world);
            creature.runtime.update_penalties();
            let lowest = creature.runtime.lowest_point(&creature.world);
            let highest = creature.runtime.highest_point(&creature.world);
            let dist_ground = creature
                .runtime
                .distance_from_ground(&creature.world, lowest);
            if dist_ground > creature.max_dist_ground {
                creature.max_dist_ground = dist_ground;
            }
            let weighted =
                (4.0 * dist_ground + (highest.y - lowest.y) + dist_ground) / 5.0;
            if weighted > creature.max_weighted_height {
                creature.max_weighted_height = weighted;
            }
            creature.runtime.max_jumping_height = tracked_max_jumping_height(
                creature.runtime.max_jumping_height,
                lowest.y,
                creature.start_pos.y,
            );
            creature.total_frames += 1;
            let mut touching_ground = false;
            for (ji, j) in creature.runtime.joints.iter().enumerate() {
                if j.touching_obstacle {
                    if let Some(d) = creature.collision_durations.get_mut(ji) {
                        *d += FIXED_DT;
                    }
                }
                if j.touching_ground {
                    touching_ground = true;
                }
            }
            if !touching_ground {
                creature.air_frames += 1;
            }
            time += FIXED_DT;
        }
        creature
    }

    /// Re-run one creature deterministically with recording enabled. Called
    /// once for the generation winner, replacing thousands of per-creature
    /// recorder buffers.
    fn replay_recording(
        &self,
        chromosome: &[f32],
        mode: NetworkMode,
    ) -> crate::data::gallery::MovementData {
        let recording_seconds = self.settings.simulation_time.clamp(0, 10);
        let mut creature =
            self.build_creature_with_mode(chromosome.to_vec(), recording_seconds, mode);
        let force_scale = self.muscle_force_scale;
        let mut clock = 0.0f32;
        let mut time = 0.0f32;
        while time < self.duration {
            creature.brain.update(&mut creature.runtime, &creature.world);
            if force_scale != 1.0 {
                for m in &mut creature.runtime.muscles {
                    m.current_force *= force_scale;
                }
            }
            creature.runtime.apply_muscle_forces(&mut creature.world);
            creature.runtime.apply_wing_forces(&mut creature.world);
            creature.world.step(FIXED_DT);
            creature.runtime.update_triggers(&creature.world);
            creature.runtime.update_penalties();
            time += FIXED_DT;
            if time >= self.duration {
                // The live recorder is replaced by the next generation before
                // it can sample the final step, so don't sample it here either.
                break;
            }
            clock += FIXED_DT;
            if !creature.recorder.is_full() && creature.recorder.should_record_new_sample(clock) {
                creature.recorder.begin_recording_sample(clock);
                for (i, joint) in creature.runtime.joints.iter().enumerate() {
                    creature
                        .recorder
                        .record_joint_position(i, creature.world.bodies[joint.body].pos);
                }
                for i in 0..creature.runtime.muscles.len() {
                    let muscle = &creature.runtime.muscles[i];
                    let force = if muscle.action == crate::creature_runtime::MuscleAction::Expand {
                        -muscle.current_force
                    } else {
                        muscle.current_force
                    };
                    creature.recorder.record_muscle_force(i, force);
                }
                creature.recorder.end_recording_sample();
            }
        }
        creature.recorder.to_movement_data()
    }

    fn finish_generation(&mut self) {
        use crate::data::creature::Objective;
        let duration = self.duration.max(1.0);
        let vibration_filter = self.pause.vibration_filter_enabled
            && matches!(
                self.settings.objective,
                Objective::Running | Objective::Climbing
            );
        let objective = self.settings.objective;
        let mut solutions: Vec<Solution> = Vec::with_capacity(self.creatures.len());
        for creature in self.creatures.iter() {
            // Raw fitness per objective, mirroring the original trackers.
            let raw: f32 = match objective {
                Objective::Running => raw_running_fitness(
                    creature.runtime.get_x_position(&creature.world) - creature.start_x,
                    duration,
                ),
                Objective::Jumping => raw_jumping_fitness(creature.max_weighted_height),
                Objective::ObstacleJump => raw_obstacle_jump_fitness(
                    creature.max_dist_ground,
                    &creature.collision_durations,
                    creature.runtime.joints.len(),
                ),
                Objective::Climbing => raw_climbing_fitness(
                    creature.runtime.get_y_position(&creature.world) - creature.start_pos.y,
                    duration,
                ),
                Objective::Flying => raw_flying_fitness(
                    creature.max_dist_ground,
                    creature.air_frames,
                    creature.total_frames,
                    duration,
                ),
            };
            // Creature.GetStatistics order: penalties, then max(0), then store
            // as unclampedFitness. Selection sorts on this value.
            let unclamped = unclamped_fitness(raw, creature.runtime.penalty_total());
            // V4 only touches locomotive gait objectives; the default path
            // (filter off) returns `unclamped` without extra arithmetic.
            let gait = if vibration_filter {
                let end = creature.runtime.get_position(&creature.world);
                creature.vibration_metrics(end)
            } else {
                GaitMetrics::default()
            };
            let fitness = if !vibration_filter {
                unclamped
            } else {
                apply_vibration_filter(objective, unclamped, gait.factor)
            };
            solutions.push(Solution {
                chromosome: creature.chromosome.clone(),
                fitness,
                raw_fitness: unclamped,
                gait_severity: gait.severity,
                gait_confirmed: gait.confirmed,
            });
        }
        // Capture the mode each creature actually ran with. In batch mode a
        // selector or toggle change between batches can mix modes within one
        // generation, so this cannot be read from the live settings later.
        let modes: Vec<NetworkMode> = self
            .creatures
            .iter()
            .map(|creature| creature.network_mode)
            .collect();
        // Batch mode: accumulate this batch and run the next one. The
        // generation only evaluates once every batch has finished,
        // mirroring `Evolution.SimulateGeneration`.
        if self.settings.simulate_in_batches {
            self.batch_solutions.extend(solutions.into_iter());
            self.batch_modes.extend(modes);
            if !self.pending_chromosomes.is_empty() {
                let batch_size = self.settings.batch_size.max(1) as usize;
                let next: Vec<Vec<f32>> = self
                    .pending_chromosomes
                    .drain(..batch_size.min(self.pending_chromosomes.len()))
                    .collect();
                self.batch_number += 1;
                self.spawn_batch_inner(next);
                return;
            }
            // Last batch done: evaluate the full generation below.
            let solutions = std::mem::take(&mut self.batch_solutions);
            let modes = std::mem::take(&mut self.batch_modes);
            self.finish_generation_evaluation(solutions, modes);
            return;
        }
        self.finish_generation_evaluation(solutions, modes);
    }

    fn finish_generation_evaluation(
        &mut self,
        solutions: Vec<Solution>,
        modes: Vec<NetworkMode>,
    ) {
        use crate::data::creature::Objective;
        let duration = self.duration.max(1.0);
        let objective = self.settings.objective;
        let filter_on = self.pause.vibration_filter_enabled
            && matches!(objective, Objective::Running | Objective::Climbing);
        // With the filter on, a clean creature is preferred for the winner
        // display as well as parent selection. Otherwise the same vibrator
        // would keep appearing in the winner box and look like a no-op.
        let any_clean = solutions.iter().any(|s| !s.gait_confirmed);
        // Winner selection uses the same scaled score as fitness (Running
        // distance-equivalent ordering falls out of the monotonic fitness).
        let mut best_index = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, sol) in solutions.iter().enumerate() {
            if filter_on && any_clean && sol.gait_confirmed {
                continue;
            }
            // Fitness already carries the vibration factor, so selection matches
            // the original `SortGenerationByFitness` on unclamped stats.
            let score = if objective == Objective::Running {
                sol.fitness * 55.0 * duration
            } else {
                sol.fitness
            };
            if score > best_score {
                best_score = score;
                best_index = i;
            }
        }
        if best_index < solutions.len() {
            let winner_fitness = solutions[best_index].fitness;
            let winner_chromosome = solutions[best_index].chromosome.clone();
            let winner_mode = modes
                .get(best_index)
                .copied()
                .unwrap_or_else(|| NetworkMode::from_settings(&self.network_settings));
            // In all-at-once mode the winner is still live, so its stats come
            // from the simulated world. In batch mode the winner may belong to
            // an earlier batch, so stats are recomputed from a deterministic
            // replay of the winning chromosome (same fixed steps, same scene).
            let batch_mode = self.settings.simulate_in_batches;
            let live_winner = if !batch_mode {
                self.creatures.get(best_index)
            } else {
                None
            };
            let (stats, best_pose) = if let Some(winner) = live_winner {
                (
                    winner.runtime.get_statistics(
                        &winner.world,
                        duration.round() as i32,
                        winner_fitness,
                    ),
                    Some(
                        winner
                            .runtime
                            .joints
                            .iter()
                            .map(|j| winner.world.bodies[j.body].pos)
                            .collect(),
                    ),
                )
            } else {
                let replayed = self.replay_final_state(&winner_chromosome, winner_mode);
                (
                    replayed.runtime.get_statistics(
                        &replayed.world,
                        duration.round() as i32,
                        winner_fitness,
                    ),
                    Some(
                        replayed
                            .runtime
                            .joints
                            .iter()
                            .map(|j| replayed.world.bodies[j.body].pos)
                            .collect(),
                    ),
                )
            };
            let movement = self.replay_recording(&winner_chromosome, winner_mode);
            let ctx = crate::brain::calculate_unique_muscles_context(&self.design);
            let kind = self.brain_kind();
            let mut recording_network = self.network_settings.clone();
            winner_mode.apply(&mut recording_network);
            self.best_recording = Some(GalleryRecording {
                generation: self.generation,
                date_binary: crate::saves::date_binary(crate::saves::local_now()),
                task: self.settings.objective,
                stats: stats.clone(),
                network_input_count: kind.input_count() as i32,
                network_output_count: kind.output_count(ctx.number_of_unique_muscle_ids) as i32,
                network_settings: recording_network,
                design: self.design.clone(),
                scene: self.scene.clone(),
                movement,
            });
            self.best_creatures.push(Some(ChromosomeData {
                chromosome: winner_chromosome,
                stats,
            }));
            self.best_modes.push(winner_mode);
            self.best_generation = self.generation;
            self.best_distance = self.global_best_distance();
            self.best_pose = best_pose;
            // On the first completed generation the best-creature playback
            // begins (BestCreaturesController subscribes to NewGenerationDidBegin).
            if self.best_view.playback.is_none() {
                self.show_best_creature(self.best_creatures.len() as i32);
            }
            // AutoSaver.Update(currentGenerationNumber, this) runs here, after
            // the recording is created and before the next chromosomes are
            // generated (Evolution.EvaluateSolutions).
            if autosave_due(
                self.autosave_enabled,
                self.generation,
                self.autosave_distance,
            ) {
                self.save_simulation();
            }
        }
        let mut next = next_generation_with_gait(&solutions, &self.settings, filter_on);
        // Keep the genome layout consistent if the opt-in strength setting was
        // changed between generations (e.g. by a future UI). New slots start
        // neutral at 1.0x, so no strength jump is introduced.
        let want = total_chromosome_length_for_kind(
            &self.design,
            &self.network_settings,
            self.brain_kind(),
            self.settings.evolve_muscle_strengths,
        );
        for chromosome in next.iter_mut() {
            if chromosome.len() != want {
                chromosome.resize(want, 0.0);
            }
        }
        self.current_chromosomes = next.clone();
        self.duration = self.settings.simulation_time.max(1) as f32;
        self.generation += 1;
        self.spawn_batch(next);
    }

    pub fn update(&mut self, ui: &mut Ui, dt: f32) -> SimulationEvent {
        ui.begin_frame();
        let mut event = SimulationEvent::None;
        self.saved_flash = (self.saved_flash - dt).max(0.0);
        self.last_physics_ms = 0.0;
        self.last_steps = 0;

        let slide_dir = if self.visibility_open {
            dt / 0.3
        } else {
            -dt / 0.3
        };
        self.visibility_anim = (self.visibility_anim + slide_dir).clamp(0.0, 1.0);

        // Fixed-step simulation, mirroring Physics.simulationMode = Script.
        // The pause and About Saving overlays set Time.timeScale = 0.
        if !self.paused && !self.about_saving_open {
            let physics_start = std::time::Instant::now();
            let speed = self.speed();
            self.accumulator += (dt * speed).min(if speed > 1.0 { 2.0 } else { 0.1 });
            let frame_clock = (speed > 1.0).then(std::time::Instant::now);
            let max_steps = if speed > 1.0 { 4096 } else { 8 };
            let mut steps = 0;
            while self.accumulator >= FIXED_DT && steps < max_steps {
                if speed > 1.0
                    && steps > 0
                    && frame_clock.is_some_and(|start| start.elapsed() >= SPEED_STEP_BUDGET)
                {
                    break;
                }
                let leftover = self.accumulator - FIXED_DT;
                let generation_before = self.generation;
                self.fixed_step();
                if self.generation != generation_before {
                    // A completed generation starts a fresh scene. At 1x the
                    // original drops the sub-step remainder; at higher speeds
                    // carry it into the new generation so the dial stays
                    // accurate.
                    self.accumulator = if speed > 1.0 {
                        leftover.max(0.0)
                    } else {
                        // Matches the original loop, which subtracted the step
                        // from an accumulator that spawn_batch had reset to 0.
                        -FIXED_DT
                    };
                } else {
                    self.accumulator = leftover;
                }
                if let Some(best) = &mut self.best_view.playback {
                    best.fixed_step();
                }
                self.record_clock += FIXED_DT;
                self.record_due_samples();
                steps += 1;
            }
            // If the machine cannot keep up, discard the backlog instead of
            // spending the next frames catching up forever.
            if speed > 1.0 {
                self.accumulator = self.accumulator.min(2.0);
            }
            self.last_physics_ms = physics_start.elapsed().as_secs_f32() * 1000.0;
            self.last_steps = steps;

            // BestCreaturesController autoplay: advance after
            // Settings.SimulationTime seconds, polling time / 30 while the
            // next generation has not been simulated yet.
            if let Some(generation) = self.best_view.update(
                dt,
                dt * speed,
                self.best_creatures.len() as i32,
                self.settings.simulation_time as f32,
            ) {
                self.show_best_creature(generation);
            }
        }
        self.remaining = (self.duration - self.time).max(0.0);

        // About Saving is a full-screen BasicTextInfoView. Its Back button and
        // Escape close it without resuming the simulation (the modal itself
        // only stops Time.timeScale while visible).
        if self.about_saving_open {
            // ScrollRect with ScrollSensitivity 16 on the 2x about canvas.
            // Macroquad reports raw Win32 wheel deltas (120 per notch), so one
            // notch must move 16 canvas units * 2 = 32 screen pixels.
            let content_height = self.about_content_height(ui);
            let max_scroll = (content_height + 614.0 - 900.0).max(0.0);
            let scroll = mouse_wheel().1;
            if scroll != 0.0 {
                self.about_scroll =
                    (self.about_scroll - scroll / 120.0 * 32.0).clamp(0.0, max_scroll);
            }
            self.about_scroll = self.about_scroll.min(max_scroll);
            if ui.hit(194.0 + ui.center_x(0.0), 728.0, 174.0, 72.0)
                && is_mouse_button_released(MouseButton::Left)
            {
                self.about_saving_open = false;
            }
            return event;
        }

        // Input only; chrome is painted after the world in `render`.
        let mut consumed = false;
        if self.paused {
            // PauseViewController shows SettingsView with the simulation,
            // neural-network-editing and general groups. Changes apply to the
            // running configuration (population/time take effect next spawn).
            let continued = self
                .pause
                .update(ui, &mut self.settings, &mut self.network_settings);
            if continued {
                self.paused = false;
            }
            return event;
        }

        if self.screen == SimScreen::BestCreatures {
            return self.update_best_screen(ui);
        }

        // TrackedCamera's scroll gesture (ZoomableCamera.SetZoom). One notch
        // is one orthographic unit; the scene's zoomInLength is 0, so only
        // zooming out from 12.24 to 27.24 is possible.
        let (_, wheel) = mouse_wheel();
        if wheel != 0.0 {
            self.camera_ortho = camera_ortho_after_scroll(self.camera_ortho, wheel);
        }

        // SimulationInputManager: LeftArrow/RightArrow focus the previous/next
        // creature, same as the on-screen camera arrows.
        if is_key_pressed(KeyCode::Left) {
            self.cycle_focus(false);
        }
        if is_key_pressed(KeyCode::Right) {
            self.cycle_focus(true);
        }

        if !self.paused {
            let mut index = self.speed_index;
            if is_key_pressed(KeyCode::LeftBracket) || is_key_pressed(KeyCode::Minus) {
                index = index.saturating_sub(1);
            }
            if is_key_pressed(KeyCode::RightBracket) || is_key_pressed(KeyCode::Equal) {
                index = (index + 1).min(SPEED_STEPS.len() - 1);
            }
            if index != self.speed_index {
                self.set_speed_index(index);
            }
        }

        consumed = self.update_save_menu(ui);
        if !consumed {
            consumed = self.update_speed_control(ui);
        }

        let rx = ui.right(0.0);
        let cx = ui.center_x(0.0);
        let by = ui.bottom(0.0);
        // The VISIBILITY control slides with its panel: closed it sits at the
        // top centre (y=24..81), open it follows the panel down to y=365.
        let vis_y = 24.0 + 341.0 * self.visibility_anim;
        if self.generation > 1
            && ui.hit(1316.0 + rx, 8.0, 276.0, 176.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.screen = SimScreen::BestCreatures;
            self.best_view.input_focus = false;
            consumed = true;
        }

        if ui.hit(702.0 + cx, vis_y, 196.0, 57.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.visibility_open = !self.visibility_open;
            consumed = true;
        }
        if self.visibility_anim > 0.95 {
            self.update_visibility_controls(ui);
        }
        if ui.hit(10.0, 840.0 + by, 210.0, 60.0) && is_mouse_button_released(MouseButton::Left) {
            event = SimulationEvent::Back;
        }
        if ui.hit(740.0 + cx, 840.0 + by, 120.0, 60.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.paused = true;
            self.save_menu_open = false;
            self.pause.reset();
        }
        if ui.hit(1410.0 + rx, 840.0 + by, 190.0, 60.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.save_menu_open = !self.save_menu_open;
            consumed = true;
        }
        // Camera control arrows cycle the watched creature like
        // CameraFollowController.FocusOnPrevious/NextCreature.
        if !consumed
            && ui.hit(18.0, 76.0, 60.0, 44.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.cycle_focus(false);
        }
        if !consumed
            && ui.hit(132.0, 76.0, 60.0, 44.0)
            && is_mouse_button_released(MouseButton::Left)
        {
            self.cycle_focus(true);
        }

        event
    }

    pub fn speed(&self) -> f32 {
        SPEED_STEPS[self.speed_index.min(SPEED_STEPS.len() - 1)]
    }

    fn set_speed_index(&mut self, index: usize) {
        self.speed_index = index.min(SPEED_STEPS.len() - 1);
        // Drop any catch-up backlog from the previous dial position so
        // switching down takes effect immediately.
        self.accumulator = self.accumulator.min(0.1);
        SIM_SPEED_INDEX.store(
            self.speed_index,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn speed_button_x(index: usize) -> f32 {
        322.0 + index as f32 * 44.0
    }

    /// Extra feature: segmented speed dial in the bottom bar.
    fn update_speed_control(&mut self, ui: &Ui) -> bool {
        let released = is_mouse_button_released(MouseButton::Left);
        let cx = ui.center_x(0.0);
        let by = ui.bottom(0.0);
        let area = ui.hit(240.0 + cx, 846.0 + by, 400.0, 52.0);
        if !area || !released {
            return false;
        }
        for index in 0..SPEED_STEPS.len() {
            if ui.hit(Self::speed_button_x(index) + cx, 851.0 + by, 40.0, 36.0) {
                self.set_speed_index(index);
                return true;
            }
        }
        true
    }

    fn record_due_samples(&mut self) {
        let clock = self.record_clock;
        if self
            .creatures
            .first()
            .is_none_or(|c| c.recorder.is_full() || !c.recorder.should_record_new_sample(clock))
        {
            return;
        }
        for creature in &mut self.creatures {
            creature.recorder.begin_recording_sample(clock);
            for (i, joint) in creature.runtime.joints.iter().enumerate() {
                creature
                    .recorder
                    .record_joint_position(i, creature.world.bodies[joint.body].pos);
            }
            for i in 0..creature.runtime.muscles.len() {
                let muscle = &creature.runtime.muscles[i];
                let force = if muscle.action == crate::creature_runtime::MuscleAction::Expand {
                    -muscle.current_force
                } else {
                    muscle.current_force
                };
                creature.recorder.record_muscle_force(i, force);
            }
            creature.recorder.end_recording_sample();
        }
    }

    /// Shared SAVE menu. Returns true while the menu is open so the caller can
    /// suppress world input.
    fn update_save_menu(&mut self, ui: &Ui) -> bool {
        if !self.save_menu_open {
            return false;
        }
        let released = is_mouse_button_released(MouseButton::Left);
        let rx = ui.right(0.0);
        if released && ui.hit(1152.0 + rx, 406.0, 428.0, 103.0) {
            // The gallery button is not interactable until a generation has
            // finished (`BestCreatureRecording != null`).
            if self.best_recording.is_some() {
                self.save_to_gallery();
                self.save_menu_open = false;
            }
        } else if released && ui.hit(1152.0 + rx, 523.0, 428.0, 104.0) {
            self.save_simulation();
            self.save_menu_open = false;
        } else if released && ui.hit(1152.0 + rx, 643.0, 209.0, 72.0) {
            self.autosave_enabled = !self.autosave_enabled;
            crate::prefs::set_auto_save_enabled(self.autosave_enabled);
        } else if released && ui.hit(1371.0 + rx, 643.0, 209.0, 72.0) {
            self.about_saving_open = true;
            self.about_scroll = 0.0;
        } else if released && ui.hit(1152.0 + rx, 729.0, 428.0, 72.0) {
            self.save_menu_open = false;
        }
        true
    }

    fn best_generation(&self) -> i32 {
        self.best_view
            .playback
            .as_ref()
            .map(|p| p.generation)
            .unwrap_or(0)
    }

    fn commit_best_input(&mut self) {
        if let Ok(value) = self.best_view.input_buffer.parse::<i32>() {
            self.select_best_creature(value);
        }
        self.best_view.input_focus = false;
    }

    fn update_best_screen(&mut self, ui: &Ui) -> SimulationEvent {
        let mut event = SimulationEvent::None;
        if self.update_save_menu(ui) {
            return event;
        }

        let current = self.best_generation();
        let released = is_mouse_button_released(MouseButton::Left);
        let pressed = is_mouse_button_pressed(MouseButton::Left);

        if self.best_view.input_focus {
            if is_key_pressed(KeyCode::Backspace) {
                self.best_view.input_buffer.pop();
            }
            while let Some(c) = get_char_pressed() {
                if c.is_ascii_digit() && self.best_view.input_buffer.len() < 5 {
                    self.best_view.input_buffer.push(c);
                }
            }
            let enter = is_key_pressed(KeyCode::Enter);
            let click_away = pressed && !ui.hit(210.0, 12.4, 88.0, 58.8);
            if enter || click_away {
                self.commit_best_input();
            }
        }

        if released && ui.hit(210.0, 12.4, 88.0, 58.8) {
            self.best_view.input_focus = true;
            self.best_view.input_buffer = self.best_generation().to_string();
        } else if released && ui.hit(323.6, 12.6, 72.8, 55.6) {
            self.select_best_creature((current - 1).max(1));
            self.best_view.input_focus = false;
        } else if released && ui.hit(399.6, 12.6, 72.8, 55.6) {
            self.select_best_creature(current + 1);
            self.best_view.input_focus = false;
        } else if released && ui.hit(520.0, 10.0, 216.0, 60.0) {
            let enabled = !self.best_view.autoplay;
            self.best_view
                .set_autoplay(enabled, self.settings.simulation_time as f32);
        }

        let rx = ui.right(0.0);
        let cx = ui.center_x(0.0);
        let by = ui.bottom(0.0);
        if released && ui.hit(1316.0 + rx, 8.0, 276.0, 176.0) {
            self.screen = SimScreen::Simulation;
        }
        if released && ui.hit(10.0, 840.0 + by, 210.0, 60.0) {
            event = SimulationEvent::Back;
        }
        if released && ui.hit(740.0 + cx, 840.0 + by, 120.0, 60.0) {
            self.paused = true;
            self.save_menu_open = false;
            self.pause.reset();
        }
        if released && ui.hit(1410.0 + rx, 840.0 + by, 190.0, 60.0) {
            self.save_menu_open = !self.save_menu_open;
        }
        event
    }

    fn update_visibility_controls(&mut self, ui: &Ui) {
        // Slider geometry: track x870..1065, handle inset 18 px, matching the
        // Unity Slider with a 36 px handle. Values are clamped, like
        // SimulationVisibilityOptionsView. The panel is centre-anchored.
        let cx = ui.center_x(0.0);
        if is_mouse_button_down(MouseButton::Left) {
            if ui.hit(870.0 + cx, 30.0, 195.0, 40.0) {
                let v = ((ui.mouse.x - 888.0 - cx) / (1047.0 - 888.0)).clamp(0.0, 1.0);
                if (v - self.hidden_opacity).abs() > f32::EPSILON {
                    self.hidden_opacity = v;
                    crate::prefs::set_hidden_creature_opacity(v);
                }
            } else if ui.hit(870.0 + cx, 98.0, 195.0, 40.0) {
                let v = ((ui.mouse.x - 888.0 - cx) / (1047.0 - 888.0)).clamp(0.0, 1.0);
                if (v - self.grid_visibility).abs() > f32::EPSILON {
                    self.grid_visibility = v;
                    let flying = self.settings.objective == Objective::Flying;
                    crate::prefs::set_grid_visibility(v, flying);
                }
            }
        }
        if ui.hit(988.0 + cx, 163.0, 80.0, 40.0) && is_mouse_button_released(MouseButton::Left) {
            self.show_muscles = !self.show_muscles;
            crate::prefs::set_show_muscles(self.show_muscles);
        }
        if ui.hit(988.0 + cx, 231.0, 80.0, 40.0) && is_mouse_button_released(MouseButton::Left) {
            if self.show_muscles {
                self.show_muscle_contraction = !self.show_muscle_contraction;
                crate::prefs::set_show_muscle_contraction(self.show_muscle_contraction);
            }
        }
    }

    fn save_to_gallery(&mut self) {
        if let Some(recording) = &self.best_recording {
            if crate::saves::save_gallery(recording).is_some() {
                self.saved_flash = 3.5;
            }
        }
    }

    fn save_simulation(&mut self) {
        let data = SimulationData {
            version: 3,
            settings: self.settings,
            network_settings: self.network_settings.clone(),
            creature_design: self.design.clone(),
            scene_description: self.scene.clone(),
            best_creatures: self.best_creatures.clone(),
            current_chromosomes: self.current_chromosomes.clone(),
            last_v2_simulated_generation: self.last_v2_simulated_generation,
        };
        if let Some(path) =
            crate::saves::save_simulation(&data, self.save_path.as_deref())
        {
            self.save_path = Some(path);
            self.saved_flash = 3.5;
        }
    }

    fn cycle_focus(&mut self, forward: bool) {
        if self.creatures.len() < 2 {
            return;
        }
        if forward {
            self.creatures.rotate_left(1);
        } else {
            self.creatures.rotate_right(1);
        }
    }

    fn fixed_step(&mut self) {
        // Unity runs all FixedUpdate callbacks before the physics simulation:
        // the brain reads the pose left by the previous step, writes muscle
        // forces, and those forces act in the step that follows. The first
        // FixedUpdate therefore sees the spawn pose (no gravity applied yet).
        //
        // Creatures do not interact, so each one owns an independent physics
        // world and the entire step runs in parallel. The work within one
        // creature stays in the same order as Unity's fixed update.
        let force_scale = self.muscle_force_scale;
        let vibration_filter = self.pause.vibration_filter_enabled
            && matches!(
                self.settings.objective,
                Objective::Running | Objective::Climbing
            );
        self.creatures.par_iter_mut().for_each(|creature| {
            creature.brain.update(&mut creature.runtime, &creature.world);
            if force_scale != 1.0 {
                for m in &mut creature.runtime.muscles {
                    m.current_force *= force_scale;
                }
            }
            // Rolling-obstacle spawner: one ball every interval, 5 s lifetime.
            // Balls are `BodyKind::Ball` circles (mass 5, r 2.5, layer 10) with
            // an initial 20 m/s kick (5000 N * 0.02 s / 5 kg).
            if let Some(spawn) = creature.spawner_pos {
                creature.spawner_timer += FIXED_DT;
                // Expire old balls by parking them far below the world.
                for (idx, age) in creature.ball_ages.iter_mut() {
                    *age += FIXED_DT;
                    if *age > creature.spawner_lifetime {
                        if let Some(b) = creature.world.bodies.get_mut(*idx) {
                            b.pos = macroquad::prelude::Vec2::new(0.0, -1000.0);
                            b.vel = macroquad::prelude::Vec2::ZERO;
                            b.is_kinematic = true;
                            b.inv_mass = 0.0;
                        }
                    }
                }
                if creature.spawner_timer >= creature.spawner_interval {
                    creature.spawner_timer = 0.0;
                    // Reuse an expired slot when possible, else push a new body.
                    let mut reused = None;
                    for (slot, (idx, age)) in creature.ball_ages.iter_mut().enumerate() {
                        if *age > creature.spawner_lifetime {
                            reused = Some(slot);
                            // Reactivate below; keep index.
                            let _ = idx;
                            break;
                        }
                    }
                    let vel = creature.spawner_vel;
                    if let Some(slot) = reused {
                        let idx = creature.ball_ages[slot].0;
                        if let Some(b) = creature.world.bodies.get_mut(idx) {
                            b.pos = spawn;
                            b.vel = vel;
                            b.is_kinematic = false;
                            b.inv_mass = 1.0 / 5.0;
                        }
                        creature.ball_ages[slot].1 = 0.0;
                    } else if creature.ball_ages.len() < 6 {
                        let mut b = crate::physics::Body::new(
                            crate::physics::BodyKind::Ball,
                            spawn,
                            0.0,
                            crate::physics::Shape::Circle { radius: 2.5 },
                            5.0,
                            10,
                            0,
                        );
                        b.vel = vel;
                        b.angular_drag = 0.05;
                        let idx = creature.world.add_body(b);
                        creature.ball_ages.push((idx, 0.0));
                    }
                }
            }
            creature.runtime.apply_muscle_forces(&mut creature.world);
            creature.runtime.apply_wing_forces(&mut creature.world);
            creature.world.step(FIXED_DT);
            creature.runtime.update_triggers(&creature.world);
            creature.runtime.update_penalties();
            // Joint-level wiggle (Manhattan, no sqrt in the hot loop). The
            // default path keeps the original two passes; the enabled filter
            // adds the y centre to the existing path pass.
            let center_x = creature.runtime.get_x_position(&creature.world);
            // The filter observes up to four joints and muscles per step,
            // feeding the tracker inside the joint path loop that already
            // runs. Four keeps the p75 robust while staying under the
            // 0.05 ms/step guardrail at 10k. The default path never enters
            // this branch.
            let gait_sampling = if vibration_filter {
                creature.vibration.begin_step(
                    creature.runtime.joints.len(),
                    creature.runtime.muscles.len(),
                )
            } else {
                false
            };
            let (center_y, step_path) = if vibration_filter {
                let mut cy = 0.0f32;
                let mut path = 0.0f32;
                for (i, j) in creature.runtime.joints.iter().enumerate() {
                    let p = creature.world.bodies[j.body].pos;
                    cy += p.y;
                    if let Some(prev) = creature.prev_joints.get(i) {
                        path += (p.x - prev.x).abs() + (p.y - prev.y).abs();
                    }
                    if let Some(slot) = creature.prev_joints.get_mut(i) {
                        *slot = p;
                    }
                    if gait_sampling && i < GAIT_JOINT_SAMPLE_LIMIT {
                        creature.vibration.observe_joint(i, p);
                    }
                }
                let n = creature.runtime.joints.len();
                if n > 0 {
                    cy /= n as f32;
                }
                (Some(cy), path)
            } else {
                let mut path = 0.0f32;
                for (i, j) in creature.runtime.joints.iter().enumerate() {
                    let p = creature.world.bodies[j.body].pos;
                    if let Some(prev) = creature.prev_joints.get(i) {
                        path += (p.x - prev.x).abs() + (p.y - prev.y).abs();
                    }
                    if let Some(slot) = creature.prev_joints.get_mut(i) {
                        *slot = p;
                    }
                }
                (None, path)
            };
            creature.path_x += (center_x - creature.last_center_x).abs();
            creature.last_center_x = center_x;
            creature.joint_path += step_path;
            if let Some(center_y) = center_y {
                if gait_sampling {
                    for (k, muscle) in creature
                        .runtime
                        .muscles
                        .iter()
                        .take(GAIT_MUSCLE_SAMPLE_LIMIT)
                        .enumerate()
                    {
                        let sign = if matches!(
                            muscle.action,
                            crate::creature_runtime::MuscleAction::Expand
                        ) {
                            1.0
                        } else {
                            -1.0
                        };
                        creature
                            .vibration
                            .observe_muscle(k, sign * muscle.activation_percent);
                    }
                }
                creature
                    .vibration
                    .end_step(Vec2::new(center_x, center_y));
            }
            // Per-objective trackers (mirror the original ObjectiveTrackers).
            let lowest = creature.runtime.lowest_point(&creature.world);
            let highest = creature.runtime.highest_point(&creature.world);
            let dist_ground = creature.runtime.distance_from_ground(&creature.world, lowest);
            if dist_ground > creature.max_dist_ground {
                creature.max_dist_ground = dist_ground;
            }
            let weighted = (4.0 * dist_ground + (highest.y - lowest.y) + dist_ground) / 5.0;
            if weighted > creature.max_weighted_height {
                creature.max_weighted_height = weighted;
            }
            // maxJumpingHeight = max(lowest.y - initial.y), updated every step.
            creature.runtime.max_jumping_height = tracked_max_jumping_height(
                creature.runtime.max_jumping_height,
                lowest.y,
                creature.start_pos.y,
            );
            // Obstacle collision durations + flying airtime.
            creature.total_frames += 1;
            let mut touching_ground = false;
            for (ji, j) in creature.runtime.joints.iter().enumerate() {
                if j.touching_obstacle {
                    if let Some(d) = creature.collision_durations.get_mut(ji) {
                        *d += FIXED_DT;
                    }
                }
                if j.touching_ground {
                    touching_ground = true;
                }
            }
            if !touching_ground {
                creature.air_frames += 1;
            }
        });
        self.time += FIXED_DT;
        self.total_steps += 1;
        self.batch_steps += 1;
        if self.batch_steps >= generation_step_count(self.settings.simulation_time) {
            self.finish_generation();
        }
    }

    fn camera(&self) -> (Vec2, f32) {
        let target = self
            .creatures
            .first()
            .map(|c| c.runtime.get_position(&c.world))
            .unwrap_or(Vec2::ZERO);
        self.camera_for(target)
    }

    fn camera_for(&self, target: Vec2) -> (Vec2, f32) {
        self.camera_for_viewport(target, screen_height())
    }

    fn camera_for_viewport(&self, target: Vec2, viewport_height: f32) -> (Vec2, f32) {
        let ortho = self.camera_ortho;
        let ppu = viewport_height / (2.0 * ortho);
        let cp = &self.scene.camera_control_points;
        // TrackedCamera.GetInterpolatedControlPoint: interpolate the track
        // height and pivot at the target's x, clamping only the pivot.
        let t = (target.x - cp[0].x) / (cp[1].x - cp[0].x).max(1e-6);
        let pivot = (cp[0].pivot + t * (cp[1].pivot - cp[0].pivot)).clamp(0.0, 1.0);
        let track_y = cp[0].y + t * (cp[1].y - cp[0].y);
        let base_y = track_y - (pivot - 0.5) * (2.0 * ortho);
        let visible_h = 2.0 * ortho;
        let start = base_y + 0.25 * visible_h;
        let end = base_y + 0.4 * visible_h;
        let t = ((target.y - start) / (end - start)).clamp(0.0, 1.0);
        // Easing.EaseInOutQuad, used by TrackedCamera's vertical follow.
        let eased = if t < 0.5 {
            2.0 * t * t
        } else {
            (4.0 - 2.0 * t) * t - 1.0
        };
        let y = base_y.max(base_y + (target.y - base_y) * eased);
        (Vec2::new(target.x, y), ppu)
    }

    fn world_to_screen(&self, p: Vec2, camera: Vec2, ppu: f32) -> Vec2 {
        Vec2::new(
            screen_width() * 0.5 + (p.x - camera.x) * ppu,
            screen_height() * 0.5 - (p.y - camera.y) * ppu,
        )
    }

    pub fn render(&self, ui: &Ui) {
        if self.screen == SimScreen::BestCreatures {
            self.render_best_screen(ui);
            return;
        }
        let (camera, ppu) = self.camera();
        self.render_background(ui, camera, ppu, self.best_distance);

        // Hidden population. All non-watched creatures render behind the
        // active one with the original's 0.225 hidden opacity.
        if self.show_ghosts {
            // Only the nearest ghosts are visible behind the watched creature.
            // Extreme populations cap this list; drawing every ghost was the
            // main rendering cost for large runs and is visually equivalent to
            // the overlaid pile in the original.
            for creature in self.creatures.iter().skip(1).take(GHOST_RENDER_LIMIT) {
                self.render_creature(ui, &creature.world, &creature.runtime, camera, ppu, false);
            }
        }
        // ObstacleJump's 5 kg balls live on the dynamic foreground layer in
        // the original, so they occlude the hidden-creature mask behind them
        // (the reference ball is a solid near-black 2.5-unit sphere).
        self.render_rolling_balls(camera, ppu);
        if let Some(creature) = self.creatures.first() {
            self.render_creature(ui, &creature.world, &creature.runtime, camera, ppu, true);
        }
        self.draw_chrome(ui);
    }

    fn render_rolling_balls(&self, camera: Vec2, ppu: f32) {
        let Some(creature) = self.creatures.first() else {
            return;
        };
        for (idx, _) in &creature.ball_ages {
            if let Some(b) = creature.world.bodies.get(*idx) {
                if b.is_kinematic || b.pos.y < -500.0 {
                    continue;
                }
                let p = self.world_to_screen(b.pos, camera, ppu);
                let r = 2.5 * ppu;
                if p.x < -r || p.x > screen_width() + r {
                    continue;
                }
                draw_circle(p.x, p.y, r, Color::new(0.12, 0.12, 0.12, 1.0));
                draw_circle_lines(p.x, p.y, r, 2.0, Color::new(0.07, 0.07, 0.07, 1.0));
            }
        }
    }

    fn render_background(&self, ui: &Ui, camera: Vec2, ppu: f32, best_marker: f32) {
        // Static terrain from the first creature's world. Running is a single
        // 1e6-wide ground box; ObstacleJump adds two tall walls; Climbing adds
        // a 45-degree ground plus a short run of 3x3 steps. Each box is drawn
        // as a rotated quad so non-flat scenes are visible (the old code only
        // drew a flat fill at GROUND_TOP).
        let boxes: Vec<(Vec2, f32, Vec2, bool, bool)> = self
            .creatures
            .first()
            .map(|c| {
                c.world
                    .boxes
                    .iter()
                    .map(|b| (b.pos, b.angle, b.half, b.ground_tag, b.obstacle_tag))
                    .collect()
            })
            .unwrap_or_default();
        // Flat-ground fast path: keep the textured fill for the common case.
        let flat_only = boxes.iter().all(|(_, a, h, _, _)| {
            a.abs() < 0.001 && h.x > 1000.0
        });
        if flat_only {
            // Ground: the cube's top face is textured with crumpled paper, tinted
            // dark by the scene lighting.
            let top = self.world_to_screen(Vec2::new(camera.x, GROUND_TOP), camera, ppu);
            if let Some(texture) = &ui.ground {
                let ground_h = screen_height() - top.y;
                let tile_world = 20.0; // 1e6 cube width / 50000 texture repeat
                let tile = tile_world * ppu;
                let world_left = camera.x - screen_width() * 0.5 / ppu;
                let mut x = -((world_left / tile_world).rem_euclid(1.0)) * tile;
                while x < screen_width() {
                    draw_texture_ex(
                        texture,
                        x,
                        top.y,
                        Color::new(0.42, 0.42, 0.44, 1.0),
                        DrawTextureParams {
                            dest_size: Some(Vec2::new(tile, ground_h)),
                            source: Some(Rect::new(
                                0.0,
                                texture.height() * 0.38,
                                texture.width(),
                                texture.height() * 0.62,
                            )),
                            ..Default::default()
                        },
                    );
                    x += tile;
                }
            } else {
                draw_rectangle(
                    0.0,
                    top.y,
                    screen_width(),
                    screen_height() - top.y,
                    ui::GROUND_FALLBACK,
                );
            }
        } else {
            // Non-flat scenes: dark page background plus one quad per box.
            draw_rectangle(0.0, 0.0, screen_width(), screen_height(), ui::BG);
            for (pos, angle, half, ground, obstacle) in &boxes {
                let (s, c) = angle.sin_cos();
                let corners = [
                    Vec2::new(-half.x, -half.y),
                    Vec2::new(half.x, -half.y),
                    Vec2::new(half.x, half.y),
                    Vec2::new(-half.x, half.y),
                ];
                let world_corners: Vec<Vec2> = corners
                    .iter()
                    .map(|l| Vec2::new(pos.x + c * l.x - s * l.y, pos.y + s * l.x + c * l.y))
                    .collect();
                let screen_corners: Vec<Vec2> = world_corners
                    .iter()
                    .map(|w| self.world_to_screen(*w, camera, ppu))
                    .collect();
                let color = if *obstacle {
                    Color::new(0.35, 0.33, 0.33, 1.0)
                } else if *ground {
                    Color::new(0.42, 0.42, 0.44, 1.0)
                } else {
                    Color::new(0.5, 0.5, 0.5, 1.0)
                };
                if screen_corners.len() == 4 {
                    draw_triangle(
                        screen_corners[0],
                        screen_corners[1],
                        screen_corners[2],
                        color,
                    );
                    draw_triangle(
                        screen_corners[0],
                        screen_corners[2],
                        screen_corners[3],
                        color,
                    );
                }
            }
        }
        // Distance markers. The label is top-anchored at the marker transform,
        // matching the reference (the numbers sit below the world-space point).
        // Scenes without a DistanceMarkerSpawner (ObstacleJump) show none.
        if let Some(layout) = self.marker_layout() {
            for i in 1..=100 {
                let p = self.world_to_screen(
                    layout.origin + layout.right * (layout.spacing * i as f32),
                    camera,
                    ppu,
                );
                if p.x < -120.0 || p.x > screen_width() + 120.0 {
                    continue;
                }
                let label = ((i as f32 * layout.label_factor) as i32).to_string();
                let size = 52.0 * ui.scale();
                let w = measure_text(&label, ui.heading.as_ref(), size as u16, 1.0).width;
                draw_text_ex(
                    &label,
                    p.x - w * 0.5,
                    p.y + size * 0.72,
                    TextParams {
                        font: ui.heading.as_ref(),
                        font_size: size as u16,
                        color: Color::new(0.784, 0.784, 0.784, 1.0),
                        ..Default::default()
                    },
                );
            }

            // Best distance marker: the original instantiates a semi-transparent
            // flag sprite (DistanceMarkerSpawner's bestMarkerTemplate) at the best
            // distance. Its alpha (0.243) over the page colour yields the pale
            // pink seen in captures.
            if best_marker.is_finite() {
                let p = self.world_to_screen(
                    layout.origin + layout.right * best_marker,
                    camera,
                    ppu,
                );
                if p.x > -80.0 && p.x < screen_width() + 80.0 {
                    self.draw_best_flag(ui, p, ppu, layout.best_rotation);
                }
            }
        }
    }

    fn draw_best_flag(&self, ui: &Ui, p: Vec2, ppu: f32, _rotation: f32) {
        // Sprite flag_heavy@2x: 96.85x223.87 px at 100 ppu, pivot
        // (0.3709, 0.5000), scaled by (0.5549, 0.5294) and placed at
        // y = -0.85 relative to the marker spawner.
        let content_w = 96.847_755 / 100.0 * 0.554_857_73 * ppu;
        let content_h = 223.872_56 / 100.0 * 0.529_425_9 * ppu;
        let x = p.x - 0.370_931_48 * content_w;
        let y = p.y + 0.85 * ppu - content_h * 0.5;
        let tint = Color::new(0.698_113_2, 0.158_287_3, 0.141_598_43, 0.243_137_26);
        if let Some(tex) = &ui.flag {
            draw_texture_ex(
                tex,
                x,
                y,
                tint,
                DrawTextureParams {
                    dest_size: Some(Vec2::new(content_w, content_h)),
                    source: Some(Rect::new(92.076_12, 16.076_12, 96.847_755, 223.872_56)),
                    ..Default::default()
                },
            );
        } else {
            // Vector fallback with the same silhouette.
            let pole_w = content_w * 0.10;
            draw_rectangle(
                x + content_w * 0.30,
                y,
                pole_w,
                content_h,
                Color::new(0.92, 0.70, 0.69, 1.0),
            );
            draw_triangle(
                Vec2::new(x + content_w, y + content_h * 0.12),
                Vec2::new(x + content_w * 0.33, y + content_h * 0.20),
                Vec2::new(x + content_w * 0.33, y + content_h * 0.42),
                Color::new(0.92, 0.70, 0.69, 1.0),
            );
        }
    }

    fn render_creature(
        &self,
        ui: &Ui,
        world: &PhysicsWorld,
        runtime: &CreatureRuntime,
        camera: Vec2,
        ppu: f32,
        active: bool,
    ) {
        // SimulationBackgroundRenderer applies Settings.HiddenCreatureOpacity
        // to the background creature material. Blending the base colours with
        // that alpha reproduces the washed-out ghost pile.
        let alpha = if active { 1.0 } else { self.hidden_opacity };
        let bone_color = Color::new(0.23, 0.23, 0.24, alpha);
        // Bone line renderers use a 0.5 world-unit width in the original.
        let bone_width = 0.5 * ppu;
        for b in &runtime.bones {
            let a = world.bodies[runtime.joints[b.start_joint].body].pos;
            let e = world.bodies[runtime.joints[b.end_joint].body].pos;
            let pa = self.world_to_screen(a, camera, ppu);
            let pe = self.world_to_screen(e, camera, ppu);
            if b.is_wing {
                crate::ui::draw_wing(ui, pa, pe, ppu, b.inverted, alpha);
            }
            crate::ui::draw_bone_shaded(pa, pe, bone_width, bone_color);
        }
        if self.show_muscles {
            for m in &runtime.muscles {
                let a = world.bodies[runtime.bones[m.start_bone].body].pos;
                let e = world.bodies[runtime.bones[m.end_bone].body].pos;
                let pa = self.world_to_screen(a, camera, ppu);
                let pe = self.world_to_screen(e, camera, ppu);
                let ratio = (m.current_force / m.strength.max(1e-6)).clamp(0.0, 1.0);
                // Original widthMultiplier: 0.5 + ratio * (1.5 - 0.5).
                let width = (0.5 + 1.0 * ratio) * ppu;
                let (core, rim) = match m.action {
                    crate::creature_runtime::MuscleAction::Expand if m.can_expand => {
                        (crate::ui::MUSCLE_BLUE_CORE, crate::ui::MUSCLE_BLUE_RIM)
                    }
                    _ => (crate::ui::MUSCLE_RED_CORE, crate::ui::MUSCLE_RED_RIM),
                };
                let w = if active && self.show_muscle_contraction {
                    width
                } else {
                    0.5 * ppu
                };
                crate::ui::draw_muscle_spindle(pa, pe, w, core, rim, alpha);
            }
        }
        for j in &runtime.joints {
            let p = self.world_to_screen(world.bodies[j.body].pos, camera, ppu);
            let r = 0.45 * ppu;
            crate::ui::draw_joint_shaded(p, r, false, alpha);
        }
    }

    fn render_best_screen(&self, ui: &Ui) {
        let target = self
            .best_view
            .playback
            .as_ref()
            .map(|p| p.position())
            .unwrap_or(Vec2::ZERO);
        let (camera, ppu) = self.camera_for(target);
        // The playback scene is a full SimulationScene, so it keeps the ground,
        // distance markers and the best-of-this-generation flag.
        let marker = self.playback_marker_distance().unwrap_or(f32::NEG_INFINITY);
        self.render_background(ui, camera, ppu, marker);
        if let Some(best) = &self.best_view.playback {
            self.render_creature(ui, &best.world, &best.runtime, camera, ppu, true);
        }
        self.render_best_header(ui);
        self.render_best_pip(ui);
        if self.save_menu_open {
            self.render_save_menu(ui);
        }
        self.render_bottom_bar(ui);
        if self.saved_flash > 0.0 {
            self.render_saved_label(ui);
        }
        if self.best_view.error_visible() {
            self.render_best_error(ui);
        }
        if self.paused {
            self.pause.render(ui, &self.settings, &self.network_settings);
        }
        if self.about_saving_open {
            self.render_about_saving(ui);
        }
    }

    fn render_best_header(&self, ui: &Ui) {
        ui.heading("GENERATION", 22.0, 56.0, 44.0, INK);

        // Generation input field: 44x29.4 at the 500x450 reference canvas
        // (scale 2 at 1600x900).
        let field = ui.rect(212.0, 14.4, 84.0, 54.0);
        ui::draw_rectangle_rounded(field, 0.10, 8, Color::new(249.0 / 255.0, 249.0 / 255.0, 249.0 / 255.0, 1.0));
        ui::draw_rectangle_rounded_lines(field, 0.10, 8, 1.5, Color::new(0.192, 0.192, 0.192, 1.0));
        // The input field is refreshed from CurrentGeneration.
        let value = if self.best_view.input_focus {
            self.best_view.input_buffer.clone()
        } else {
            self.best_generation().to_string()
        };
        // InputField text: BestFit over a 29.8x22.2 rect picks size 40; the
        // value is horizontally centred in the field.
        let w = ui.heading_width(&value, 38.5) * 0.95;
        ui.heading_aspect(&value, 253.0 - w * 0.5, 55.0, 38.5, INK, 0.95);

        let arrow_color = Color::new(0.203_921_57, 0.2, 0.203_921_57, 0.9);
        if let Some(arrow) = &ui.left_arrow {
            ui.image(arrow, 323.6, 12.6, 72.8, 55.6, None, false, arrow_color);
            ui.image(arrow, 399.6, 12.6, 72.8, 55.6, None, true, arrow_color);
        } else {
            ui.icon_arrow(323.6, 12.6, 72.8, -1.0, arrow_color);
            ui.icon_arrow(399.6, 12.6, 72.8, 1.0, arrow_color);
        }

        // Autoplay toggle: 160x80 background at 0.25 scale, plus TMP label.
        let track = ui.rect(520.0, 20.0, 80.0, 40.0);
        let track_color = if self.best_view.autoplay {
            Color::new(0.105_882_36, 0.262_745_1, 0.309_803_93, 1.0)
        } else {
            Color::new(0.5, 0.5, 0.5, 1.0)
        };
        ui::draw_rectangle_rounded(track, 1.0, 16, track_color);
        let kx = if self.best_view.autoplay { 580.0 } else { 540.0 };
        draw_circle(kx * ui.sx, 40.0 * ui.sy, 18.5 * ui.scale(), WHITE);
        ui.heading_aspect("Autoplay", 616.4, 52.0, 34.5, INK, 0.98);

        // Fitness and stats text block.
        if let Some(Some(data)) = self
            .best_creatures
            .get((self.best_generation() - 1).max(0) as usize)
        {
            let stats = &data.stats;
            let fitness = (stats.fitness * 1000.0).round() / 10.0;
            ui.heading_aspect(
                &format!("Fitness: {}%", format_number(fitness)),
                22.0,
                113.0,
                34.0,
                INK,
                0.945,
            );
            let ctx = crate::brain::calculate_unique_muscles_context(&self.design);
            let outputs = ctx.number_of_unique_muscle_ids as i32 + 1;
            let mut lines: Vec<String> = vec![
                format!("Simulation Time:  {}s", stats.simulation_time),
                format!("Average Speed:  {:.2} m/s", stats.average_speed / 5.0),
                format!(
                    "Horiz. distance from start:  {:.1}m",
                    stats.horizontal_distance_travelled / 5.0
                ),
                format!(
                    "Vert. distance from start:  {:.1}m",
                    stats.vertical_distance_travelled / 5.0
                ),
                format!(
                    "Maximum jumping height:  {:.1}m",
                    stats.max_jumping_height / 5.0
                ),
                format!("Number of bones:  {}", stats.number_of_bones),
                format!("Number of muscles:  {}", stats.number_of_muscles),
                format!("Weight:  {}kg", format_number(stats.weight)),
            ];
            for (i, line) in lines.drain(..).enumerate() {
                ui.heading(&line, 22.0, 151.0 + 36.0 * i as f32, 30.0, Color::new(0.196, 0.196, 0.196, 0.847));
            }
            let layers = self.network_settings.nodes_per_intermediate_layer.len() as i32 + 2;
            ui.heading(
                &format!("Neural Net: {} layers", layers),
                22.0,
                475.0,
                30.0,
                Color::new(0.196, 0.196, 0.196, 1.0),
            );
            let kind = self.brain_kind();
            let node_count = kind.input_count() as i32 + stats.number_of_muscles;
            let mut nodes = format!("{} nodes ({}", node_count, kind.input_count());
            for n in &self.network_settings.nodes_per_intermediate_layer {
                nodes.push_str(&format!(" + {}", n));
            }
            nodes.push_str(&format!(" + {})", outputs));
            ui.heading(&nodes, 22.0, 511.0, 30.0, Color::new(0.196, 0.196, 0.196, 1.0));
        }
    }

    fn render_best_pip(&self, ui: &Ui) {
        if self.generation <= 1 {
            return;
        }
        let rx = ui.right(0.0);
        let panel = ui.rect(1326.0 + rx, 18.0, 256.0, 156.0);
        self.render_pip_population(ui, panel);
        ui.centered_heading_aspect(
            &format!("Generation {}", self.generation),
            1453.0 + rx,
            62.0,
            37.0,
            INK,
            0.932,
        );
        self.render_pip_frame(ui);
    }

    fn render_pip_frame(&self, ui: &Ui) {
        let rx = ui.right(0.0);
        let outer = ui.rect(1316.0 + rx, 8.0, 276.0, 176.0);
        let dark = Color::new(0.196_078_43, 0.196_078_43, 0.196_078_43, 1.0);
        if let Some(mask) = &ui.pip_mask {
            draw_texture_ex(
                mask,
                outer.x,
                outer.y,
                dark,
                DrawTextureParams {
                    dest_size: Some(Vec2::new(outer.w, outer.h)),
                    ..Default::default()
                },
            );
            return;
        }
        // Fallback: page-coloured centre with a thick rounded border.
        draw_rectangle(outer.x, outer.y, outer.w, outer.h, ui::BG);
        for (inset, color) in [(0.0, dark), (10.0, ui::BG)] {
            let r = Rect::new(
                outer.x + inset * ui.scale(),
                outer.y + inset * ui.scale(),
                outer.w - 2.0 * inset * ui.scale(),
                outer.h - 2.0 * inset * ui.scale(),
            );
            ui::draw_rectangle_rounded_lines(r, 0.16, 12, 20.0 * ui.scale(), color);
        }
    }

    /// A RenderTexture of the live population, drawn with the same camera
    /// framing as the full simulation screen.
    fn render_pip_population(&self, ui: &Ui, panel: Rect) {
        let target = self
            .creatures
            .first()
            .map(|c| c.runtime.get_position(&c.world))
            .unwrap_or(Vec2::ZERO);
        let (camera, _) = self.camera_for(target);
        let ppu = self.mini_ppu(panel);
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(Some((
            panel.x as i32,
            panel.y as i32,
            panel.w as i32,
            panel.h as i32,
        )));
        self.render_mini_background(ui, panel, target, self.best_distance);
        for (index, creature) in self
            .creatures
            .iter()
            .enumerate()
            .take(GHOST_RENDER_LIMIT + 1)
        {
            let alpha = if index == 0 { 1.0 } else { self.hidden_opacity };
            self.render_mini_creature(
                ui,
                panel,
                camera,
                ppu,
                &creature.world,
                &creature.runtime,
                alpha,
                index == 0,
            );
        }
        gl.quad_gl.scissor(None);
    }

    /// The best-creature camera output shown while the simulation is visible.
    fn render_pip_best(&self, ui: &Ui, panel: Rect) {
        let Some(best) = &self.best_view.playback else {
            return;
        };
        let target = best.position();
        let (camera, _) = self.camera_for(target);
        let ppu = self.mini_ppu(panel);
        let marker = self.playback_marker_distance().unwrap_or(f32::NEG_INFINITY);
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(Some((
            panel.x as i32,
            panel.y as i32,
            panel.w as i32,
            panel.h as i32,
        )));
        self.render_mini_background(ui, panel, target, marker);
        self.render_mini_creature(
            ui,
            panel,
            camera,
            ppu,
            &best.world,
            &best.runtime,
            1.0,
            true,
        );
        gl.quad_gl.scissor(None);
    }

    fn mini_ppu(&self, panel: Rect) -> f32 {
        panel.h / (2.0 * ORTHO)
    }

    fn mini_project(&self, panel: Rect, camera: Vec2, ppu: f32, p: Vec2) -> Vec2 {
        Vec2::new(
            panel.x + panel.w * 0.5 + (p.x - camera.x) * ppu,
            panel.y + panel.h * 0.5 - (p.y - camera.y) * ppu,
        )
    }

    fn render_mini_background(
        &self,
        ui: &Ui,
        panel: Rect,
        target: Vec2,
        best_marker: f32,
    ) {
        let ppu = self.mini_ppu(panel);
        let camera = self.camera_for(target).0;
        draw_rectangle(panel.x, panel.y, panel.w, panel.h, ui::BG);
        let top = self.mini_project(panel, camera, ppu, Vec2::new(camera.x, GROUND_TOP));
        let ground_h = (panel.y + panel.h - top.y).max(0.0);
        if ground_h > 0.0 {
            if let Some(texture) = &ui.ground {
                let tile_world = 20.0;
                let tile = tile_world * ppu;
                let world_left = camera.x - panel.w * 0.5 / ppu;
                let mut x = panel.x - ((world_left / tile_world).rem_euclid(1.0)) * tile;
                let mut u = 0.0;
                if x < panel.x {
                    u = (panel.x - x) / tile;
                    x = panel.x;
                }
                while x < panel.x + panel.w - 0.01 {
                    let available = tile * (1.0 - u);
                    let w = available.min(panel.x + panel.w - x);
                    draw_texture_ex(
                        texture,
                        x,
                        top.y,
                        Color::new(0.42, 0.42, 0.44, 1.0),
                        DrawTextureParams {
                            dest_size: Some(Vec2::new(w, ground_h)),
                            source: Some(Rect::new(
                                texture.width() * u,
                                texture.height() * 0.38,
                                texture.width() * (w / tile),
                                texture.height() * 0.62,
                            )),
                            ..Default::default()
                        },
                    );
                    x += w;
                    u = 0.0;
                }
            } else {
                draw_rectangle(panel.x, top.y, panel.w, ground_h, ui::GROUND_FALLBACK);
            }
        }
        let label_size = 52.0 * (panel.h / screen_height());
        if let Some(layout) = self.marker_layout() {
            if label_size >= 5.0 {
                for i in 1..=100 {
                    let p = self.mini_project(
                        panel,
                        camera,
                        ppu,
                        layout.origin + layout.right * (layout.spacing * i as f32),
                    );
                    if p.x < panel.x - 40.0 || p.x > panel.x + panel.w + 40.0 {
                        continue;
                    }
                    let label = ((i as f32 * layout.label_factor) as i32).to_string();
                    let w = measure_text(&label, ui.heading.as_ref(), label_size as u16, 1.0).width;
                    draw_text_ex(
                        &label,
                        p.x - w * 0.5,
                        p.y + label_size * 0.72,
                        TextParams {
                            font: ui.heading.as_ref(),
                            font_size: label_size as u16,
                            color: Color::new(0.784, 0.784, 0.784, 1.0),
                            ..Default::default()
                        },
                    );
                }
            }
            if best_marker.is_finite() {
                let p = self.mini_project(
                    panel,
                    camera,
                    ppu,
                    layout.origin + layout.right * best_marker,
                );
                if p.x > panel.x - 20.0 && p.x < panel.x + panel.w + 20.0 {
                    self.draw_best_flag(ui, p, ppu, layout.best_rotation);
                }
            }
        }
    }

    fn render_mini_creature(
        &self,
        ui: &Ui,
        panel: Rect,
        camera: Vec2,
        ppu: f32,
        world: &PhysicsWorld,
        runtime: &CreatureRuntime,
        alpha: f32,
        active: bool,
    ) {
        let project = |p: Vec2| self.mini_project(panel, camera, ppu, p);
        let inside = |p: Vec2| {
            p.x > panel.x - 24.0
                && p.x < panel.x + panel.w + 24.0
                && p.y > panel.y - 24.0
                && p.y < panel.y + panel.h + 24.0
        };
        let bone_color = Color::new(0.23, 0.23, 0.24, alpha);
        let bone_w = (0.5 * ppu).max(1.0);
        for b in &runtime.bones {
            let a = world.bodies[runtime.joints[b.start_joint].body].pos;
            let e = world.bodies[runtime.joints[b.end_joint].body].pos;
            let pa = project(a);
            let pe = project(e);
            if inside(pa) || inside(pe) {
                if b.is_wing {
                    crate::ui::draw_wing(ui, pa, pe, ppu, b.inverted, alpha);
                }
                crate::ui::draw_bone_shaded(pa, pe, bone_w, bone_color);
            }
        }
        if self.show_muscles {
            for m in &runtime.muscles {
                let a = world.bodies[runtime.bones[m.start_bone].body].pos;
                let e = world.bodies[runtime.bones[m.end_bone].body].pos;
                let pa = project(a);
                let pe = project(e);
                if !(inside(pa) || inside(pe)) {
                    continue;
                }
                let ratio = (m.current_force / m.strength.max(1e-6)).clamp(0.0, 1.0);
                // widthMultiplier = 0.5 + ratio * 1.0 (min 0.5, max 1.5).
                let width = bone_w * (0.5 + 1.0 * ratio).max(0.5).min(1.5) / 1.0;
                let full = bone_w * (0.5 + 1.0 * ratio);
                let (core, rim) = match m.action {
                    crate::creature_runtime::MuscleAction::Expand if m.can_expand => {
                        (crate::ui::MUSCLE_BLUE_CORE, crate::ui::MUSCLE_BLUE_RIM)
                    }
                    _ => (crate::ui::MUSCLE_RED_CORE, crate::ui::MUSCLE_RED_RIM),
                };
                let w = if active && self.show_muscle_contraction {
                    full
                } else {
                    bone_w
                };
                let _ = width;
                crate::ui::draw_muscle_spindle(pa, pe, w, core, rim, alpha);
            }
        }
        for j in &runtime.joints {
            let p = project(world.bodies[j.body].pos);
            if !inside(p) {
                continue;
            }
            let r = (0.45 * ppu).max(1.5);
            crate::ui::draw_joint_shaded(p, r, false, alpha);
        }
    }

    fn render_best_error(&self, ui: &Ui) {
        let alpha = self.best_view.error_alpha();
        if alpha <= 0.0 {
            return;
        }
        let color = Color::new(0.661_764_74, 0.243_295_86, 0.243_295_86, alpha);
        // Error Message rect is 340x123 at the 500x450 reference canvas,
        // centred at (+2, +29) from the canvas centre: at 1600x900 its top-left
        // is (164, 269), font 44, line pitch 53 (a blank line between).
        let lines: Vec<&str> = self.best_view.error_text.split('\n').collect();
        for (i, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            ui.centered_heading_aspect(
                line,
                803.5 + ui.center_x(0.0),
                309.0 + 53.0 * i as f32,
                44.0,
                color,
                0.972,
            );
        }
    }

    fn draw_chrome(&self, ui: &Ui) {
        ui.heading(
            &generation_label(
                self.generation,
                self.settings.simulate_in_batches,
                self.batch_number,
                self.total_batches,
            ),
            20.0,
            54.0,
            46.0,
            INK,
        );
        ui.icon_arrow(28.0, 82.0, 42.0, -1.0, Color::new(0.36, 0.36, 0.36, 1.0));
        ui.icon_camera(89.0, 86.0, 40.0, Color::new(0.36, 0.36, 0.36, 1.0));
        ui.icon_arrow(145.0, 82.0, 42.0, 1.0, Color::new(0.36, 0.36, 0.36, 1.0));

        if self.visibility_anim > 0.001 {
            self.render_visibility_options(ui);
        }

        let cx = ui.center_x(0.0);
        let vis_y = 24.0 + 341.0 * self.visibility_anim;
        let vis = ui.rect(702.0 + cx, vis_y, 196.0, 57.0);
        ui::draw_rectangle_rounded(vis, 0.2, 8, Color::new(0.961, 0.961, 0.961, 1.0));
        ui::draw_rectangle_rounded_lines(vis, 0.2, 8, 1.0, Color::new(0.42, 0.42, 0.42, 1.0));
        ui.centered_heading(
            "VISIBILITY",
            800.0 + cx,
            vis_y + 40.0,
            33.0,
            Color::new(0.196, 0.196, 0.196, 1.0),
        );

        self.render_best_thumbnail(ui);
        if self.save_menu_open {
            self.render_save_menu(ui);
        }
        self.render_bottom_bar(ui);
        self.render_speed_control(ui);
        if self.saved_flash > 0.0 {
            self.render_saved_label(ui);
        }

        if self.paused {
            self.pause.render(ui, &self.settings, &self.network_settings);
        }
        if self.about_saving_open {
            self.render_about_saving(ui);
        }
    }

    fn render_visibility_options(&self, ui: &Ui) {
        let dy = (1.0 - self.visibility_anim) * 340.0;
        let cx = ui.center_x(0.0);
        // SlidingContainer clips its content to the container bounds.
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(Some((
            ((494.0 + cx) * ui.sx) as i32,
            0,
            (611.0 * ui.sx) as i32,
            (340.0 * ui.sy) as i32,
        )));
        let panel = ui.rect(494.0 + cx, dy - 20.0, 611.0, 360.0);
        ui::draw_rectangle_rounded(panel, 0.05, 12, Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0));

        let labels = [
            ("HIDDEN CREATURE OPACITY", 63.0),
            ("GRID VISIBILITY", 130.0),
            ("SHOW MUSCLES", 195.0),
            ("SHOW MUSCLE CONTRACTION", 261.0),
        ];
        for (text, y) in labels {
            ui.heading(text, 531.0 + cx, y + dy, 36.0, INK);
        }
        let disabled = !self.show_muscles;
        let legend_alpha = if disabled { 0.5 } else { 1.0 };
        ui.heading(
            "EXPANDING",
            531.0 + cx,
            298.0 + dy,
            28.0,
            Color::new(0.27, 0.66, 0.77, legend_alpha),
        );
        ui.heading(
            "CONTRACTING",
            693.0 + cx,
            298.0 + dy,
            28.0,
            Color::new(0.82, 0.0, 0.0, legend_alpha),
        );

        self.render_overlay_slider(ui, 870.0 + cx, 44.0 + dy, self.hidden_opacity);
        self.render_overlay_slider(ui, 870.0 + cx, 112.0 + dy, self.grid_visibility);
        self.render_overlay_toggle(ui, 988.0 + cx, 163.0 + dy, 80.0, 40.0, self.show_muscles, 1.0);
        self.render_overlay_toggle(
            ui,
            988.0 + cx,
            231.0 + dy,
            80.0,
            40.0,
            self.show_muscle_contraction && self.show_muscles,
            if disabled { 0.5 } else { 1.0 },
        );
        gl.quad_gl.scissor(None);
    }

    fn render_overlay_slider(&self, ui: &Ui, x: f32, y: f32, value: f32) {
        let track = ui.rect(x, y, 195.0, 14.0);
        ui::draw_rectangle_rounded(track, 0.5, 10, Color::new(0.84, 0.84, 0.84, 1.0));
        let fill_w = 18.0 + value.clamp(0.0, 1.0) * 159.0;
        if fill_w > 6.0 {
            let fill = ui.rect(x + 1.0, y + 1.0, (fill_w - 1.0).max(0.0), 12.0);
            ui::draw_rectangle_rounded(fill, 0.5, 10, Color::new(1.0, 1.0, 1.0, 1.0));
        }
        ui::draw_rectangle_rounded_lines(
            track,
            0.5,
            10,
            1.0,
            Color::new(0.35, 0.35, 0.35, 1.0),
        );
        let center = ui.rect(x + fill_w, y + 7.0, 0.0, 0.0).point();
        draw_circle(center.x, center.y, 18.0 * ui.scale(), Color::new(0.961, 0.961, 0.961, 1.0));
        draw_circle_lines(
            center.x,
            center.y,
            18.0 * ui.scale(),
            1.4 * ui.scale(),
            Color::new(0.38, 0.38, 0.38, 1.0),
        );
    }

    fn render_overlay_toggle(
        &self,
        ui: &Ui,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        on: bool,
        alpha: f32,
    ) {
        let track_color = if on {
            Color::new(0.106, 0.263, 0.31, alpha)
        } else {
            Color::new(0.50, 0.50, 0.50, alpha)
        };
        let r = ui.rect(x, y, w, h);
        ui::draw_rectangle_rounded(r, 0.5, 12, track_color);
        let knob_x = if on { x + w - 20.0 } else { x + 20.0 };
        draw_circle(
            knob_x * ui.sx,
            (y + h * 0.5) * ui.sy,
            17.0 * ui.scale(),
            Color::new(1.0, 1.0, 1.0, alpha),
        );
    }

    fn render_save_menu(&self, ui: &Ui) {
        let rx = ui.right(0.0);
        let gallery = ui.rect(1152.0 + rx, 406.0, 428.0, 103.0);
        // Non-interactable button tint: base teal * selectable disabled colour
        // (0.345, 0.345, 0.345, 0.298) composited over the light page.
        let gallery_color = if self.best_recording.is_some() {
            Color::new(0.106, 0.263, 0.31, 1.0)
        } else {
            Color::new(153.0 / 255.0, 157.0 / 255.0, 158.0 / 255.0, 1.0)
        };
        ui::draw_rectangle_rounded(gallery, 0.08, 10, gallery_color);
        ui.centered_heading("SAVE TO GALLERY", 1366.0 + rx, 476.0, 54.0, WHITE);

        let sim = ui.rect(1152.0 + rx, 523.0, 428.0, 104.0);
        ui::draw_rectangle_rounded(sim, 0.08, 10, Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0));
        ui::draw_rectangle_rounded_lines(sim, 0.08, 10, 2.0, Color::new(0.42, 0.42, 0.42, 1.0));
        ui.centered_heading(
            "SAVE SIMULATION",
            1366.0 + rx,
            595.0,
            54.0,
            Color::new(0.349, 0.349, 0.349, 1.0),
        );

        for (x, w) in [(1152.0, 209.0), (1371.0, 209.0)] {
            let r = ui.rect(x + rx, 643.0, w, 72.0);
            ui::draw_rectangle_rounded(
                r,
                0.10,
                10,
                Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0),
            );
            ui::draw_rectangle_rounded_lines(r, 0.10, 10, 2.0, Color::new(0.42, 0.42, 0.42, 1.0));
        }
        ui.heading(
            "AUTOSAVE",
            1174.0 + rx,
            690.0,
            29.0,
            Color::new(0.349, 0.349, 0.349, 1.0),
        );
        let toggle = ui.rect(1286.0 + rx, 661.0, 74.0, 36.0);
        ui::draw_rectangle_rounded(
            toggle,
            0.5,
            12,
            if self.autosave_enabled {
                Color::new(0.106, 0.263, 0.31, 1.0)
            } else {
                Color::new(0.50, 0.50, 0.50, 1.0)
            },
        );
        let kx = if self.autosave_enabled {
            1286.0 + rx + 74.0 - 18.0
        } else {
            1286.0 + rx + 18.0
        };
        draw_circle(kx * ui.sx, 679.0 * ui.sy, 16.0 * ui.scale(), WHITE);
        ui.centered_heading(
            "ABOUT SAVING",
            1477.0 + rx,
            689.0,
            29.0,
            Color::new(0.349, 0.349, 0.349, 1.0),
        );

        let cancel = ui.rect(1152.0 + rx, 729.0, 428.0, 72.0);
        ui::draw_rectangle_rounded(cancel, 0.10, 10, Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0));
        ui::draw_rectangle_rounded_lines(cancel, 0.10, 10, 2.0, Color::new(0.42, 0.42, 0.42, 1.0));
        ui.centered_heading(
            "CANCEL",
            1367.0 + rx,
            780.0,
            43.0,
            Color::new(0.349, 0.349, 0.349, 1.0),
        );

        if self.best_recording.is_none() {
            // TMP label above the button, centred, teal (reference ink bbox
            // 1264..1468 x 372..389 at 1600x900).
            ui.centered_heading(
                "WAITING FOR SIMULATION...",
                1366.0 + rx,
                390.0,
                25.2,
                Color::new(0.106, 0.263, 0.31, 1.0),
            );
        }
    }

    fn render_saved_label(&self, ui: &Ui) {
        // Saved Label: legacy UI Text with BebasNeue, 29 px * canvas scale *
        // parent 1.15625 (~60 px), centred above the SAVE action. AnimationUtils
        // .Flash fades the CanvasGroup over 3.5 s.
        let alpha = (self.saved_flash / 3.5).clamp(0.0, 1.0);
        ui.centered_heading(
            "SAVED",
            1350.0 + ui.right(0.0),
            873.0 + ui.bottom(0.0),
            60.0,
            Color::new(0.405_370_12, 0.683_823_5, 0.316_771_2, alpha),
        );
    }

    /// Height of the laid-out About Saving text in screen pixels. Mirrors the
    /// increments in `render_about_saving` without drawing.
    fn about_content_height(&self, ui: &Ui) -> f32 {
        let text = about_saving_text();
        let line_h = 30.5;
        // The TMP text RectTransform is 441 canvas units wide, i.e. 882 px at
        // the 2x About canvas scale.
        let wrap_w = 882.0;
        let mut height = 0.0;
        for raw in text.lines() {
            let (line, size, heading) = parse_info_line(raw);
            if line.is_empty() {
                height += line_h;
                continue;
            }
            if heading {
                let is_title = size >= 40;
                let size_px = if is_title { 80.0 } else { 60.0 };
                if !is_title {
                    height += 5.5;
                }
                height += size_px + 4.5;
            } else {
                height += wrap_bold(ui, &line, wrap_w, 26.0).len() as f32 * line_h;
            }
        }
        height
    }

    fn render_about_saving(&self, ui: &Ui) {
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(22.0 / 255.0, 22.0 / 255.0, 22.0 / 255.0, 1.0),
        );
        // TMP text is Roboto-Bold at a 2x canvas scale: 13 px base -> 26 px
        // body, <size=40> title -> 80 px, <size=30> subheads -> 60 px. TMP's
        // inline <b> style adds a faux-bold horizontal stretch to headings.
        let text = about_saving_text();
        let cx = ui.center_x(0.0);
        let rx = ui.right(0.0);
        let font_size = 26.0;
        let line_h = 30.5;
        let wrap_w = 882.0;
        let mut y = 114.0 - self.about_scroll;
        let mut content_height = 0.0;
        let gl = unsafe { get_internal_gl() };
        // The Scroll View viewport spans the full 450-unit-high canvas.
        gl.quad_gl.scissor(Some((
            ((390.0 + cx) * ui.sx) as i32,
            0,
            (930.0 * ui.sx) as i32,
            (900.0 * ui.sy) as i32,
        )));
        for raw in text.lines() {
            let (line, size, heading) = parse_info_line(raw);
            if line.is_empty() {
                y += line_h;
                content_height += line_h;
                continue;
            }
            if heading {
                let is_title = size >= 40;
                let size_px = if is_title { 80.0 } else { 60.0 };
                let aspect = if is_title { 1.047 } else { 1.066 };
                if !is_title {
                    y += 5.5;
                    content_height += 5.5;
                }
                ui.bold_text_aspect(
                    &line,
                    409.0 + cx,
                    y + size_px * 0.76,
                    size_px,
                    Color::new(0.94, 0.94, 0.94, 1.0),
                    aspect,
                );
                let trailing = if is_title { 4.5 } else { 4.5 };
                y += size_px + trailing;
                content_height += size_px + trailing;
            } else {
                for wrapped in wrap_bold(ui, &line, wrap_w, font_size) {
                    ui.bold_text_aspect(
                        &wrapped,
                        410.0 + cx,
                        y + font_size * 0.76,
                        font_size,
                        Color::new(0.94, 0.94, 0.94, 1.0),
                        1.011,
                    );
                    y += line_h;
                    content_height += line_h;
                }
            }
        }
        gl.quad_gl.scissor(None);

        // VerticalLayoutGroup: 50 units top and 250 units bottom padding;
        // ScrollRect viewport is 450 units high. At canvas scale 2 these are
        // 100/500/900 px. The content's y origin (our first layout line) sits
        // 114 px below the content top, hence the 614 px total offset.
        let total = (content_height + 614.0).max(1.0);
        let viewport = 900.0;
        let track_h = 814.0;
        // The about Scrollbar has a fixed 0.3 handle size (it is not wired to
        // the ScrollRect as a sizing handle), so the thumb stays 244 px tall.
        let thumb_h = track_h * 0.3;
        let max_scroll = (total - viewport).max(1.0);
        let progress = (self.about_scroll / max_scroll).clamp(0.0, 1.0);
        // Unity scrollbar: 18 px wide, track 32/255, handle 49/255.
        let track = ui.rect(1389.0 + rx, 43.0, 18.0, track_h);
        ui::draw_rectangle_rounded(track, 0.5, 10, Color::new(32.0 / 255.0, 32.0 / 255.0, 32.0 / 255.0, 1.0));
        let thumb = ui.rect(
            1389.0 + rx,
            43.0 + progress * (track_h - thumb_h),
            18.0,
            thumb_h,
        );
        ui::draw_rectangle_rounded(thumb, 0.5, 10, Color::new(49.0 / 255.0, 49.0 / 255.0, 49.0 / 255.0, 1.0));

        let back = ui.rect(193.0 + cx, 729.0, 174.0, 74.0);
        ui::draw_rectangle_rounded(back, 0.10, 10, Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0));
        ui.centered_heading("BACK", 279.5 + cx, 784.0, 52.0, Color::new(0.196, 0.196, 0.196, 1.0));
    }

    fn render_bottom_bar(&self, ui: &Ui) {
        let by = ui.bottom(0.0);
        let cx = ui.center_x(0.0);
        let rx = ui.right(0.0);
        let bar = ui.rect(0.0, 841.0 + by, ui.w, 59.0);
        draw_rectangle(
            bar.x,
            bar.y,
            bar.w,
            bar.h,
            Color::new(0.0, 0.0, 0.0, 0.35),
        );
        let text = Color::new(0.41, 0.41, 0.42, 1.0);
        ui.icon_arrow(18.0, 850.0 + by, 40.0, -1.0, text);
        ui.heading("BACK", 112.0, 886.0 + by, 40.0, text);
        ui.icon_pause(800.0 + cx, 870.0 + by, Color::new(0.36, 0.36, 0.36, 1.0));
        ui.heading("SAVE", 1428.0 + rx, 886.0 + by, 38.0, text);
        ui.icon_camera(1538.0 + rx, 856.0 + by, 34.0, text);
    }

    /// Extra feature: speed dial rendered into the free space of the bottom
    /// bar between the pause button and SAVE. The original scene has 1x only.
    fn render_speed_control(&self, ui: &Ui) {
        let muted = Color::new(0.41, 0.41, 0.42, 1.0);
        let cx = ui.center_x(0.0);
        let by = ui.bottom(0.0);
        ui.heading("SPEED", 252.0 + cx, 884.0 + by, 27.0, muted);
        for (index, speed) in SPEED_STEPS.iter().enumerate() {
            let x = Self::speed_button_x(index) + cx;
            let active = index == self.speed_index;
            let r = ui.rect(x, 851.0 + by, 40.0, 36.0);
            if active {
                ui::draw_rectangle_rounded(r, 0.18, 8, TEAL);
            } else {
                ui::draw_rectangle_rounded(
                    r,
                    0.18,
                    8,
                    Color::new(0.945, 0.945, 0.945, 0.92),
                );
                ui::draw_rectangle_rounded_lines(
                    r,
                    0.18,
                    8,
                    1.0,
                    Color::new(0.50, 0.50, 0.50, 0.85),
                );
            }
            ui.centered_heading(
                &format!("{}x", *speed as i32),
                x + 20.0,
                877.0 + by,
                21.0,
                if active { WHITE } else { INK },
            );
        }
    }

    fn render_best_thumbnail(&self, ui: &Ui) {
        if self.generation <= 1 {
            return;
        }
        let rx = ui.right(0.0);
        let panel = ui.rect(1326.0 + rx, 18.0, 256.0, 156.0);
        self.render_pip_best(ui, panel);
        let best_generation = self.best_generation();
        let title = if best_generation > 0 {
            format!("Best of Gen. {}", best_generation)
        } else {
            "Best of Previous".to_string()
        };
        ui.centered_heading_aspect(&title, 1453.0 + rx, 62.0, 37.0, INK, 0.932);
        self.render_pip_frame(ui);
    }
}

fn about_saving_text() -> &'static str {
    use std::sync::OnceLock;
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| {
        let mut candidates: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(root) = std::env::var("EVOLUTION_ASSETS") {
            candidates.push(
                std::path::PathBuf::from(root)
                    .join("Resources/text/aboutsaving/en.txt"),
            );
        }
        candidates.push("assets/Resources/text/aboutsaving/en.txt".into());
        candidates.push(
            "extracted/ar_project/ExportedProject/Assets/Resources/text/aboutsaving/en.txt"
                .into(),
        );
        for p in candidates {
            if let Ok(text) = std::fs::read_to_string(&p) {
                return text;
            }
        }
        String::new()
    })
}

/// Strip the single TMP rich-text wrapper used by the About Saving text asset.
fn parse_info_line(raw: &str) -> (String, i32, bool) {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("<b><size=") {
        if let Some(close) = rest.find('>') {
            let size = rest[..close].trim().parse::<i32>().unwrap_or(0);
            let mut text = &rest[close + 1..];
            if let Some(stripped) = text.strip_suffix("</size></b>") {
                text = stripped;
            }
            return (text.trim().to_string(), size, true);
        }
    }
    (trimmed.to_string(), 0, false)
}

fn wrap_bold(ui: &Ui, text: &str, max_w: f32, size: f32) -> Vec<String> {
    let font = ui.bold.as_ref();
    let mut out = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let candidate = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        let width = measure_text(&candidate, font, ui.text_size(size) as u16, 1.0).width
            / ui.sx.max(0.001);
        if !line.is_empty() && width > max_w {
            out.push(line);
            line = word.to_string();
        } else {
            line = candidate;
        }
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::creature::Objective;
    use crate::data::scene::{climbing_scene, obstacle_jump_scene, running_scene};

    #[test]
    fn distance_markers_follow_the_scene_spawner() {
        // Running: origin (-0.45,1.63), right +X, 25 units apart, labels 5,10...
        let running = marker_layout_for(&running_scene()).expect("running has markers");
        assert!((running.origin - Vec2::new(-0.45, 1.63)).length() < 1e-5);
        assert!((running.spacing - 25.0).abs() < 1e-5);
        assert!((running.label_factor - 5.0).abs() < 1e-5);
        assert!((running.right - Vec2::new(1.0, 0.0)).length() < 1e-5);

        // Climbing: rotated 45 degrees, 17.6777-unit spacing, first marker at
        // (12.05,18.0) and labels that stay 5,10,... because the factor x
        // distance product is exactly 5.
        let climbing = marker_layout_for(&climbing_scene()).expect("climbing has markers");
        let first = climbing.origin + climbing.right * climbing.spacing;
        assert!((first.x - 12.05).abs() < 1e-4, "{first:?}");
        assert!((first.y - 18.0).abs() < 1e-4, "{first:?}");
        assert!((climbing.spacing - 25.0 / 2.0_f32.sqrt()).abs() < 1e-4);
        assert!((climbing.label_factor - 5.0).abs() < 1e-5);
        assert!((climbing.right - Vec2::new(0.5_f32.sqrt(), 0.5_f32.sqrt())).length() < 1e-5);

        // ObstacleJump has no DistanceMarkerSpawner and must render no markers.
        assert!(marker_layout_for(&obstacle_jump_scene()).is_none());
    }

    #[test]
    fn obstacle_ball_matches_the_5000n_impulse() {
        let (pos, vel, interval, lifetime) =
            rolling_spawner(&obstacle_jump_scene()).expect("obstacle scene has a spawner");
        assert!((pos - Vec2::new(31.1, 4.41)).length() < 1e-5);
        // 5000 N * 0.02 s / 5 kg = 20 m/s along transform.right (180 degrees).
        assert!((vel.x + 20.0).abs() < 1e-4, "{vel:?}");
        assert!(vel.y.abs() < 1e-4);
        assert!((interval - 5.0).abs() < 1e-6);
        assert!((lifetime - 5.0).abs() < 1e-6);
    }

    fn frogger_config() -> Option<SimulationConfig> {
        let path = std::path::Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        if !path.exists() {
            return None;
        }
        let data = crate::codec::load_simulation_file(path, true)?;
        Some(SimulationConfig {
            design: data.creature_design,
            scene: data.scene_description,
            settings: data.settings,
            network_settings: data.network_settings,
            chromosomes: data.current_chromosomes,
            best_creatures: Vec::new(),
            start_generation: data.best_creatures.len() as i32 + 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        })
    }

    fn strength_test_design() -> crate::data::creature::CreatureDesign {
        use crate::data::creature::{BoneData, JointData, MuscleData};
        let mut design = CreatureDesign::default();
        for (id, x) in [(1, 0.0), (2, 1.0), (3, 2.0)] {
            design
                .joints
                .push(JointData::new(id, Vec2::new(x, 10.0), 1.0, 0.0));
        }
        for (id, start, end) in [(4, 1, 2), (5, 2, 3)] {
            design.bones.push(BoneData {
                id,
                start_joint_id: start,
                end_joint_id: end,
                weight: 1.0,
                is_wing: false,
                inverted: false,
                legacy: false,
            });
        }
        design.muscles.push(MuscleData {
            id: 6,
            start_bone_id: 4,
            end_bone_id: 5,
            strength: 1500.0,
            can_expand: true,
            user_id: String::new(),
        });
        design
    }

    fn strength_test_brain_len(design: &CreatureDesign) -> usize {
        brain_chromosome_length_for_kind(
            design,
            &NeuralNetworkSettings::default(),
            crate::brain::BrainKind::Universal,
        )
    }

    fn strength_test_config(
        design: &CreatureDesign,
        evolve: bool,
        chromosomes: Vec<Vec<f32>>,
    ) -> SimulationConfig {
        SimulationConfig {
            design: design.clone(),
            scene: crate::data::scene::running_scene(),
            settings: SimulationSettings {
                population_size: chromosomes.len().max(1) as i32,
                simulation_time: 1,
                evolve_muscle_strengths: evolve,
                ..Default::default()
            },
            network_settings: NeuralNetworkSettings::default(),
            chromosomes,
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        }
    }

    #[test]
    fn simulation_applies_ground_friction_setting() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut config = strength_test_config(&design, false, vec![vec![0.0; brain_len]]);
        config.settings.ground_friction = 0.08;
        let sim = Simulation::new(config);
        assert!(!sim.creatures.is_empty());
        for creature in &sim.creatures {
            assert!((creature.world.friction - 0.08).abs() < 1e-6);
        }
    }

    #[test]
    fn tracked_camera_scroll_zoom_clamps_to_scene_limits() {
        // ZoomableCamera.SetZoom: one notch changes the orthographic size by
        // one unit; SimulationContainerScene has zoomInLength 0 and
        // zoomOutLength 15, so 12.24 is both the initial and minimum size and
        // 27.24 is the maximum.
        assert_eq!(camera_ortho_after_scroll(ORTHO, 0.0), ORTHO);
        assert_eq!(camera_ortho_after_scroll(ORTHO, SCROLL_NOTCH), ORTHO);
        assert_eq!(
            camera_ortho_after_scroll(ORTHO, -SCROLL_NOTCH),
            ORTHO + 1.0
        );
        assert_eq!(
            camera_ortho_after_scroll(ORTHO + 14.5, -SCROLL_NOTCH),
            ORTHO + CAMERA_ZOOM_OUT
        );
        // Scrolling back up cannot go below the initial size.
        assert_eq!(
            camera_ortho_after_scroll(ORTHO + 3.0, 10.0 * SCROLL_NOTCH),
            ORTHO
        );
    }

    #[test]
    fn tracked_camera_interpolates_track_and_uses_ease_in_out_quad() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut config = strength_test_config(&design, false, vec![vec![0.0; brain_len]]);
        config.settings.population_size = 1;
        let mut sim = Simulation::new(config);
        sim.camera_ortho = ORTHO;
        sim.scene.camera_control_points = [
            CameraControlPoint::new(0.0, 4.0, 0.5),
            CameraControlPoint::new(10.0, 6.0, 0.5),
        ];

        // The camera x follows the target; the track height is interpolated
        // between the control points (5 at x = 5). A target below the vertical
        // tracking band leaves the camera on the track.
        let (camera, _) = sim.camera_for_viewport(Vec2::new(5.0, -100.0), 900.0);
        assert!((camera.x - 5.0).abs() < 1e-6);
        assert!((camera.y - 5.0).abs() < 1e-6);

        // 25% into the vertical tracking band. EaseInOutQuad(0.25) = 0.125,
        // whereas the old smoothstep would give 0.15625.
        let start = 5.0 + 0.25 * 2.0 * ORTHO;
        let end = 5.0 + 0.4 * 2.0 * ORTHO;
        let target_y = start + 0.25 * (end - start);
        let (camera, _) = sim.camera_for_viewport(Vec2::new(5.0, target_y), 900.0);
        let expected = 5.0 + 0.125 * (target_y - 5.0);
        assert!((camera.y - expected).abs() < 1e-4);

        // Above the band the camera tracks the target exactly.
        let (camera, _) = sim.camera_for_viewport(Vec2::new(5.0, end + 10.0), 900.0);
        assert!((camera.y - (end + 10.0)).abs() < 1e-4);
    }

    #[test]
    fn muscle_strength_evolution_extends_and_scales_genome() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);

        // Off: the original genome length and authored strength are untouched.
        let off = Simulation::new(strength_test_config(
            &design,
            false,
            vec![vec![0.0; brain_len]],
        ));
        assert_eq!(off.creatures[0].chromosome.len(), brain_len);
        assert_eq!(off.creatures[0].runtime.muscles[0].strength, 1500.0);

        // On: one suffix gene, applied as a 2^gene multiplier.
        let mut chromosome = vec![0.0; brain_len];
        chromosome.push(1.0);
        let on = Simulation::new(strength_test_config(&design, true, vec![chromosome]));
        assert_eq!(on.creatures[0].chromosome.len(), brain_len + 1);
        assert!((on.creatures[0].runtime.muscles[0].strength - 3000.0).abs() < 1e-3);

        // A saved genome with the suffix is recognised even if the flag is
        // absent, so evolved strengths survive older save metadata.
        let mut chromosome = vec![0.0; brain_len];
        chromosome.push(-2.0);
        let inferred =
            Simulation::new(strength_test_config(&design, false, vec![chromosome]));
        assert!(inferred.settings.evolve_muscle_strengths);
        assert_eq!(inferred.creatures[0].chromosome.len(), brain_len + 1);
        assert!((inferred.creatures[0].runtime.muscles[0].strength - 375.0).abs() < 1e-3);
    }

    #[test]
    fn muscle_strength_evolution_ignores_mixed_saved_lengths() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut long = vec![0.0; brain_len];
        long.push(1.0);
        let sim = Simulation::new(strength_test_config(
            &design,
            false,
            vec![vec![0.0; brain_len], long],
        ));
        assert!(!sim.settings.evolve_muscle_strengths);
        assert!(sim
            .creatures
            .iter()
            .all(|c| c.chromosome.len() == brain_len));
        assert!(sim
            .creatures
            .iter()
            .all(|c| c.runtime.muscles[0].strength == 1500.0));
    }

    #[test]
    fn muscle_strength_genes_survive_generation_boundary() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut first = vec![0.0; brain_len];
        first.push(1.0);
        let mut second = vec![0.0; brain_len];
        second.push(-1.0);
        let mut sim = Simulation::new(strength_test_config(
            &design,
            true,
            vec![first, second],
        ));
        let generation = sim.generation;
        for _ in 0..60 {
            sim.fixed_step();
            if sim.generation > generation {
                break;
            }
        }
        assert!(sim.generation > generation);
        assert_eq!(sim.current_chromosomes[0].len(), brain_len + 1);
        assert!(sim
            .creatures
            .iter()
            .all(|c| c.chromosome.len() == brain_len + 1));
        for creature in &sim.creatures {
            let expected =
                1500.0 * crate::creature_runtime::muscle_strength_multiplier(
                    creature.chromosome[brain_len],
                );
            assert!(
                (creature.runtime.muscles[0].strength - expected).abs() < 1e-2,
                "next generation must apply its strength genes"
            );
        }
    }

    fn gait_window(progress: f32, severity: f32) -> GaitWindow {
        GaitWindow {
            progress,
            severity,
            reversals: 0.0,
            stride: 0.0,
        }
    }

    /// Drive a synthetic pose through the real tracker. Two joints and two
    /// muscles are enough to exercise the reversal, hysteresis and stride
    /// paths without building a physics world.
    fn drive_gait(
        objective: Objective,
        body_len: f32,
        seconds: f32,
        mut pose: impl FnMut(f32) -> (Vec2, [Vec2; 2], [f32; 2]),
    ) -> GaitMetrics {
        let mut track = VibrationTrack::new(seconds, objective, body_len);
        let steps = ((seconds / FIXED_DT).round() as usize).max(1);
        let mut last = Vec2::ZERO;
        for step in 0..steps {
            let t = step as f32 * FIXED_DT;
            let (center, joints, muscles) = pose(t);
            last = center;
            track.observe(center, &joints, &muscles);
        }
        track.metrics(last)
    }

    #[test]
    fn gait_track_skips_warmup_and_closes_windows() {
        // 10 s: 59-step windows. The eighth window absorbs the remainder.
        let mut track = VibrationTrack::new(10.0, Objective::Running, 1.0);
        let mut last = Vec2::ZERO;
        for i in 0..500 {
            last = Vec2::new(i as f32 * 0.1, 0.0);
            track.observe(last, &[], &[]);
        }
        assert_eq!(track.closed_windows, 7);
        let metrics = track.metrics(last);
        // The start pose is captured on the 25th call (i = 24), so progress
        // is (499 - 24) * 0.1 = 47.5, not the full 49.9.
        assert!((metrics.progress - 47.5).abs() < 1e-3);
        assert!(!metrics.confirmed);
        assert_eq!(metrics.factor, 1.0);

        // Climbing measures the y axis; horizontal motion is not progress.
        let mut climb = VibrationTrack::new(10.0, Objective::Climbing, 1.0);
        let mut last = Vec2::ZERO;
        for i in 0..500 {
            last = Vec2::new(i as f32, i as f32);
            climb.observe(last, &[], &[]);
        }
        assert!((climb.metrics(last).progress - 475.0).abs() < 1e-2);
    }

    #[test]
    fn gait_factor_smoothstep_endpoints() {
        assert_eq!(gait_severity_factor(0.0), 1.0);
        assert_eq!(gait_severity_factor(0.19), 1.0);
        assert_eq!(gait_severity_factor(0.20), 1.0);
        assert!((gait_severity_factor(0.65) - 0.25).abs() < 1e-6);
        assert_eq!(gait_severity_factor(0.9), 0.25);
        let mut previous = 1.0;
        for i in 0..=100 {
            let severity = i as f32 / 100.0;
            let value = gait_severity_factor(severity);
            assert!(
                value <= previous + 1e-6,
                "factor must be non-increasing at {severity}"
            );
            previous = value;
        }
        assert!((gait_severity_factor(0.425) - 0.625).abs() < 1e-6);
    }

    #[test]
    fn gait_track_separates_walkers_from_ratchets() {
        use std::f32::consts::TAU;
        let walker = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            let center = Vec2::new(1.2 * t, 0.0);
            let a = 0.1 * (TAU * 6.0 * t).sin();
            (
                center,
                [center + Vec2::new(a, 0.0), center - Vec2::new(a, 0.0)],
                [(TAU * 6.0 * t).sin(), -(TAU * 6.0 * t).sin()],
            )
        });
        assert!(!walker.confirmed, "6 Hz long-stride walker must stay clean");
        assert!(walker.severity < 0.20, "walker severity {}", walker.severity);
        assert_eq!(walker.factor, 1.0);

        let large = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            let center = Vec2::new(0.5 * t, 0.0);
            let a = 0.5 * (TAU * 2.0 * t).sin();
            (
                center,
                [center + Vec2::new(a, 0.0), center - Vec2::new(a, 0.0)],
                [(TAU * 2.0 * t).sin(), -(TAU * 2.0 * t).sin()],
            )
        });
        assert!(!large.confirmed);
        assert_eq!(large.factor, 1.0);

        let ratchet = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            let center = Vec2::new(0.4 * t, 0.0);
            let a = 0.002 * (TAU * 20.0 * t).sin();
            (
                center,
                [center + Vec2::new(a, 0.0), center - Vec2::new(a, 0.0)],
                [(TAU * 20.0 * t).sin(), -(TAU * 20.0 * t).sin()],
            )
        });
        assert!(ratchet.confirmed, "20 Hz short-stride ratchet must be gated");
        assert!(ratchet.severity > 0.65, "ratchet severity {}", ratchet.severity);
        assert_eq!(ratchet.factor, 0.25);
    }

    #[test]
    fn gait_track_ignores_in_place_buzz_and_late_stop() {
        use std::f32::consts::TAU;
        let in_place = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            let a = 0.3 * (TAU * 20.0 * t).sin();
            (
                Vec2::ZERO,
                [Vec2::new(a, 0.0), Vec2::new(-a, 0.0)],
                [(TAU * 20.0 * t).sin(), -(TAU * 20.0 * t).sin()],
            )
        });
        assert!(!in_place.confirmed, "in-place buzz has no productive distance");
        assert!(in_place.progress < 0.01);

        // Walk for 7 s, then buzz in place for 3 s. The distance was produced
        // by walking, so the creature must not be gated.
        let late_stop = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            let center = Vec2::new(1.2 * t.min(7.0), 0.0);
            let a = 0.1 * (TAU * 6.0 * t).sin();
            (
                center,
                [center + Vec2::new(a, 0.0), center - Vec2::new(a, 0.0)],
                [(TAU * 6.0 * t).sin(), -(TAU * 6.0 * t).sin()],
            )
        });
        assert!(!late_stop.confirmed);
        assert_eq!(late_stop.factor, 1.0);
    }

    #[test]
    fn gait_track_catches_a_productive_late_ratchet() {
        use std::f32::consts::TAU;
        let late_ratchet = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            let center = if t < 7.0 {
                Vec2::new(1.2 * t, 0.0)
            } else {
                Vec2::new(8.4 + 1.2 * (t - 7.0), 0.0)
            };
            let (a, frequency) = if t < 7.0 {
                (0.1 * (TAU * 6.0 * t).sin(), 6.0)
            } else {
                (0.002 * (TAU * 20.0 * t).sin(), 20.0)
            };
            (
                center,
                [center + Vec2::new(a, 0.0), center - Vec2::new(a, 0.0)],
                [
                    (TAU * frequency * t).sin(),
                    -(TAU * frequency * t).sin(),
                ],
            )
        });
        assert!(
            late_ratchet.confirmed,
            "a late ratchet that produces 30% of the distance must be gated"
        );
        assert_eq!(late_ratchet.factor, 0.25);
    }

    #[test]
    fn vibration_filter_is_off_by_default() {
        assert!(!PauseState::default().vibration_filter_enabled);
        // Filter-off fitness is the raw unclamped value, unchanged.
        let raw = unclamped_fitness(0.8, 0.2);
        assert_eq!(apply_vibration_filter(Objective::Running, raw, 1.0), raw);
        assert_eq!(raw, 0.6);
    }

    #[test]
    fn vibration_filter_only_applies_to_locomotion() {
        for objective in [
            Objective::Jumping,
            Objective::ObstacleJump,
            Objective::Flying,
        ] {
            assert_eq!(apply_vibration_filter(objective, 0.7, 0.0), 0.7);
        }
        assert_eq!(apply_vibration_filter(Objective::Running, 0.7, 0.5), 0.35);
        // Climbing keeps its +0.5 baseline and scales progress above it.
        assert_eq!(apply_vibration_filter(Objective::Climbing, 0.9, 0.5), 0.7);
        assert_eq!(apply_vibration_filter(Objective::Climbing, 0.3, 0.0), 0.3);
    }

    #[test]
    fn vibration_filter_changes_generation_winner() {
        let Some(base) = frogger_config() else {
            return;
        };
        if base.chromosomes.len() < 2 {
            return;
        }
        let clean = base.chromosomes[0].clone();
        let vibrator = base.chromosomes[1].clone();
        let run = |filter: bool| -> Vec<f32> {
            let mut config = SimulationConfig {
                design: base.design.clone(),
                scene: base.scene.clone(),
                settings: base.settings,
                network_settings: base.network_settings.clone(),
                chromosomes: vec![clean.clone(), vibrator.clone()],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
                save_path: None,
            };
            config.settings.population_size = 2;
            let mut sim = Simulation::new(config);
            // Walker: 10 units progress in clean windows. Vibrator: 20 units
            // from high-frequency, short-stride windows.
            for (index, (distance, severity)) in
                [(10.0f32, 0.0f32), (20.0, 1.0)].into_iter().enumerate()
            {
                let creature = &mut sim.creatures[index];
                for joint in &creature.runtime.joints {
                    creature.world.bodies[joint.body].pos.x = distance;
                    creature.world.bodies[joint.body].pos.y = 0.0;
                }
                creature.start_x = 0.0;
                creature.start_pos = macroquad::prelude::Vec2::ZERO;
                creature.last_center_x = distance;
                creature.path_x = distance;
                let windows: Vec<_> = (0..8)
                    .map(|_| gait_window(distance / 8.0, severity))
                    .collect();
                creature.vibration.seed(
                    macroquad::prelude::Vec2::ZERO,
                    macroquad::prelude::Vec2::new(distance, 0.0),
                    1.0,
                    &windows,
                );
            }
            sim.pause.vibration_filter_enabled = filter;
            sim.finish_generation();
            sim.best_creatures
                .last()
                .unwrap()
                .as_ref()
                .unwrap()
                .chromosome
                .clone()
        };
        // Without the filter the farther (vibrating) creature wins.
        assert_eq!(run(false), vibrator);
        // With V4 the clean walker is both the winner display and the parent
        // pool, even though the vibrator travels twice as far.
        assert_eq!(run(true), clean);
    }

    #[test]
    fn vibration_filter_does_not_promote_zero_progress() {
        // In-place buzz: high severity but no objective progress.
        let stationary = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            use std::f32::consts::TAU;
            let a = 0.3 * (TAU * 20.0 * t).sin();
            (
                Vec2::ZERO,
                [Vec2::new(a, 0.0), Vec2::new(-a, 0.0)],
                [(TAU * 20.0 * t).sin(), -(TAU * 20.0 * t).sin()],
            )
        });
        assert!(!stationary.confirmed);
        assert_eq!(
            apply_vibration_filter(Objective::Running, 0.0, stationary.factor),
            0.0
        );
        let walker = drive_gait(Objective::Running, 1.0, 10.0, |t| {
            use std::f32::consts::TAU;
            let center = Vec2::new(1.2 * t, 0.0);
            let a = 0.1 * (TAU * 6.0 * t).sin();
            (
                center,
                [center + Vec2::new(a, 0.0), center - Vec2::new(a, 0.0)],
                [(TAU * 6.0 * t).sin(), -(TAU * 6.0 * t).sin()],
            )
        });
        assert_eq!(walker.factor, 1.0);
        assert!(
            apply_vibration_filter(Objective::Running, 0.2, walker.factor) > 0.0
        );
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn fitness_raw_formulas_match_objective_trackers() {
        // RunningObjectiveTracker.cs:16
        close(raw_running_fitness(550.0, 10.0), 1.0);
        close(raw_running_fitness(55.0, 10.0), 0.1);
        close(raw_running_fitness(-55.0, 10.0), -0.1);

        // JumpingObjectiveTracker.cs:28 (the tracker does not clamp; the
        // display clamp happens in Creature.GetStatistics).
        close(raw_jumping_fitness(20.0), 1.0);
        close(raw_jumping_fitness(10.0), 0.5);
        close(raw_jumping_fitness(21.0), 1.05);

        // ObstacleJumpObjectiveTracker.cs:34-44.
        close(raw_obstacle_jump_fitness(20.0, &[0.0, 0.0], 2), 1.0);
        // 0.4 s total over both joints = 0.2 s average, collisionFitness 0.5.
        // With zero height: max(0.5*0.5, 0.3*0 + 0.7*0.5) = 0.35.
        close(raw_obstacle_jump_fitness(0.0, &[0.4, 0.0], 2), 0.35);
        close(raw_obstacle_jump_fitness(10.0, &[0.0, 0.0], 2), 0.85);

        // ClimbingObjectiveTracker.cs:12-15.
        close(raw_climbing_fitness(100.0, 10.0), 1.5);
        close(raw_climbing_fitness(-25.0, 10.0), 0.25);
        close(raw_climbing_fitness(0.0, 10.0), 0.5);

        // FlyingObjectiveTracker.cs:30-33.
        close(raw_flying_fitness(40.0, 0, 10, 10.0), 0.5);
        close(raw_flying_fitness(0.0, 10, 10, 10.0), 0.5);
        close(raw_flying_fitness(40.0, 5, 10, 5.0), 0.5);
        close(raw_flying_fitness(80.0, 0, 10, 10.0), 0.5);
        close(raw_flying_fitness(40.0, 0, 0, 10.0), 0.5);
    }

    #[test]
    fn fitness_penalties_subtract_before_clamp() {
        // Creature.cs:506-518: raw - penalties, then max(0), then clamp [0,1].
        close(unclamped_fitness(0.8, 0.5), 0.3);
        close(unclamped_fitness(0.1, 0.5), 0.0);
        close(unclamped_fitness(1.2, 0.0), 1.2);
        close(unclamped_fitness(0.8, 0.3 + 0.3), 0.2);

        close(clamped_fitness(1.2), 1.0);
        close(clamped_fitness(-0.1), 0.0);
        close(clamped_fitness(0.42), 0.42);
    }

    #[test]
    fn fitness_stats_use_absolute_positions_and_speed() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = base;
        config.settings.population_size = 1;
        let mut sim = Simulation::new(config);
        let creature = &mut sim.creatures[0];
        let n = creature.runtime.joints.len();
        for (i, joint) in creature.runtime.joints.iter().enumerate() {
            creature.world.bodies[joint.body].pos =
                macroquad::prelude::Vec2::new(10.0 + i as f32 * 2.0, 4.0 + i as f32);
        }
        creature.runtime.max_jumping_height = 3.25;
        let mean_x = 10.0 + (n - 1) as f32;
        let mean_y = 4.0 + (n - 1) as f32 / 2.0;
        let stats = creature.runtime.get_statistics(&creature.world, 20, 0.42);
        close(stats.horizontal_distance_travelled, mean_x);
        close(stats.vertical_distance_travelled, mean_y);
        close(
            stats.average_speed,
            ((mean_x / 20.0).powi(2) + (mean_y / 20.0).powi(2)).sqrt(),
        );
        close(stats.unclamped_fitness, 0.42);
        close(stats.fitness, 0.42);
        assert_eq!(stats.simulation_time, 20);
        close(stats.max_jumping_height, 3.25);

        // The displayed score is clamped, the stored unclamped value is not.
        let high = creature.runtime.get_statistics(&creature.world, 20, 1.7);
        close(high.unclamped_fitness, 1.7);
        close(high.fitness, 1.0);
    }

    #[test]
    fn fitness_max_jumping_height_is_monotonic_and_non_negative() {
        close(tracked_max_jumping_height(0.0, -2.0, 0.0), 0.0);
        close(tracked_max_jumping_height(0.0, 3.0, 0.0), 3.0);
        close(tracked_max_jumping_height(3.0, 1.0, 0.0), 3.0);
        close(tracked_max_jumping_height(2.0, 5.0, 1.0), 4.0);
    }

    #[test]
    fn fitness_penalty_affects_generation_winner() {
        let Some(base) = frogger_config() else {
            return;
        };
        if base.chromosomes.len() < 2 {
            return;
        }
        let clean = base.chromosomes[0].clone();
        let penalised = base.chromosomes[1].clone();
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: vec![penalised.clone(), clean.clone()],
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 2;
        let mut sim = Simulation::new(config);
        // Identical final position: penalty order decides the winner.
        for creature in sim.creatures.iter_mut() {
            for joint in &creature.runtime.joints {
                creature.world.bodies[joint.body].pos =
                    macroquad::prelude::Vec2::new(10.0, 0.0);
            }
            creature.start_x = 0.0;
            creature.start_pos = macroquad::prelude::Vec2::ZERO;
        }
        let penalised_id = sim.creatures[0].runtime.joints[0].id;
        for joint in &mut sim.creatures[0].runtime.joints {
            joint.penalty = 0.0;
        }
        sim.creatures[0].runtime.joints[0].penalty = 0.005;
        sim.creatures[0]
            .runtime
            .joint_ids_with_penalty
            .insert(penalised_id);
        sim.pause.vibration_filter_enabled = false;
        sim.finish_generation();
        assert_eq!(
            sim.best_creatures.last().unwrap().as_ref().unwrap().chromosome,
            clean,
            "the unpenalised creature must win when raw fitness ties"
        );
        let expected = raw_running_fitness(10.0, sim.duration.max(1.0));
        close(
            sim.best_creatures
                .last()
                .unwrap()
                .as_ref()
                .unwrap()
                .stats
                .unclamped_fitness,
            expected,
        );
    }

    fn advance_to_next_batch(sim: &mut Simulation) {
        let before = (sim.generation, sim.batch_number);
        for _ in 0..2000 {
            sim.fixed_step();
            if (sim.generation, sim.batch_number) != before {
                return;
            }
        }
        panic!("batch did not finish within 40 simulated seconds");
    }

    #[test]
    fn batching_accumulates_solutions_and_numbers_generations() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: Vec::new(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        // actualBatchSize = BatchSize, numberOfBatches = ceil(5/2) = 3.
        config.settings.population_size = 5;
        config.settings.simulate_in_batches = true;
        config.settings.batch_size = 2;
        config.settings.simulation_time = 2;
        let mut sim = Simulation::new(config);
        assert_eq!(sim.generation, 1);
        assert_eq!(sim.batch_number, 1);
        assert_eq!(sim.total_batches, 3);
        assert_eq!(sim.creatures.len(), 2);
        assert_eq!(sim.pending_chromosomes.len(), 3);

        advance_to_next_batch(&mut sim);
        assert_eq!(sim.generation, 1, "a batch must not advance the generation");
        assert_eq!(sim.batch_number, 2);
        assert_eq!(sim.creatures.len(), 2);
        assert_eq!(sim.pending_chromosomes.len(), 1);
        assert_eq!(sim.batch_solutions.len(), 2);

        advance_to_next_batch(&mut sim);
        assert_eq!(sim.generation, 1);
        assert_eq!(sim.batch_number, 3);
        assert_eq!(sim.creatures.len(), 1, "last batch uses the remainder");
        assert_eq!(sim.pending_chromosomes.len(), 0);
        assert_eq!(sim.batch_solutions.len(), 4);

        advance_to_next_batch(&mut sim);
        // The full generation was evaluated once, then the next generation
        // started at batch 1.
        assert_eq!(sim.generation, 2);
        assert_eq!(sim.batch_number, 1);
        assert_eq!(sim.creatures.len(), 2);
        assert_eq!(sim.pending_chromosomes.len(), 3);
        assert!(sim.batch_solutions.is_empty());
        assert_eq!(sim.best_creatures.len(), 1);
    }

    #[test]
    fn all_at_once_mode_uses_one_batch() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: Vec::new(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 4;
        config.settings.simulate_in_batches = false;
        config.settings.batch_size = 2;
        let sim = Simulation::new(config);
        assert_eq!(sim.creatures.len(), 4);
        assert_eq!(sim.total_batches, 1);
        assert_eq!(sim.batch_number, 1);
        assert!(sim.pending_chromosomes.is_empty());
    }

    #[test]
    fn generation_timeout_uses_exact_fixed_step_count() {
        // WaitForSeconds(1) at 0.02 s fixed steps = 50 steps, regardless of
        // f32 accumulation drift.
        assert_eq!(generation_step_count(1), 50);
        assert_eq!(generation_step_count(2), 100);
        assert_eq!(generation_step_count(10), 500);
        assert_eq!(generation_step_count(1000), 50_000);

        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: Vec::new(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 2;
        config.settings.simulate_in_batches = false;
        config.settings.simulation_time = 1;
        let mut sim = Simulation::new(config);
        let mut steps = 0;
        while sim.generation == 1 && steps < 200 {
            sim.fixed_step();
            steps += 1;
        }
        assert_eq!(steps, 50, "a one-second generation must run 50 steps");
        assert_eq!(sim.generation, 2);
    }

    #[test]
    fn keep_best_copies_top_two_into_next_generation() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: Vec::new(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 4;
        config.settings.simulate_in_batches = false;
        config.settings.keep_best_creatures = true;
        config.settings.simulation_time = 1;
        let mut sim = Simulation::new(config);
        let original: Vec<Vec<f32>> = sim
            .creatures
            .iter()
            .map(|creature| creature.chromosome.clone())
            .collect();
        for (i, creature) in sim.creatures.iter_mut().enumerate() {
            let x = 10.0 * (i + 1) as f32;
            for joint in &creature.runtime.joints {
                creature.world.bodies[joint.body].pos =
                    macroquad::prelude::Vec2::new(x, 0.0);
            }
            creature.start_x = 0.0;
            creature.start_pos = macroquad::prelude::Vec2::ZERO;
        }
        sim.pause.vibration_filter_enabled = false;
        sim.finish_generation();
        assert_eq!(sim.generation, 2);
        assert_eq!(
            sim.current_chromosomes[0], original[3],
            "fittest chromosome is copied first"
        );
        assert_eq!(
            sim.current_chromosomes[1], original[2],
            "runner-up is copied second"
        );
    }

    #[test]
    fn autosave_boundary_matches_auto_saver() {
        assert!(!autosave_due(false, 10, 5));
        assert!(!autosave_due(true, 1, 5));
        assert!(!autosave_due(true, 2, 5));
        assert!(autosave_due(true, 5, 5));
        assert!(autosave_due(true, 10, 5));
        assert!(!autosave_due(true, 11, 5));
        assert!(autosave_due(true, 2, 1));
        // Defensive distance clamp: a corrupt 0 cannot divide by zero.
        assert!(autosave_due(true, 10, 0));
    }

    #[test]
    fn generation_label_matches_overlay_view() {
        // EvolutionOverlayView.cs:69-72 appends the batch counts whenever
        // SimulateInBatches is enabled, not only for multi-batch populations.
        assert_eq!(generation_label(5, false, 2, 3), "GENERATION 5");
        assert_eq!(generation_label(5, true, 1, 1), "GENERATION 5 (1/1)");
        assert_eq!(generation_label(5, true, 2, 3), "GENERATION 5 (2/3)");
    }

    #[test]
    #[ignore = "vibration-filter calibration"]
    fn vibration_efficiency_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        println!(
            "VibrationTrack size {} bytes per creature",
            std::mem::size_of::<VibrationTrack>()
        );
        for (label, chromosomes, population) in [
            ("saved", base.chromosomes.clone(), 200usize),
            ("random", Vec::new(), 200usize),
        ] {
            let mut config = SimulationConfig {
                design: base.design.clone(),
                scene: base.scene.clone(),
                settings: base.settings,
                network_settings: base.network_settings.clone(),
                chromosomes,
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
                save_path: None,
            };
            config.settings.population_size = population as i32;
            let mut sim = Simulation::new(config);
            sim.pause.vibration_filter_enabled = true;
            let steps = (sim.duration / FIXED_DT).round() as usize;
            println!(
                "{label} probe: {population} chromosomes, duration {:.1}s, {steps} steps, objective {:?}",
                sim.duration, sim.settings.objective
            );
            for _ in 0..steps - 1 {
                sim.fixed_step();
            }
            let mut rows: Vec<(f32, f32, bool, f32, f32, f32)> = sim
                .creatures
                .iter()
                .map(|c| {
                    let m = c.vibration_metrics(c.runtime.get_position(&c.world));
                    (
                        m.severity,
                        m.factor,
                        m.confirmed,
                        m.progress,
                        m.reversals,
                        m.stride,
                    )
                })
                .collect();
            rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let quantile = |p: f32, col: usize| {
                let row = rows[((rows.len() - 1) as f32 * p) as usize];
                match col {
                    0 => row.0,
                    1 => row.1,
                    3 => row.3,
                    4 => row.4,
                    _ => row.5,
                }
            };
            println!(
                "{label} V4 severity: min {:.3} p10 {:.3} median {:.3} p90 {:.3} max {:.3}",
                quantile(0.0, 0),
                quantile(0.1, 0),
                quantile(0.5, 0),
                quantile(0.9, 0),
                quantile(1.0, 0)
            );
            println!(
                "{label} V4 factor: min {:.3} p10 {:.3} median {:.3} p90 {:.3} max {:.3}",
                quantile(0.0, 1),
                quantile(0.1, 1),
                quantile(0.5, 1),
                quantile(0.9, 1),
                quantile(1.0, 1)
            );
            let confirmed = rows.iter().filter(|r| r.2).count();
            let productive = rows.iter().filter(|r| r.3 > 0.05).count();
            println!(
                "{label} V4 confirmed {confirmed}/{}, productive {productive}/{}, median reversals {:.1}/s stride {:.3} BL",
                rows.len(),
                rows.len(),
                quantile(0.5, 4),
                quantile(0.5, 5)
            );
            let mut by_net: Vec<(f32, f32, bool, f32)> = sim
                .creatures
                .iter()
                .map(|c| {
                    let net = (c.runtime.get_x_position(&c.world) - c.start_x).max(0.0);
                    let m = c.vibration_metrics(c.runtime.get_position(&c.world));
                    (net, m.severity, m.confirmed, m.factor)
                })
                .collect();
            by_net.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let top_n = (by_net.len() / 10).max(1);
            let mut top_severity: Vec<f32> = by_net.iter().take(top_n).map(|v| v.1).collect();
            top_severity.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let top_confirmed = by_net.iter().take(top_n).filter(|v| v.2).count();
            println!(
                "{label} top-distance decile: net >= {:.1}, severity median {:.3}, confirmed {top_confirmed}/{top_n}",
                by_net[top_n - 1].0,
                top_severity[top_severity.len() / 2]
            );
            for (net, severity, confirmed, factor) in by_net.iter().take(5) {
                println!(
                    "  top net {net:.1}: severity {severity:.3} confirmed {confirmed} factor {factor:.3}"
                );
            }
            let walkers = rows.iter().filter(|r| !r.2 && r.3 > 0.05).count();
            let gated = rows.iter().filter(|r| r.2).count();
            println!("{label} V4 clean-productive {walkers}, gated {gated}");
        }
    }

    #[test]
    #[ignore = "vibration-filter selection calibration"]
    fn vibration_selection_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        let run = |filter: bool, generations: usize| {
            let mut config = SimulationConfig {
                design: base.design.clone(),
                scene: base.scene.clone(),
                settings: base.settings,
                network_settings: base.network_settings.clone(),
                chromosomes: base.chromosomes.clone(),
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
                save_path: None,
            };
            config.settings.population_size = 200;
            let mut sim = Simulation::new(config);
            sim.pause.vibration_filter_enabled = filter;
            println!(
                "filter {}: {} saved chromosomes",
                if filter { "on" } else { "off" },
                sim.current_chromosomes.len()
            );
            for _ in 0..generations {
                let generation = sim.generation;
                while sim.generation == generation {
                    sim.fixed_step();
                }
                if let Some(Some(best)) = sim.best_creatures.last() {
                    println!(
                        "  gen {}: distance {:.1}, fitness {:.3}, unclamped {:.3}",
                        generation,
                        best.stats.horizontal_distance_travelled,
                        best.stats.fitness,
                        best.stats.unclamped_fitness
                    );
                }
            }
        };
        run(false, 5);
        run(true, 5);
    }

    #[test]
    #[ignore = "diagnostic: ground-friction dependence of vibration locomotion"]
    fn vibration_friction_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        let build = |chromosomes: Vec<Vec<f32>>, ground_friction: f32, population: usize| {
            let mut settings = base.settings;
            settings.population_size = population as i32;
            settings.ground_friction = ground_friction;
            SimulationConfig {
                design: base.design.clone(),
                scene: base.scene.clone(),
                settings,
                network_settings: base.network_settings.clone(),
                chromosomes,
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
                save_path: None,
            }
        };
        let mut sim = Simulation::new(build(base.chromosomes.clone(), 1.0, 200));
        let steps = (sim.duration / FIXED_DT).round() as usize;
        sim.pause.vibration_filter_enabled = true;
        for _ in 0..steps - 1 {
            sim.fixed_step();
        }
        let mut rows: Vec<(usize, f32, f32, bool, f32, f32, Vec<f32>)> = sim
            .creatures
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let m = c.vibration_metrics(c.runtime.get_position(&c.world));
                (
                    i,
                    c.runtime.get_x_position(&c.world) - c.start_x,
                    m.severity,
                    m.confirmed,
                    m.reversals,
                    m.stride,
                    c.chromosome.clone(),
                )
            })
            .collect();
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        println!(
            "population {}: net {:.2}..{:.2}, severity {:.3}..{:.3}, confirmed {}/{}",
            rows.len(),
            rows.last().map(|r| r.1).unwrap_or(0.0),
            rows.first().map(|r| r.1).unwrap_or(0.0),
            rows.iter().map(|r| r.2).fold(f32::INFINITY, f32::min),
            rows.iter().map(|r| r.2).fold(f32::NEG_INFINITY, f32::max),
            rows.iter().filter(|r| r.3).count(),
            rows.len()
        );
        let vibrator = rows.iter().find(|r| r.1 > 1.0 && r.3).cloned();
        let walker = rows
            .iter()
            .find(|r| r.1 > 10.0 && !r.3 && r.2 < 0.20)
            .cloned();
        for (label, pick) in [("vibrator", vibrator), ("walker", walker)] {
            let Some((idx, net, severity, confirmed, reversals, stride, chromosome)) = pick else {
                println!("{label}: none found");
                continue;
            };
            println!(
                "{label}: index {idx} net {net:.2} severity {severity:.3} confirmed {confirmed} reversals {reversals:.1}/s stride {stride:.3} BL"
            );
            for mu in [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0] {
                let mut sim = Simulation::new(build(vec![chromosome.clone()], mu, 1));
                sim.pause.vibration_filter_enabled = true;
                for _ in 0..steps - 1 {
                    sim.fixed_step();
                }
                let c = &sim.creatures[0];
                let m = c.vibration_metrics(c.runtime.get_position(&c.world));
                println!(
                    "  mu {mu:.2}: net {:.2} severity {:.3} confirmed {} reversals {:.1}/s stride {:.3} factor {:.3}",
                    c.runtime.get_x_position(&c.world) - c.start_x,
                    m.severity,
                    m.confirmed,
                    m.reversals,
                    m.stride,
                    m.factor
                );
            }
        }
    }

    #[test]
    #[ignore = "performance probe"]
    fn vibration_filter_perf_overhead() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: base.chromosomes.clone(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 10000;
        let mut sim = Simulation::new(config);
        let timed = |sim: &mut Simulation| -> f64 {
            let start = std::time::Instant::now();
            for _ in 0..10 {
                sim.fixed_step();
            }
            start.elapsed().as_secs_f64() * 1000.0 / 10.0
        };
        // Interleave off/on blocks on the same simulation and alternate their
        // order so frequency drift and Rayon scheduling affect both equally.
        let mut off_samples = Vec::new();
        let mut on_samples = Vec::new();
        let mut deltas = Vec::new();
        for round in 0..9 {
            let mut measure_off = |sim: &mut Simulation| {
                sim.pause.vibration_filter_enabled = false;
                for _ in 0..5 {
                    sim.fixed_step();
                }
                off_samples.push(timed(sim));
            };
            let mut measure_on = |sim: &mut Simulation| {
                sim.pause.vibration_filter_enabled = true;
                // Tracker warm-up is 25 steps; run 30 so every on sample
                // measures the steady-state post-warm-up path.
                for _ in 0..30 {
                    sim.fixed_step();
                }
                on_samples.push(timed(sim));
            };
            if round % 2 == 0 {
                measure_off(&mut sim);
                measure_on(&mut sim);
            } else {
                measure_on(&mut sim);
                measure_off(&mut sim);
            }
            let off = *off_samples.last().unwrap();
            let on = *on_samples.last().unwrap();
            deltas.push(on - off);
        }
        off_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        on_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let off = off_samples[off_samples.len() / 2];
        let on = on_samples[on_samples.len() / 2];
        let median_delta = deltas[deltas.len() / 2];
        println!(
            "10k step medians: filter off {off:.3} ms, on {on:.3} ms, paired delta {median_delta:+.3} ms/step"
        );
        println!(
            "deltas: {}",
            deltas
                .iter()
                .map(|d| format!("{d:+.3}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        // Guardrail: <= 0.05 ms/step. Scheduling noise is a few hundredths of
        // a millisecond, so allow a little headroom while still catching a
        // real regression.
        assert!(
            median_delta <= 0.08,
            "vibration overhead {median_delta:.3} ms/step exceeds 0.08"
        );
    }

    #[test]
    #[ignore = "performance probe"]
    fn perf_generation_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: base.chromosomes.clone(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 10000;
        let mut sim = Simulation::new(config);
        for _ in 0..3 {
            let generation = sim.generation;
            let start = std::time::Instant::now();
            while sim.generation == generation {
                sim.fixed_step();
            }
            println!(
                "generation {generation} -> {generation} wall {:?}",
                start.elapsed()
            );
        }
    }

    #[test]
    #[ignore = "recording determinism check"]
    fn winner_replay_matches_live_recording() {
        let Some(mut config) = frogger_config() else {
            return;
        };
        config.settings.population_size = 8;
        config.start_generation = 1;
        let mut sim = Simulation::new(config);
        let seconds = sim.settings.simulation_time.clamp(0, 10);
        for c in &mut sim.creatures {
            c.recorder = Recorder::new(seconds, sim.design.joints.len(), sim.design.muscles.len());
        }
        let generation = sim.generation;
        while sim.generation == generation {
            let before = sim.generation;
            sim.fixed_step();
            if sim.generation == before {
                sim.record_clock += FIXED_DT;
                sim.record_due_samples();
            }
        }
        let expected = sim.best_recording.as_ref().unwrap().movement.clone();
        let chromosome = sim.best_creatures.last().unwrap().as_ref().unwrap().chromosome.clone();
        let actual = sim.replay_recording(
            &chromosome,
            NetworkMode::from_settings(&sim.network_settings),
        );
        assert_eq!(expected.timestamps, actual.timestamps);
        assert_eq!(expected.joint_positions, actual.joint_positions);
        assert_eq!(expected.muscle_forces, actual.muscle_forces);
        println!(
            "replay matched: {} samples, {} joints, {} muscles",
            expected.timestamps.len(),
            expected.joint_positions.len(),
            expected.muscle_forces.len()
        );
    }

    #[test]
    #[ignore = "performance probe"]
    fn perf_scaling_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        for population in [100usize, 1000, 2000, 5000, 10000] {
            let mut config = SimulationConfig {
                design: base.design.clone(),
                scene: base.scene.clone(),
                settings: base.settings,
                network_settings: base.network_settings.clone(),
                chromosomes: base.chromosomes.clone(),
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            config.settings.population_size = population as i32;
            let t0 = std::time::Instant::now();
            let mut sim = Simulation::new(config);
            let spawn = t0.elapsed();
            let t1 = std::time::Instant::now();
            for _ in 0..50 {
                sim.fixed_step();
            }
            let steps = t1.elapsed();
            println!(
                "population {:5} spawn {:8.3?} 50 steps {:8.3?} ({:.2} ms/step)",
                population,
                spawn,
                steps,
                steps.as_secs_f64() * 1000.0 / 50.0
            );
        }
    }

    #[test]
    #[ignore = "performance probe"]
    fn perf_phase_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: base.chromosomes.clone(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 10000;
        let mut sim = Simulation::new(config);
        let sample = &sim.creatures[0];
        println!(
            "per creature: bodies {} hinges {} springs {} joints {} bones {} muscles {} boxes {} trigger_targets {}",
            sample.world.bodies.len(),
            sample.world.hinges.len(),
            sample.world.springs.len(),
            sample.runtime.joints.len(),
            sample.runtime.bones.len(),
            sample.runtime.muscles.len(),
            sample.world.boxes.len(),
            sample.world.trigger_targets().len(),
        );
        let mut phase = [0f64; 5];
        let iterations = 30;
        for _ in 0..iterations {
            let t = std::time::Instant::now();
            sim.creatures.par_iter_mut().for_each(|c| {
                c.brain.update(&mut c.runtime, &c.world);
            });
            phase[0] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            sim.creatures.par_iter_mut().for_each(|c| {
                c.runtime.apply_muscle_forces(&mut c.world);
                c.runtime.apply_wing_forces(&mut c.world);
            });
            phase[1] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            sim.creatures.par_iter_mut().for_each(|c| {
                c.world.step(FIXED_DT);
            });
            phase[2] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            sim.creatures.par_iter_mut().for_each(|c| {
                c.runtime.update_triggers(&c.world);
            });
            phase[3] += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            sim.creatures.par_iter_mut().for_each(|c| {
                c.runtime.update_penalties();
            });
            phase[4] += t.elapsed().as_secs_f64();
        }
        let n = iterations as f64;
        let names = ["brain", "muscles", "world.step", "triggers", "penalties"];
        for (name, seconds) in names.iter().zip(phase) {
            println!("{name:12} {:8.3} ms/step", seconds * 1000.0 / n);
        }
        println!("total        {:8.3} ms/step", phase.iter().sum::<f64>() * 1000.0 / n);
    }

    #[test]
    #[ignore = "performance probe"]
    fn perf_world_phase_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        let mut config = SimulationConfig {
            design: base.design.clone(),
            scene: base.scene.clone(),
            settings: base.settings,
            network_settings: base.network_settings.clone(),
            chromosomes: base.chromosomes.clone(),
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        config.settings.population_size = 10000;
        let mut sim = Simulation::new(config);
        for c in &mut sim.creatures {
            c.world.profile = true;
        }
        let iterations = 30;
        let t = std::time::Instant::now();
        for _ in 0..iterations {
            sim.creatures.par_iter_mut().for_each(|c| {
                c.world.step(FIXED_DT);
            });
        }
        let wall = t.elapsed().as_secs_f64();
        let mut sums = [0f64; 7];
        let mut contacts = 0usize;
        for c in &sim.creatures {
            for (sum, value) in sums.iter_mut().zip(c.world.profile_times) {
                *sum += value;
            }
            contacts += c.world.contact_snapshot().len();
        }
        let n = iterations as f64;
        let total: f64 = sums.iter().sum();
        let names = [
            "forces",
            "detect (initial)",
            "solver prep",
            "velocity solver",
            "integrate",
            "hinge corrections",
            "contact corrections",
        ];
        println!(
            "wall {:8.3} ms/step; cpu {:8.3} ms/step; contacts/creature {:.2}",
            wall * 1000.0 / n,
            total * 1000.0 / n,
            contacts as f64 / sim.creatures.len() as f64
        );
        for (name, seconds) in names.iter().zip(sums) {
            println!(
                "{name:20} {:8.3} ms/step-cpu ({:5.1}%)",
                seconds * 1000.0 / n,
                seconds / total * 100.0
            );
        }
    }

    #[test]
    fn loaded_population_matches_save() {
        let Some(config) = frogger_config() else {
            return;
        };
        let expected = config.chromosomes.len();
        let sim = Simulation::new(config);
        assert_eq!(sim.creatures.len(), expected);
        assert_eq!(sim.generation, 40);
        assert!(sim.creatures.iter().all(|c| !c.chromosome.is_empty()));
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn zeroforce_spring_tuning() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/ZEROFORCE.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let candidates: &[(crate::creature_runtime::SpringModel, f32, f32)] = &[
            (crate::creature_runtime::SpringModel::CentersRestInitial, 500.0, 25.0),
            (crate::creature_runtime::SpringModel::CentersRestInitial, 1000.0, 50.0),
            (crate::creature_runtime::SpringModel::CentersRestInitial, 2000.0, 100.0),
            (crate::creature_runtime::SpringModel::CentersRestInitial, 4000.0, 200.0),
            (crate::creature_runtime::SpringModel::CentersRestInitial, 8000.0, 400.0),
            (crate::creature_runtime::SpringModel::ManualCoincide, 100.0, 5.0),
            (crate::creature_runtime::SpringModel::ManualCoincide, 300.0, 15.0),
            (crate::creature_runtime::SpringModel::ManualCoincide, 1000.0, 50.0),
        ];
        for &(model, k, d) in candidates {
            let mut world = crate::physics::PhysicsWorld::new(-50.0);
            crate::creature_runtime::add_running_ground(&mut world);
            let mut creature = crate::creature_runtime::CreatureRuntime::build(
                &mut world,
                &g.design,
                true,
                g.scene.drop_height,
                false,
                model,
            );
            for s in world.springs.iter_mut() {
                s.spring = k;
                s.damper = d;
            }
            let mut brain = crate::brain::UniversalBrain::new(
                &g.design,
                &g.network_settings,
                Some(&vec![0.0f32; 130]),
            );
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut max = 0.0f32;
            let mut count = 0usize;
            for _ in 0..500 {
                creature.apply_muscle_forces(&mut world);
                creature.apply_wing_forces(&mut world);
                world.step(dt);
                brain.update(&mut creature, &world);
                creature.update_triggers(&world);
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= world.time + dt * 0.5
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
            println!(
                "{:?} k {:.0} d {:.0} mean {:.4} max {:.4}",
                model,
                k,
                d,
                sum / count.max(1) as f32,
                max
            );
        }
    }

    fn load_gallery(path: &str) -> crate::data::gallery::GalleryRecording {
        let bytes = std::fs::read(path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap()
    }

    /// Sweep the effective contact friction against the two passive/active
    /// recordings that do not depend on aliased brain output timing.
    #[test]
    #[ignore = "calibration against the reference recordings"]
    fn friction_joint_probe() {
        let p4 = load_gallery("extracted/reference/saves/PHYSTEST4.evolutiongallery");
        let z = load_gallery("extracted/reference/saves/ZEROFORCE.evolutiongallery");
        let p4_last = p4.movement.sample_count() - 1;
        let z_last = z.movement.sample_count() - 1;
        let rec_p4 = (
            p4.movement.joint_positions[2][p4_last].x - p4.movement.joint_positions[0][p4_last].x,
            p4.movement.joint_positions[1][p4_last].y,
        );
        let rec_z = (
            z.movement.joint_positions[2][z_last].x - z.movement.joint_positions[0][z_last].x,
            z.movement.joint_positions[1][z_last].y,
        );
        println!("recorded p4 width {:.3} center_y {:.3}; zero width {:.3} center_y {:.3}", rec_p4.0, rec_p4.1, rec_z.0, rec_z.1);
        for mu in [0.35f32, 0.4, 0.45, 0.48, 0.5, 0.52, 0.55, 0.6] {
            // Passive V (PHYSTEST4, ManualCoincide).
            let mut world = PhysicsWorld::new(-50.0);
            add_running_ground(&mut world);
            world.friction = mu;
            let mut creature = CreatureRuntime::build(
                &mut world,
                &p4.design,
                true,
                p4.scene.drop_height,
                false,
                SpringModel::ManualCoincide,
            );
            let dt = 0.02f32;
            let samples = p4.movement.sample_count();
            let mut cs = 0usize;
            let (mut sum, mut count) = (0.0f32, 0usize);
            for tick in 0..500 {
                let t = (tick + 1) as f32 * dt;
                for m in creature.muscles.iter_mut() {
                    m.action = crate::creature_runtime::MuscleAction::Contract;
                    m.current_force = 0.01;
                }
                creature.apply_muscle_forces(&mut world);
                creature.apply_wing_forces(&mut world);
                world.step(dt);
                creature.update_triggers(&world);
                while cs < samples && p4.movement.timestamps[cs] <= t + dt * 0.5 {
                    let mut err = 0.0;
                    for i in 0..3 {
                        err += world.bodies[creature.joints[i].body]
                            .pos
                            .distance(p4.movement.joint_positions[i][cs]);
                    }
                    sum += err / 3.0;
                    count += 1;
                    cs += 1;
                }
            }
            let a = world.bodies[creature.joints[0].body].pos;
            let b = world.bodies[creature.joints[1].body].pos;
            let c = world.bodies[creature.joints[2].body].pos;
            let p4_mean = sum / count.max(1) as f32;
            let p4_w = c.x - a.x;
            let p4_y = b.y;
            let p4_final = (p4_w - rec_p4.0).abs() + (p4_y - rec_p4.1).abs();

            // Active ZEROFORCE, CentersRestInitial.
            let data = crate::codec::load_simulation_file(
                std::path::Path::new("extracted/reference/saves/EvolutionSaves/ZEROFORCE.evol"),
                true,
            )
            .unwrap();
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: z.design.clone(),
                scene: z.scene.clone(),
                settings,
                network_settings: z.network_settings.clone(),
                chromosomes: vec![vec![0.0; 130]],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new_with_spring(config, SpringModel::CentersRestInitial);
            for creature in &mut sim.creatures {
                creature.world.friction = mu;
            }
            let zsamples = z.movement.sample_count();
            let mut cs = 0usize;
            let (mut zsum, mut zcount) = (0.0f32, 0usize);
            for _ in 0..500 {
                sim.fixed_step();
                while cs < zsamples && z.movement.timestamps[cs] <= sim.time + dt * 0.5 {
                    let c = &sim.creatures[0];
                    let mut err = 0.0;
                    for i in 0..3 {
                        err += c.world.bodies[c.runtime.joints[i].body]
                            .pos
                            .distance(z.movement.joint_positions[i][cs]);
                    }
                    zsum += err / 3.0;
                    zcount += 1;
                    cs += 1;
                }
            }
            let c = &sim.creatures[0];
            let a = c.world.bodies[c.runtime.joints[0].body].pos;
            let b = c.world.bodies[c.runtime.joints[1].body].pos;
            let cc = c.world.bodies[c.runtime.joints[2].body].pos;
            let zmean = zsum / zcount.max(1) as f32;
            let z_w = cc.x - a.x;
            let z_y = b.y;
            let zfinal = (z_w - rec_z.0).abs() + (z_y - rec_z.1).abs();
            println!(
                "mu {:.2}: p4 mean {:.4} final {:.3} (w {:.3} y {:.3}) | zero mean {:.4} final {:.3} (w {:.3} y {:.3}) | sum {:.4}",
                mu, p4_mean, p4_final, p4_w, p4_y, zmean, zfinal, z_w, z_y, p4_mean + zmean + p4_final + zfinal
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn zeroforce_schedule_dump() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/ZEROFORCE.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        for s in 0..12 {
            println!(
                "s{:>2} t {:.4} step_floor {:>2} step_round {:>2} f {:>8.3} j0 ({:.3},{:.3}) j1 ({:.3},{:.3})",
                s,
                g.movement.timestamps[s],
                (g.movement.timestamps[s] / 0.02).floor() as i32,
                (g.movement.timestamps[s] / 0.02).round() as i32,
                g.movement.muscle_forces[0][s],
                g.movement.joint_positions[0][s].x,
                g.movement.joint_positions[0][s].y,
                g.movement.joint_positions[1][s].x,
                g.movement.joint_positions[1][s].y,
            );
        }
        // Our brain-call force sequence with the current schedule.
        let save_path = std::path::Path::new("extracted/reference/saves/EvolutionSaves/ZEROFORCE.evol");
        let data = crate::codec::load_simulation_file(save_path, true).unwrap();
        let mut settings = data.settings.clone();
        settings.population_size = 1;
        settings.simulation_time = 1000;
        let config = SimulationConfig {
            design: g.design.clone(),
            scene: g.scene.clone(),
            settings,
            network_settings: g.network_settings.clone(),
            chromosomes: vec![vec![0.0; 130]],
            best_creatures: Vec::new(),
            start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
        };
        let mut sim = Simulation::new(config);
        for step in 0..8 {
            sim.fixed_step();
            let c = &sim.creatures[0];
            let f = c.runtime.muscles[0].current_force
                * if c.runtime.muscles[0].action == crate::creature_runtime::MuscleAction::Expand { -1.0 } else { 1.0 };
            let pose: Vec<_> = c.runtime.joints.iter().map(|j| {
                let p = c.world.bodies[j.body].pos;
                ((p.x * 1000.0).round() / 1000.0, (p.y * 1000.0).round() / 1000.0)
            }).collect();
            println!("step {} t {:.3} brainforce {:>8.3} pose {:?}", step + 1, sim.time, f, pose);
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn zeroforce_replay() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/ZEROFORCE.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/EvolutionSaves/ZEROFORCE.evol");
        let data = crate::codec::load_simulation_file(save_path, true).unwrap();
        let rec_last: Vec<(f32, f32)> = (0..g.movement.joint_positions.len())
            .map(|i| {
                let p = g.movement.joint_positions[i][299];
                ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
            })
            .collect();
        println!("recorded s299 {:?} force {:?}", rec_last, g.movement.muscle_forces.iter().map(|f| f[299]).collect::<Vec<_>>());
        for model in [
            crate::creature_runtime::SpringModel::None,
            crate::creature_runtime::SpringModel::CentersRestInitial,
            crate::creature_runtime::SpringModel::CentersRestZero,
            crate::creature_runtime::SpringModel::ManualCoincide,
            crate::creature_runtime::SpringModel::ManualCoincideScaled,
            crate::creature_runtime::SpringModel::ManualRestInitial,
            crate::creature_runtime::SpringModel::HardCoincide,
        ] {
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: g.design.clone(),
                scene: g.scene.clone(),
                settings,
                network_settings: g.network_settings.clone(),
                chromosomes: vec![vec![0.0; 130]],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new_with_spring(config, model);
            let dt = 0.02f32;
            let samples = g.movement.sample_count();
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut max = 0.0f32;
            let mut count = 0usize;
            for _ in 0..500 {
                sim.fixed_step();
                while compare_sample < samples
                    && g.movement.timestamps[compare_sample] <= sim.time + dt * 0.5
                {
                    let c = &sim.creatures[0];
                    let mut err = 0.0f32;
                    for i in 0..c.runtime.joints.len().min(g.movement.joint_positions.len()) {
                        let p = c.world.bodies[c.runtime.joints[i].body].pos;
                        err += p.distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= c.runtime.joints.len().max(1) as f32;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    if compare_sample <= 10 || [20usize, 50, 100, 150, 299].contains(&compare_sample) {
                        let c = &sim.creatures[0];
                        let mut pose = Vec::new();
                        for j in &c.runtime.joints {
                            let p = c.world.bodies[j.body].pos;
                            pose.push(((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0));
                        }
                        let force = c.runtime.muscles[0].current_force
                            * if c.runtime.muscles[0].action == crate::creature_runtime::MuscleAction::Expand { -1.0 } else { 1.0 };
                        println!(
                            "{:?} s{:>3} pose {:?} force {:.2} err {:.3}",
                            model, compare_sample, pose, force, err
                        );
                    }
                    compare_sample += 1;
                }
            }
            let c = &sim.creatures[0];
            let final_pose: Vec<(f32, f32)> = c
                .runtime
                .joints
                .iter()
                .map(|j| {
                    let p = c.world.bodies[j.body].pos;
                    ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                })
                .collect();
            println!(
                "{:?} final x {:.3} y {:.3} mean {:.4} max {:.4} pose {:?}",
                model,
                c.runtime.get_x_position(&c.world),
                c.runtime.get_y_position(&c.world),
                sum / count.max(1) as f32,
                max,
                final_pose
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_design_brain_probe() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let Some(data) = crate::codec::load_simulation_file(save_path, true) else {
            return;
        };
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        for mode in ["design", "design_shifted"] {
            let mut world = PhysicsWorld::new(-50.0);
            crate::creature_runtime::add_running_ground(&mut world);
            let mut creature = crate::creature_runtime::CreatureRuntime::build(
                &mut world,
                &g.design,
                false,
                g.scene.drop_height,
                false,
                crate::creature_runtime::SpringModel::CentersRestInitial,
            );
            if mode == "design_shifted" {
                let shift = creature.calculate_spawn_shift(&mut world, &g.design, g.scene.drop_height, false);
                creature.apply_shift(&mut world, shift);
            }
            creature.update_triggers(&world);
            let mut brain = crate::brain::UniversalBrain::new(&g.design, &g.network_settings, Some(&best.chromosome));
            brain.update_inputs(&creature, &world);
            let inputs = brain.network.inputs.clone();
            let out = brain.network.calculate_outputs();
            let signed: Vec<f32> = creature
                .muscles
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let v = 2.0 * out[i] - 1.0;
                    let mag = v.abs().min(1.0) * m.strength;
                    if v < 0.0 { mag } else { -mag }
                })
                .collect();
            println!(
                "{mode} inputs {:?}\n  outputs {:?}\n  signed {:?}\n  rec s1 {:?}",
                inputs.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                out.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                signed.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
                g.movement
                    .muscle_forces
                    .iter()
                    .map(|f| (f[1] * 10.0).round() / 10.0)
                    .collect::<Vec<_>>()
            );
        }
        // Interpolate the design/spawn inputs to see whether the recorded first
        // force corresponds to a partially-shifted pose.
        for i in 0..=10 {
            let lambda = i as f32 / 10.0;
            let mut net = crate::brain::FeedForwardNetwork::new(11, 6, &g.network_settings, Some(&best.chromosome));
            net.inputs[0] = 5.766_f32 * (1.0 - lambda) + 0.5 * lambda;
            net.inputs[2] = 12.128_f32 * (1.0 - lambda) + 4.68 * lambda;
            net.inputs[3] = net.inputs[2];
            net.inputs[10] = 0.01677;
            let out = net.calculate_outputs();
            let signed: Vec<f32> = g
                .design
                .muscles
                .iter()
                .enumerate()
                .map(|(k, m)| {
                    let v = 2.0 * out[k] - 1.0;
                    let mag = v.abs().min(1.0) * m.strength;
                    if v < 0.0 { mag } else { -mag }
                })
                .collect();
            println!(
                "lambda {:.1} signed {:?}",
                lambda,
                signed.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_spawn_brain_probe() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let Some(data) = crate::codec::load_simulation_file(save_path, true) else {
            return;
        };
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        let mut world = PhysicsWorld::new(-50.0);
        crate::creature_runtime::add_running_ground(&mut world);
        let mut creature = crate::creature_runtime::CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            crate::creature_runtime::SpringModel::ManualCoincide,
        );
        for (i, j) in creature.joints.iter().enumerate() {
            world.bodies[j.body].pos = g.movement.joint_positions[i][0];
            world.bodies[j.body].vel = Vec2::ZERO;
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
        let mut brain = crate::brain::UniversalBrain::new(&g.design, &g.network_settings, Some(&best.chromosome));
        for sample in 0..12usize {
            if sample > 0 {
                let t0 = g.movement.timestamps[sample - 1];
                let t2 = g.movement.timestamps[sample + 1];
                for (i, j) in creature.joints.iter().enumerate() {
                    let p0 = g.movement.joint_positions[i][sample - 1];
                    let p1 = g.movement.joint_positions[i][sample];
                    let p2 = g.movement.joint_positions[i][sample + 1];
                    let b = &mut world.bodies[j.body];
                    b.pos = p1;
                    b.vel = (p2 - p0) / (t2 - t0);
                    if sample == 0 {
                        b.vel = Vec2::ZERO;
                    }
                }
                for bone in &creature.bones {
                    let i0 = bone.start_joint;
                    let i1 = bone.end_joint;
                    let p0a = g.movement.joint_positions[i0][sample - 1];
                    let p0b = g.movement.joint_positions[i1][sample - 1];
                    let p1a = g.movement.joint_positions[i0][sample];
                    let p1b = g.movement.joint_positions[i1][sample];
                    let d0 = p0b - p0a;
                    let d1 = p1b - p1a;
                    let a0 = f32::atan2(-d0.x, d0.y);
                    let a1 = f32::atan2(-d1.x, d1.y);
                    let dt = g.movement.timestamps[sample] - g.movement.timestamps[sample - 1];
                    let b = &mut world.bodies[bone.body];
                    b.pos = (p1a + p1b) * 0.5;
                    b.angle = a1;
                    b.ang_vel = angle_delta(a1, a0) / dt;
                }
                creature.update_triggers(&world);
            }
            brain.update_inputs(&creature, &world);
            let inputs = brain.network.inputs.clone();
            let out = brain.network.calculate_outputs();
            let signed: Vec<f32> = creature
                .muscles
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let v = 2.0 * out[i] - 1.0;
                    let mag = v.abs().min(1.0) * m.strength;
                    if v < 0.0 { mag } else { -mag }
                })
                .collect();
            println!(
                "call {sample} inputs {:?}\n  outputs {:?}\n  signed {:?}\n  rec next {:?}",
                inputs.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                out.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                signed.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
                g.movement
                    .muscle_forces
                    .iter()
                    .map(|f| (f[sample + 1] * 10.0).round() / 10.0)
                    .collect::<Vec<_>>()
            );
            if let Some(last) = out.last() {
                let angle = last * 2.0 * std::f32::consts::PI;
                brain.custom_raycast_angle = 0.1 * angle + 0.9 * brain.custom_raycast_angle;
            }
        }
    }

    fn angle_delta(a: f32, b: f32) -> f32 {
        let mut d = a - b;
        while d > std::f32::consts::PI {
            d -= 2.0 * std::f32::consts::PI;
        }
        while d < -std::f32::consts::PI {
            d += 2.0 * std::f32::consts::PI;
        }
        d
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_model_sweep() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let Some(data) = crate::codec::load_simulation_file(save_path, true) else {
            return;
        };
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        let samples = g.movement.sample_count();
        for model in [
            crate::creature_runtime::SpringModel::None,
            crate::creature_runtime::SpringModel::CentersRestInitial,
            crate::creature_runtime::SpringModel::CentersRestZero,
            crate::creature_runtime::SpringModel::ManualCoincide,
            crate::creature_runtime::SpringModel::ManualCoincideScaled,
            crate::creature_runtime::SpringModel::ManualRestInitial,
            crate::creature_runtime::SpringModel::ManualRestInitialScaled,
        ] {
            for force_scale in [1.0f32, 1.5, 2.0, 3.0] {
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: g.design.clone(),
                scene: g.scene.clone(),
                settings,
                network_settings: g.network_settings.clone(),
                chromosomes: vec![best.chromosome.clone()],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new_with_spring(config, model);
            sim.muscle_force_scale = force_scale;
            let dt = 0.02f32;
            let mut compare_sample = 0usize;
            let (mut sum, mut max, mut count) = (0.0f32, 0.0f32, 0usize);
            let mut first_force = None;
            let mut force_err_05 = 0.0f32;
            let mut early_err = 0.0f32;
            let mut early_count = 0usize;
            let mut early_detail = Vec::new();
            for _ in 0..500 {
                let t = sim.time;
                while compare_sample < samples && g.movement.timestamps[compare_sample] < t + dt {
                    let c = &sim.creatures[0];
                    let mut err = 0.0f32;
                    for i in 0..c.runtime.joints.len().min(g.movement.joint_positions.len()) {
                        let p = c.world.bodies[c.runtime.joints[i].body].pos;
                        err += p.distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= c.runtime.joints.len().max(1) as f32;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    if compare_sample == 1 {
                        first_force = Some(
                            c.runtime
                                .muscles
                                .iter()
                                .map(|m| {
                                    let f = if m.action == crate::creature_runtime::MuscleAction::Expand {
                                        -m.current_force
                                    } else {
                                        m.current_force
                                    };
                                    (f * 10.0).round() / 10.0
                                })
                                .collect::<Vec<_>>(),
                        );
                    }
                    if (2..=15).contains(&compare_sample) {
                        for (i, m) in c.runtime.muscles.iter().enumerate() {
                            let f = if m.action == crate::creature_runtime::MuscleAction::Expand {
                                -m.current_force
                            } else {
                                m.current_force
                            };
                            force_err_05 += (f - g.movement.muscle_forces[i][compare_sample]).abs();
                        }
                    }
                    if (1..=8).contains(&compare_sample) {
                        early_err += err;
                        early_count += 1;
                        let pose = c
                            .runtime
                            .joints
                            .iter()
                            .map(|j| {
                                let p = c.world.bodies[j.body].pos;
                                ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                            })
                            .collect::<Vec<_>>();
                        let force = c
                            .runtime
                            .muscles
                            .iter()
                            .map(|m| {
                                let f = if m.action == crate::creature_runtime::MuscleAction::Expand {
                                    -m.current_force
                                } else {
                                    m.current_force
                                };
                                (f * 10.0).round() / 10.0
                            })
                            .collect::<Vec<_>>();
                        early_detail.push((compare_sample, err, pose, force));
                    }
                    compare_sample += 1;
                }
                sim.fixed_step();
            }
            let c = &sim.creatures[0];
            println!(
                "gallery weight {:.3} x {:.3} y {:.3} jump {:.3} speed {:.3} time {} bones {} joints {} inverted {:?} legacy {:?}",
                g.stats.weight,
                g.stats.horizontal_distance_travelled,
                g.stats.vertical_distance_travelled,
                g.stats.max_jumping_height,
                g.stats.average_speed,
                g.stats.simulation_time,
                g.design.bones.len(),
                g.design.joints.len(),
                g.design.bones.iter().map(|b| b.inverted).collect::<Vec<_>>(),
                g.design.bones.iter().map(|b| b.legacy).collect::<Vec<_>>()
            );
            let c0 = &sim.creatures[0];
            let masses: Vec<f32> = c0
                .runtime
                .bones
                .iter()
                .map(|b| c0.world.bodies[b.body].mass)
                .collect();
            let joint_masses: Vec<f32> = c0
                .runtime
                .joints
                .iter()
                .map(|j| c0.world.bodies[j.body].mass)
                .collect();
            println!("bone masses {masses:?} joint masses {joint_masses:?}");
            println!(
                "recorded s1 {:?} s2 {:?} s4 {:?}",
                g.movement.muscle_forces.iter().map(|f| f[1]).collect::<Vec<_>>(),
                g.movement.muscle_forces.iter().map(|f| f[2]).collect::<Vec<_>>(),
                g.movement.muscle_forces.iter().map(|f| f[4]).collect::<Vec<_>>()
            );
            println!(
                "{:?} k {:.1} final ({:.2},{:.2}) mean {:.3} max {:.3} f05 {:.0} first {:?} early {:.3}",
                model,
                force_scale,
                c.runtime.get_x_position(&c.world),
                c.runtime.get_y_position(&c.world),
                sum / count.max(1) as f32,
                max,
                force_err_05,
                first_force,
                early_err / early_count.max(1) as f32
            );
            if force_scale == 1.0 {
                for (s, err, pose, force) in early_detail {
                    println!("  {model:?} s{s} err {err:.3} pose {pose:?} force {force:?}");
                }
            }
            }
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_gen61_replay() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let Some(data) = crate::codec::load_simulation_file(save_path, true) else {
            println!("missing replay save");
            return;
        };
        // Pick the stored best whose recorded x matches this gallery.
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        println!(
            "gallery x {:.4} y {:.4}; picked chromosome x {:.4} gene0 {:.5}",
            g.stats.horizontal_distance_travelled,
            g.stats.vertical_distance_travelled,
            best.stats.horizontal_distance_travelled,
            best.chromosome[0]
        );
        let mut settings = data.settings.clone();
        settings.population_size = 1;
        settings.simulation_time = 1000;
        let config = SimulationConfig {
            design: g.design.clone(),
            scene: g.scene.clone(),
            settings,
            network_settings: g.network_settings.clone(),
            chromosomes: vec![best.chromosome.clone()],
            best_creatures: Vec::new(),
            start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
        };
        let mut sim = Simulation::new(config);
        println!(
            "gallery y {:.4} fit {:.6}; picked y {:.4} fit {:.6}",
            g.stats.vertical_distance_travelled,
            g.stats.fitness,
            best.stats.vertical_distance_travelled,
            best.stats.fitness
        );
        let dt = 0.02f32;
        let samples = g.movement.sample_count();
        let mut compare_sample = 0usize;
        let mut sum = 0.0f32;
        let mut max = 0.0f32;
        let mut count = 0usize;
        let mut reported = 1usize;
        for step in 0..500 {
            let t = sim.time;
            // A recorded sample at time ts reflects the latest fixed step whose
            // state is visible during [t, t+dt). Compare before advancing.
            while compare_sample < samples && g.movement.timestamps[compare_sample] < t + dt {
                let c = &sim.creatures[0];
                let mut err = 0.0f32;
                for i in 0..c.runtime.joints.len().min(g.movement.joint_positions.len()) {
                    let p = c.world.bodies[c.runtime.joints[i].body].pos;
                    err += p.distance(g.movement.joint_positions[i][compare_sample]);
                }
                err /= c.runtime.joints.len().max(1) as f32;
                sum += err;
                max = max.max(err);
                count += 1;
                if compare_sample <= 12
                    || [20usize, 50, 100, 150, 200, 299].contains(&compare_sample)
                {
                    let c = &sim.creatures[0];
                    let x = c.runtime.get_x_position(&c.world);
                    let y = c.runtime.get_y_position(&c.world);
                    let rec_x: f32 = g
                        .movement
                        .joint_positions
                        .iter()
                        .map(|j| j[compare_sample].x)
                        .sum::<f32>()
                        / g.movement.joint_positions.len().max(1) as f32;
                    let rec_y: f32 = g
                        .movement
                        .joint_positions
                        .iter()
                        .map(|j| j[compare_sample].y)
                        .sum::<f32>()
                        / g.movement.joint_positions.len().max(1) as f32;
                    let sim_forces: Vec<f32> = c
                        .runtime
                        .muscles
                        .iter()
                        .map(|m| {
                            if m.action == crate::creature_runtime::MuscleAction::Expand {
                                -m.current_force
                            } else {
                                m.current_force
                            }
                        })
                        .collect();
                    if compare_sample == 299 {
                        let sim_pose = c
                            .runtime
                            .joints
                            .iter()
                            .map(|j| {
                                let p = c.world.bodies[j.body].pos;
                                ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                            })
                            .collect::<Vec<_>>();
                        let rec_pose = (0..g.movement.joint_positions.len())
                            .map(|i| {
                                let p = g.movement.joint_positions[i][compare_sample];
                                ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                            })
                            .collect::<Vec<_>>();
                        println!("final sim pose {sim_pose:?}\n      rec pose {rec_pose:?}");
                    }
                    println!(
                        "s{:>3} t {:.3} sim ({:.3},{:.3}) rec ({:.3},{:.3}) err {:.3}\n     poses sim {:?}\n           rec {:?}\n     simf {:?}\n     recf {:?}",
                        compare_sample,
                        t,
                        x,
                        y,
                        rec_x,
                        rec_y,
                        err,
                        c.runtime
                            .joints
                            .iter()
                            .map(|j| {
                                let p = c.world.bodies[j.body].pos;
                                ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                            })
                            .collect::<Vec<_>>(),
                        (0..g.movement.joint_positions.len())
                            .map(|i| {
                                let p = g.movement.joint_positions[i][compare_sample];
                                ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                            })
                            .collect::<Vec<_>>(),
                        sim_forces.iter().map(|f| (f * 10.0).round() / 10.0).collect::<Vec<_>>(),
                        g.movement
                            .muscle_forces
                            .iter()
                            .map(|f| (f[compare_sample] * 10.0).round() / 10.0)
                            .collect::<Vec<_>>()
                    );
                    reported += 1;
                }
                compare_sample += 1;
            }
            sim.fixed_step();
        }
        let c = &sim.creatures[0];
        println!(
            "final sim x {:.3} y {:.3} recorded x {:.3} y {:.3} mean err {:.4} max {:.4}",
            c.runtime.get_x_position(&c.world),
            c.runtime.get_y_position(&c.world),
            g.stats.horizontal_distance_travelled,
            g.stats.vertical_distance_travelled,
            sum / count.max(1) as f32,
            max
        );
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn dump_frogger_replay() {
        let path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let Some(data) = crate::codec::load_simulation_file(path, true) else {
            println!("missing replay save");
            return;
        };
        println!(
            "best len {} current {}",
            data.best_creatures.len(),
            data.current_chromosomes.len()
        );
        for (i, b) in data.best_creatures.iter().enumerate() {
            if let Some(b) = b {
                let mut hash = 0u64;
                for v in &b.chromosome {
                    hash = hash.wrapping_mul(1099511628211).wrapping_add(v.to_bits() as u64);
                }
                println!(
                    "best idx {} gene0 {:.5} stats x {:.4} y {:.4} fit {:.6} len {} hash {:x}",
                    i,
                    b.chromosome.first().copied().unwrap_or(0.0),
                    b.stats.horizontal_distance_travelled,
                    b.stats.vertical_distance_travelled,
                    b.stats.fitness,
                    b.chromosome.len(),
                    hash
                );
            }
        }
        for (i, c) in data.current_chromosomes.iter().enumerate() {
            println!(
                "current {} len {} gene0 {:.5}",
                i,
                c.len(),
                c.first().copied().unwrap_or(0.0)
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_trajectory() {
        let path = std::path::Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        let data = crate::codec::load_simulation_file(path, true).unwrap();
        let best = data.best_creatures.iter().rev().flatten().next().unwrap();
        let mut settings = data.settings.clone();
        settings.population_size = 1;
        settings.simulation_time = 1000;
        let config = SimulationConfig {
            design: data.creature_design.clone(),
            scene: data.scene_description.clone(),
            settings,
            network_settings: data.network_settings.clone(),
            chromosomes: vec![best.chromosome.clone()],
            best_creatures: Vec::new(),
            start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
        };
        let mut sim = Simulation::new(config);
        for step in 0..500 {
            sim.fixed_step();
            if step % 25 == 24 {
                let c = &sim.creatures[0];
                let x = c.runtime.get_x_position(&c.world);
                let y = c.runtime.get_y_position(&c.world);
                let forces: Vec<f32> = c
                    .runtime
                    .muscles
                    .iter()
                    .map(|m| {
                        if m.action == crate::creature_runtime::MuscleAction::Expand {
                            -m.current_force
                        } else {
                            m.current_force
                        }
                    })
                    .collect();
                println!(
                    "t {:5.2} x {:8.3} y {:6.3} dx {:8.3} forces {:?}",
                    (step + 1) as f32 * 0.02,
                    x,
                    y,
                    x - c.start_x,
                    forces.iter().map(|f| (f * 10.0).round() / 10.0).collect::<Vec<_>>()
                );
            }
        }
        println!("recorded final x {:.3}", best.stats.horizontal_distance_travelled);
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_spring_model_sweep() {
        let path = std::path::Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        let data = crate::codec::load_simulation_file(path, true).unwrap();
        let best = data.best_creatures.iter().rev().flatten().next().unwrap();
        for model in [
            crate::creature_runtime::SpringModel::None,
            crate::creature_runtime::SpringModel::CentersRestInitial,
            crate::creature_runtime::SpringModel::CentersRestZero,
            crate::creature_runtime::SpringModel::ManualCoincide,
            crate::creature_runtime::SpringModel::ManualCoincideScaled,
            crate::creature_runtime::SpringModel::ManualRestInitial,
            crate::creature_runtime::SpringModel::HardCoincide,
        ] {
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: data.creature_design.clone(),
                scene: data.scene_description.clone(),
                settings,
                network_settings: data.network_settings.clone(),
                chromosomes: vec![best.chromosome.clone()],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new_with_spring(config, model);
            for _ in 0..500 {
                sim.fixed_step();
            }
            let c = &sim.creatures[0];
            let x = c.runtime.get_x_position(&c.world);
            let y = c.runtime.get_y_position(&c.world);
            println!(
                "{:?}: final x {:.3} y {:.3} | recorded x {:.3} y {:.3}",
                model,
                x,
                y,
                best.stats.horizontal_distance_travelled,
                best.stats.vertical_distance_travelled
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_gen61_spring_models() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let data = crate::codec::load_simulation_file(save_path, true).unwrap();
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        println!(
            "design: {} joints, {} bones, {} muscles",
            g.design.joints.len(),
            g.design.bones.len(),
            g.design.muscles.len()
        );
        println!("physics: {:?}", g.scene.physics);
        println!("drop height {} structures {}", g.scene.drop_height, g.scene.structures.len());
        for j in &g.design.joints {
            print!("J{} w{} ({:.2},{:.2}) ", j.id, j.weight, j.position.x, j.position.y);
        }
        println!();
        for b in &g.design.bones {
            print!(
                "B{} w{} leg{} wing{} inv{} {}-{} ",
                b.id, b.weight, b.legacy, b.is_wing, b.inverted, b.start_joint_id, b.end_joint_id
            );
        }
        println!();
        for m in &g.design.muscles {
            print!("M{}-{} s{} e{} uid{} ", m.start_bone_id, m.end_bone_id, m.strength, m.can_expand, m.user_id);
        }
        println!();
        for s in (0..g.movement.sample_count()).step_by(10) {
            let rx: f32 = g.movement.joint_positions.iter().map(|j| j[s].x).sum::<f32>()
                / g.movement.joint_positions.len() as f32;
            let ry: f32 = g.movement.joint_positions.iter().map(|j| j[s].y).sum::<f32>()
                / g.movement.joint_positions.len() as f32;
            print!("s{} ({:.2},{:.2}) ", s, rx, ry);
        }
        println!();
        let samples = g.movement.sample_count();
        for model in [
            crate::creature_runtime::SpringModel::CentersRestInitial,
            crate::creature_runtime::SpringModel::ManualCoincide,
            crate::creature_runtime::SpringModel::HardCoincide,
        ] {
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: g.design.clone(),
                scene: g.scene.clone(),
                settings,
                network_settings: g.network_settings.clone(),
                chromosomes: vec![best.chromosome.clone()],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new_with_spring(config, model);
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut max = 0.0f32;
            let mut count = 0usize;
            for _ in 0..500 {
                let t = sim.time;
                while compare_sample < samples && g.movement.timestamps[compare_sample] < t + 0.02 {
                    let c = &sim.creatures[0];
                    let mut err = 0.0f32;
                    for i in 0..c.runtime.joints.len() {
                        err += c.world.bodies[c.runtime.joints[i].body]
                            .pos
                            .distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= c.runtime.joints.len().max(1) as f32;
                    sum += err;
                    max = max.max(err);
                    count += 1;
                    if [4usize, 7, 10, 20, 30].contains(&compare_sample) {
                        let c = &sim.creatures[0];
                        let mut per = Vec::new();
                        let mut hinge = 0.0f32;
                        for (i, j) in c.runtime.joints.iter().enumerate() {
                            let p = c.world.bodies[j.body].pos;
                            per.push(format!("{}:{:.2}/{:.2}", i, p.distance(g.movement.joint_positions[i][compare_sample]), p.x - g.movement.joint_positions[i][compare_sample].x));
                        }
                        for h in &c.world.hinges {
                            let p = c.world.bodies[h.a].world_point(h.ra);
                            let q = c.world.bodies[h.b].world_point(h.rb);
                            hinge = hinge.max(p.distance(q));
                        }
                        let mut spring = Vec::new();
                        for sp in &c.world.springs {
                            let p = c.world.bodies[sp.a].world_point(sp.ra);
                            let q = c.world.bodies[sp.b].world_point(sp.rb);
                            spring.push(format!("{:.2}", p.distance(q)));
                        }
                        println!(
                            "  {:?} s{} per {:?} maxhinge {:.3} springs {:?}",
                            model, compare_sample, per, hinge, spring
                        );
                        if model == crate::creature_runtime::SpringModel::ManualCoincide {
                            let sims: Vec<String> = c
                                .runtime
                                .joints
                                .iter()
                                .map(|j| {
                                    let p = c.world.bodies[j.body].pos;
                                    format!("({:.2},{:.2})", p.x, p.y)
                                })
                                .collect();
                            let recs: Vec<String> = (0..c.runtime.joints.len())
                                .map(|i| {
                                    let p = g.movement.joint_positions[i][compare_sample];
                                    format!("({:.2},{:.2})", p.x, p.y)
                                })
                                .collect();
                            println!("    sim {:?}\n    rec {:?}", sims, recs);
                        }
                    }
                    if [0usize, 10, 20, 30, 50, 100, 299].contains(&compare_sample) {
                        let x = c.runtime.get_x_position(&c.world);
                        let y = c.runtime.get_y_position(&c.world);
                        let rx: f32 = g.movement.joint_positions.iter().map(|j| j[compare_sample].x).sum::<f32>()
                            / g.movement.joint_positions.len() as f32;
                        let ry: f32 = g.movement.joint_positions.iter().map(|j| j[compare_sample].y).sum::<f32>()
                            / g.movement.joint_positions.len() as f32;
                        println!(
                            "{:?} s{:>3} t {:.2} sim ({:.2},{:.2}) rec ({:.2},{:.2}) err {:.2}",
                            model, compare_sample, t, x, y, rx, ry, err
                        );
                    }
                    compare_sample += 1;
                }
                sim.fixed_step();
            }
            let c = &sim.creatures[0];
            println!(
                "{:?} final ({:.2},{:.2}) mean {:.3} max {:.3}",
                model,
                c.runtime.get_x_position(&c.world),
                c.runtime.get_y_position(&c.world),
                sum / count.max(1) as f32,
                max
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_gen61_pose_probe() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let data = crate::codec::load_simulation_file(save_path, true).unwrap();
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        let mut settings = data.settings.clone();
        settings.population_size = 1;
        settings.simulation_time = 1000;
        let config = SimulationConfig {
            design: g.design.clone(),
            scene: g.scene.clone(),
            settings,
            network_settings: g.network_settings.clone(),
            chromosomes: vec![best.chromosome.clone()],
            best_creatures: Vec::new(),
            start_generation: 1,
            last_v2_simulated_generation: 0,
            save_path: None,
        };
        let mut sim = Simulation::new_with_spring(config, crate::creature_runtime::SpringModel::ManualCoincide);
        let mut sample = 1usize;
        for tick in 0..500 {
            sim.fixed_step();
            let t = (tick + 1) as f32 * 0.02;
            while sample < g.movement.sample_count() && g.movement.timestamps[sample] <= t + 0.01 {
                if [7usize, 10, 20, 30, 50, 100, 200, 299].contains(&sample) {
                    let c = &sim.creatures[0];
                    let sims: Vec<(f32, f32)> = c
                        .runtime
                        .joints
                        .iter()
                        .map(|j| {
                            let p = c.world.bodies[j.body].pos;
                            ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                        })
                        .collect();
                    let recs: Vec<(f32, f32)> = (0..c.runtime.joints.len())
                        .map(|i| {
                            let p = g.movement.joint_positions[i][sample];
                            ((p.x * 100.0).round() / 100.0, (p.y * 100.0).round() / 100.0)
                        })
                        .collect();
                    let mut err = 0.0;
                    for i in 0..c.runtime.joints.len() {
                        err += c.world.bodies[c.runtime.joints[i].body]
                            .pos
                            .distance(g.movement.joint_positions[i][sample]);
                    }
                    println!("s{} t {:.2} err {:.2}\n  sim {:?}\n  rec {:?}", sample, t, err / c.runtime.joints.len() as f32, sims, recs);
                }
                sample += 1;
            }
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn recorded_spring_separation() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let mut world = crate::physics::PhysicsWorld::new(-50.0);
        crate::creature_runtime::add_running_ground(&mut world);
        let creature = crate::creature_runtime::CreatureRuntime::build(
            &mut world,
            &g.design,
            true,
            g.scene.drop_height,
            false,
            crate::creature_runtime::SpringModel::ManualCoincide,
        );
        let spring_info: Vec<_> = world
            .springs
            .iter()
            .map(|s| (s.a, s.b, s.ra, s.rb))
            .collect();
        let bone_joints: Vec<(usize, usize)> = creature
            .bones
            .iter()
            .map(|b| (b.start_joint, b.end_joint))
            .collect();
        let mut body_bone = vec![0usize; world.bodies.len()];
        for (bi, b) in creature.bones.iter().enumerate() {
            body_bone[b.body] = bi;
        }
        let pose = |s: usize| -> Vec<(Vec2, f32)> {
            bone_joints
                .iter()
                .map(|&(si, ei)| {
                    let p0 = g.movement.joint_positions[si][s];
                    let p1 = g.movement.joint_positions[ei][s];
                    let d = p1 - p0;
                    let angle = if d.length() > 1e-6 { f32::atan2(-d.x, d.y) } else { 0.0 };
                    ((p0 + p1) * 0.5, angle)
                })
                .collect()
        };
        for s in [0usize, 4, 7, 10, 20, 30, 50, 100, 150, 200, 250, 299] {
            let poses = pose(s);
            let mut parts = Vec::new();
            for &(a, b, ra, rb) in &spring_info {
                let (pa, aa) = poses[body_bone[a]];
                let (pb, ab) = poses[body_bone[b]];
                let wa = pa + Vec2::new(aa.cos() * ra.x - aa.sin() * ra.y, aa.sin() * ra.x + aa.cos() * ra.y);
                let wb = pb + Vec2::new(ab.cos() * rb.x - ab.sin() * rb.y, ab.sin() * rb.x + ab.cos() * rb.y);
                parts.push(format!("{:.2}", wa.distance(wb)));
            }
            // Hinge error should be zero in the recording; bone lengths fixed.
            let lens: Vec<String> = bone_joints
                .iter()
                .map(|&(si, ei)| format!("{:.2}", g.movement.joint_positions[si][s].distance(g.movement.joint_positions[ei][s])))
                .collect();
            println!("s{:>3} springs {:?} bone lens {:?}", s, parts, lens);
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_gen61_solver_sweep() {
        let gallery_path = std::path::Path::new("extracted/reference/saves/FROGGER_GEN61.evolutiongallery");
        let bytes = std::fs::read(gallery_path).unwrap();
        let mut r = crate::data::binary::Reader::new(&bytes);
        let g = crate::data::gallery::GalleryRecording::decode_binary(&mut r).unwrap();
        let save_path = std::path::Path::new("extracted/reference/saves/FROGGER_REPLAY57.evol");
        let data = crate::codec::load_simulation_file(save_path, true).unwrap();
        let best = data
            .best_creatures
            .iter()
            .flatten()
            .min_by(|a, b| {
                (a.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled)
                    .abs()
                    .partial_cmp(&(b.stats.horizontal_distance_travelled - g.stats.horizontal_distance_travelled).abs())
                    .unwrap()
            })
            .unwrap();
        for (k, d) in [
            (1000.0f32, 50.0f32),
            (500.0, 25.0),
            (300.0, 15.0),
            (200.0, 10.0),
            (150.0, 7.5),
            (100.0, 5.0),
            (75.0, 3.75),
            (50.0, 2.5),
            (25.0, 1.25),
        ] {
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: g.design.clone(),
                scene: g.scene.clone(),
                settings,
                network_settings: g.network_settings.clone(),
                chromosomes: vec![best.chromosome.clone()],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new_with_spring(config, crate::creature_runtime::SpringModel::ManualCoincide);
            for c in &mut sim.creatures {
                for s in &mut c.world.springs {
                    s.spring = k;
                    s.damper = d;
                }
            }
            let mut compare_sample = 0usize;
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for _ in 0..500 {
                let t = sim.time;
                while compare_sample < g.movement.sample_count()
                    && g.movement.timestamps[compare_sample] < t + 0.02
                {
                    let c = &sim.creatures[0];
                    let mut err = 0.0f32;
                    for i in 0..c.runtime.joints.len() {
                        err += c.world.bodies[c.runtime.joints[i].body]
                            .pos
                            .distance(g.movement.joint_positions[i][compare_sample]);
                    }
                    err /= c.runtime.joints.len() as f32;
                    if compare_sample < 100 {
                        sum += err;
                        count += 1;
                    }
                    if [20usize, 30, 50, 100, 299].contains(&compare_sample) {
                        println!(
                            "k {:.0} d {:.0} s{:>3} t {:.2} sim ({:.2},{:.2}) err {:.2}",
                            k,
                            d,
                            compare_sample,
                            t,
                            c.runtime.get_x_position(&c.world),
                            c.runtime.get_y_position(&c.world),
                            err
                        );
                    }
                    compare_sample += 1;
                }
                sim.fixed_step();
            }
            let c = &sim.creatures[0];
            println!(
                "k {:.0} d {:.0} mean(first100) {:.3} final ({:.2},{:.2})",
                k,
                d,
                sum / count.max(1) as f32,
                c.runtime.get_x_position(&c.world),
                c.runtime.get_y_position(&c.world)
            );
        }
    }

    #[test]
    #[ignore = "calibration against the reference save"]
    fn frogger_best_chromosomes_replay() {
        let path = std::path::Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        let data = crate::codec::load_simulation_file(path, true).unwrap();
        let summarize = |name: &str, c: &[f32]| {
            let min = c.iter().cloned().fold(f32::INFINITY, f32::min);
            let max = c.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mean = c.iter().sum::<f32>() / c.len().max(1) as f32;
            println!(
                "{} len {} min {:.4} max {:.4} mean {:.5} first {:?}",
                name,
                c.len(),
                min,
                max,
                mean,
                &c[..c.len().min(8)]
            );
        };
        for (i, b) in data.best_creatures.iter().enumerate().take(3) {
            if let Some(b) = b {
                summarize(&format!("best {}", i + 1), &b.chromosome);
            }
        }
        for (i, c) in data.current_chromosomes.iter().enumerate().take(3) {
            summarize(&format!("current {}", i), c);
        }
        let mut worst = 0.0f32;
        for i in (0..data.best_creatures.len()).rev().take(8) {
            let Some(best) = &data.best_creatures[i] else { continue };
            let mut settings = data.settings.clone();
            settings.population_size = 1;
            settings.simulation_time = 1000;
            let config = SimulationConfig {
                design: data.creature_design.clone(),
                scene: data.scene_description.clone(),
                settings,
                network_settings: data.network_settings.clone(),
                chromosomes: vec![best.chromosome.clone()],
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
            save_path: None,
            };
            let mut sim = Simulation::new(config);
            for _ in 0..500 {
                sim.fixed_step();
            }
            let c = &sim.creatures[0];
            let x = c.runtime.get_x_position(&c.world);
            let rec_x = best.stats.horizontal_distance_travelled;
            let y = c.runtime.get_y_position(&c.world);
            let rec_y = best.stats.vertical_distance_travelled;
            let d = (x - rec_x).abs();
            worst = worst.max(d);
            println!(
                "gen {:2} sim x {:.2} y {:.2} | rec x {:.2} y {:.2} | dx {:+.2} dy {:+.2} recfit {:.4}",
                i + 1, x, y, rec_x, rec_y, x - rec_x, y - rec_y, best.stats.fitness
            );
        }
        println!("worst |dx| {:.2}", worst);
    }

    #[test]
    fn first_generation_travels_right_like_the_recording() {
        let Some(config) = frogger_config() else {
            return;
        };
        let mut config = config;
        // Keep the batch alive while we measure one simulated generation.
        config.settings.simulation_time = 1000;
        let mut sim = Simulation::new(config);
        for _ in 0..500 {
            sim.fixed_step();
        }
        let c = &sim.creatures[0];
        let distance = c.runtime.get_x_position(&c.world) - c.start_x;
        println!(
            "batch[0] distance after one generation: {distance} (best recorded 162.58)"
        );
        // batch[0] is an arbitrary chromosome from the evolved population, not
        // the recorded best, so only the direction is a stable property here.
        assert!(
            distance > 10.0,
            "expected rightward travel, got {distance}"
        );
    }

    #[test]
    fn activation_snapshot_uses_the_spawned_activation() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut config = strength_test_config(&design, false, vec![vec![0.0; brain_len]; 2]);
        config.network_settings.activation_function = ActivationFunction::Sigmoid;
        let mut sim = Simulation::new(config);
        // Change the selector after spawning; the running creatures still use
        // sigmoid, so the generation winner must be labelled sigmoid.
        sim.network_settings.activation_function = ActivationFunction::Gelu;
        sim.finish_generation();
        assert_eq!(sim.best_modes.len(), 1);
        assert_eq!(sim.best_modes[0].activation, ActivationFunction::Sigmoid);
        assert_eq!(
            sim.best_recording
                .as_ref()
                .unwrap()
                .network_settings
                .activation_function,
            ActivationFunction::Sigmoid
        );
    }

    #[test]
    fn network_mode_snapshot_keeps_spawned_toggles() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut config = strength_test_config(&design, false, vec![vec![0.0; brain_len]; 2]);
        config.network_settings.stateless_sigmoid = false;
        config.network_settings.scale_sensor_inputs = true;
        let mut sim = Simulation::new(config);
        // These switches did not exist when the creatures spawned.
        sim.network_settings.stateless_sigmoid = true;
        sim.network_settings.scale_sensor_inputs = false;
        sim.finish_generation();
        let mode = sim.best_modes[0];
        assert!(!mode.stateless_sigmoid);
        assert!(mode.scale_sensor_inputs);
        let recorded = &sim.best_recording.as_ref().unwrap().network_settings;
        assert!(!recorded.stateless_sigmoid);
        assert!(recorded.scale_sensor_inputs);
    }

    #[test]
    fn weight_init_preset_applies_to_initial_chromosomes() {
        let design = strength_test_design();
        let mut config = strength_test_config(&design, false, Vec::new());
        config.settings.population_size = 32;
        config.network_settings.weight_init = crate::data::settings::WeightInit::Xavier;
        let sim = Simulation::new(config);
        let layers = brain_layer_sizes_for_kind(
            &design,
            &sim.network_settings,
            crate::brain::BrainKind::Universal,
        );
        let max_limit = layers
            .windows(2)
            .map(|w| {
                crate::data::settings::WeightInit::Xavier.limit(w[0], w[1])
            })
            .fold(0.0f32, f32::max);
        assert_eq!(sim.current_chromosomes.len(), 32);
        assert!(sim
            .current_chromosomes
            .iter()
            .all(|c| c.iter().all(|w| w.is_finite() && w.abs() <= max_limit + 1e-6)));
        assert!(sim.current_chromosomes.iter().any(|c| c.iter().any(|w| *w != 0.0)));
    }

    #[test]
    #[ignore = "experimental network option calibration"]
    fn experimental_network_mode_probe() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let chromosome: Vec<f32> = (0..brain_len)
            .map(|i| ((i * 37 % 101) as f32 / 10.0) - 5.0)
            .collect();
        println!("one chromosome through a 3 s generation:");
        for stateless_sigmoid in [false, true] {
            let mut config =
                strength_test_config(&design, false, vec![chromosome.clone()]);
            config.network_settings.stateless_sigmoid = stateless_sigmoid;
            config.settings.population_size = 1;
            config.settings.simulation_time = 3;
            let mut sim = Simulation::new(config);
            let generation = sim.generation;
            while sim.generation == generation {
                sim.fixed_step();
            }
            let stats = &sim.best_creatures.last().unwrap().as_ref().unwrap().stats;
            println!(
                "  stateless sigmoid {:<5} distance {:.1} fitness {:.4}",
                stateless_sigmoid, stats.horizontal_distance_travelled, stats.fitness
            );
        }
    }

    #[test]
    fn batch_activation_snapshot_keeps_earlier_batch_winner() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let mut config = strength_test_config(&design, false, vec![vec![0.0; brain_len]; 4]);
        config.settings.simulate_in_batches = true;
        config.settings.batch_size = 2;
        let mut sim = Simulation::new(config);
        // Batch 1 travels far and will win; batch 2 stays near the start.
        for creature in sim.creatures.iter_mut() {
            let x = creature.start_x + 100.0;
            for joint in &creature.runtime.joints {
                creature.world.bodies[joint.body].pos.x = x;
            }
        }
        // Switch between batches: batch 1 ran with sigmoid, batch 2 with GELU.
        sim.network_settings.activation_function = ActivationFunction::Gelu;
        sim.finish_generation();
        assert_eq!(
            sim.batch_modes
                .iter()
                .map(|mode| mode.activation)
                .collect::<Vec<_>>(),
            vec![ActivationFunction::Sigmoid, ActivationFunction::Sigmoid]
        );
        for creature in sim.creatures.iter_mut() {
            let x = creature.start_x + 1.0;
            for joint in &creature.runtime.joints {
                creature.world.bodies[joint.body].pos.x = x;
            }
        }
        sim.finish_generation();
        assert_eq!(sim.best_modes.len(), 1);
        assert_eq!(sim.best_modes[0].activation, ActivationFunction::Sigmoid);
        assert!(sim.batch_modes.is_empty());
        assert_eq!(
            sim.best_recording
                .as_ref()
                .unwrap()
                .network_settings
                .activation_function,
            ActivationFunction::Sigmoid
        );
    }

    #[test]
    fn non_default_activation_changes_spawned_creature_behaviour() {
        let design = strength_test_design();
        let brain_len = strength_test_brain_len(&design);
        let chromosome: Vec<f32> = (0..brain_len)
            .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
            .collect();
        let mut default_config =
            strength_test_config(&design, false, vec![chromosome.clone()]);
        default_config.settings.simulation_time = 1;
        let mut default = Simulation::new(default_config);
        let mut gelu_config = strength_test_config(&design, false, vec![chromosome]);
        gelu_config.settings.simulation_time = 1;
        gelu_config.network_settings.activation_function = ActivationFunction::Gelu;
        let mut gelu = Simulation::new(gelu_config);
        for _ in 0..10 {
            default.fixed_step();
            gelu.fixed_step();
        }
        let d = default.creatures[0]
            .runtime
            .get_position(&default.creatures[0].world);
        let g = gelu.creatures[0]
            .runtime
            .get_position(&gelu.creatures[0].world);
        assert!(
            d.distance(g) > 1e-4,
            "GELU must change the spawned creature's motion: {d:?} vs {g:?}"
        );
    }

    #[test]
    #[ignore = "activation behaviour diagnostic"]
    fn activation_behaviour_probe() {
        let Some(base) = frogger_config() else {
            return;
        };
        for activation in ActivationFunction::ALL {
            let mut config = SimulationConfig {
                design: base.design.clone(),
                scene: base.scene.clone(),
                settings: base.settings,
                network_settings: base.network_settings.clone(),
                chromosomes: base.chromosomes.iter().take(16).cloned().collect(),
                best_creatures: Vec::new(),
                start_generation: 1,
                last_v2_simulated_generation: 0,
                save_path: None,
            };
            config.settings.population_size = 16;
            config.settings.simulation_time = 10;
            config.network_settings.activation_function = activation;
            let mut sim = Simulation::new(config);
            let mut previous: Vec<Vec<crate::creature_runtime::MuscleAction>> = sim
                .creatures
                .iter()
                .map(|c| c.runtime.muscles.iter().map(|m| m.action).collect())
                .collect();
            let mut flips = 0usize;
            let mut samples = 0usize;
            let mut full = 0usize;
            for _ in 0..499 {
                sim.fixed_step();
                for (ci, creature) in sim.creatures.iter().enumerate() {
                    for (mi, muscle) in creature.runtime.muscles.iter().enumerate() {
                        samples += 1;
                        if muscle.current_force >= muscle.strength - 1e-3 {
                            full += 1;
                        }
                        if previous[ci][mi] != muscle.action {
                            flips += 1;
                        }
                        previous[ci][mi] = muscle.action;
                    }
                }
            }
            let best_distance = sim
                .creatures
                .iter()
                .map(|c| c.runtime.get_x_position(&c.world) - c.start_x)
                .fold(f32::MIN, f32::max);
            println!(
                "{activation:?}: best distance {best_distance:.2}, full-force {:.1}%, action flips {:.1}%",
                full as f32 * 100.0 / samples.max(1) as f32,
                flips as f32 * 100.0 / samples.max(1) as f32
            );
        }
    }
}
