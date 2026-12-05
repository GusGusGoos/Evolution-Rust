//! Best-creature playback state.
//!
//! Evidence: `Keiwando.Evolution/BestCreaturesController.cs`.
//! * A dedicated physics scene simulates one creature with the selected
//!   generation's chromosome.
//! * Autoplay is enabled at startup. Every `Settings.SimulationTime` seconds
//!   the next simulated generation is shown; while it does not exist yet the
//!   controller polls every `time / 30` seconds.
//! * Selecting a generation restarts playback from a fresh spawn.
//! * Disabling autoplay does not stop the running physics scene.

use macroquad::prelude::Vec2;

use crate::brain::{BrainKind, UniversalBrain};
use crate::creature_runtime::{
    add_scene_geometry, scene_contains_stairs, CreatureRuntime, SpringModel,
};
use crate::data::creature::CreatureDesign;
use crate::data::settings::NeuralNetworkSettings;
use crate::physics::PhysicsWorld;

const FIXED_DT: f32 = 0.02;

pub struct BestPlayback {
    pub generation: i32,
    pub world: PhysicsWorld,
    pub runtime: CreatureRuntime,
    pub brain: UniversalBrain,
    pub start_x: f32,
}

impl BestPlayback {
    pub fn new(
        generation: i32,
        design: &CreatureDesign,
        chromosome: &[f32],
        network_settings: &NeuralNetworkSettings,
        scene: &crate::data::scene::SimulationSceneDescription,
        spring_model: SpringModel,
    ) -> Self {
        Self::new_with_kind(
            generation,
            design,
            chromosome,
            network_settings,
            scene,
            spring_model,
            BrainKind::Universal,
            0,
        )
    }

    pub fn new_with_kind(
        generation: i32,
        design: &CreatureDesign,
        chromosome: &[f32],
        network_settings: &NeuralNetworkSettings,
        scene: &crate::data::scene::SimulationSceneDescription,
        spring_model: SpringModel,
        kind: BrainKind,
        strength_gene_count: usize,
    ) -> Self {
        let mut world = PhysicsWorld::new(scene.physics.gravity);
        add_scene_geometry(&mut world, scene);
        let mut runtime = CreatureRuntime::build(
            &mut world,
            design,
            true,
            scene.drop_height,
            scene_contains_stairs(scene),
            spring_model,
        );
        // Legacy saves rotate with sin(angle); keep playback consistent.
        runtime.uses_legacy_rotation = kind.is_legacy();
        let brain_len = chromosome.len().saturating_sub(strength_gene_count);
        if strength_gene_count > 0 {
            runtime.apply_muscle_strength_genes(design, &chromosome[brain_len..]);
        }
        let start_x = runtime.get_x_position(&world);
        let brain =
            UniversalBrain::new_with_kind(design, network_settings, Some(&chromosome[..brain_len]), kind);
        Self {
            generation,
            world,
            runtime,
            brain,
            start_x,
        }
    }

    pub fn fixed_step(&mut self) {
        self.brain.update(&mut self.runtime, &self.world);
        self.runtime.apply_muscle_forces(&mut self.world);
        self.world.step(FIXED_DT);
        self.runtime.update_triggers(&self.world);
        self.runtime.update_penalties();
    }

    pub fn position(&self) -> Vec2 {
        self.runtime.get_position(&self.world)
    }

    pub fn distance(&self) -> f32 {
        self.runtime.get_x_position(&self.world) - self.start_x
    }
}

pub struct BestView {
    pub playback: Option<BestPlayback>,
    pub autoplay: bool,
    /// Seconds until the autoplay routine advances (reset on every playback).
    autoplay_timer: f32,
    /// Poll accumulator used while waiting for the next generation.
    poll_timer: f32,
    waiting_for_next: bool,
    pub input_focus: bool,
    pub input_buffer: String,
    pub error_text: String,
    /// Seconds since ShowErrorMessage. `AnimationUtils.Flash(1, 3.5)` keeps
    /// the message fully opaque for one second, then fades it out over 3.5.
    error_elapsed: f32,
    error_visible: bool,
}

impl Default for BestView {
    fn default() -> Self {
        Self {
            playback: None,
            autoplay: true,
            autoplay_timer: 0.0,
            poll_timer: 0.0,
            waiting_for_next: false,
            input_focus: false,
            input_buffer: String::new(),
            error_text: String::new(),
            error_elapsed: 0.0,
            error_visible: false,
        }
    }
}

impl BestView {
    /// Builds and starts a fresh playback for `generation`.
    pub fn start(
        &mut self,
        generation: i32,
        design: &CreatureDesign,
        chromosome: &[f32],
        network_settings: &NeuralNetworkSettings,
        scene: &crate::data::scene::SimulationSceneDescription,
        spring_model: SpringModel,
        simulation_time: f32,
    ) {
        self.start_with_kind(
            generation,
            design,
            chromosome,
            network_settings,
            scene,
            spring_model,
            simulation_time,
            BrainKind::Universal,
            0,
        )
    }

    pub fn start_with_kind(
        &mut self,
        generation: i32,
        design: &CreatureDesign,
        chromosome: &[f32],
        network_settings: &NeuralNetworkSettings,
        scene: &crate::data::scene::SimulationSceneDescription,
        spring_model: SpringModel,
        simulation_time: f32,
        kind: BrainKind,
        strength_gene_count: usize,
    ) {
        self.playback = Some(BestPlayback::new_with_kind(
            generation,
            design,
            chromosome,
            network_settings,
            scene,
            spring_model,
            kind,
            strength_gene_count,
        ));
        // ShowBestCreature calls AutoPlay, which restarts the wait timer.
        self.autoplay_timer = simulation_time.max(0.01);
        self.poll_timer = 0.0;
        self.waiting_for_next = false;
    }

    /// Disabling autoplay stops the coroutine. Re-enabling starts a fresh
    /// `WaitForSeconds(SimulationTime)` without resetting the playback scene.
    pub fn set_autoplay(&mut self, enabled: bool, simulation_time: f32) {
        self.autoplay = enabled;
        self.waiting_for_next = false;
        self.poll_timer = 0.0;
        if enabled {
            self.autoplay_timer = simulation_time.max(0.01);
        }
    }

    /// Advances the autoplay timing and returns the generation that should be
    /// started now.
    ///
    /// `dt` drives the error-label fade (UI time, never scaled); `sim_dt` is
    /// the simulated time elapsed this frame, so autoplay keeps pace with the
    /// speed dial and the playback scene it drives.
    pub fn update(
        &mut self,
        dt: f32,
        sim_dt: f32,
        best_count: i32,
        simulation_time: f32,
    ) -> Option<i32> {
        if self.error_visible {
            self.error_elapsed += dt;
            if self.error_elapsed >= 4.5 {
                self.error_visible = false;
            }
        }
        if !self.autoplay || self.playback.is_none() || best_count <= 0 {
            return None;
        }
        let simulation_time = simulation_time.max(0.01);
        if !self.waiting_for_next {
            self.autoplay_timer -= sim_dt;
            if self.autoplay_timer > 0.0 {
                return None;
            }
            self.waiting_for_next = true;
            self.poll_timer = 0.0;
        }

        let current = self.playback.as_ref().map(|p| p.generation).unwrap_or(0);
        if current < best_count {
            self.waiting_for_next = false;
            return Some(current + 1);
        }
        self.poll_timer += sim_dt;
        if self.poll_timer >= simulation_time / 30.0 {
            self.poll_timer = 0.0;
            if current < best_count {
                self.waiting_for_next = false;
                return Some(current + 1);
            }
        }
        None
    }

    pub fn show_error(&mut self, generation: i32, count: i32) {
        self.error_text = format!(
            "Generation {} has not been simulated yet.\n\nCurrently Simulated up to Generation {}",
            generation, count
        );
        self.error_elapsed = 0.0;
        self.error_visible = true;
    }

    pub fn hide_error(&mut self) {
        self.error_visible = false;
    }

    /// Current CanvasGroup alpha of the error label.
    pub fn error_alpha(&self) -> f32 {
        if !self.error_visible {
            return 0.0;
        }
        if self.error_elapsed <= 1.0 {
            1.0
        } else {
            (1.0 - (self.error_elapsed - 1.0) / 3.5).clamp(0.0, 1.0)
        }
    }

    pub fn error_visible(&self) -> bool {
        self.error_visible
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature_runtime::SpringModel;

    #[test]
    fn frogger_default_best_reproduces_saved_distance() {
        let path = std::path::Path::new(
            "extracted/reference/saves/EvolutionSaves/FROGGER - Running - Default - Gen 40.evol",
        );
        let Some(data) = crate::codec::load_simulation_file(path, true) else {
            return;
        };
        let Some(best) = data.best_creatures.last().and_then(|b| b.as_ref()) else {
            return;
        };
        let expected = best.stats.horizontal_distance_travelled;
        let mut playback = BestPlayback::new(
            data.best_creatures.len() as i32,
            &data.creature_design,
            &best.chromosome,
            &data.network_settings,
            &data.scene_description,
            SpringModel::ManualCoincide,
        );
        for _ in 0..500 {
            playback.fixed_step();
        }
        let distance = playback.distance();
        println!(
            "stored distance {:.2} (avg speed {:.2}, weight {:.2}), sim distance {:.2}",
            expected, best.stats.average_speed, best.stats.weight, distance
        );
        // The saved stat comes from the original's run. D015's calibrated
        // spring/muscle model must reproduce it within a few units.
        assert!(
            (distance - expected).abs() < 10.0,
            "FROGGER playback distance {distance:.2} diverged from saved {expected:.2}"
        );
    }
}
