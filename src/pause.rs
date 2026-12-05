//! PAUSED settings overlay (`PauseViewController` + `SettingsManager.Setup(...,
//! setupForPauseScreen: true)`).
//!
//! Evidence: `extracted/src/Keiwando.Evolution/PauseViewController.cs`,
//! `SettingsManager.cs` (3 original groups: Simulation, Neural Network, General;
//! the simulation reset, layer count and network reset controls are disabled
//! while paused), `SimulationContainerScene.unity` and
//! `captures/orig_pause_1600.png`. The EXPERIMENTAL tab is additive to 4.0.5
//! and holds the optional muscle-strength evolution, vibration filter and
//! hidden-layer activation selector.
//! Geometry at 1600x900: tabs y=88 h=62, panels y=150 h=660, rows y=165 h=60.

use macroquad::prelude::*;

use crate::data::creature::{
    MutationAlgorithm, Objective, RecombinationAlgorithm, SelectionAlgorithm,
};
use crate::data::settings::{
    ActivationFunction, NeuralNetworkSettings, SimulationSettings, WeightInit,
};
use crate::editor::{
    draw_tooltip, multiselect, open_source_code, recombination_name, settings_button,
    ACTIVATION_FUNCTION_TOOLTIP, BATCH_SIZE_TOOLTIP, CREDITS_TOOLTIP,
    EVOLVE_MUSCLE_STRENGTHS_TOOLTIP, IMPRESSUM, KEEP_BEST_TOOLTIP, MUTATION_RATE_TOOLTIP,
    MUTATION_TOOLTIP, NETWORK_RESET_TOOLTIP, POPULATION_SIZE_TOOLTIP,
    QUIT_TOOLTIP, RECOMBINATION_TOOLTIP, SCALE_SENSOR_INPUTS_TOOLTIP, SELECTION_TOOLTIP,
    SIMULATE_IN_BATCHES_TOOLTIP, SIMULATION_RESET_TOOLTIP, SIMULATION_TIME_TOOLTIP,
    STATELESS_SIGMOID_TOOLTIP, TASK_TOOLTIP, VIBRATION_FILTER_TOOLTIP, WEIGHT_INIT_TOOLTIP,
};
use crate::ui::{self, draw_rectangle_rounded, SettingsLayout, Ui, INK};

const X: f32 = 200.0;
const TOP: f32 = 165.0;
const ROW_H: f32 = 60.0;
const PANEL_BOTTOM: f32 = 810.0;
const WHITE: Color = Color::new(1.0, 1.0, 1.0, 1.0);
const TAB_BG: Color = Color::new(0.212, 0.212, 0.212, 1.0);
const ROW_BG: Color = Color::new(0.114, 0.114, 0.114, 1.0);
const TIP_BG: Color = Color::new(34.0 / 255.0, 34.0 / 255.0, 34.0 / 255.0, 1.0);
const NETWORK_LAYERS_PAUSE_TOOLTIP: &str = "The total number of layers in the neural network that controls the creature's muscles.\nThis cannot be changed during a simulation.";
const GREEN: Color = Color::new(127.0 / 255.0, 171.0 / 255.0, 69.0 / 255.0, 1.0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Focus {
    PopulationSize,
    SimulationTime,
    BatchSize,
}

pub struct PauseState {
    tab: usize,
    row: usize,
    focus: Option<Focus>,
    buffer: String,
    fullscreen: bool,
    /// Extra feature, persisted in PlayerPrefs: penalise creatures that
    /// vibrate in place instead of travelling.
    pub vibration_filter_enabled: bool,
}

impl Default for PauseState {
    fn default() -> Self {
        Self {
            tab: 0,
            row: 0,
            focus: None,
            buffer: String::new(),
            fullscreen: false,
            vibration_filter_enabled: false,
        }
    }
}

impl PauseState {
    pub fn with_vibration_filter(vibration_filter_enabled: bool) -> Self {
        Self {
            vibration_filter_enabled,
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        self.focus = None;
        self.row = 0;
    }

    /// Handles input and returns true when CONTINUE was pressed.
    pub fn update(
        &mut self,
        ui: &Ui,
        settings: &mut SimulationSettings,
        network: &mut NeuralNetworkSettings,
    ) -> bool {
        let released = is_mouse_button_released(MouseButton::Left);
        let pressed = is_mouse_button_pressed(MouseButton::Left);
        // `Settings View.prefab` is shared with the editor settings menu. Its
        // 800x600 Expand canvas shrinks the centred column at narrow sizes.
        let l = SettingsLayout::new(ui);

        let continue_x = l.xc(800.0) - l.s(100.0);
        if ui.hit(continue_x, l.y(828.0), l.s(200.0), l.s(60.0)) && released {
            self.focus = None;
            return true;
        }

        // Tabs.
        let tabs = ["SIMULATION", "NEURAL NETWORK", "GENERAL", "EXPERIMENTAL"];
        for (i, _) in tabs.iter().enumerate() {
            let (x, w) = l.tabs(i, tabs.len());
            if ui.hit(x, l.y(90.0), w, l.s(60.0)) && released && self.tab != i {
                self.tab = i;
                self.row = 0;
                self.focus = None;
            }
        }

        let rows = row_count(self.tab);
        let mut clicked_row = None;
        for i in 0..rows {
            let y = l.y(TOP + i as f32 * ROW_H);
            if y >= l.y(PANEL_BOTTOM) {
                break;
            }
            if ui.hit(l.left, y, l.settings - l.s(15.0), l.s(ROW_H)) && released {
                clicked_row = Some(i);
            }
        }

        // Text fields commit on Enter or when focus moves elsewhere.
        if self.focus.is_some() {
            if is_key_pressed(KeyCode::Backspace) {
                self.buffer.pop();
            }
            while let Some(c) = get_char_pressed() {
                if c.is_ascii_digit() && self.buffer.len() < 6 {
                    self.buffer.push(c);
                }
            }
            let enter = is_key_pressed(KeyCode::Enter);
            let click_away =
                pressed && !ui.hit(l.xr(833.0), 0.0, l.s(114.0), l.y(900.0));
            if enter || click_away {
                self.commit_focus(settings);
            }
        }

        if self.tab == 0 {
            self.update_simulation_rows(ui, settings, network, clicked_row, l);
        } else if self.tab == 2 {
            self.update_general_rows(ui, clicked_row, l);
        } else if self.tab == 3 {
            self.update_experimental_rows(ui, settings, network, clicked_row, l);
        } else if let Some(i) = clicked_row {
            self.row = i.min(rows.saturating_sub(1));
        }

        false
    }

    fn commit_focus(&mut self, settings: &mut SimulationSettings) {
        if let Some(focus) = self.focus.take() {
            if let Ok(v) = self.buffer.parse::<i32>() {
                match focus {
                    Focus::PopulationSize => {
                        settings.population_size = v.clamp(2, 10_000);
                        settings.batch_size =
                            settings.batch_size.clamp(1, settings.population_size.max(1));
                    }
                    Focus::SimulationTime => {
                        settings.simulation_time = v.clamp(1, 100_000);
                    }
                    Focus::BatchSize => {
                        settings.batch_size =
                            v.clamp(1, settings.population_size.max(1));
                    }
                }
            }
        }
    }

    fn update_simulation_rows(
        &mut self,
        ui: &Ui,
        settings: &mut SimulationSettings,
        network: &NeuralNetworkSettings,
        clicked_row: Option<usize>,
        l: SettingsLayout,
    ) {
        let released = is_mouse_button_released(MouseButton::Left);
        let pressed = is_mouse_button_pressed(MouseButton::Left);
        for i in 0..11 {
            let y = l.y(TOP + i as f32 * ROW_H);
            if y >= l.y(PANEL_BOTTOM) {
                break;
            }
            let cy = y + l.s(ROW_H) * 0.5;
            if let Some(r) = clicked_row {
                if r == i {
                    self.row = i;
                }
            }
            match i {
                0 | 1 | 5 => {
                    let (focus, enabled, value) = match i {
                        0 => (
                            Focus::PopulationSize,
                            true,
                            settings.population_size.to_string(),
                        ),
                        1 => (
                            Focus::SimulationTime,
                            true,
                            settings.simulation_time.to_string(),
                        ),
                        _ => (
                            Focus::BatchSize,
                            settings.simulate_in_batches,
                            settings.batch_size.to_string(),
                        ),
                    };
                    let focused = self.focus == Some(focus) && enabled;
                    let text = if focused {
                        self.buffer.clone()
                    } else {
                        value
                    };
                    ui.text_input_aligned(
                        l.xr(833.0),
                        cy - l.s(20.0),
                        l.s(114.0),
                        l.s(40.0),
                        &text,
                        focused,
                        enabled,
                        true,
                    );
                    if enabled
                        && ui.hit(
                            l.xr(833.0),
                            cy - l.s(20.0),
                            l.s(114.0),
                            l.s(40.0),
                        )
                        && pressed
                    {
                        if self.focus != Some(focus) {
                            self.buffer = match focus {
                                Focus::PopulationSize => settings.population_size.to_string(),
                                Focus::SimulationTime => settings.simulation_time.to_string(),
                                Focus::BatchSize => settings.batch_size.to_string(),
                            };
                        }
                        self.focus = Some(focus);
                        self.row = i;
                    }
                }
                2 => {
                    // `disabledIf = setupForPauseScreen`: the objective cannot
                    // be changed while a simulation is running, even though the
                    // pause screen still lists it.
                    let _ = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        &name_objective(settings.objective),
                        l.xr(795.0),
                    );
                }
                3 => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        settings.keep_best_creatures,
                        true,
                        GREEN,
                    ) {
                        settings.keep_best_creatures = !settings.keep_best_creatures;
                        self.row = i;
                    }
                }
                4 => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        settings.simulate_in_batches,
                        true,
                        GREEN,
                    ) {
                        settings.simulate_in_batches = !settings.simulate_in_batches;
                        self.row = i;
                    }
                }
                6 => {
                    let delta = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        selection_name(settings.selection_algorithm),
                        l.xr(795.0),
                    );
                    if delta != 0 {
                        const ORDER: [SelectionAlgorithm; 4] = [
                            SelectionAlgorithm::FitnessProportional,
                            SelectionAlgorithm::RankProportional,
                            SelectionAlgorithm::TournamentSelection,
                            SelectionAlgorithm::Uniform,
                        ];
                        let idx = ORDER
                            .iter()
                            .position(|a| *a == settings.selection_algorithm)
                            .unwrap_or(0);
                        settings.selection_algorithm =
                            ORDER[(idx as i32 + delta).rem_euclid(ORDER.len() as i32) as usize];
                        self.row = i;
                    }
                }
                7 => {
                    let delta = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        recombination_name(settings.recombination_algorithm),
                        l.xr(795.0),
                    );
                    if delta != 0 {
                        let all = RecombinationAlgorithm::all();
                        let idx = all
                            .iter()
                            .position(|a| *a == settings.recombination_algorithm)
                            .unwrap_or(0);
                        settings.recombination_algorithm =
                            all[(idx as i32 + delta).rem_euclid(all.len() as i32) as usize];
                        self.row = i;
                    }
                }
                8 => {
                    let delta = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        mutation_name(settings.mutation_algorithm),
                        l.xr(795.0),
                    );
                    if delta != 0 {
                        let all = MutationAlgorithm::all();
                        let idx = all
                            .iter()
                            .position(|a| *a == settings.mutation_algorithm)
                            .unwrap_or(0);
                        settings.mutation_algorithm =
                            all[(idx as i32 + delta).rem_euclid(all.len() as i32) as usize];
                        self.row = i;
                    }
                }
                9 => {
                    let value = format!("{}%", (settings.mutation_rate * 100.0) as i32);
                    let vw = ui.heading_width(&value, l.s(26.0));
                    ui.heading(
                        &value,
                        l.xr(740.0) - vw,
                        cy + l.s(9.0),
                        l.s(26.0),
                        WHITE,
                    );
                    if let Some(v) =
                        ui.slider(l.xr(770.0), cy, l.s(176.0), settings.mutation_rate, true)
                    {
                        settings.mutation_rate = v.clamp(0.0, 1.0);
                        self.row = i;
                    }
                }
                10 => {
                    // Disabled on the pause screen (`disabledIf` = setupForPauseScreen).
                    let r = ui.rect(l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(32.0));
                    ui::draw_rectangle_rounded(
                        r,
                        0.22,
                        8,
                        Color::new(0.20, 0.20, 0.20, 1.0),
                    );
                    ui.centered_heading(
                        "RESET",
                        l.xr(773.0) + l.s(86.5),
                        cy + l.s(11.0),
                        l.s(30.0),
                        Color::new(0.45, 0.45, 0.45, 1.0),
                    );
                    if released
                        && ui.hit(
                            l.xr(773.0),
                            cy - l.s(20.0),
                            l.s(173.0),
                            l.s(32.0),
                        )
                    {
                        self.row = i;
                    }
                }
                _ => {}
            }
        }
        let _ = network;
    }

    fn update_general_rows(
        &mut self,
        ui: &Ui,
        clicked_row: Option<usize>,
        l: SettingsLayout,
    ) {
        let released = is_mouse_button_released(MouseButton::Left);
        for i in 0..6 {
            let y = l.y(TOP + i as f32 * ROW_H);
            let cy = y + l.s(ROW_H) * 0.5;
            if let Some(r) = clicked_row {
                if r == i {
                    self.row = i;
                }
            }
            match i {
                0 => {
                    let value = if self.fullscreen {
                        "Fullscreen"
                    } else {
                        "Windowed"
                    };
                    let delta = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        value,
                        l.xr(795.0),
                    );
                    if delta != 0 {
                        self.fullscreen = !self.fullscreen;
                        set_fullscreen(self.fullscreen);
                        self.row = i;
                    }
                }
                3 => {
                    if settings_button(
                        ui,
                        "ORIGINAL GAME",
                        l.xr(773.0),
                        cy - l.s(20.0),
                        l.s(173.0),
                        l.s(40.0),
                    ) {
                        open_source_code();
                        self.row = i;
                    }
                }
                5 => {
                    if settings_button(
                        ui,
                        "QUIT GAME",
                        l.xr(773.0),
                        cy - l.s(20.0),
                        l.s(173.0),
                        l.s(40.0),
                    ) {
                        std::process::exit(0);
                    }
                }
                _ => {
                    if released
                        && ui.hit(
                            l.left,
                            y,
                            l.settings - l.s(15.0),
                            l.s(ROW_H),
                        )
                    {
                        self.row = i;
                    }
                }
            }
        }
    }

    fn update_experimental_rows(
        &mut self,
        ui: &Ui,
        settings: &mut SimulationSettings,
        network: &mut NeuralNetworkSettings,
        clicked_row: Option<usize>,
        l: SettingsLayout,
    ) {
        for i in 0..6 {
            let y = l.y(TOP + i as f32 * ROW_H);
            let cy = y + l.s(ROW_H) * 0.5;
            if let Some(r) = clicked_row {
                if r == i {
                    self.row = i;
                }
            }
            match i {
                0 => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        settings.evolve_muscle_strengths,
                        true,
                        GREEN,
                    ) {
                        settings.evolve_muscle_strengths =
                            !settings.evolve_muscle_strengths;
                        // Experimental options persist immediately, so QUIT
                        // GAME cannot lose the change before the Back sync.
                        crate::prefs::set_string(
                            crate::prefs::keys::SIMULATION_SETTINGS,
                            &settings.to_json().to_string(),
                        );
                        self.row = i;
                    }
                }
                1 => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        self.vibration_filter_enabled,
                        true,
                        GREEN,
                    ) {
                        self.vibration_filter_enabled = !self.vibration_filter_enabled;
                        crate::prefs::set_vibration_filter(self.vibration_filter_enabled);
                        self.row = i;
                    }
                }
                2 => {
                    let delta = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        network.activation_function.name(),
                        l.xr(795.0),
                    );
                    if delta != 0 {
                        let order = ActivationFunction::ALL;
                        let idx = network.activation_function.index() as i32;
                        network.activation_function =
                            order[(idx + delta).rem_euclid(order.len() as i32) as usize];
                        // Persisted immediately so the choice survives QUIT
                        // and is inherited by the next simulation.
                        crate::prefs::set_string(
                            crate::prefs::keys::NETWORK_SETTINGS,
                            &network.to_json().to_string(),
                        );
                        self.row = i;
                    }
                }
                3 => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        network.stateless_sigmoid,
                        true,
                        GREEN,
                    ) {
                        network.stateless_sigmoid = !network.stateless_sigmoid;
                        crate::prefs::set_string(
                            crate::prefs::keys::NETWORK_SETTINGS,
                            &network.to_json().to_string(),
                        );
                        self.row = i;
                    }
                }
                4 => {
                    if ui.toggle_colored(
                        l.xr(890.0),
                        cy - l.s(15.0),
                        l.s(60.0),
                        l.s(30.0),
                        network.scale_sensor_inputs,
                        true,
                        GREEN,
                    ) {
                        network.scale_sensor_inputs = !network.scale_sensor_inputs;
                        crate::prefs::set_string(
                            crate::prefs::keys::NETWORK_SETTINGS,
                            &network.to_json().to_string(),
                        );
                        self.row = i;
                    }
                }
                5 => {
                    let delta = multiselect(
                        ui,
                        l.xr(654.0),
                        y,
                        l.s(292.0),
                        l.s(ROW_H),
                        network.weight_init.name(),
                        l.xr(795.0),
                    );
                    if delta != 0 {
                        let order = WeightInit::ALL;
                        let idx = network.weight_init.index() as i32;
                        network.weight_init =
                            order[(idx + delta).rem_euclid(order.len() as i32) as usize];
                        crate::prefs::set_string(
                            crate::prefs::keys::NETWORK_SETTINGS,
                            &network.to_json().to_string(),
                        );
                        self.row = i;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn render(
        &self,
        ui: &Ui,
        settings: &SimulationSettings,
        network: &NeuralNetworkSettings,
    ) {
        // PauseViewController deactivates the simulation UI and shows SettingsView
        // over a dimmed (blurred in the original) simulation.
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.0, 0.0, 0.0, 0.912),
        );
        let l = SettingsLayout::new(ui);
        ui.centered_heading("PAUSED", l.xc(800.0), l.y(62.0), l.s(50.0), WHITE);

        // Tabs.
        let tabs = ["SIMULATION", "NEURAL NETWORK", "GENERAL", "EXPERIMENTAL"];
        for (i, tab) in tabs.iter().enumerate() {
            let (x, w) = l.tabs(i, tabs.len());
            let active = self.tab == i;
            draw_rectangle_rounded(
                ui.rect(x, l.y(90.0), w, l.s(60.0)),
                0.14,
                10,
                if active { WHITE } else { TAB_BG },
            );
            ui.centered_heading(
                tab,
                x + w * 0.5,
                l.y(134.0),
                l.s(36.0),
                if active { INK } else { WHITE },
            );
        }

        let panel_y = l.y(150.0);
        let panel_h = l.s(660.0);
        if self.tab == 1 {
            let panel = ui.rect(l.left, panel_y, l.content, panel_h);
            draw_rectangle(panel.x, panel.y, panel.w, panel.h, ROW_BG);
            self.render_network(ui, network, l);
            if let Some(tip) = self.tooltip() {
                draw_tooltip(
                    ui,
                    l.xt(995.0),
                    l.y(184.0),
                    l.tooltip_w() - l.s(30.0),
                    tip,
                );
            }
        } else {
            let rows = ui.rect(l.left, panel_y, l.settings, panel_h);
            draw_rectangle(rows.x, rows.y, rows.w, rows.h, ROW_BG);
            let tips = ui.rect(l.tooltip_x(), panel_y, l.tooltip_w(), panel_h);
            draw_rectangle(tips.x, tips.y, tips.w, tips.h, TIP_BG);
            // Scrollbar track (only the simulation tab overflows).
            if row_count(self.tab) as f32 * ROW_H > 645.0 {
                draw_rectangle_rounded(
                    ui.rect(l.xr(967.0), l.y(159.0), l.s(10.0), l.s(631.0)),
                    0.5,
                    8,
                    Color::new(0.25, 0.25, 0.25, 1.0),
                );
            }

            // Rows are clipped to the scroll viewport.
            let gl = unsafe { get_internal_gl() };
            gl.quad_gl.scissor(Some((
                ui.px(l.left + l.s(1.0)) as i32,
                ui.py(panel_y) as i32,
                ((l.settings - l.s(16.0)) * ui.sx) as i32,
                (panel_h * ui.sy) as i32,
            )));
            self.render_rows(ui, settings, network, l);
            gl.quad_gl.scissor(None);

            if let Some(tip) = self.tooltip() {
                draw_tooltip(
                    ui,
                    l.xt(995.0),
                    l.y(184.0),
                    l.tooltip_w() - l.s(30.0),
                    tip,
                );
            }
        }

        ui.centered_heading(
            "CONTINUE",
            l.xc(800.0),
            l.y(865.0),
            l.s(36.0),
            Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0),
        );
    }

    fn render_rows(
        &self,
        ui: &Ui,
        settings: &SimulationSettings,
        network: &NeuralNetworkSettings,
        l: SettingsLayout,
    ) {
        let rows = row_count(self.tab);
        for i in 0..rows {
            let y = l.y(TOP + i as f32 * ROW_H);
            if y >= l.y(PANEL_BOTTOM) {
                break;
            }
            if self.row == i {
                let r = ui.rect(
                    l.left + l.s(2.0),
                    y,
                    l.settings - l.s(19.0),
                    l.s(ROW_H).min(l.y(PANEL_BOTTOM) - y),
                );
                draw_rectangle(
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    Color::new(0.231, 0.231, 0.231, 1.0),
                );
            }
            let label = row_label(self.tab, i);
            if !label.is_empty() {
                ui.heading(
                    label,
                    l.xl(215.0),
                    y + l.s(42.0),
                    l.s(33.0),
                    WHITE,
                );
            }
            let cy = y + l.s(ROW_H) * 0.5;
            if self.tab == 0 {
                match i {
                    0 | 1 | 5 => {
                        let (focus, enabled, value) = match i {
                            0 => (Focus::PopulationSize, true, settings.population_size.to_string()),
                            1 => (Focus::SimulationTime, true, settings.simulation_time.to_string()),
                            _ => (
                                Focus::BatchSize,
                                settings.simulate_in_batches,
                                settings.batch_size.to_string(),
                            ),
                        };
                        let focused = self.focus == Some(focus) && enabled;
                        let text = if focused {
                            self.buffer.clone()
                        } else {
                            value
                        };
                        ui.text_input_aligned(
                            l.xr(833.0),
                            cy - l.s(20.0),
                            l.s(114.0),
                            l.s(40.0),
                            &text,
                            focused,
                            enabled,
                            true,
                        );
                    }
                    2 => {
                        let value = name_objective(settings.objective);
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            &value,
                            l.xr(795.0),
                        );
                    }
                    3 => {
                        ui.toggle_colored(
                            l.xr(890.0),
                            cy - l.s(15.0),
                            l.s(60.0),
                            l.s(30.0),
                            settings.keep_best_creatures,
                            true,
                            GREEN,
                        );
                    }
                    4 => {
                        ui.toggle_colored(
                            l.xr(890.0),
                            cy - l.s(15.0),
                            l.s(60.0),
                            l.s(30.0),
                            settings.simulate_in_batches,
                            true,
                            GREEN,
                        );
                    }
                    6 => {
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            selection_name(settings.selection_algorithm),
                            l.xr(795.0),
                        );
                    }
                    7 => {
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            recombination_name(settings.recombination_algorithm),
                            l.xr(795.0),
                        );
                    }
                    8 => {
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            mutation_name(settings.mutation_algorithm),
                            l.xr(795.0),
                        );
                    }
                    9 => {
                        let value = format!("{}%", (settings.mutation_rate * 100.0) as i32);
                        let vw = ui.heading_width(&value, l.s(26.0));
                        ui.heading(
                            &value,
                            l.xr(740.0) - vw,
                            cy + l.s(9.0),
                            l.s(26.0),
                            WHITE,
                        );
                        ui.slider(l.xr(770.0), cy, l.s(176.0), settings.mutation_rate, true);
                    }
                    10 => {
                        let r = ui.rect(l.xr(773.0), cy - l.s(20.0), l.s(173.0), l.s(32.0));
                        ui::draw_rectangle_rounded(
                            r,
                            0.22,
                            8,
                            Color::new(0.20, 0.20, 0.20, 1.0),
                        );
                        ui.centered_heading(
                            "RESET",
                            l.xr(773.0) + l.s(86.5),
                            cy + l.s(11.0),
                            l.s(30.0),
                            Color::new(0.45, 0.45, 0.45, 1.0),
                        );
                    }
                    _ => {}
                }
            } else if self.tab == 2 {
                match i {
                    0 => {
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            if self.fullscreen { "Fullscreen" } else { "Windowed" },
                            l.xr(795.0),
                        );
                    }
                    3 => {
                        draw_settings_button(
                            ui,
                            "ORIGINAL GAME",
                            l.xr(773.0),
                            cy - l.s(20.0),
                            l.s(173.0),
                            l.s(40.0),
                        );
                    }
                    5 => {
                        draw_settings_button(
                            ui,
                            "QUIT GAME",
                            l.xr(773.0),
                            cy - l.s(20.0),
                            l.s(173.0),
                            l.s(40.0),
                        );
                    }
                    _ => {}
                }
            } else if self.tab == 3 {
                match i {
                    0 => {
                        ui.toggle_colored(
                            l.xr(890.0),
                            cy - l.s(15.0),
                            l.s(60.0),
                            l.s(30.0),
                            settings.evolve_muscle_strengths,
                            true,
                            GREEN,
                        );
                    }
                    1 => {
                        ui.toggle_colored(
                            l.xr(890.0),
                            cy - l.s(15.0),
                            l.s(60.0),
                            l.s(30.0),
                            self.vibration_filter_enabled,
                            true,
                            GREEN,
                        );
                    }
                    2 => {
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            network.activation_function.name(),
                            l.xr(795.0),
                        );
                    }
                    3 => {
                        ui.toggle_colored(
                            l.xr(890.0),
                            cy - l.s(15.0),
                            l.s(60.0),
                            l.s(30.0),
                            network.stateless_sigmoid,
                            true,
                            GREEN,
                        );
                    }
                    4 => {
                        ui.toggle_colored(
                            l.xr(890.0),
                            cy - l.s(15.0),
                            l.s(60.0),
                            l.s(30.0),
                            network.scale_sensor_inputs,
                            true,
                            GREEN,
                        );
                    }
                    5 => {
                        multiselect(
                            ui,
                            l.xr(654.0),
                            y,
                            l.s(292.0),
                            l.s(ROW_H),
                            network.weight_init.name(),
                            l.xr(795.0),
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    fn render_network(&self, ui: &Ui, network: &NeuralNetworkSettings, l: SettingsLayout) {
        let left = Vec2::new(l.xc(384.0), l.y(580.0));
        let right = Vec2::new(l.xc(1215.0), l.y(580.0));
        let col_x = l.xc(800.0);
        let center_y = l.y(581.0);
        let per_col = network.nodes_per_intermediate_layer.clone();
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
        crate::editor::draw_arc_arrow(ui);
        // Disabled layer count inputs.
        for i in 0..per_col.len() {
            let cx = if layer_count == 1 {
                col_x
            } else {
                first_x + i as f32 * dx
            };
            ui.text_input_ex(
                cx - l.s(43.0),
                l.y(301.0),
                l.s(85.0),
                l.s(39.0),
                &per_col[i].to_string(),
                false,
                false,
                crate::ui::TextAlign::Left,
                l.s(27.0),
            );
        }
    }

    fn tooltip(&self) -> Option<&'static str> {
        match self.tab {
            0 => [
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
                SIMULATION_RESET_TOOLTIP,
            ]
            .get(self.row)
            .copied(),
            1 => [
                NETWORK_LAYERS_PAUSE_TOOLTIP,
                NETWORK_RESET_TOOLTIP,
            ]
            .get(self.row)
            .copied(),
            3 => [
                EVOLVE_MUSCLE_STRENGTHS_TOOLTIP,
                VIBRATION_FILTER_TOOLTIP,
                ACTIVATION_FUNCTION_TOOLTIP,
                STATELESS_SIGMOID_TOOLTIP,
                SCALE_SENSOR_INPUTS_TOOLTIP,
                WEIGHT_INIT_TOOLTIP,
            ]
            .get(self.row)
            .copied(),
            _ => [
                "",
                CREDITS_TOOLTIP,
                "0.1.0",
                "keiwando.com/evolution",
                IMPRESSUM,
                QUIT_TOOLTIP,
            ]
            .get(self.row)
            .copied(),
        }
    }
}

fn draw_settings_button(ui: &Ui, label: &str, x: f32, y: f32, w: f32, h: f32) {
    let r = ui.rect(x, y, w, h);
    ui::draw_rectangle_rounded(r, 0.22, 8, Color::new(0.36, 0.36, 0.36, 1.0));
    ui.centered_heading(label, x + w * 0.5, y + h * 0.775, h * 0.75, WHITE);
}

fn row_count(tab: usize) -> usize {
    match tab {
        0 => 11,
        1 => 2,
        2 => 6,
        _ => 6,
    }
}

fn row_label(tab: usize, i: usize) -> &'static str {
    if tab == 0 {
        [
            "Population Size",
            "Simulation Time",
            "Task",
            "Keep Best Creatures",
            "Simulate In Batches",
            "Batch Size",
            "Selection Algorithm",
            "Recombination Algorithm",
            "Mutation Algorithm",
            "Mutation Rate",
            "Reset",
        ]
        .get(i)
        .copied()
        .unwrap_or("")
    } else if tab == 1 {
        ["Number of Layers", "Reset"].get(i).copied().unwrap_or("")
    } else if tab == 2 {
        [
            "Window Mode",
            "Credits",
            "Version",
            "Original Game",
            "Impressum",
            "Quit Game",
        ]
        .get(i)
        .copied()
        .unwrap_or("")
    } else {
        [
            "Evolve Muscle Strengths",
            "Disable Vibration",
            "Activation Function",
            "Stateless Sigmoid",
            "Scale Sensor Inputs",
            "Weight Initialization",
        ]
        .get(i)
        .copied()
        .unwrap_or("")
    }
}

fn name_objective(o: Objective) -> &'static str {
    o.name()
}

fn selection_name(a: SelectionAlgorithm) -> &'static str {
    a.name()
}

fn mutation_name(a: MutationAlgorithm) -> &'static str {
    crate::editor::mutation_name(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_tabs_keep_original_rows_and_add_experimental() {
        assert_eq!(row_count(0), 11);
        assert_eq!(row_count(1), 2);
        assert_eq!(row_count(2), 6);
        assert_eq!(row_count(3), 6);
        assert_eq!(row_label(2, 0), "Window Mode");
        assert_eq!(row_label(3, 0), "Evolve Muscle Strengths");
        assert_eq!(row_label(3, 1), "Disable Vibration");
        assert_eq!(row_label(3, 2), "Activation Function");
        assert_eq!(row_label(3, 3), "Stateless Sigmoid");
        assert_eq!(row_label(3, 4), "Scale Sensor Inputs");
        assert_eq!(row_label(3, 5), "Weight Initialization");
    }

    #[test]
    fn experimental_tab_exposes_activation_tooltip() {
        let pause = PauseState {
            tab: 3,
            row: 2,
            ..PauseState::default()
        };
        assert_eq!(pause.tooltip(), Some(ACTIVATION_FUNCTION_TOOLTIP));
    }
}
