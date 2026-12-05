//! Gallery overlay (`GalleryViewController`) and gallery recording playback
//! (`GalleryPlaybackScene` / `CreatureRecordingPlayer`).
//!
//! Evidence: `Keiwando.Evolution.UI/GalleryViewController.cs`,
//! `GalleryPlaybackController.cs`, `CreatureRecordingPlayer.cs`,
//! `Creature.cs` Update(), `DistanceMarkerSpawnerBehaviour.cs`, and the
//! reference captures `orig_gallery1.png`, `orig_gallery_full1.png`,
//! `orig_gallery_stats.png`, `orig_gallery_visibility.png`,
//! `orig_gallery_import_menu.png`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use macroquad::prelude::*;

use crate::data::binary::Reader;
use crate::data::creature::{BoneData, CreatureDesign, MuscleData, Objective};
use crate::data::gallery::{GalleryRecording, MovementData};
use crate::data::scene::SimulationSceneDescription;
use crate::prefs::SimulationPrefs;
use crate::ui::{self, Ui, INK};

const ORTHO: f32 = 12.24;
const GROUND_TOP: f32 = 0.03013;
const MARKER_BASE_X: f32 = -0.45;
const MARKER_BASE_Y: f32 = 1.63;
const MARKER_SPACING: f32 = 25.0;
const MARKER_LABEL_STEP: i32 = 5;

const GRID_LEFT: f32 = 224.0;
const GRID_TOP: f32 = 88.0;
const CARD_W: f32 = 372.0;
const CARD_H: f32 = 231.0;
const COL_PITCH: f32 = 390.0;
const ROW_PITCH: f32 = 246.0;
const COLUMNS: usize = 3;
const ROWS: usize = 3;
const CELLS: usize = COLUMNS * ROWS;

const BG_OVERLAY: Color = Color::new(0.0, 0.0, 0.0, 0.882);

pub enum GalleryEvent {
    None,
    Close,
}

struct GalleryEntry {
    filename: String,
    path: PathBuf,
    recording: GalleryRecording,
}

/// `CreatureRecordingSerializer.GetCreatureRecordingFilenames` orders the
/// files by `LastAccessTime` descending (`FileUtil.GetFilenamesInDirectory`).
fn load_entries() -> Vec<GalleryEntry> {
    let dir = crate::saves::persistent_data_dir().join("GalleryRecordings");
    let mut files: Vec<(SystemTime, String, PathBuf)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("evolutiongallery") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let meta = std::fs::metadata(&path).ok();
            let time = meta
                .as_ref()
                .and_then(|m| m.accessed().or_else(|_| m.modified()).ok())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            files.push((time, stem.to_string(), path));
        }
    }
    files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::new();
    for (_, filename, path) in files {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let mut reader = Reader::new(&bytes);
        let Some(recording) = GalleryRecording::decode_binary(&mut reader) else {
            continue;
        };
        out.push(GalleryEntry {
            filename,
            path,
            recording,
        });
    }
    out
}

fn format_number(value: f32) -> String {
    if (value - value.round()).abs() < 1e-5 {
        format!("{}", value.round() as i64)
    } else {
        format!("{}", value)
    }
}

fn objective_name(task: Objective) -> &'static str {
    task.name()
}

pub struct Gallery {
    entries: Vec<GalleryEntry>,
    page: usize,
    time: f32,
    /// Seconds since the grid cells (re)started their looping playback.
    cell_elapsed: f32,
    fullscreen: Option<usize>,
    full_elapsed: f32,
    show_stats: bool,
    visibility_open: bool,
    visibility_anim: f32,
    grid_more_open: bool,
    fullscreen_more_open: bool,
    delete_open: bool,
    delete_filename: String,
    prefs: SimulationPrefs,
    show_muscles: bool,
    show_muscle_contraction: bool,
    grid_visibility: f32,
    slider_drag: bool,
}

impl Gallery {
    pub fn new() -> Self {
        let prefs = SimulationPrefs::load();
        let entries = load_entries();
        let grid_visibility = prefs.default_grid_visibility;
        Self {
            entries,
            page: 0,
            time: 0.0,
            cell_elapsed: 0.0,
            fullscreen: None,
            full_elapsed: 0.0,
            show_stats: false,
            visibility_open: false,
            visibility_anim: 0.0,
            grid_more_open: false,
            fullscreen_more_open: false,
            delete_open: false,
            delete_filename: String::new(),
            prefs,
            show_muscles: prefs.show_muscles,
            show_muscle_contraction: prefs.show_muscle_contraction,
            grid_visibility,
            slider_drag: false,
        }
    }

    fn page_count(&self) -> usize {
        ((self.entries.len() + CELLS - 1) / CELLS).max(1)
    }

    fn clamp_page(&mut self) {
        self.page = self.page.min(self.page_count().saturating_sub(1));
    }

    fn reload(&mut self, focus_filename: Option<&str>) {
        let previous = self
            .fullscreen
            .and_then(|i| self.entries.get(i))
            .map(|e| e.filename.clone());
        self.entries = load_entries();
        self.fullscreen = previous.and_then(|name| {
            self.entries
                .iter()
                .position(|e| e.filename == name)
        });
        if let Some(name) = focus_filename {
            if let Some(index) = self.entries.iter().position(|e| e.filename == name) {
                self.page = index / CELLS;
            }
        }
        self.clamp_page();
        self.cell_elapsed = 0.0;
    }

    pub fn update_and_render(&mut self, ui: &Ui, dt: f32) -> GalleryEvent {
        self.time += dt;
        let target = if self.visibility_open { 1.0 } else { 0.0 };
        let speed = (dt * 6.0).max(0.0);
        if self.visibility_anim < target {
            self.visibility_anim = (self.visibility_anim + speed).min(1.0);
        } else if self.visibility_anim > target {
            self.visibility_anim = (self.visibility_anim - speed).max(0.0);
        }
        if self.fullscreen.is_some() {
            self.full_elapsed += dt;
        } else {
            self.cell_elapsed += dt;
        }

        // The original blurs the editor behind a 0.892 black overlay. The
        // editor frame is drawn by main before this call; we approximate the
        // blur by first drawing a ghosted editor grid + creature silhouette at
        // low alpha, then the dark overlay. This preserves the reference look
        // (ghosted chrome visible through the dim) without a blur shader.
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(1.0, 1.0, 1.0, 0.06),
        );
        // Ghosted vertical grid lines hint at the blurred editor canvas.
        for i in 0..16 {
            let x = i as f32 * screen_width() / 16.0;
            draw_line(
                x,
                0.0,
                x,
                screen_height(),
                1.0,
                Color::new(1.0, 1.0, 1.0, 0.05),
            );
        }
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            BG_OVERLAY,
        );

        match self.fullscreen {
            Some(index) => self.render_fullscreen(ui, index),
            None => self.render_grid(ui),
        }

        self.handle_input(ui)
    }

    // ---------------------------------------------------------------- grid

    fn render_grid(&self, ui: &Ui) {
        ui.centered_heading("GALLERY", 800.0, 69.5, 53.5, WHITE);

        for cell in 0..CELLS {
            let index = self.page * CELLS + cell;
            let Some(entry) = self.entries.get(index) else {
                continue;
            };
            let col = cell % COLUMNS;
            let row = cell / COLUMNS;
            let x = GRID_LEFT + col as f32 * COL_PITCH;
            let y = GRID_TOP + row as f32 * ROW_PITCH;
            self.draw_card(ui, Rect::new(x, y, CARD_W, CARD_H), entry);
        }

        self.render_grid_bottom_bar(ui);
        if self.grid_more_open {
            self.render_grid_more_menu(ui);
        }
        if self.delete_open {
            self.render_delete_dialog(ui);
        }
    }

    fn draw_card(&self, ui: &Ui, card: Rect, entry: &GalleryEntry) {
        ui::draw_rectangle_rounded(card, 0.035, 10, BG_OVERLAY);
        // The cell contents occupy x+1..x+w-2, y+3..y+h-4 (matching the
        // reference card crop) and have rounded corners of radius 8.
        let inner = Rect::new(card.x + 1.0, card.y + 3.0, card.w - 2.0, card.h - 5.0);
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(Some((
            inner.x as i32,
            inner.y as i32,
            inner.w as i32,
            inner.h as i32,
        )));
        draw_rectangle(
            inner.x,
            inner.y,
            inner.w,
            inner.h,
            Color::new(0.93, 0.93, 0.93, 1.0),
        );
        self.render_scene(ui, inner, &entry.recording, self.cell_elapsed, None);
        gl.quad_gl.scissor(None);
        // Mask the square scene corners with the overlay colour, emulating the
        // Mask Image's rounded clip.
        let r = 8.1;
        let t = 3.6;
        let (l, rgt) = (inner.x + r, inner.x + inner.w - r);
        let (top, bot) = (inner.y + r, inner.y + inner.h - r);
        for (cx, cy, rotation) in [
            (l, top, 180.0),
            (rgt, top, 270.0),
            (rgt, bot, 0.0),
            (l, bot, 90.0),
        ] {
            draw_arc(cx, cy, 8, r, rotation, t, 90.0, BG_OVERLAY);
        }
    }

    fn render_grid_bottom_bar(&self, ui: &Ui) {
        ui.heading("CLOSE", 52.5, 878.5, 43.0, WHITE);
        ui.centered_heading(
            &format!("Page {}/{}", self.page + 1, self.page_count()),
            800.0,
            876.0,
            32.0,
            WHITE,
        );
        let pages = self.page_count();
        let prev_color = if self.page > 0 {
            WHITE
        } else {
            Color::new(1.0, 1.0, 1.0, 0.154)
        };
        let next_color = if self.page + 1 < pages {
            WHITE
        } else {
            Color::new(1.0, 1.0, 1.0, 0.154)
        };
        draw_arrow(ui, 678.0, 847.0, 46.0, 36.0, false, prev_color);
        draw_arrow(ui, 876.0, 846.0, 46.0, 36.0, true, next_color);
        self.render_more_dots();
    }

    fn render_more_dots(&self) {
        for i in 0..3 {
            draw_circle(
                1504.5 + i as f32 * 29.5,
                854.5,
                7.5,
                WHITE,
            );
        }
    }

    fn render_grid_more_menu(&self, ui: &Ui) {
        let rect = Rect::new(1369.0, 723.0, 210.0, 66.0);
        ui::draw_rectangle_rounded(rect, 0.08, 8, Color::new(0.973, 0.973, 0.973, 1.0));
        ui::draw_rectangle_rounded_lines(
            rect,
            0.08,
            8,
            1.0,
            Color::new(0.78, 0.78, 0.78, 1.0),
        );
        let w = ui.heading_width("IMPORT", 43.0);
        ui.heading("IMPORT", 1474.0 - w * 0.5, 771.0, 43.0, INK);
    }

    // ---------------------------------------------------------- fullscreen

    fn render_fullscreen(&self, ui: &Ui, index: usize) {
        let entry = &self.entries[index];
        let viewport = Rect::new(0.0, 0.0, screen_width(), screen_height());
        draw_rectangle(
            0.0,
            0.0,
            viewport.w,
            viewport.h,
            Color::new(0.93, 0.93, 0.93, 1.0),
        );
        self.render_scene(ui, viewport, &entry.recording, self.full_elapsed, None);

        if self.show_stats {
            self.render_stats(ui, entry);
        }
        self.render_fullscreen_buttons(ui);
        if self.visibility_anim > 0.001 {
            self.render_visibility_panel(ui, entry);
        }
        self.render_fullscreen_bottom_bar(ui);
        if self.fullscreen_more_open {
            self.render_fullscreen_more_menu(ui);
        }
        if self.delete_open {
            self.render_delete_dialog(ui);
        }
    }

    fn render_fullscreen_buttons(&self, ui: &Ui) {
        self.render_small_button(
            ui,
            20.0,
            20.0,
            139.0,
            49.0,
            if self.show_stats {
                "Hide Stats"
            } else {
                "Show Stats"
            },
            53.0,
        );
        let vis_y = 17.0 + 240.0 * self.visibility_anim;
        self.render_small_button(
            ui,
            712.0,
            vis_y,
            176.0,
            52.0,
            "Visibility",
            vis_y + 36.0,
        );
    }

    fn render_small_button(
        &self,
        ui: &Ui,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        label: &str,
        baseline: f32,
    ) {
        let rect = Rect::new(x, y, w, h);
        ui::draw_rectangle_rounded(rect, 0.12, 8, Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0));
        ui::draw_rectangle_rounded_lines(
            rect,
            0.12,
            8,
            1.0,
            Color::new(104.0 / 255.0, 104.0 / 255.0, 104.0 / 255.0, 1.0),
        );
        let tw = ui.heading_width(label, 24.0);
        ui.heading(label, x + w * 0.5 - tw * 0.5, baseline, 24.0, INK);
    }

    fn render_stats(&self, ui: &Ui, entry: &GalleryEntry) {
        let rec = &entry.recording;
        let stats = &rec.stats;
        let fitness = (stats.fitness * 1000.0).round() / 10.0;
        let mut lines: Vec<String> = vec![
            rec.design.name.clone(),
            format!("Fitness: {}%", format_number(fitness)),
            format!("Generation: {}", rec.generation),
            format!("Task: {}", objective_name(rec.task)),
            String::new(),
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
            String::new(),
            format!(
                "Neural Net: {} layers",
                rec.network_settings.nodes_per_intermediate_layer.len() + 2
            ),
        ];
        let total = rec.network_input_count + stats.number_of_muscles;
        let mut nodes = format!("{} nodes ({}", total, rec.network_input_count);
        for n in &rec.network_settings.nodes_per_intermediate_layer {
            nodes.push_str(&format!(" + {}", n));
        }
        nodes.push_str(&format!(" + {})", rec.network_output_count));
        lines.push(nodes);

        let color = Color::new(0.196, 0.196, 0.196, 1.0);
        for (i, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            ui.heading(line, 20.0, 112.0 + 30.24 * i as f32, 25.2, color);
        }
    }

    fn render_visibility_panel(&self, ui: &Ui, entry: &GalleryEntry) {
        let slide = (1.0 - self.visibility_anim) * 250.0;
        let panel = Rect::new(524.0, -20.0 - slide, 551.0, 255.0);
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.scissor(Some((524, 0, 551, 253)));
        ui::draw_rectangle_rounded(
            panel,
            0.035,
            10,
            Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0),
        );
        ui::draw_rectangle_rounded_lines(
            panel,
            0.035,
            10,
            1.0,
            Color::new(74.0 / 255.0, 74.0 / 255.0, 74.0 / 255.0, 1.0),
        );
        let labels = [
            ("GRID VISIBILITY", 46.0),
            ("SHOW MUSCLES", 104.0),
            ("SHOW MUSCLE CONTRACTION", 164.0),
        ];
        for (text, y) in labels {
            // TMP autosizing: the labels share a 250 px width; the long
            // contraction label shrinks to fit.
            let mut size = 32.9;
            let width = ui.heading_width(text, size);
            if width > 250.0 {
                size *= 250.0 / width;
            }
            ui.heading(text, 559.0, y - slide, size, INK);
        }
        let disabled = !self.show_muscles;
        let alpha = if disabled { 0.5 } else { 1.0 };
        ui.heading(
            "EXPANDING",
            559.0,
            198.0 - slide,
            26.3,
            Color::new(0.27, 0.66, 0.77, alpha),
        );
        ui.heading(
            "CONTRACTING",
            703.0,
            198.0 - slide,
            26.3,
            Color::new(0.82, 0.0, 0.0, alpha),
        );
        // Grid visibility slider.
        let track = Rect::new(865.0, 26.5 - slide, 174.0, 18.0);
        ui::draw_rectangle_rounded(track, 0.5, 10, Color::new(0.84, 0.84, 0.84, 1.0));
        let fill_w = 16.0 + self.grid_visibility.clamp(0.0, 1.0) * 157.0;
        if fill_w > 6.0 {
            ui::draw_rectangle_rounded(
                Rect::new(track.x + 1.0, track.y + 1.0, fill_w - 1.0, 16.0),
                0.5,
                10,
                WHITE,
            );
        }
        ui::draw_rectangle_rounded_lines(
            track,
            0.5,
            10,
            1.0,
            Color::new(0.35, 0.35, 0.35, 1.0),
        );
        let cx = track.x + fill_w;
        draw_circle(
            cx,
            track.y + 9.0,
            16.5,
            Color::new(0.961, 0.961, 0.961, 1.0),
        );
        draw_circle_lines(
            cx,
            track.y + 9.0,
            16.5,
            1.4,
            Color::new(0.38, 0.38, 0.38, 1.0),
        );
        self.render_toggle(
            ui,
            970.0,
            76.0 - slide,
            self.show_muscles,
            1.0,
        );
        self.render_toggle(
            ui,
            970.0,
            136.0 - slide,
            self.show_muscle_contraction && self.show_muscles,
            if disabled { 0.5 } else { 1.0 },
        );
        gl.quad_gl.scissor(None);
        let _ = entry;
    }

    fn render_toggle(&self, _ui: &Ui, x: f32, y: f32, on: bool, alpha: f32) {
        let color = if on {
            Color::new(0.106, 0.263, 0.31, alpha)
        } else {
            Color::new(0.5, 0.5, 0.5, alpha)
        };
        ui::draw_rectangle_rounded(Rect::new(x, y, 71.0, 35.0), 0.5, 16, color);
        let knob = if on { x + 53.5 } else { x + 17.5 };
        draw_circle(knob, y + 17.5, 15.0, Color::new(1.0, 1.0, 1.0, alpha));
    }

    fn render_fullscreen_bottom_bar(&self, ui: &Ui) {
        ui.heading("CLOSE", 36.5, 871.5, 55.2, Color::new(0.196, 0.196, 0.196, 1.0));
        let count = self.entries.len();
        let index = self.fullscreen.unwrap_or(0);
        let color = Color::new(0.196, 0.196, 0.196, 1.0);
        let disabled = Color::new(0.196, 0.196, 0.196, 0.2);
        draw_arrow(
            ui,
            713.0,
            837.0,
            44.0,
            36.0,
            false,
            if index > 0 { color } else { disabled },
        );
        draw_arrow(
            ui,
            842.0,
            837.0,
            44.0,
            36.0,
            true,
            if index + 1 < count { color } else { disabled },
        );
        for i in 0..3 {
            draw_circle(
                1504.5 + i as f32 * 29.5,
                854.5,
                7.5,
                Color::new(0.196, 0.196, 0.196, 1.0),
            );
        }
    }

    fn render_fullscreen_more_menu(&self, ui: &Ui) {
        for (label, y) in [("EXPORT", 633.0), ("DELETE", 723.0)] {
            let rect = Rect::new(1369.0, y, 210.0, 66.0);
            ui::draw_rectangle_rounded(
                rect,
                0.08,
                8,
                Color::new(0.973, 0.973, 0.973, 1.0),
            );
            ui::draw_rectangle_rounded_lines(
                rect,
                0.08,
                8,
                1.0,
                Color::new(0.78, 0.78, 0.78, 1.0),
            );
            let w = ui.heading_width(label, 43.0);
            ui.heading(label, 1474.0 - w * 0.5, y + 48.0, 43.0, INK);
        }
    }

    fn render_delete_dialog(&self, ui: &Ui) {
        draw_rectangle(
            0.0,
            0.0,
            screen_width(),
            screen_height(),
            Color::new(0.0, 0.0, 0.0, 0.93),
        );
        // Legacy Text: Bebas Neue 39 on the 500x500 canvas, with a trailing
        // space before the explicit line break.
        let lines = ["DO YOU REALLY WANT TO ", "DELETE THIS FILE?"];
        for (i, line) in lines.iter().enumerate() {
            let w = ui.heading_width(line, 70.2);
            ui.heading(line, 800.0 - w * 0.5, 233.0 + 84.0 * i as f32, 70.2, WHITE);
        }
        let mut name_lines: Vec<String> = Vec::new();
        let mut current = String::new();
        for word in self.delete_filename.split(' ') {
            let candidate = if current.is_empty() {
                word.to_string()
            } else {
                format!("{current} {word}")
            };
            if ui.bold_width(&candidate, 48.0) * 1.03 > 590.0 && !current.is_empty() {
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
            let w = ui.bold_width(line, 48.0) * 1.03;
            ui.bold_text_aspect(
                line,
                800.0 - w * 0.5,
                411.0 + 54.0 * i as f32,
                48.0,
                WHITE,
                1.03,
            );
        }
        let red = "THIS CANNOT BE UNDONE!";
        let rw = ui.heading_width(red, 56.0);
        ui.heading(
            red,
            800.0 - rw * 0.5,
            574.0,
            56.0,
            Color::new(200.0 / 255.0, 38.0 / 255.0, 34.0 / 255.0, 1.0),
        );
        for (label, x, w, color) in [
            (
                "DELETE",
                478.0,
                302.0,
                Color::new(200.0 / 255.0, 38.0 / 255.0, 34.0 / 255.0, 1.0),
            ),
            (
                "CANCEL",
                819.0,
                303.0,
                Color::new(41.0 / 255.0, 65.0 / 255.0, 72.0 / 255.0, 1.0),
            ),
        ] {
            ui::draw_rectangle_rounded(
                Rect::new(x, 626.0, w, 99.0),
                0.1,
                8,
                Color::new(0.957, 0.957, 0.957, 1.0),
            );
            let lw = ui.heading_width(label, 66.0);
            ui.heading(label, x + w * 0.5 - lw * 0.5, 703.0, 66.0, color);
        }
    }

    // ---------------------------------------------------------- scene draw

    fn camera_for(
        &self,
        scene: &SimulationSceneDescription,
        target: Vec2,
        viewport_h: f32,
    ) -> (Vec2, f32) {
        let ppu = viewport_h / (2.0 * ORTHO);
        let cp = &scene.camera_control_points;
        let pivot = if target.x <= cp[0].x {
            cp[0].pivot
        } else if target.x >= cp[1].x {
            cp[1].pivot
        } else {
            let t = (target.x - cp[0].x) / (cp[1].x - cp[0].x).max(1e-6);
            (cp[0].pivot + t * (cp[1].pivot - cp[0].pivot)).clamp(0.0, 1.0)
        };
        let base_y = -(pivot - 0.5) * (2.0 * ORTHO);
        let visible_h = 2.0 * ORTHO;
        let start = base_y + 0.25 * visible_h;
        let end = base_y + 0.4 * visible_h;
        let t = ((target.y - start) / (end - start)).clamp(0.0, 1.0);
        let eased = t * t * (3.0 - 2.0 * t);
        let y = base_y.max(base_y + (target.y - base_y) * eased);
        (Vec2::new(target.x, y), ppu)
    }

    fn project(viewport: Rect, camera: Vec2, ppu: f32, p: Vec2) -> Vec2 {
        Vec2::new(
            viewport.x + viewport.w * 0.5 + (p.x - camera.x) * ppu,
            viewport.y + viewport.h * 0.5 - (p.y - camera.y) * ppu,
        )
    }

    fn render_scene(
        &self,
        ui: &Ui,
        viewport: Rect,
        recording: &GalleryRecording,
        elapsed: f32,
        ground_override: Option<f32>,
    ) {
        let pose = sample_pose(recording, elapsed);
        let target = pose.center();
        let (camera, ppu) = self.camera_for(&recording.scene, target, viewport.h);

        let ground_y = ground_override.unwrap_or_else(|| {
            Self::project(viewport, camera, ppu, Vec2::new(camera.x, GROUND_TOP)).y
        });
        if ground_y < viewport.y + viewport.h {
            if let Some(texture) = &ui.ground {
                let tile_world = 20.0;
                let tile = tile_world * ppu;
                let world_left = camera.x - viewport.w * 0.5 / ppu;
                let mut x = viewport.x - (world_left / tile_world).rem_euclid(1.0) * tile;
                while x < viewport.x + viewport.w {
                    draw_texture_ex(
                        texture,
                        x,
                        ground_y,
                        Color::new(0.42, 0.42, 0.44, 1.0),
                        DrawTextureParams {
                            dest_size: Some(Vec2::new(
                                tile,
                                viewport.y + viewport.h - ground_y,
                            )),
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
                    viewport.x,
                    ground_y,
                    viewport.w,
                    viewport.y + viewport.h - ground_y,
                    ui::GROUND_FALLBACK,
                );
            }
        }

        let marker_size = 52.0 * (viewport.h / 900.0);
        for i in 1..=100 {
            let x = MARKER_BASE_X + MARKER_SPACING * i as f32;
            let p = Self::project(
                viewport,
                camera,
                ppu,
                Vec2::new(x, MARKER_BASE_Y),
            );
            if p.x < viewport.x - 120.0 || p.x > viewport.x + viewport.w + 120.0 {
                continue;
            }
            let label = (i * MARKER_LABEL_STEP).to_string();
            let w = measure_text(
                &label,
                ui.heading.as_ref(),
                marker_size as u16,
                1.0,
            )
            .width;
            draw_text_ex(
                &label,
                p.x - w * 0.5,
                p.y + marker_size * 0.72,
                TextParams {
                    font: ui.heading.as_ref(),
                    font_size: marker_size as u16,
                    color: Color::new(0.784, 0.784, 0.784, 1.0),
                    ..Default::default()
                },
            );
        }

        let distance = crate::simulation::objective_distance(&recording.stats, recording.task);
        if distance.is_finite() {
            let p = Self::project(
                viewport,
                camera,
                ppu,
                Vec2::new(MARKER_BASE_X + distance, MARKER_BASE_Y),
            );
            if p.x > viewport.x - 80.0 && p.x < viewport.x + viewport.w + 80.0 {
                draw_flag(ui, p, ppu);
            }
        }

        self.render_pose(ui, viewport, camera, ppu, recording, &pose);
    }

    fn render_pose(
        &self,
        ui: &Ui,
        viewport: Rect,
        camera: Vec2,
        ppu: f32,
        recording: &GalleryRecording,
        pose: &Pose,
    ) {
        let design = &recording.design;
        let bone_color = Color::new(0.23, 0.23, 0.24, 1.0);
        let bone_width = 0.5 * ppu;
        let project = |p: Vec2| Self::project(viewport, camera, ppu, p);

        for bone in &design.bones {
            let Some(a) = pose.joint_by_id(bone.start_joint_id) else {
                continue;
            };
            let Some(b) = pose.joint_by_id(bone.end_joint_id) else {
                continue;
            };
            let pa = project(a);
            let pe = project(b);
            if bone.is_wing {
                crate::ui::draw_wing(ui, pa, pe, ppu, bone.inverted, 1.0);
            }
            crate::ui::draw_bone_shaded(pa, pe, bone_width, bone_color);
        }

        if self.show_muscles {
            for (index, muscle) in design.muscles.iter().enumerate() {
                let Some(start) = pose.bone_center(bone_by_id(design, muscle.start_bone_id)) else {
                    continue;
                };
                let Some(end) = pose.bone_center(bone_by_id(design, muscle.end_bone_id)) else {
                    continue;
                };
                let pa = project(start);
                let pe = project(end);
                let force = pose
                    .muscle_forces
                    .get(index)
                    .copied()
                    .unwrap_or(0.0);
                let ratio = (force.abs() / muscle.strength.max(1e-6)).clamp(0.0, 1.0);
                let width = (0.5 + 1.0 * ratio) * ppu;
                let (core, rim) = if force < 0.0 && muscle.can_expand {
                    (crate::ui::MUSCLE_BLUE_CORE, crate::ui::MUSCLE_BLUE_RIM)
                } else {
                    (crate::ui::MUSCLE_RED_CORE, crate::ui::MUSCLE_RED_RIM)
                };
                let w = if self.show_muscle_contraction {
                    width
                } else {
                    0.5 * ppu
                };
                crate::ui::draw_muscle_spindle(pa, pe, w, core, rim, 1.0);
            }
        }

        for joint in &design.joints {
            let Some(p) = pose.joint_by_id(joint.id) else {
                continue;
            };
            let p = project(p);
            let r = 0.45 * ppu;
            crate::ui::draw_joint_shaded(p, r, false, 1.0);
        }
        let _ = ui;
    }

    // ---------------------------------------------------------------- input

    fn handle_input(&mut self, ui: &Ui) -> GalleryEvent {
        if self.delete_open {
            if is_mouse_button_released(MouseButton::Left) {
                if ui.hit(478.0, 626.0, 302.0, 99.0) {
                    let path = self
                        .fullscreen
                        .and_then(|i| self.entries.get(i))
                        .map(|e| e.path.clone());
                    if let Some(path) = path {
                        let _ = std::fs::remove_file(path);
                    }
                    // DeleteConfirmationDialog's handler exits fullscreen and
                    // reloads the gallery.
                    self.fullscreen = None;
                    self.full_elapsed = 0.0;
                    self.delete_open = false;
                    self.reload(None);
                    return GalleryEvent::None;
                }
                if ui.hit(819.0, 626.0, 303.0, 99.0) {
                    self.delete_open = false;
                }
            }
            return GalleryEvent::None;
        }

        if self.fullscreen.is_some() {
            self.handle_fullscreen_input(ui);
        } else if self.handle_grid_input(ui) {
            return GalleryEvent::Close;
        }
        GalleryEvent::None
    }

    /// Returns true when the Close button was pressed.
    fn handle_grid_input(&mut self, ui: &Ui) -> bool {
        let mut close = false;
        if is_mouse_button_released(MouseButton::Left) {
            // Import menu takes priority over the dots button.
            if self.grid_more_open && ui.hit(1369.0, 723.0, 210.0, 66.0) {
                self.grid_more_open = false;
                self.import_recording();
                return false;
            }
            if ui.hit(1470.0, 830.0, 126.0, 50.0) {
                self.grid_more_open = !self.grid_more_open;
                return false;
            }
            if self.grid_more_open && !ui.hit(1369.0, 723.0, 210.0, 66.0) {
                self.grid_more_open = false;
            }
            if ui.hit(0.0, 820.0, 300.0, 80.0) {
                self.grid_more_open = false;
                close = true;
            }
            if ui.hit(670.0, 840.0, 60.0, 50.0) {
                if self.page > 0 {
                    self.page -= 1;
                    self.cell_elapsed = 0.0;
                }
            } else if ui.hit(868.0, 840.0, 60.0, 50.0) {
                if self.page + 1 < self.page_count() {
                    self.page += 1;
                    self.cell_elapsed = 0.0;
                }
            }
            for cell in 0..CELLS {
                let index = self.page * CELLS + cell;
                if index >= self.entries.len() {
                    break;
                }
                let col = (cell % COLUMNS) as f32;
                let row = (cell / COLUMNS) as f32;
                let rect = Rect::new(
                    GRID_LEFT + col * COL_PITCH,
                    GRID_TOP + row * ROW_PITCH,
                    CARD_W,
                    CARD_H,
                );
                if ui.hit(rect.x, rect.y, rect.w, rect.h) {
                    self.fullscreen = Some(index);
                    self.full_elapsed = 0.0;
                    self.show_stats = false;
                    self.visibility_open = false;
                    self.visibility_anim = 0.0;
                    self.fullscreen_more_open = false;
                    break;
                }
            }
        }
        close
    }

    fn handle_fullscreen_input(&mut self, ui: &Ui) {
        if is_mouse_button_down(MouseButton::Left) && self.visibility_open {
            if (self.slider_drag || ui.hit(850.0, 19.0, 200.0, 34.0))
                && ui.hit(850.0, 19.0, 200.0, 34.0)
            {
                self.slider_drag = true;
                let value = ((ui.mouse.x - 873.0) / 157.0).clamp(0.0, 1.0);
                self.set_grid_visibility(value);
            }
        }
        if !is_mouse_button_down(MouseButton::Left) {
            self.slider_drag = false;
        }
        if is_mouse_button_released(MouseButton::Left) {
            if self.fullscreen_more_open {
                let index = self.fullscreen.unwrap();
                if ui.hit(1369.0, 633.0, 210.0, 66.0) {
                    self.fullscreen_more_open = false;
                    self.export_recording(index);
                    return;
                }
                if ui.hit(1369.0, 723.0, 210.0, 66.0) {
                    self.fullscreen_more_open = false;
                    self.delete_filename = self.entries[index].filename.clone();
                    self.delete_open = true;
                    return;
                }
                if !ui.hit(1470.0, 830.0, 126.0, 50.0)
                    && !ui.hit(1369.0, 633.0, 210.0, 155.0)
                {
                    self.fullscreen_more_open = false;
                }
            }
            if ui.hit(20.0, 20.0, 139.0, 49.0) {
                self.show_stats = !self.show_stats;
                return;
            }
            let vis_y = 17.0 + 240.0 * self.visibility_anim;
            if ui.hit(712.0, vis_y, 176.0, 52.0) {
                self.visibility_open = !self.visibility_open;
                return;
            }
            if self.visibility_open {
                // Slider interaction.
                if ui.hit(865.0, 19.0, 174.0, 34.0) || self.slider_drag {
                    let value = ((ui.mouse.x - 873.0) / 157.0).clamp(0.0, 1.0);
                    self.set_grid_visibility(value);
                }
                if ui.hit(960.0, 68.0, 90.0, 50.0) {
                    self.show_muscles = !self.show_muscles;
                    crate::prefs::set_show_muscles(self.show_muscles);
                    if !self.show_muscles {
                        self.show_muscle_contraction = false;
                        crate::prefs::set_show_muscle_contraction(false);
                    }
                    return;
                }
                if ui.hit(960.0, 128.0, 90.0, 50.0) && self.show_muscles {
                    self.show_muscle_contraction = !self.show_muscle_contraction;
                    crate::prefs::set_show_muscle_contraction(self.show_muscle_contraction);
                    return;
                }
            }
            if ui.hit(0.0, 820.0, 300.0, 80.0) {
                self.fullscreen = None;
                self.fullscreen_more_open = false;
                self.cell_elapsed = 0.0;
                return;
            }
            if ui.hit(700.0, 830.0, 70.0, 60.0) {
                if let Some(index) = self.fullscreen {
                    if index > 0 {
                        self.fullscreen = Some(index - 1);
                        self.full_elapsed = 0.0;
                    }
                }
                return;
            }
            if ui.hit(825.0, 830.0, 70.0, 60.0) {
                if let Some(index) = self.fullscreen {
                    if index + 1 < self.entries.len() {
                        self.fullscreen = Some(index + 1);
                        self.full_elapsed = 0.0;
                    }
                }
                return;
            }
            if ui.hit(1470.0, 830.0, 126.0, 50.0) {
                self.fullscreen_more_open = !self.fullscreen_more_open;
                return;
            }
        } else {
            self.slider_drag = false;
        }
    }

    fn set_grid_visibility(&mut self, value: f32) {
        self.grid_visibility = value;
        let flying = self
            .fullscreen
            .and_then(|i| self.entries.get(i))
            .map(|e| e.recording.task == Objective::Flying)
            .unwrap_or(false);
        crate::prefs::set_grid_visibility(value, flying);
    }

    fn import_recording(&mut self) {
        let Some(path) = crate::native_dialog::open_file(
            "Import Recording",
            "Evolution Gallery (*.evolutiongallery)",
            "*.evolutiongallery",
        ) else {
            return;
        };
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let mut reader = Reader::new(&bytes);
        let Some(recording) = GalleryRecording::decode_binary(&mut reader) else {
            return;
        };
        if let Some(name) = crate::saves::save_gallery(&recording) {
            self.reload(Some(&name));
        }
    }

    fn export_recording(&mut self, index: usize) {
        let Some(entry) = self.entries.get(index) else {
            return;
        };
        let suggested = format!("{}.evolutiongallery", entry.filename);
        let dir = crate::saves::persistent_data_dir().join("GalleryRecordings");
        let Some(path) = crate::native_dialog::save_file(
            "Export Recording",
            "Evolution Gallery (*.evolutiongallery)",
            "*.evolutiongallery",
            "evolutiongallery",
            &suggested,
            Some(&dir),
        ) else {
            return;
        };
        let _ = std::fs::write(path, std::fs::read(&entry.path).unwrap_or_default());
    }
}

fn bone_by_id(design: &CreatureDesign, id: i32) -> Option<&BoneData> {
    design.bones.iter().find(|b| b.id == id)
}

struct Pose {
    joints: Vec<Vec2>,
    joint_ids: Vec<i32>,
    muscle_forces: Vec<f32>,
    bone_centers: HashMap<i32, Vec2>,
}

impl Pose {
    fn center(&self) -> Vec2 {
        if self.joints.is_empty() {
            return Vec2::ZERO;
        }
        let sum = self
            .joints
            .iter()
            .fold(Vec2::ZERO, |acc, p| acc + *p);
        sum / self.joints.len() as f32
    }

    fn joint_by_id(&self, id: i32) -> Option<Vec2> {
        self.joint_ids
            .iter()
            .position(|&i| i == id)
            .and_then(|i| self.joints.get(i).copied())
    }

    fn bone_center(&self, bone: Option<&BoneData>) -> Option<Vec2> {
        bone.and_then(|b| self.bone_centers.get(&b.id).copied())
    }
}

fn sample_pose(recording: &GalleryRecording, elapsed: f32) -> Pose {
    let movement: &MovementData = &recording.movement;
    let design = &recording.design;
    let mut joints: Vec<Vec2> = design.joints.iter().map(|j| j.position).collect();
    let joint_ids: Vec<i32> = design.joints.iter().map(|j| j.id).collect();
    let mut forces = vec![0.0f32; design.muscles.len()];

    let n = movement.sample_count();
    if n > 0 {
        let last = movement.timestamps[n - 1];
        let t = if last > 0.0001 {
            elapsed % last
        } else {
            0.0
        };
        let mut sample = 0usize;
        let mut interp = 0.0f32;
        for i in 1..n {
            let time = movement.timestamps[i];
            if time > t {
                sample = i - 1;
                let dt = time - movement.timestamps[i - 1];
                interp = if dt > 0.0001 {
                    ((t - movement.timestamps[i - 1]) / dt).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                break;
            }
            sample = i;
            interp = 0.0;
        }
        for (index, row) in movement.joint_positions.iter().enumerate() {
            if let Some(&a) = row.get(sample) {
                let b = row.get(sample + 1).copied().unwrap_or(a);
                if index < joints.len() {
                    joints[index] = a.lerp(b, interp);
                }
            }
        }
        for (index, force) in forces.iter_mut().enumerate() {
            if let Some(row) = movement.muscle_forces.get(index) {
                *force = row.get(sample).copied().unwrap_or(0.0);
            }
        }
    }

    let mut bone_centers = HashMap::new();
    for bone in &design.bones {
        let a = joints
            .iter()
            .enumerate()
            .find(|(i, _)| joint_ids.get(*i).copied() == Some(bone.start_joint_id))
            .map(|(_, p)| *p);
        let b = joints
            .iter()
            .enumerate()
            .find(|(i, _)| joint_ids.get(*i).copied() == Some(bone.end_joint_id))
            .map(|(_, p)| *p);
        if let (Some(a), Some(b)) = (a, b) {
            bone_centers.insert(bone.id, (a + b) * 0.5);
        }
    }

    Pose {
        joints,
        joint_ids,
        muscle_forces: forces,
        bone_centers,
    }
}

/// The arrow sprite is 64x64 with 4..58 x 13..55 opaque content. `visible_*`
/// is the on-screen content rectangle measured from the reference UI.
fn draw_arrow(
    ui: &Ui,
    visible_x: f32,
    visible_y: f32,
    visible_w: f32,
    visible_h: f32,
    flip: bool,
    color: Color,
) {
    let Some(tex) = &ui.left_arrow else {
        return;
    };
    let w = visible_w * 64.0 / 54.0;
    let h = visible_h * 64.0 / 42.0;
    let left = if flip { 6.0 } else { 4.0 };
    let x = visible_x - left / 64.0 * w;
    let y = visible_y - 13.0 / 64.0 * h;
    ui.image(tex, x, y, w, h, None, flip, color);
}

fn draw_flag(ui: &Ui, p: Vec2, ppu: f32) {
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
    }
}

impl Default for Gallery {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
fn _unused(_: &Path, _: &[MuscleData]) {}
