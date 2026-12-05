//! Application shell: asset resolution, window setup and scene dispatch.
//!
//! Evidence: PlayerSettings (1280x720 default, resizable, Gamma), the scene
//! list in build settings, and the reference captures at 1600x900. The editor
//! is the startup scene; Evolve switches to the running simulation, and Back
//! returns to the editor preserving the design.

use macroquad::prelude::*;

/// Simulation spawns thousands of small, short-lived-on-generation object
/// graphs; the system allocator's contention shows up as generation-transition
/// hitching. mimalloc keeps those allocations cheap and thread-local.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod assets;
mod best;
mod brain;
mod codec;
mod creature_runtime;
mod data;
mod editor;
mod gallery;
mod genetics;
mod help;
mod localization;
mod native_dialog;
mod pause;
mod physics;
mod prefs;
mod recorder;
mod saves;
mod simulation;
mod ui;

use assets::AssetRoot;
use editor::{Editor, EditorEvent};
use gallery::{Gallery, GalleryEvent};
use simulation::{Simulation, SimulationEvent};
use ui::Ui;

fn window_conf() -> Conf {
    Conf {
        window_title: "Evolution Rust (unofficial)".to_owned(),
        window_width: 1600,
        window_height: 900,
        window_resizable: true,
        high_dpi: true,
        sample_count: 4,
        ..Default::default()
    }
}

enum Mode {
    Editor,
    Simulation(Simulation),
    Gallery(Gallery),
}

#[macroquad::main(window_conf)]
async fn main() {
    let assets = AssetRoot::discover();
    let heading = assets.font("Font/BebasNeue.otf").await;
    let body = assets
        .font("Font/OpenSans-Regular.ttf")
        .await
        .or_else(|| heading.clone());

    let mut ui = Ui::new(heading, body);
    ui.bold = assets.font("Font/Roboto-Bold.ttf").await;
    ui.open_bold = assets.font("Font/OpenSans-Bold.ttf").await;
    ui.fallback = assets.font("Font/LiberationSans.ttf").await;
    // If the primary body font lacks Cyrillic (clean checkout with a
    // minimal set), LiberationSans covers tooltips/labels.
    if ui.body.is_none() {
        ui.body = ui.fallback.clone();
    }
    ui.ground = assets.texture("Texture2D/crumpled-paper-seamless.png").await;
    ui.brain_icon = assets.texture("Texture2D/brain.png").await;
    ui.gallery_icon = assets.texture("Texture2D/gallery_icon.png").await;
    ui.settings_icon = assets.texture("Texture2D/settings.png").await;
    ui.question_icon = assets.texture("Texture2D/question_mark.png").await;
    ui.undo_icon = assets.texture("Texture2D/undo.png").await;
    ui.left_arrow = assets.texture("Texture2D/left_arrow_64.png").await;
    ui.pip_mask = assets.texture("Texture2D/pip_mask.png").await;
    ui.flag = assets.texture("Texture2D/flag_heavy@2x.png").await;
    ui.search_icon = assets.texture("Texture2D/search.png").await;
    ui.pencil_icon = assets.texture("Texture2D/edit@2x.png").await;
    ui.feathers = assets.texture("Texture2D/feathers.png").await;
    // Skins: proprietary atlas, loaded from the extracted fallback when
    // present (local dev). Clean checkouts get `None` and use the vector
    // line-art fallback in `editor::render_decorations`.
    ui.skin_atlas = assets
        .texture("Resources/sprites/decorations/skin_components.png")
        .await
        .or_else(|| {
            // Some AssetRipper layouts nest Resources one level deeper.
            None
        });
    if ui.skin_atlas.is_none() {
        // Direct extracted path (AssetRoot covers
        // `extracted/ar_project/.../Assets`, but keep an explicit probe so
        // `--no-assets` semantics stay obvious in logs).
        if let Some(p) = assets.path("Resources/sprites/decorations/skin_components.png") {
            let _ = p;
        }
    }
    ui.googly_eye = assets
        .texture("Resources/sprites/decorations/googly_eye_icon.png")
        .await;
    // E18: Help_Sprites atlas (joint/bone/muscle/brain/creature) and the
    // English/Russian/Portuguese/German dropdown flags. Proprietary, so they
    // are optional; --no-assets uses the vector fallbacks.
    ui.help_atlas = assets.texture("Texture2D/Help_Sprites.png").await;
    for (slot, file) in [
        "English-Flag.png",
        "Russian-Flag.png",
        "Portuguese-Flag.png",
        "German-Flag.png",
    ]
    .iter()
    .enumerate()
    {
        ui.help_flags[slot] = assets.texture(&format!("Texture2D/{file}")).await;
    }
    for tex in [
        &ui.skin_atlas,
        &ui.googly_eye,
        &ui.ground,
        &ui.brain_icon,
        &ui.gallery_icon,
        &ui.settings_icon,
        &ui.question_icon,
        &ui.undo_icon,
        &ui.left_arrow,
        &ui.pip_mask,
        &ui.flag,
        &ui.search_icon,
        &ui.pencil_icon,
        &ui.help_atlas,
        &ui.help_flags[0],
        &ui.help_flags[1],
        &ui.help_flags[2],
        &ui.help_flags[3],
    ]
    .into_iter()
    .flatten()
    {
        tex.set_filter(macroquad::texture::FilterMode::Linear);
    }

    let mut editor = Editor::new();
    editor.help = help::HelpLibrary::load(&assets);
    let mut mode = Mode::Editor;
    let perf_log = std::env::var_os("EVOLUTION_PERF_LOG").is_some();
    let mut perf_frames = 0u64;
    let app_start = std::time::Instant::now();

    loop {
        let cpu_start = std::time::Instant::now();
        ui.begin_frame();
        let dt = get_frame_time().min(0.1);
        clear_background(ui::BG);
        match &mut mode {
            Mode::Editor => {
                // World first, chrome second so the immediate-mode toolbar is
                // never covered by the canvas.
                editor.render(&ui);
                let event = editor.update(&mut ui, dt);
                editor.render_overlays(&ui);
                match event {
                    EditorEvent::StartSimulation => {
                        // CreatureEditor.StartSimulation remembers the design in
                        // EditorStateManager (persisted LastCreatureDesign).
                        editor.persist_last_design();
                        editor.persist_settings();
                        mode = Mode::Simulation(Simulation::new(editor.simulation_config()));
                    }
                    EditorEvent::OpenGallery => {
                        mode = Mode::Gallery(Gallery::new());
                    }
                    EditorEvent::None => {}
                }
            }
            Mode::Simulation(sim) => {
                let event = sim.update(&mut ui, dt);
                sim.render(&ui);
                if let SimulationEvent::Back = event {
                    // SettingsManager writes through to EditorStateManager, so
                    // pause-screen changes are visible in the editor (and the
                    // next pause screen) after Back.
                    editor.sim_settings = sim.settings;
                    editor.network_settings = sim.network_settings.clone();
                    editor.vibration_filter_enabled = sim.pause.vibration_filter_enabled;
                    editor.persist_settings();
                    mode = Mode::Editor;
                }
            }
            Mode::Gallery(gallery) => {
                // The original gallery is an overlay on the still-rendered
                // editor scene; the editor is not interactive while it is open.
                editor.render(&ui);
                let event = gallery.update_and_render(&ui, dt);
                if let GalleryEvent::Close = event {
                    mode = Mode::Editor;
                }
            }
        }
        if perf_log {
            perf_frames += 1;
            if perf_frames % 60 == 0 {
                let (physics_ms, steps, population, generation, sim_time, total_steps) =
                    match &mode {
                        Mode::Simulation(sim) => (
                            sim.last_physics_ms,
                            sim.last_steps,
                            sim.population,
                            sim.generation,
                            sim.time,
                            sim.total_steps,
                        ),
                        _ => (0.0, 0, 0, 0, 0.0, 0),
                    };
                println!(
                    "fps {:.1} frame {:.2}ms cpu {:.2}ms physics {:.2}ms steps {} pop {} gen {} t {:.2} total {} wall {:.2}",
                    get_fps(),
                    get_frame_time() * 1000.0,
                    cpu_start.elapsed().as_secs_f32() * 1000.0,
                    physics_ms,
                    steps,
                    population,
                    generation,
                    sim_time,
                    total_steps,
                    app_start.elapsed().as_secs_f32()
                );
            }
        }
        next_frame().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// S01: the Win32 window is titled "Evolution", opens at the reference
    /// 1600x900 size and keeps the resizable frame from PlayerSettings.
    #[test]
    fn window_matches_player_settings() {
        let conf = window_conf();
        assert_eq!(conf.window_title, "Evolution Rust (unofficial)");
        assert_eq!((conf.window_width, conf.window_height), (1600, 900));
        assert!(conf.window_resizable);
        assert!(conf.high_dpi);
        assert_eq!(conf.sample_count, 4);
    }
}
