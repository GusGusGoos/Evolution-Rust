//! Shared immediate-mode UI helpers.
//!
//! All layout numbers are expressed in the original 1600x900 client space and
//! mapped to the current window. This keeps the editor and simulation chrome
//! aligned with the reference captures while remaining resolution independent.

use macroquad::prelude::*;

pub const CANVAS_W: f32 = 1600.0;
pub const CANVAS_H: f32 = 900.0;

pub const BG: Color = Color::new(238.0 / 255.0, 238.0 / 255.0, 238.0 / 255.0, 1.0);
pub const INK: Color = Color::new(50.0 / 255.0, 50.0 / 255.0, 50.0 / 255.0, 1.0);
pub const MUTED: Color = Color::new(120.0 / 255.0, 120.0 / 255.0, 120.0 / 255.0, 1.0);
pub const TEAL: Color = Color::new(27.0 / 255.0, 67.0 / 255.0, 79.0 / 255.0, 1.0);
pub const TEAL_LIGHT: Color = Color::new(46.0 / 255.0, 105.0 / 255.0, 122.0 / 255.0, 1.0);
pub const GREEN: Color = Color::new(90.0 / 255.0, 154.0 / 255.0, 74.0 / 255.0, 1.0);
pub const RED: Color = Color::new(190.0 / 255.0, 40.0 / 255.0, 40.0 / 255.0, 1.0);
pub const PANEL: Color = Color::new(250.0 / 255.0, 250.0 / 255.0, 250.0 / 255.0, 1.0);
pub const BORDER: Color = Color::new(205.0 / 255.0, 205.0 / 255.0, 205.0 / 255.0, 1.0);
pub const BUTTON_FILL: Color = Color::new(245.0 / 255.0, 245.0 / 255.0, 245.0 / 255.0, 1.0);
pub const BUTTON_BORDER: Color = Color::new(109.0 / 255.0, 109.0 / 255.0, 109.0 / 255.0, 1.0);
pub const TEAL_TEXT: Color = Color::new(10.0 / 255.0, 63.0 / 255.0, 84.0 / 255.0, 1.0);
pub const GROUND_FALLBACK: Color = Color::new(0.39, 0.39, 0.41, 1.0);

/// Filled rounded rectangle. macroquad has no built-in rounded rectangles, so
/// this composes the centre cross with four corner circles, matching the soft
/// corners of the reference's UI panels.
pub fn draw_rectangle_rounded(r: Rect, roundness: f32, _segments: u8, color: Color) {
    let rad = (roundness * r.w.min(r.h) * 0.5).clamp(0.0, r.w.min(r.h) * 0.5);
    if rad <= 0.5 {
        draw_rectangle(r.x, r.y, r.w, r.h, color);
        return;
    }
    draw_rectangle(r.x + rad, r.y, r.w - 2.0 * rad, r.h, color);
    draw_rectangle(r.x, r.y + rad, rad, r.h - 2.0 * rad, color);
    draw_rectangle(r.x + r.w - rad, r.y + rad, rad, r.h - 2.0 * rad, color);
    draw_circle(r.x + rad, r.y + rad, rad, color);
    draw_circle(r.x + r.w - rad, r.y + rad, rad, color);
    draw_circle(r.x + rad, r.y + r.h - rad, rad, color);
    draw_circle(r.x + r.w - rad, r.y + r.h - rad, rad, color);
}

/// Stroked rounded rectangle used for the thin outlines on buttons.
pub fn draw_rectangle_rounded_lines(
    r: Rect,
    roundness: f32,
    segments: u8,
    thickness: f32,
    color: Color,
) {
    let rad = (roundness * r.w.min(r.h) * 0.5).clamp(0.0, r.w.min(r.h) * 0.5);
    if rad <= 0.5 {
        draw_rectangle_lines(r.x, r.y, r.w, r.h, thickness, color);
        return;
    }
    draw_rectangle(r.x + rad, r.y, r.w - 2.0 * rad, thickness, color);
    draw_rectangle(
        r.x + rad,
        r.y + r.h - thickness,
        r.w - 2.0 * rad,
        thickness,
        color,
    );
    draw_rectangle(r.x, r.y + rad, thickness, r.h - 2.0 * rad, color);
    draw_rectangle(
        r.x + r.w - thickness,
        r.y + rad,
        thickness,
        r.h - 2.0 * rad,
        color,
    );
    let seg = segments.max(4);
    let t = thickness * 0.5;
    draw_arc(
        r.x + rad,
        r.y + rad,
        seg,
        rad - t,
        180.0,
        thickness,
        90.0,
        color,
    );
    draw_arc(
        r.x + r.w - rad,
        r.y + rad,
        seg,
        rad - t,
        270.0,
        thickness,
        90.0,
        color,
    );
    draw_arc(
        r.x + r.w - rad,
        r.y + r.h - rad,
        seg,
        rad - t,
        0.0,
        thickness,
        90.0,
        color,
    );
    draw_arc(
        r.x + rad,
        r.y + r.h - rad,
        seg,
        rad - t,
        90.0,
        thickness,
        90.0,
        color,
    );
}

#[derive(Clone, Copy, PartialEq)]
pub enum TextAlign {
    Center,
    Left,
    Right,
}

#[derive(Clone)]
pub struct Ui {
    pub heading: Option<Font>,
    pub body: Option<Font>,
    /// Roboto-Bold is the original tooltip face.
    pub bold: Option<Font>,
    /// OpenSans-Bold is used by the in-simulation overlay labels.
    pub open_bold: Option<Font>,
    /// LiberationSans fallback for Cyrillic/tooltip coverage.
    pub fallback: Option<Font>,
    pub ground: Option<Texture2D>,
    pub brain_icon: Option<Texture2D>,
    pub gallery_icon: Option<Texture2D>,
    pub settings_icon: Option<Texture2D>,
    /// question_mark sprite for the editor help button (the original tints
    /// this white glyph to #3A3B3D).
    pub question_icon: Option<Texture2D>,
    pub undo_icon: Option<Texture2D>,
    /// left_arrow_64 sprite (the right arrow is the same sprite mirrored).
    pub left_arrow: Option<Texture2D>,
    /// pip_mask sprite: the rounded dark border of the BEST OF PREVIOUS
    /// picture-in-picture view.
    pub pip_mask: Option<Texture2D>,
    /// flag_heavy@2x sprite used by the best-distance marker.
    pub flag: Option<Texture2D>,
    /// Magnifier sprite inside the file-browser search field.
    pub search_icon: Option<Texture2D>,
    /// Edit/pencil sprite on the file browser's selection bar.
    pub pencil_icon: Option<Texture2D>,
    /// Skin atlas (`skin_components.png`, 2048px, proprietary). Loaded from
    /// the extracted fallback when present; `None` in clean checkouts
    /// without assets, where vector line-art fallbacks are used instead.
    pub skin_atlas: Option<Texture2D>,
    /// Standalone googly-eye icon (DecorationType 0 has its own prefab).
    pub googly_eye: Option<Texture2D>,
    /// `Bone.prefab`'s "Wing Sprite" feather row (`feathers.png`).
    pub feathers: Option<Texture2D>,
    /// Help_Sprites atlas (joint/bone/muscle/brain/creature illustrations).
    /// Loaded from the extracted fallback; absent in clean checkouts.
    pub help_atlas: Option<Texture2D>,
    /// Language flags in HelpViewController order:
    /// English, Russian, Portuguese, German.
    pub help_flags: [Option<Texture2D>; 4],
    pub sx: f32,
    pub sy: f32,
    /// Virtual canvas extents at the current uniform scale. The design is
    /// authored at 1600x900; Unity's Editor Canvas uses a square 470x470
    /// reference with Expand, so the scale is min(screen_w, screen_h) / 900
    /// and the virtual canvas grows horizontally on wide windows or
    /// vertically on tall ones.
    pub w: f32,
    pub h: f32,
    pub mouse: Vec2,
    /// Extra virtual-canvas translation applied to every draw and hit-test.
    /// Full-screen scenes anchored to the centre (pause/settings) can keep
    /// their 1600-wide layout and follow a narrower virtual canvas by setting
    /// this to `center_x(0.0)`.
    pub ox: f32,
    pub oy: f32,
}

/// Uniform UI scale and virtual-canvas size for a physical client size.
/// Editor Canvas: ScaleWithScreenSize + Expand against a square 470x470
/// reference. The design canvas is 1600x900, so the effective scale is
/// min(width, height) / 900 and the virtual canvas keeps aspect by growing on
/// the unconstrained axis.
pub fn canvas_metrics(width: f32, height: f32) -> (f32, f32, f32) {
    let scale = (width.min(height) / CANVAS_H).max(0.001);
    (scale, width / scale, height / scale)
}

fn canvas_scale(width: f32, height: f32) -> f32 {
    canvas_metrics(width, height).0
}

/// Shared geometry for `Settings View.prefab`, used by the editor settings
/// menu (Settings Menu Canvas, 800x600 Expand) and the pause overlay (Pause
/// Canvas, 800x600 Expand).
///
/// The root stretches with a 40-logical-unit inset on each side and 60 at the
/// top/bottom. `Centered Content` has a preferred width of 800, so the column
/// is `min(800, canvas_width - 80)` logical units. Inside it the Settings and
/// Tooltip containers start from 520/280 units and absorb extra or missing
/// width at their 1.5:1 flexible ratio. The design coordinate system is the
/// 1600x900 editor canvas, so one logical unit is 1.5 design units at
/// 1600x900.
#[derive(Clone, Copy)]
pub struct SettingsLayout {
    /// Left edge of the centred column (design units).
    pub left: f32,
    /// Column width (design units).
    pub content: f32,
    /// Settings column width (design units).
    pub settings: f32,
    /// Design units per logical unit (1.5 at 1600x900).
    pub unit: f32,
}

impl SettingsLayout {
    pub fn new(ui: &Ui) -> Self {
        let sw = screen_width().max(1.0);
        let sh = screen_height().max(1.0);
        let unity = (sw / 800.0).min(sh / 600.0).max(0.0001);
        let unit = unity / ui.sx.max(0.0001);
        let canvas_w = sw / unity;
        let content_units = (canvas_w - 80.0).clamp(0.0, 800.0);
        Self {
            left: (ui.w - content_units * unit) * 0.5,
            content: content_units * unit,
            settings: (520.0 + 0.6 * (content_units - 800.0)) * unit,
            unit,
        }
    }

    /// The 1600x900 design coordinates in this layout are authored at
    /// `unit == 1.5`; `k` maps them to the current logical scale.
    pub fn k(&self) -> f32 {
        self.unit / 1.5
    }

    /// Left-anchored coordinate (relative to the 1600x900 design origin).
    pub fn xl(&self, x: f32) -> f32 {
        self.left + (x - 200.0) * self.k()
    }

    /// Right-anchored coordinate inside the settings column (old right edge
    /// was 980 design units at 1600x900).
    pub fn xr(&self, x: f32) -> f32 {
        self.left + self.settings - (980.0 - x) * self.k()
    }

    /// Left-anchored coordinate inside the tooltip column (old left edge was
    /// 980 design units at 1600x900).
    pub fn xt(&self, x: f32) -> f32 {
        self.left + self.settings + (x - 980.0) * self.k()
    }

    /// Centre-anchored coordinate (old centre was 800 at 1600x900).
    pub fn xc(&self, x: f32) -> f32 {
        self.left + self.content * 0.5 + (x - 800.0) * self.k()
    }

    pub fn y(&self, y: f32) -> f32 {
        y * self.k()
    }

    pub fn s(&self, value: f32) -> f32 {
        value * self.k()
    }

    /// Equal-width tab cells with the prefab's 4-logical-unit spacing (6
    /// design units at 1600x900).
    pub fn tabs(&self, index: usize, count: usize) -> (f32, f32) {
        let gap = 6.0 * self.k();
        let count = count.max(1);
        let w = (self.content - gap * (count - 1) as f32) / count as f32;
        (self.left + index as f32 * (w + gap), w)
    }

    pub fn tooltip_x(&self) -> f32 {
        self.left + self.settings
    }

    pub fn tooltip_w(&self) -> f32 {
        self.content - self.settings
    }
}

impl Ui {
    fn blank(heading: Option<Font>, body: Option<Font>) -> Self {
        Self {
            heading,
            body,
            bold: None,
            open_bold: None,
            fallback: None,
            ground: None,
            brain_icon: None,
            gallery_icon: None,
            settings_icon: None,
            question_icon: None,
            undo_icon: None,
            left_arrow: None,
            pip_mask: None,
            flag: None,
            search_icon: None,
            pencil_icon: None,
            skin_atlas: None,
            googly_eye: None,
            feathers: None,
            help_atlas: None,
            help_flags: [None, None, None, None],
            sx: 1.0,
            sy: 1.0,
            w: CANVAS_W,
            h: CANVAS_H,
            mouse: Vec2::ZERO,
            ox: 0.0,
            oy: 0.0,
        }
    }

    pub fn new(heading: Option<Font>, body: Option<Font>) -> Self {
        let mut ui = Self::blank(heading, body);
        ui.begin_frame();
        ui
    }

    #[cfg(test)]
    fn test_canvas(w: f32, h: f32) -> Self {
        let mut ui = Self::blank(None, None);
        ui.w = w;
        ui.h = h;
        ui
    }

    pub fn begin_frame(&mut self) {
        let w = screen_width();
        let h = screen_height();
        // Editor Canvas (EditorScene.unity) uses ScaleWithScreenSize,
        // reference 470x470, ScreenMatchMode.Expand. 470 canvas units map to
        // the 900-unit design height, so uniform design scale is
        // min(screen_w, screen_h) / 900. This keeps the top/left chrome the
        // same physical size when only the width changes (verified against
        // the original at 1600x900 and 1200x900).
        let scale = canvas_scale(w, h);
        self.sx = scale;
        self.sy = scale;
        self.w = w / scale;
        self.h = h / scale;
        self.ox = 0.0;
        self.oy = 0.0;
        let (mx, my) = mouse_position();
        self.mouse = Vec2::new(mx / self.sx, my / self.sy);
    }

    pub fn scale(&self) -> f32 {
        self.sx
    }

    /// Apply a virtual-canvas translation to all subsequent drawing and
    /// hit-testing. Call `set_offset(0.0, 0.0)` to restore.
    pub fn set_offset(&mut self, x: f32, y: f32) {
        self.ox = x;
        self.oy = y;
    }

    /// Virtual x/y to physical pixels, including the active offset.
    pub fn px(&self, x: f32) -> f32 {
        (x + self.ox) * self.sx
    }

    pub fn py(&self, y: f32) -> f32 {
        (y + self.oy) * self.sy
    }

    /// X coordinate for an element anchored to the right edge of the 1600-wide
    /// design canvas.
    pub fn right(&self, x: f32) -> f32 {
        x + (self.w - CANVAS_W)
    }

    /// Y coordinate for an element anchored to the bottom edge of the 900-high
    /// design canvas.
    pub fn bottom(&self, y: f32) -> f32 {
        y + (self.h - CANVAS_H)
    }

    /// X coordinate for an element anchored to the horizontal centre.
    pub fn center_x(&self, x: f32) -> f32 {
        x + (self.w - CANVAS_W) * 0.5
    }

    /// Y coordinate for an element anchored to the vertical centre.
    pub fn center_y(&self, y: f32) -> f32 {
        y + (self.h - CANVAS_H) * 0.5
    }

    pub fn rect(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::new(self.px(x), self.py(y), w * self.sx, h * self.sy)
    }

    pub fn hit(&self, x: f32, y: f32, w: f32, h: f32) -> bool {
        let x = x + self.ox;
        let y = y + self.oy;
        self.mouse.x >= x
            && self.mouse.x <= x + w
            && self.mouse.y >= y
            && self.mouse.y <= y + h
    }

    pub fn text_size(&self, size: f32) -> f32 {
        // Snap to whole physical pixels: macroquad truncates `font_size` to
        // u16, so fractional sizes shimmer between widths. Rounding keeps
        // Bebas/OpenSans advances stable frame to frame.
        (size * self.scale()).round().max(1.0)
    }

    pub fn text(&self, text: &str, x: f32, y: f32, size: f32, color: Color) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.body.as_ref(),
                font_size: self.text_size(size) as u16,
                color,
                ..Default::default()
            },
        );
    }

    pub fn bold_text(&self, text: &str, x: f32, y: f32, size: f32, color: Color) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.bold.as_ref().or(self.body.as_ref()),
                font_size: self.text_size(size) as u16,
                color,
                ..Default::default()
            },
        );
    }

    /// Roboto-Bold with a horizontal stretch. TMP applies a faux-bold style
    /// to `<b>` headings which widens their advances by ~4.7%, while keeping
    /// the same cap height.
    pub fn bold_text_aspect(
        &self,
        text: &str,
        x: f32,
        y: f32,
        size: f32,
        color: Color,
        aspect: f32,
    ) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.bold.as_ref().or(self.body.as_ref()),
                font_size: self.text_size(size) as u16,
                font_scale_aspect: aspect,
                color,
                ..Default::default()
            },
        );
    }

    pub fn bold_width(&self, text: &str, size: f32) -> f32 {
        measure_text(
            text,
            self.bold.as_ref().or(self.body.as_ref()),
            self.text_size(size) as u16,
            1.0,
        )
        .width
            / self.sx
    }

    pub fn open_bold_text(&self, text: &str, x: f32, y: f32, size: f32, color: Color) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.open_bold.as_ref().or(self.body.as_ref()),
                font_size: self.text_size(size) as u16,
                color,
                ..Default::default()
            },
        );
    }

    pub fn open_bold_width(&self, text: &str, size: f32) -> f32 {
        let m = measure_text(
            text,
            self.open_bold.as_ref().or(self.body.as_ref()),
            self.text_size(size) as u16,
            1.0,
        );
        m.width / self.sx
    }

    pub fn heading(&self, text: &str, x: f32, y: f32, size: f32, color: Color) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.heading.as_ref().or(self.body.as_ref()),
                font_size: self.text_size(size) as u16,
                color,
                ..Default::default()
            },
        );
    }

    /// Bebas heading with a horizontal stretch/compression. Unity's dynamic
    /// font advances are ~5% narrower than macroquad's at the same nominal
    /// pixel size for labels that use Best Fit; this compensates.
    pub fn heading_aspect(
        &self,
        text: &str,
        x: f32,
        y: f32,
        size: f32,
        color: Color,
        aspect: f32,
    ) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.heading.as_ref().or(self.body.as_ref()),
                font_size: self.text_size(size) as u16,
                font_scale_aspect: aspect,
                color,
                ..Default::default()
            },
        );
    }

    pub fn text_width(&self, text: &str, size: f32) -> f32 {
        let m = measure_text(text, self.body.as_ref(), self.text_size(size) as u16, 1.0);
        m.width / self.sx
    }

    pub fn heading_width(&self, text: &str, size: f32) -> f32 {
        let m = measure_text(
            text,
            self.heading.as_ref().or(self.body.as_ref()),
            self.text_size(size) as u16,
            1.0,
        );
        m.width / self.sx
    }

    fn help_font(&self, russian: bool) -> Option<&Font> {
        if russian {
            self.fallback.as_ref().or(self.body.as_ref())
        } else {
            self.body.as_ref()
        }
    }

    fn help_bold_font(&self, russian: bool) -> Option<&Font> {
        if russian {
            self.fallback.as_ref().or(self.body.as_ref())
        } else {
            self.bold.as_ref().or(self.body.as_ref())
        }
    }

    pub fn help_text(&self, text: &str, x: f32, y: f32, size: f32, color: Color, russian: bool) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.help_font(russian),
                font_size: self.text_size(size) as u16,
                color,
                ..Default::default()
            },
        );
    }

    pub fn help_bold_text(
        &self,
        text: &str,
        x: f32,
        y: f32,
        size: f32,
        color: Color,
        russian: bool,
    ) {
        draw_text_ex(
            text,
            self.px(x),
            self.py(y),
            TextParams {
                font: self.help_bold_font(russian),
                font_size: self.text_size(size) as u16,
                color,
                ..Default::default()
            },
        );
    }

    pub fn help_text_width(&self, text: &str, size: f32, russian: bool) -> f32 {
        let m = measure_text(
            text,
            self.help_font(russian),
            self.text_size(size) as u16,
            1.0,
        );
        m.width / self.sx
    }

    pub fn help_bold_width(&self, text: &str, size: f32, russian: bool) -> f32 {
        let m = measure_text(
            text,
            self.help_bold_font(russian),
            self.text_size(size) as u16,
            1.0,
        );
        m.width / self.sx
    }

    pub fn centered(&self, text: &str, cx: f32, y: f32, size: f32, color: Color) {
        let w = self.text_width(text, size);
        self.text(text, cx - w * 0.5, y, size, color);
    }

    pub fn centered_heading(&self, text: &str, cx: f32, y: f32, size: f32, color: Color) {
        let w = self.heading_width(text, size);
        self.heading(text, cx - w * 0.5, y, size, color);
    }

    /// Bebas heading whose right ink edge sits at `right`. The objective
    /// dropdown in the original right-aligns every item (measured at
    /// 1544 design units on the 1600-wide editor canvas).
    pub fn right_heading(&self, text: &str, right: f32, y: f32, size: f32, color: Color) {
        let w = self.heading_width(text, size);
        self.heading(text, right - w, y, size, color);
    }

    pub fn centered_heading_aspect(
        &self,
        text: &str,
        cx: f32,
        y: f32,
        size: f32,
        color: Color,
        aspect: f32,
    ) {
        let w = self.heading_width(text, size) * aspect;
        self.heading_aspect(text, cx - w * 0.5, y, size, color, aspect);
    }

    /// Flat button with the reference's thin border. `active` slightly shades
    /// the fill for the selected tool.
    pub fn button(&self, label: &str, x: f32, y: f32, w: f32, h: f32, active: bool) -> bool {
        self.button_sized(label, x, y, w, h, 40.0, active, false, None)
    }

    /// Flat button with an explicit label size (the small SKIN/BACK button
    /// uses 30 px instead of the toolbar's 40).
    pub fn button_with_size(
        &self,
        label: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        font_size: f32,
        active: bool,
    ) -> bool {
        self.button_sized(label, x, y, w, h, font_size, active, false, None)
    }

    /// Toolbar button: the reference renders these labels larger than the top
    /// bar actions and left-aligns them 31 design units inside the button
    /// (tool label RectTransform, measured from the 1200x900 capture).
    pub fn tool_button(&self, label: &str, x: f32, y: f32, w: f32, h: f32, active: bool) -> bool {
        self.button_sized(label, x, y, w, h, 48.0, active, false, Some(31.0))
    }

    /// Teal primary action (EVOLVE / LOAD).
    pub fn primary_button(
        &self,
        label: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        font_size: f32,
    ) -> bool {
        let hovered = self.hit(x, y, w, h);
        let r = self.rect(x, y, w, h);
        let fill = if hovered { TEAL_LIGHT } else { TEAL };
        draw_rectangle_rounded(r, 0.12, 8, fill);
        let tw = self.heading_width(label, font_size);
        self.heading(
            label,
            x + (w - tw) * 0.5,
            y + h * 0.5 + font_size * 0.36,
            font_size,
            WHITE,
        );
        hovered && is_mouse_button_released(MouseButton::Left)
    }

    /// Top-left navigation button (SIMULATIONS): white fill, teal label.
    pub fn nav_button(&self, label: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
        let hovered = self.hit(x, y, w, h);
        let r = self.rect(x, y, w, h);
        draw_rectangle_rounded(r, 0.1, 8, BUTTON_FILL);
        draw_rectangle_rounded_lines(r, 0.1, 8, 1.2, BUTTON_BORDER);
        let size = 41.0;
        let tw = self.heading_width(label, size);
        self.heading(
            label,
            x + (w - tw) * 0.5,
            y + h * 0.5 + size * 0.36,
            size,
            if hovered { TEAL_LIGHT } else { TEAL_TEXT },
        );
        hovered && is_mouse_button_released(MouseButton::Left)
    }

    fn button_sized(
        &self,
        label: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        font_size: f32,
        _active: bool,
        primary: bool,
        label_left: Option<f32>,
    ) -> bool {
        let hovered = self.hit(x, y, w, h);
        let pressed = hovered && is_mouse_button_down(MouseButton::Left);
        // Unity Selectable ColorTint multiplies the image colour (245/255):
        // normal 1.0, highlighted 0.9607843, pressed 0.78431374. Selection is
        // signalled only by the +20 px slide, not by a second tint.
        let fill = if primary {
            if hovered { TEAL_LIGHT } else { TEAL }
        } else if pressed {
            Color::new(0.7538, 0.7538, 0.7538, 1.0)
        } else if hovered {
            Color::new(0.9224, 0.9224, 0.9224, 1.0)
        } else {
            BUTTON_FILL
        };
        let r = self.rect(x, y, w, h);
        draw_rectangle_rounded(r, 0.1, 8, fill);
        if !primary {
            draw_rectangle_rounded_lines(r, 0.1, 8, 1.2, BUTTON_BORDER);
        }
        let color = if primary { WHITE } else { INK };
        let tx = match label_left {
            Some(inset) => x + inset,
            None => {
                let tw = self.heading_width(label, font_size);
                x + (w - tw) * 0.5
            }
        };
        self.heading(
            label,
            tx,
            y + h * 0.5 + font_size * 0.36,
            font_size,
            color,
        );
        hovered && is_mouse_button_released(MouseButton::Left)
    }

    pub fn outlined_button(&self, label: &str, x: f32, y: f32, w: f32, h: f32) -> bool {
        let hovered = self.hit(x, y, w, h);
        let pressed = hovered && is_mouse_button_down(MouseButton::Left);
        let r = self.rect(x, y, w, h);
        let fill = if pressed {
            Color::new(0.784, 0.784, 0.784, 1.0)
        } else if hovered {
            Color::new(0.922, 0.922, 0.922, 1.0)
        } else {
            BUTTON_FILL
        };
        draw_rectangle_rounded(r, 0.12, 8, fill);
        draw_rectangle_rounded_lines(r, 0.12, 8, 1.2, BUTTON_BORDER);
        let size = 34.0;
        let tw = self.heading_width(label, size);
        self.heading(label, x + (w - tw) * 0.5, y + h * 0.5 + size * 0.36, size, INK);
        hovered && is_mouse_button_released(MouseButton::Left)
    }

    pub fn icon_camera(&self, x: f32, y: f32, s: f32, color: Color) {
        let r = self.rect(x, y, s, s * 0.72);
        draw_rectangle_rounded(r, 0.25, 6, color);
        let lens = self.rect(x + s * 0.28, y + s * 0.2, s * 0.44, s * 0.34);
        draw_rectangle_rounded(lens, 0.4, 6, BG);
        let bump = self.rect(x + s * 0.32, y - s * 0.12, s * 0.36, s * 0.2);
        draw_rectangle_rounded(bump, 0.4, 6, color);
    }

    pub fn icon_arrow(&self, x: f32, y: f32, s: f32, dir: f32, color: Color) {
        let cx = self.px(x + s * 0.5);
        let cy = self.py(y + s * 0.5);
        let half = s * 0.5 * self.sx.min(self.sy);
        let tip = Vec2::new(cx + dir * half, cy);
        let back = -dir * half * 0.75;
        draw_triangle(
            tip,
            Vec2::new(cx + back, cy - half * 0.55),
            Vec2::new(cx + back, cy + half * 0.55),
            color,
        );
        draw_rectangle(
            cx + back - if dir > 0.0 { half * 0.35 } else { 0.0 },
            cy - half * 0.2,
            half * 0.35,
            half * 0.4,
            color,
        );
    }

    /// Draw an extracted sprite in canvas coordinates.
    pub fn image(
        &self,
        tex: &Texture2D,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        source: Option<Rect>,
        flip_x: bool,
        color: Color,
    ) {
        draw_texture_ex(
            tex,
            self.px(x),
            self.py(y),
            color,
            DrawTextureParams {
                dest_size: Some(Vec2::new(w * self.sx, h * self.sy)),
                source,
                flip_x,
                ..Default::default()
            },
        );
    }

    pub fn icon_pause(&self, cx: f32, cy: f32, color: Color) {
        let w = 7.0 * self.sx;
        let h = 34.0 * self.sy;
        let cx = self.px(cx);
        let cy = self.py(cy);
        draw_rectangle(cx - w * 1.5, cy - h * 0.5, w, h, color);
        draw_rectangle(cx + w * 0.5, cy - h * 0.5, w, h, color);
    }

    /// Reference-style pill toggle. Returns true when the user flips it.
    pub fn toggle(&self, x: f32, y: f32, w: f32, h: f32, on: bool, enabled: bool) -> bool {
        self.toggle_colored(x, y, w, h, on, enabled, Color::new(0.11, 0.33, 0.38, 1.0))
    }

    /// Toggle with an explicit ON colour (the settings screen uses green).
    pub fn toggle_colored(
        &self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        on: bool,
        enabled: bool,
        on_color: Color,
    ) -> bool {
        let hovered = enabled && self.hit(x, y, w, h);
        let r = self.rect(x, y, w, h);
        let track = if !enabled {
            Color::new(0.42, 0.42, 0.42, 1.0)
        } else if on {
            on_color
        } else {
            Color::new(0.502, 0.502, 0.502, 1.0)
        };
        draw_rectangle_rounded(r, 1.0, 12, track);
        let knob_r = h * 0.44;
        let knob_x = if on {
            x + w - h * 0.5
        } else {
            x + h * 0.5
        };
        draw_circle(
            self.px(knob_x),
            self.py(y + h * 0.5),
            knob_r * self.scale(),
            WHITE,
        );
        if hovered {
            draw_rectangle_rounded_lines(r, 1.0, 12, 2.0, TEAL_LIGHT);
        }
        hovered && is_mouse_button_released(MouseButton::Left)
    }

    /// Thin track slider with a white circular knob. `value` is 0..1 and the
    /// returned value is the new normalized position while dragging.
    pub fn slider(&self, x: f32, y: f32, w: f32, value: f32, enabled: bool) -> Option<f32> {
        self.slider_ex(x, y, w, value, enabled, 8.0, 14.0, false)
    }

    /// Large body-settings slider with a 15px outlined track and inset knob.
    pub fn body_slider(&self, x: f32, y: f32, w: f32, value: f32, enabled: bool) -> Option<f32> {
        self.slider_ex(x, y, w, value, enabled, 15.0, 15.0, true)
    }

    fn slider_ex(
        &self,
        x: f32,
        y: f32,
        w: f32,
        value: f32,
        enabled: bool,
        track_h: f32,
        knob_r: f32,
        outlined: bool,
    ) -> Option<f32> {
        let value = value.clamp(0.0, 1.0);
        let knob_x = x + knob_r + value * (w - 2.0 * knob_r);
        let track_rect = self.rect(x, y - track_h * 0.5, w, track_h);
        let knob_color = if enabled { WHITE } else { Color::new(0.72, 0.72, 0.72, 1.0) };
        let track_color = Color::new(214.0 / 255.0, 214.0 / 255.0, 214.0 / 255.0, 1.0);
        if !enabled {
            draw_rectangle_rounded(track_rect, 1.0, 12, track_color);
            draw_circle(self.px(knob_x), self.py(y), knob_r * self.scale(), knob_color);
            return None;
        }
        draw_rectangle_rounded(track_rect, 1.0, 12, track_color);
        if outlined {
            draw_rectangle_rounded_lines(
                track_rect,
                1.0,
                12,
                1.5,
                Color::new(0.28, 0.28, 0.28, 1.0),
            );
            draw_rectangle_rounded(
                self.rect(x + 1.0, y - track_h * 0.5 + 1.5, knob_x - x, track_h - 3.0),
                1.0,
                12,
                WHITE,
            );
        } else {
            draw_rectangle_rounded(
                self.rect(x, y - track_h * 0.5, knob_x - x, track_h),
                1.0,
                12,
                WHITE,
            );
        }
        draw_circle(self.px(knob_x), self.py(y), knob_r * self.scale(), WHITE);
        let over_track = self.hit(x - 16.0, y - 20.0, w + 32.0, 40.0);
        if over_track && is_mouse_button_down(MouseButton::Left) {
            let local = ((self.mouse.x - self.ox - x - knob_r) / (w - 2.0 * knob_r)).clamp(0.0, 1.0);
            return Some(local);
        }
        None
    }

    /// White rounded input field with a thin dark border. Drawing only;
    /// keyboard focus is managed by the caller.
    pub fn text_input(
        &self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        text: &str,
        active: bool,
        enabled: bool,
    ) {
        self.text_input_aligned(x, y, w, h, text, active, enabled, false);
    }

    /// Settings inputs right-align their numeric value 14px from the edge.
    pub fn text_input_aligned(
        &self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        text: &str,
        active: bool,
        enabled: bool,
        right_aligned: bool,
    ) {
        self.text_input_ex(
            x,
            y,
            w,
            h,
            text,
            active,
            enabled,
            if right_aligned {
                TextAlign::Right
            } else {
                TextAlign::Center
            },
            (h * 0.75).min(34.0),
        );
    }

    pub fn text_input_ex(
        &self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        text: &str,
        active: bool,
        enabled: bool,
        align: TextAlign,
        size: f32,
    ) {
        let r = self.rect(x, y, w, h);
        let fill = if enabled {
            WHITE
        } else {
            Color::new(0.5, 0.5, 0.5, 1.0)
        };
        draw_rectangle_rounded(r, 0.18, 8, fill);
        draw_rectangle_rounded_lines(
            r,
            0.18,
            8,
            if active { 2.0 } else { 1.2 },
            if active {
                Color::new(0.28, 0.48, 0.65, 1.0)
            } else {
                Color::new(0.32, 0.32, 0.32, 1.0)
            },
        );
        let text_color = if enabled {
            INK
        } else {
            Color::new(0.28, 0.28, 0.28, 1.0)
        };
        let tw = self.heading_width(text, size);
        let tx = match align {
            TextAlign::Right => x + w - 14.0 - tw,
            TextAlign::Left => x + 16.0,
            TextAlign::Center => x + (w - tw) * 0.5,
        };
        self.heading(text, tx, y + h * 0.5 + size * 0.36, size, text_color);
        if active {
            let caret_x = match align {
                TextAlign::Right => x + w - 12.0,
                TextAlign::Left => x + 16.0 + tw + 2.0,
                TextAlign::Center => x + (w + tw) * 0.5 + 2.0,
            };
            draw_rectangle(
                self.px(caret_x),
                self.py(y + h * 0.22),
                2.0 * self.sx,
                h * 0.56 * self.sy,
                INK,
            );
        }
    }

    /// Small dark circular help badge with a white question mark.
    pub fn help_badge(&self, cx: f32, cy: f32, r: f32) {
        draw_circle(self.px(cx), self.py(cy), r * self.scale(), Color::new(0.19, 0.19, 0.19, 1.0));
        self.centered_heading("?", cx, cy + r * 0.55, r * 1.75, WHITE);
    }

    /// Draw a loaded sprite scaled into the virtual canvas. Falls back to a
    /// muted placeholder square when the asset is unavailable.
    pub fn texture_icon(
        &self,
        texture: &Option<Texture2D>,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        color: Color,
        flip_x: bool,
    ) {
        if let Some(tex) = texture {
            draw_texture_ex(
                tex,
                self.px(x),
                self.py(y),
                color,
                DrawTextureParams {
                    dest_size: Some(Vec2::new(w * self.sx, h * self.sy)),
                    flip_x,
                    ..Default::default()
                },
            );
        } else {
            draw_rectangle(self.px(x), self.py(y), w * self.sx, h * self.sy, color);
        }
    }
}

/// Muscle palette sampled from the original Standard materials
/// (`Materials/MuscleMaterial2.mat` contracting, `MuscleMaterialBlue.mat`
/// expanding). Unity adds emission on top of albedo; the 2D equivalent is
/// pre-combined here with a darker rim and a lighter core.
pub const MUSCLE_RED_CORE: Color = Color::new(0.82, 0.16, 0.16, 1.0);
pub const MUSCLE_RED_RIM: Color = Color::new(0.45, 0.05, 0.05, 1.0);
pub const MUSCLE_BLUE_CORE: Color = Color::new(0.42, 0.68, 0.72, 1.0);
pub const MUSCLE_BLUE_RIM: Color = Color::new(0.16, 0.36, 0.40, 1.0);
pub const BONE_BASE: Color = Color::new(0.23, 0.23, 0.24, 1.0);
pub const BONE_HI: Color = Color::new(0.36, 0.36, 0.38, 1.0);
pub const JOINT_OUTER: Color = Color::new(0.48, 0.02, 0.02, 1.0);
pub const JOINT_CORE: Color = Color::new(0.88, 0.10, 0.10, 1.0);

/// Tapered lens muscle matching the reference LineRenderer look: pointed at
/// both bone anchors, fat in the middle, with a soft lighter core stripe.
/// `pa`/`pb` are already in screen pixels, `max_width_px` is the full middle
/// width (0.5 world units in the editor, 0.5-1.5 with contraction in sim).
pub fn draw_muscle_spindle(
    pa: Vec2,
    pb: Vec2,
    max_width_px: f32,
    core: Color,
    rim: Color,
    alpha: f32,
) {
    const SEGS: usize = 12;
    let mut core_c = core;
    let mut rim_c = rim;
    core_c.a *= alpha;
    rim_c.a *= alpha;
    for i in 0..SEGS {
        let t0 = i as f32 / SEGS as f32;
        let t1 = (i + 1) as f32 / SEGS as f32;
        let w0 = (max_width_px * (std::f32::consts::PI * t0).sin().powf(0.75)).max(1.0);
        let w1 = (max_width_px * (std::f32::consts::PI * t1).sin().powf(0.75)).max(1.0);
        let a0 = Vec2::new(
            pa.x + (pb.x - pa.x) * t0,
            pa.y + (pb.y - pa.y) * t0,
        );
        let a1 = Vec2::new(
            pa.x + (pb.x - pa.x) * t1,
            pa.y + (pb.y - pa.y) * t1,
        );
        // Rim pass then a narrower core pass on top gives the soft
        // fiber shading of MuscleMaterial2/Blue without a texture.
        draw_line(a0.x, a0.y, a1.x, a1.y, (w0 + w1) * 0.5, rim_c);
    }
    for i in 0..SEGS {
        let t0 = i as f32 / SEGS as f32;
        let t1 = (i + 1) as f32 / SEGS as f32;
        let w0 = (max_width_px * 0.55 * (std::f32::consts::PI * t0).sin().powf(0.8)).max(0.75);
        let w1 = (max_width_px * 0.55 * (std::f32::consts::PI * t1).sin().powf(0.8)).max(0.75);
        let a0 = Vec2::new(
            pa.x + (pb.x - pa.x) * t0,
            pa.y + (pb.y - pa.y) * t0,
        );
        let a1 = Vec2::new(
            pa.x + (pb.x - pa.x) * t1,
            pa.y + (pb.y - pa.y) * t1,
        );
        draw_line(a0.x, a0.y, a1.x, a1.y, (w0 + w1) * 0.5, core_c);
    }
    // Specular thread along the middle third.
    let m0 = Vec2::new(
        pa.x + (pb.x - pa.x) * 0.32,
        pa.y + (pb.y - pa.y) * 0.32,
    );
    let m1 = Vec2::new(
        pa.x + (pb.x - pa.x) * 0.68,
        pa.y + (pb.y - pa.y) * 0.68,
    );
    draw_line(
        m0.x,
        m0.y,
        m1.x,
        m1.y,
        (max_width_px * 0.18).max(1.0),
        Color::new(1.0, 1.0, 1.0, 0.22 * alpha),
    );
}

/// Bone with the reference's soft top-light: dark base bar plus a thinner
/// lighter bar offset one pixel up, with round caps.
pub fn draw_bone_shaded(pa: Vec2, pb: Vec2, width_px: f32, color: Color) {
    draw_line(pa.x, pa.y, pb.x, pb.y, width_px, color);
    let r = width_px * 0.5;
    draw_circle(pa.x, pa.y, r, color);
    draw_circle(pb.x, pb.y, r, color);
    let w2 = (width_px * 0.42).max(1.0);
    draw_line(
        pa.x,
        pa.y - width_px * 0.10,
        pb.x,
        pb.y - width_px * 0.10,
        w2,
        bone_highlight(color.a),
    );
}

/// Flat bone used for the original `Selection Highlight` material swap: the
/// whole capsule becomes one solid colour, with no top-light stripe.
pub fn draw_bone_flat(pa: Vec2, pb: Vec2, width_px: f32, color: Color) {
    draw_line(pa.x, pa.y, pb.x, pb.y, width_px, color);
    let r = width_px * 0.5;
    draw_circle(pa.x, pa.y, r, color);
    draw_circle(pb.x, pb.y, r, color);
}

/// Flat muscle/capsule used when a muscle is hovered or selected.
pub fn draw_capsule(pa: Vec2, pb: Vec2, width_px: f32, color: Color) {
    draw_line(pa.x, pa.y, pb.x, pb.y, width_px, color);
    let r = width_px * 0.5;
    draw_circle(pa.x, pa.y, r, color);
    draw_circle(pb.x, pb.y, r, color);
}

/// Draw `Bone.prefab`'s feather row for one wing bone.
///
/// Prefab values: child local position (1.31, -0.0063), rotation +90 deg Z,
/// local scale (0.22060062, 1.1781777), parent scale (0.5, boneLength/2, 0.5),
/// sprite rect (12.001932, 5.0761204, 875.92194, 190.91502) at PPU 100,
/// tint (1, 0.70148605, 0, 1), sorting order -2 (behind the bone).
/// `pa`/`pb` are screen-space bone endpoints and `ppu` is screen pixels per
/// world unit.
pub fn draw_wing(
    ui: &Ui,
    pa: Vec2,
    pb: Vec2,
    ppu: f32,
    inverted: bool,
    alpha: f32,
) {
    let Some(texture) = &ui.feathers else {
        return;
    };
    let delta = pb - pa;
    let len = delta.length();
    if len < 0.0001 || ppu <= 0.0 {
        return;
    }
    let dir = delta / len;
    // Bone-local +X in screen space. Unity's +X is `(d.y, -d.x)` in world
    // coordinates, which becomes `(-d_screen.y, d_screen.x)` after the Y flip.
    let mut across = Vec2::new(-dir.y, dir.x);
    if inverted {
        across = -across;
    }
    let center = (pa + pb) * 0.5
        + across * (1.31 * 0.5 * ppu)
        + dir * (-0.0063 * len * 0.5);
    // Sprite rect (PPU 100) times the child/parent scale. The bone's local Y
    // scale is `length / 2`, so the feather row is ~0.966 of the bone length;
    // the parent's X width (0.5) scales the row height.
    let width = 8.7592194 * 0.22060062 * (len * 0.5);
    let height = 1.9091502 * 1.1781777 * 0.5 * ppu;
    draw_texture_ex(
        texture,
        center.x - width * 0.5,
        center.y - height * 0.5,
        Color::new(1.0, 0.70148605, 0.0, alpha),
        DrawTextureParams {
            dest_size: Some(Vec2::new(width, height)),
            // Unity's sprite rect uses a bottom-left origin; macroquad's
            // source rect is top-left.
            source: Some(Rect::new(12.001932, 4.00886, 875.92194, 190.91502)),
            rotation: dir.y.atan2(dir.x),
            flip_y: inverted,
            ..Default::default()
        },
    );
}

/// The highlight pass of a bone has to follow the material opacity too;
/// otherwise hidden creatures leave opaque grey lines at opacity 0.
pub fn bone_highlight(alpha: f32) -> Color {
    let mut c = BONE_HI;
    c.a *= alpha;
    c
}

/// Help_Sprites sub-rects in top-left texture coordinates. The asset stores
/// Unity bottom-left glyph rects; these are `y = 1024 - (asset_y + h)`.
pub const HELP_SPRITE_RECTS: [(f32, f32, f32, f32); 5] = [
    (339.0, 89.1, 71.0, 71.0),   // joint
    (500.0, 95.0, 364.0, 70.0),  // bone
    (29.0, 19.0, 239.0, 213.0),  // muscle
    (591.0, 332.0, 373.0, 300.0), // brain
    (66.0, 329.0, 466.0, 395.0), // creature
];

pub fn help_sprite_size(index: usize, height: f32) -> f32 {
    let (_, _, w, h) = HELP_SPRITE_RECTS[index.min(4)];
    height * w / h
}

impl Ui {
    /// Draw one inline help illustration at `height` canvas units and return
    /// its advance width. Falls back to simple vector marks when the
    /// proprietary atlas is unavailable (`--no-assets`).
    pub fn help_sprite(&self, index: usize, x: f32, y: f32, height: f32, alpha: f32) -> f32 {
        let index = index.min(4);
        let (_, _, _, h) = HELP_SPRITE_RECTS[index];
        let w = height * HELP_SPRITE_RECTS[index].2 / h;
        if let Some(tex) = &self.help_atlas {
            let (rx, ry, rw, rh) = HELP_SPRITE_RECTS[index];
            draw_texture_ex(
                tex,
                self.px(x),
                self.py(y),
                Color::new(1.0, 1.0, 1.0, alpha),
                DrawTextureParams {
                    dest_size: Some(Vec2::new(w * self.sx, height * self.sy)),
                    source: Some(Rect::new(rx, ry, rw, rh)),
                    ..Default::default()
                },
            );
        } else {
            let cx = self.px(x + w * 0.5);
            let cy = self.py(y + height * 0.5);
            let s = self.scale();
            let red = Color::new(0.72, 0.08, 0.08, alpha);
            let ink = Color::new(0.22, 0.22, 0.24, alpha);
            match index {
                0 => draw_circle(cx, cy, height * 0.35 * s, red),
                1 => {
                    draw_line(
                        self.px(x + w * 0.08),
                        cy,
                        self.px(x + w * 0.92),
                        cy,
                        height * 0.22 * s,
                        ink,
                    );
                    draw_circle(self.px(x + w * 0.08), cy, height * 0.22 * s, red);
                    draw_circle(self.px(x + w * 0.92), cy, height * 0.22 * s, red);
                }
                2 => {
                    draw_ellipse(cx, cy, w * 0.35 * self.sx, height * 0.28 * self.sy, 0.0, red);
                }
                3 => {
                    draw_circle_lines(cx, cy, height * 0.38 * s, 2.0 * s, ink);
                    draw_line(cx, cy + height * 0.2 * s, cx, cy + height * 0.5 * s, 2.0 * s, ink);
                }
                _ => {
                    draw_circle(cx, cy - height * 0.1 * s, height * 0.16 * s, ink);
                    draw_line(cx, cy, cx, cy + height * 0.3 * s, 2.5 * s, ink);
                    draw_line(
                        cx,
                        cy + height * 0.25 * s,
                        cx + w * 0.3 * s,
                        cy + height * 0.4 * s,
                        2.0 * s,
                        ink,
                    );
                }
            }
        }
        w
    }
}

/// Joint sphere with radial shading: dark red rim, bright core offset
/// toward the top-left light, plus a white specular dot. Matches the
/// `Joint Color` material (pure red) lit from above in the reference.
pub fn draw_joint_shaded(p: Vec2, r_px: f32, highlight: bool, alpha: f32) {
    // The original swaps the whole joint renderer to the flat
    // `Selection Highlight` material; no specular or shaded rim remains.
    if highlight {
        draw_circle(
            p.x,
            p.y,
            r_px,
            Color::new(0.4476, 0.7964, 0.8868, alpha),
        );
        return;
    }
    let mut outer = JOINT_OUTER;
    let mut core = JOINT_CORE;
    outer.a = alpha;
    core.a = alpha;
    // Soft drop shadow like the editor canvas.
    draw_circle(p.x + 1.0, p.y + 2.0, r_px, Color::new(0.0, 0.0, 0.0, 0.18 * alpha));
    draw_circle(p.x, p.y, r_px, outer);
    let off = r_px * 0.18;
    draw_circle(p.x - off * 0.4, p.y - off * 0.5, r_px * 0.72, core);
    draw_circle(
        p.x - r_px * 0.28,
        p.y - r_px * 0.34,
        (r_px * 0.20).max(1.0),
        Color::new(1.0, 1.0, 1.0, 0.85 * alpha),
    );
}

/// `skin_components.png` source rects in atlas pixels (top-left origin,
/// 2048x2048). Index is `decoration_type - 1`; type 0 (GooglyEye) uses the
/// standalone `googly_eye_icon.png`. Rects transcribed from
/// `Resources/sprites/decorations/skin_components_{0..40}.asset` `m_Rect`
/// (Unity bottom-left origin flipped to top-left here).
pub fn skin_src_rect(decoration_type: i32) -> Option<Rect> {
    if decoration_type <= 0 {
        return None;
    }
    let i = (decoration_type - 1) as usize;
    // (x, y_top_left, w, h)
    const R: [(f32, f32, f32, f32); 41] = [
        (17.0, 22.0, 222.0, 212.0),
        (310.0, 9.0, 150.0, 236.0),
        (530.1, 15.0, 221.9, 222.0),
        (824.0, 21.0, 144.0, 213.9),
        (1080.0, 40.1, 143.0, 175.9),
        (1328.0, 52.1, 158.9, 151.9),
        (1634.0, 96.0, 61.0, 62.9),
        (1874.0, 51.0, 94.9, 154.0),
        (75.0, 332.1, 105.0, 103.9),
        (295.0, 352.0, 180.0, 63.9),
        (555.1, 314.0, 170.9, 142.9),
        (816.1, 327.0, 158.9, 114.0),
        (1042.0, 357.0, 219.0, 53.9),
        (1304.1, 326.0, 207.8, 123.0),
        (1551.0, 314.0, 226.9, 154.0),
        (1825.0, 328.0, 191.0, 112.0),
        (40.0, 580.0, 169.9, 126.9),
        (301.1, 610.1, 156.8, 67.9),
        (535.0, 596.1, 210.9, 122.9),
        (823.0, 559.1, 131.0, 145.9),
        (1088.0, 608.1, 120.9, 86.8),
        (1376.1, 598.0, 48.9, 84.9),
        (1611.0, 583.1, 107.0, 114.9),
        (1890.0, 577.1, 62.0, 129.9),
        (33.0, 876.0, 190.0, 63.0),
        (276.0, 872.0, 215.9, 66.0),
        (525.0, 863.1, 225.9, 92.9),
        (812.1, 810.0, 119.9, 190.0),
        (1120.0, 798.0, 68.9, 193.0),
        (1296.1, 786.1, 236.8, 185.9),
        (1556.1, 826.0, 217.8, 142.9),
        (1830.1, 820.1, 174.9, 147.9),
        (26.1, 1107.0, 205.9, 95.9),
        (264.0, 1095.0, 243.0, 114.0),
        (532.1, 1052.1, 213.9, 199.9),
        (790.1, 1094.1, 216.9, 114.9),
        (1036.1, 1057.0, 233.9, 194.9),
        (1291.0, 1104.0, 224.9, 95.0),
        (1593.0, 1069.0, 141.9, 140.0),
        (1824.1, 1080.1, 193.9, 150.8),
        (38.1, 1352.1, 178.9, 130.9),
    ];
    R.get(i).map(|&(x, y, w, h)| Rect::new(x, y, w, h))
}

#[cfg(test)]
mod skin_tests {
    use super::*;

    #[test]
    fn skin_rect_table_covers_all_41_sprites() {
        // Type 0 (GooglyEye) uses the standalone icon, so it has no atlas rect.
        assert!(skin_src_rect(0).is_none());
        assert!(skin_src_rect(-1).is_none());
        assert!(skin_src_rect(42).is_none());
        for t in 1..=41 {
            let r = skin_src_rect(t).expect("every atlas type has a rect");
            assert!(r.w > 0.0 && r.h > 0.0, "type {t} has empty rect");
            // All rects live inside the 2048px atlas.
            assert!(r.x >= 0.0 && r.y >= 0.0, "type {t} negative origin");
            assert!(
                r.x + r.w <= 2048.0 && r.y + r.h <= 2048.0,
                "type {t} overflows the 2048px atlas"
            );
        }
    }

    #[test]
    fn bone_highlight_respects_hidden_opacity() {
        assert_eq!(bone_highlight(1.0).a, 1.0);
        assert!((bone_highlight(0.225).a - 0.225).abs() < 1e-6);
        assert_eq!(bone_highlight(0.0).a, 0.0);
    }

    #[test]
    fn help_sprite_rects_match_the_tmp_atlas_metrics() {
        // Help_Sprites.asset spriteInfoList, converted to top-left texture
        // coordinates on the 1024x1024 atlas.
        let expected = [
            (339.0, 89.1, 71.0, 71.0),
            (500.0, 95.0, 364.0, 70.0),
            (29.0, 19.0, 239.0, 213.0),
            (591.0, 332.0, 373.0, 300.0),
            (66.0, 329.0, 466.0, 395.0),
        ];
        assert_eq!(HELP_SPRITE_RECTS, expected);
        for (x, y, w, h) in HELP_SPRITE_RECTS {
            assert!(x >= 0.0 && y >= 0.0);
            assert!(x + w <= 1024.0 && y + h <= 1024.0);
        }
        let creature_w = help_sprite_size(4, 100.0);
        assert!((creature_w - 100.0 * 466.0 / 395.0).abs() < 1e-3);
    }

    #[test]
    fn muscle_width_formula_matches_original_min_max() {
        // widthMultiplier = 0.5 + ratio * (1.5 - 0.5); ratio is clamped 0..1.
        for ratio in [0.0f32, 0.25, 0.5, 1.0, 2.0, -1.0] {
            let clamped = ratio.clamp(0.0, 1.0);
            let w = 0.5 + clamped * (1.5 - 0.5);
            assert!((0.5..=1.5).contains(&w), "ratio {ratio} gives {w}");
        }
        assert!((0.5f32 + 0.0 * 1.0 - 0.5).abs() < 1e-6);
        assert!((0.5f32 + 1.0 * 1.0 - 1.5).abs() < 1e-6);
    }

    /// Editor Canvas uses a 470x470 Expand reference, so the top-left chrome
    /// keeps its physical size when the window only gets wider (measured on
    /// the original at 1600x900 and 1200x900), while widening the virtual
    /// canvas moves right-anchored panels.
    #[test]
    fn canvas_scale_matches_unity_expand_square_reference() {
        assert_eq!(canvas_metrics(1600.0, 900.0), (1.0, 1600.0, 900.0));
        assert_eq!(canvas_metrics(1200.0, 900.0), (1.0, 1200.0, 900.0));
        let (s, w, h) = canvas_metrics(1600.0, 1080.0);
        assert!((s - 1.2).abs() < 1e-6);
        assert!((w - 1600.0 / 1.2).abs() < 1e-4);
        assert!((h - 900.0).abs() < 1e-4);
        let (s, w, h) = canvas_metrics(900.0, 1200.0);
        assert_eq!((s, w, h), (1.0, 900.0, 1200.0));
        let (s, w, h) = canvas_metrics(1280.0, 720.0);
        assert!((s - 0.8).abs() < 1e-6);
        assert!((w - 1600.0).abs() < 1e-4);
        assert!((h - 900.0).abs() < 1e-4);
    }

    #[test]
    fn anchors_track_virtual_canvas_edges() {
        let mut ui = Ui::test_canvas(1200.0, 900.0);
        assert_eq!(ui.right(1300.0), 900.0);
        assert_eq!(ui.bottom(800.0), 800.0);
        assert_eq!(ui.center_x(800.0), 600.0);
        assert_eq!(ui.center_y(450.0), 450.0);
        ui.w = 1600.0;
        ui.h = 1200.0;
        assert_eq!(ui.bottom(800.0), 1100.0);
        assert_eq!(ui.center_y(450.0), 600.0);
    }
}
