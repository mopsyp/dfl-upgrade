//! egui interface.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Key, Margin, RichText, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use parking_lot::Mutex;

use crate::camera::{self, CameraDesc, CameraThread, PhotoThread};
use crate::faces::{self, FaceEntry};
use crate::imgops::Img;
use crate::install;
use crate::onnx::Backend;
use crate::pipeline::{Cmd, EngineState, Pipeline, SourceState};
use crate::settings::{EnhancerKind, Settings};
use crate::update::{self, UpdateState};
use crate::vcam;

// ------------------------------------------------------------------ look
const BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x18);
const PANEL: Color32 = Color32::from_rgb(0x1a, 0x1d, 0x23);
const CARD: Color32 = Color32::from_rgb(0x23, 0x27, 0x2f);
const CARD_HOVER: Color32 = Color32::from_rgb(0x2c, 0x31, 0x3b);
const WIDGET: Color32 = Color32::from_rgb(0x36, 0x3c, 0x48);
const WIDGET_HOVER: Color32 = Color32::from_rgb(0x42, 0x49, 0x57);
const ACCENT: Color32 = Color32::from_rgb(0x4f, 0x8c, 0xff);
const GREEN: Color32 = Color32::from_rgb(0x1f, 0xa3, 0x5c);
const TEXT: Color32 = Color32::from_rgb(0xe8, 0xea, 0xee);
const MUTED: Color32 = Color32::from_rgb(0x9a, 0xa1, 0xad);
const WARN: Color32 = Color32::from_rgb(0xf0, 0xb4, 0x29);
const ERR: Color32 = Color32::from_rgb(0xff, 0x6b, 0x6b);

pub fn setup_style(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for (name, file) in [("segoe", r"C:\Windows\Fonts\segoeui.ttf"), ("segoe-bold", r"C:\Windows\Fonts\seguisb.ttf")] {
        if let Ok(bytes) = std::fs::read(file) {
            fonts.font_data.insert(name.into(), Arc::new(egui::FontData::from_owned(bytes)));
        }
    }
    if fonts.font_data.contains_key("segoe") {
        fonts.families.get_mut(&FontFamily::Proportional).unwrap().insert(0, "segoe".into());
    }
    if fonts.font_data.contains_key("segoe-bold") {
        fonts.families.insert(FontFamily::Name("bold".into()), vec!["segoe-bold".into(), "segoe".into()]);
    } else {
        fonts.families.insert(FontFamily::Name("bold".into()), fonts.families[&FontFamily::Proportional].clone());
    }
    ctx.set_fonts(fonts);

    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = Color32::from_rgb(0x0e, 0x10, 0x13);
    v.faint_bg_color = CARD;
    v.selection.bg_fill = ACCENT;
    v.hyperlink_color = ACCENT;
    v.window_corner_radius = CornerRadius::same(12);
    v.widgets.inactive.bg_fill = WIDGET;
    v.widgets.inactive.weak_bg_fill = WIDGET;
    v.widgets.hovered.bg_fill = WIDGET_HOVER;
    v.widgets.hovered.weak_bg_fill = WIDGET_HOVER;
    v.slider_trailing_fill = true;
    v.widgets.active.bg_fill = ACCENT;
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.noninteractive, &mut v.widgets.open] {
        w.corner_radius = CornerRadius::same(8);
    }
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    ctx.set_visuals(v);
    ctx.all_styles_mut(|s| {
        use egui::TextStyle::*;
        s.text_styles.insert(Body, FontId::proportional(15.0));
        s.text_styles.insert(Button, FontId::proportional(15.0));
        s.text_styles.insert(Small, FontId::proportional(12.5));
        s.text_styles.insert(Heading, FontId::new(22.0, FontFamily::Name("bold".into())));
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(12.0, 6.0);
        s.spacing.slider_width = 190.0;
        s.spacing.interact_size.y = 30.0;
    });
}

fn bold(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, FontFamily::Name("bold".into()))).color(TEXT)
}

fn primary_button(ui: &mut egui::Ui, text: &str, color: Color32, width: f32) -> egui::Response {
    ui.add_sized([width, 40.0], egui::Button::new(bold(text, 16.0).color(Color32::WHITE)).fill(color).corner_radius(10))
}

fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::default().fill(CARD).corner_radius(12).inner_margin(Margin::same(14)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui)
    });
}

fn step_title(ui: &mut egui::Ui, n: u32, text: &str) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::hover());
        ui.painter().circle_filled(r.center(), 12.0, ACCENT);
        ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, n.to_string(), FontId::new(14.0, FontFamily::Name("bold".into())), Color32::WHITE);
        ui.label(bold(text, 17.0));
    });
}

fn hint(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).color(MUTED).small());
}

fn to_color_image(img: &Img) -> egui::ColorImage {
    egui::ColorImage::from_rgb([img.w, img.h], &img.data)
}

fn fmt_mb(b: u64) -> String {
    format!("{:.0} MB", b as f64 / 1_048_576.0)
}

// ------------------------------------------------------------------ app state
enum Source {
    None,
    Camera(#[allow(dead_code)] CameraThread),
    Photo(#[allow(dead_code)] PhotoThread, String),
}

struct NameDialog {
    img: Img,
    tex: Option<TextureHandle>,
    name: String,
    error: Option<String>,
    opened: bool,
}

struct RenameDialog {
    entry: FaceEntry,
    name: String,
    error: Option<String>,
    opened: bool,
}

pub enum Mode {
    Main,
    Install { desktop: bool, error: Option<String> },
    Uninstall { keep_faces: bool, done: bool, error: Option<String> },
}

pub struct App {
    mode: Mode,
    s: Settings,
    pipeline: Option<Pipeline>,
    faces: Vec<FaceEntry>,
    face_tex: HashMap<String, TextureHandle>,
    preview: Option<TextureHandle>,
    preview_size: (usize, usize),
    last_frame: u64,
    cameras: Vec<CameraDesc>,
    source: Source,
    cam_err_rx: Option<Receiver<String>>,
    cam_error: Option<String>,
    update: Arc<Mutex<UpdateState>>,
    update_hidden: bool,
    last_update_check: Instant,
    name_dialog: Option<NameDialog>,
    rename_dialog: Option<RenameDialog>,
    delete_confirm: Option<FaceEntry>,
    drop_queue: VecDeque<PathBuf>,
    toast: Option<(String, Instant, bool)>,
    output_window: bool,
    compare: bool,
    vcam_name: Option<String>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, mode: Mode) -> Self {
        setup_style(&cc.egui_ctx);
        let s = Settings::load();
        let mut app = Self {
            mode,
            s,
            pipeline: None,
            faces: Vec::new(),
            face_tex: HashMap::new(),
            preview: None,
            preview_size: (0, 0),
            last_frame: 0,
            cameras: Vec::new(),
            source: Source::None,
            cam_err_rx: None,
            cam_error: None,
            update: Arc::new(Mutex::new(UpdateState::Idle)),
            update_hidden: false,
            last_update_check: Instant::now(),
            name_dialog: None,
            rename_dialog: None,
            delete_confirm: None,
            drop_queue: VecDeque::new(),
            toast: None,
            output_window: false,
            compare: false,
            vcam_name: None,
        };
        if matches!(app.mode, Mode::Main) {
            app.start_main(&cc.egui_ctx);
        }
        app
    }

    fn start_main(&mut self, ctx: &egui::Context) {
        let c = ctx.clone();
        self.pipeline = Some(Pipeline::start(self.s.clone(), move || c.request_repaint()));
        self.faces = faces::list();
        self.cameras = camera::list_cameras();
        self.vcam_name = vcam::driver_name();
        if let Some(name) = self.s.face.clone() {
            if let Some(f) = self.faces.iter().find(|f| f.name == name).cloned() {
                self.select_face(Some(&f));
            } else {
                self.s.face = None;
            }
        }
        if self.s.auto_update {
            let c = ctx.clone();
            update::check(self.update.clone(), move || c.request_repaint());
        }
    }

    fn send(&self, cmd: Cmd) {
        if let Some(p) = &self.pipeline {
            let _ = p.cmd.send(cmd);
        }
    }

    fn settings_changed(&mut self) {
        self.s.save();
        self.send(Cmd::Settings(self.s.clone()));
    }

    fn toast(&mut self, text: impl Into<String>, error: bool) {
        self.toast = Some((text.into(), Instant::now(), error));
    }

    fn select_face(&mut self, f: Option<&FaceEntry>) {
        self.s.face = f.map(|f| f.name.clone());
        self.s.save();
        let photo = f.and_then(|f| faces::load_image(&f.path).ok().map(|img| (f.name.clone(), img)));
        self.send(Cmd::SourcePhoto(photo));
    }

    fn start_camera(&mut self) {
        self.stop_source();
        let Some(p) = &self.pipeline else { return };
        let (etx, erx) = crossbeam_channel::unbounded();
        self.cam_err_rx = Some(erx);
        self.cam_error = None;
        let (w, h) = self.s.resolution;
        self.source = Source::Camera(CameraThread::start(self.s.camera, w, h, p.frames.clone(), etx));
    }

    fn start_photo(&mut self, path: PathBuf) {
        self.stop_source();
        let Some(p) = &self.pipeline else { return };
        match faces::load_image(&path) {
            Ok(img) => {
                let name = faces::name_from_path(&path);
                self.source = Source::Photo(PhotoThread::start(img, p.frames.clone()), name);
            }
            Err(e) => self.toast(format!("Nie można otworzyć zdjęcia: {e}"), true),
        }
    }

    fn stop_source(&mut self) {
        self.source = Source::None;
        self.cam_err_rx = None;
        if let Some(p) = &self.pipeline {
            p.shared.lock().output = None;
        }
        self.preview = None;
    }

    fn open_add_dialog(&mut self, path: PathBuf) {
        match faces::load_image(&path) {
            Ok(img) => {
                self.name_dialog = Some(NameDialog { name: faces::name_from_path(&path), img, tex: None, error: None, opened: false });
            }
            Err(_) => self.toast(format!("„{}” nie jest obsługiwanym zdjęciem (JPG, PNG, BMP, WEBP)", path.file_name().unwrap_or_default().to_string_lossy()), true),
        }
    }

    // -------------------------------------------------------------- frame update
    fn poll(&mut self, ctx: &egui::Context) {
        // files dropped onto the window -> ask for a name, one after another
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        self.drop_queue.extend(dropped);
        if self.name_dialog.is_none() {
            if let Some(p) = self.drop_queue.pop_front() {
                self.open_add_dialog(p);
            }
        }
        if let Some(rx) = &self.cam_err_rx {
            if let Ok(e) = rx.try_recv() {
                self.cam_error = Some(e);
                self.source = Source::None;
            }
        }
        if let Some(p) = &self.pipeline {
            let sh = p.shared.lock();
            if sh.frame_id != self.last_frame {
                if let Some((out, input)) = &sh.output {
                    let img = if self.compare { input } else { out };
                    let ci = to_color_image(img);
                    self.preview_size = (img.w, img.h);
                    match &mut self.preview {
                        Some(t) => t.set(ci, TextureOptions::LINEAR),
                        None => self.preview = Some(ctx.load_texture("preview", ci, TextureOptions::LINEAR)),
                    }
                }
                self.last_frame = sh.frame_id;
            }
        }
        let warning = self.pipeline.as_ref().and_then(|p| p.shared.lock().warning.take());
        if let Some(w) = warning {
            self.toast(w, true);
        }
        // check for updates every 6 hours
        if self.s.auto_update && self.last_update_check.elapsed() > Duration::from_secs(6 * 3600) {
            self.last_update_check = Instant::now();
            let c = ctx.clone();
            update::check(self.update.clone(), move || c.request_repaint());
        }
    }

    fn face_texture(&mut self, ctx: &egui::Context, f: &FaceEntry) -> TextureHandle {
        self.face_tex
            .entry(f.name.clone())
            .or_insert_with(|| ctx.load_texture(format!("face-{}", f.name), to_color_image(&f.thumb), TextureOptions::LINEAR))
            .clone()
    }

    // -------------------------------------------------------------- pieces
    fn update_banner(&mut self, ui: &mut egui::Ui) {
        let st = self.update.lock().clone();
        let UpdateState::Ready { version, notes, file } = st else { return };
        if self.update_hidden || self.s.skipped_version.as_deref() == Some(version.as_str()) {
            return;
        }
        egui::Panel::top("update").frame(egui::Frame::default().fill(GREEN).inner_margin(Margin::symmetric(16, 8))).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(bold(format!("Dostępna jest nowa wersja DFLive {version}"), 15.5).color(Color32::WHITE));
                let first_line = notes.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().trim_start_matches(['#', '-', '*', ' ']);
                if !first_line.is_empty() {
                    ui.label(RichText::new(format!("– {first_line}")).color(Color32::from_rgb(0xdf, 0xf7, 0xe8)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(RichText::new("✕").color(Color32::WHITE)).frame(false)).on_hover_text("Przypomnij później").clicked() {
                        self.update_hidden = true;
                    }
                    let restart = egui::Button::new(bold("Uruchom ponownie teraz", 14.5).color(GREEN)).fill(Color32::WHITE).corner_radius(8);
                    if ui.add(restart).clicked() {
                        self.stop_source();
                        if let Err(e) = update::apply_and_restart(&file) {
                            self.toast(format!("Aktualizacja nie powiodła się: {e:#}"), true);
                        }
                    }
                });
            });
        });
    }

    fn engine_status(&self) -> (EngineState, SourceState, f32, f32, usize, Option<Result<(), String>>) {
        match &self.pipeline {
            Some(p) => {
                let sh = p.shared.lock();
                (sh.engine.clone(), sh.source.clone(), sh.fps, sh.ms, sh.faces, sh.vcam.clone())
            }
            None => (EngineState::Starting, SourceState::None, 0.0, 0.0, 0, None),
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let (_, source_state, ..) = self.engine_status();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(4.0);
            // ---------- step 1: face
            card(ui, |ui| {
                step_title(ui, 1, "Wybierz twarz");
                hint(ui, "Kliknij zdjęcie osoby, którą chcesz być. Nowe zdjęcie przeciągnij na okno.");
                let size = 74.0;
                let mut clicked: Option<FaceEntry> = None;
                let faces = self.faces.clone();
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                    for f in &faces {
                        let tex = self.face_texture(&ctx, f);
                        let selected = self.s.face.as_deref() == Some(f.name.as_str());
                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(size, size + 20.0), Sense::click());
                        let img_rect = egui::Rect::from_min_size(rect.min, Vec2::splat(size));
                        let p = ui.painter();
                        // cover-crop the thumbnail into a square
                        let (tw, th) = (f.thumb.w as f32, f.thumb.h as f32);
                        let uv = if tw > th {
                            let d = (1.0 - th / tw) / 2.0;
                            egui::Rect::from_min_max(egui::pos2(d, 0.0), egui::pos2(1.0 - d, 1.0))
                        } else {
                            let d = (1.0 - tw / th) / 2.0;
                            egui::Rect::from_min_max(egui::pos2(0.0, d), egui::pos2(1.0, 1.0 - d))
                        };
                        egui::Image::new(&tex).uv(uv).corner_radius(10).paint_at(ui, img_rect);
                        let p = p.clone();
                        if selected {
                            p.rect_stroke(img_rect.expand(1.5), 11.0, Stroke::new(3.0, ACCENT), egui::StrokeKind::Outside);
                        } else if resp.hovered() {
                            p.rect_stroke(img_rect, 10.0, Stroke::new(2.0, MUTED), egui::StrokeKind::Outside);
                        }
                        let name: String = if f.name.chars().count() > 10 { f.name.chars().take(9).collect::<String>() + "…" } else { f.name.clone() };
                        p.text(egui::pos2(img_rect.center().x, img_rect.bottom() + 10.0), egui::Align2::CENTER_CENTER, name, FontId::proportional(12.5), if selected { TEXT } else { MUTED });
                        let resp = resp.on_hover_text(&f.name);
                        if resp.clicked() {
                            clicked = Some(f.clone());
                        }
                        resp.context_menu(|ui| {
                            if ui.button("✏  Zmień nazwę").clicked() {
                                self.rename_dialog = Some(RenameDialog { entry: f.clone(), name: f.name.clone(), error: None, opened: false });
                                ui.close();
                            }
                            if ui.button("🗑  Usuń").clicked() {
                                self.delete_confirm = Some(f.clone());
                                ui.close();
                            }
                        });
                    }
                    // "+" tile
                    let (rect, resp) = ui.allocate_exact_size(Vec2::new(size, size + 20.0), Sense::click());
                    let r = egui::Rect::from_min_size(rect.min, Vec2::splat(size));
                    let p = ui.painter();
                    p.rect_filled(r, 10.0, if resp.hovered() { CARD_HOVER } else { PANEL });
                    p.rect_stroke(r, 10.0, Stroke::new(1.5, MUTED.gamma_multiply(0.6)), egui::StrokeKind::Inside);
                    p.text(r.center(), egui::Align2::CENTER_CENTER, "+", FontId::proportional(30.0), MUTED);
                    p.text(egui::pos2(r.center().x, r.bottom() + 10.0), egui::Align2::CENTER_CENTER, "Dodaj", FontId::proportional(12.5), MUTED);
                    if resp.on_hover_text("Dodaj zdjęcie z dysku").clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("Zdjęcia", &["jpg", "jpeg", "png", "bmp", "webp"]).pick_file() {
                            self.open_add_dialog(path);
                        }
                    }
                });
                if let Some(f) = clicked {
                    self.select_face(Some(&f));
                }
                match &source_state {
                    SourceState::Analyzing => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Analizuję zdjęcie…");
                        });
                    }
                    SourceState::NoFace(n) => {
                        ui.colored_label(WARN, format!("⚠ Na zdjęciu „{n}” nie znaleziono twarzy. Wybierz wyraźne zdjęcie twarzy na wprost."));
                    }
                    SourceState::None if self.faces.is_empty() => {
                        ui.colored_label(MUTED, "Nie masz jeszcze żadnych twarzy – przeciągnij zdjęcie na okno.");
                    }
                    _ => {}
                }
            });
            ui.add_space(6.0);

            // ---------- step 2: camera
            card(ui, |ui| {
                step_title(ui, 2, "Włącz kamerę");
                let running = !matches!(self.source, Source::None);
                if self.cameras.is_empty() {
                    ui.colored_label(WARN, "Nie znaleziono kamery.");
                } else {
                    let cur = self.cameras.iter().find(|c| c.index == self.s.camera).map(|c| c.name.clone()).unwrap_or_else(|| "Wybierz kamerę".into());
                    let mut changed = false;
                    egui::ComboBox::from_id_salt("cam").width(ui.available_width() - 4.0).selected_text(cur).show_ui(ui, |ui| {
                        for c in &self.cameras {
                            changed |= ui.selectable_value(&mut self.s.camera, c.index, &c.name).changed();
                        }
                    });
                    if changed {
                        self.s.save();
                        if matches!(self.source, Source::Camera(_)) {
                            self.start_camera();
                        }
                    }
                }
                ui.horizontal(|ui| {
                    if ui.small_button("⟳ Odśwież listę").clicked() {
                        self.cameras = camera::list_cameras();
                    }
                    if ui.small_button("🖼 Testuj na zdjęciu").on_hover_text("Zamiast kamery użyj zdjęcia z dysku").clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("Zdjęcia", &["jpg", "jpeg", "png", "bmp", "webp"]).pick_file() {
                            self.start_photo(path);
                        }
                    }
                });
                let w = ui.available_width();
                if running {
                    if primary_button(ui, "■  Zatrzymaj", Color32::from_rgb(0x55, 0x5b, 0x66), w).clicked() {
                        self.stop_source();
                    }
                } else if primary_button(ui, "▶  Start", ACCENT, w).clicked() {
                    self.start_camera();
                }
                if let Source::Photo(_, name) = &self.source {
                    hint(ui, &format!("Źródło: zdjęcie „{name}”"));
                }
                if let Some(e) = &self.cam_error {
                    ui.colored_label(ERR, e);
                }
            });
            ui.add_space(6.0);

            // ---------- step 3: tuning
            card(ui, |ui| {
                step_title(ui, 3, "Dopasuj efekt");
                let mut changed = false;
                changed |= ui.checkbox(&mut self.s.swap_enabled, "Podmiana twarzy włączona").changed();
                ui.label("Siła podmiany");
                changed |= ui.add(egui::Slider::new(&mut self.s.strength, 0.0..=1.0).show_value(false)).changed();
                ui.label("Poprawa jakości twarzy");
                ui.horizontal(|ui| {
                    for (k, label, tip) in [
                        (EnhancerKind::Off, "Wyłączona", "Najszybciej"),
                        (EnhancerKind::Fast, "Szybka", "GPEN – ostrzejsza twarz, mały koszt"),
                        (EnhancerKind::Best, "Najlepsza", "GFPGAN – najwyższa jakość, wolniej (pobierze ~340 MB)"),
                    ] {
                        changed |= ui.selectable_value(&mut self.s.enhancer, k, label).on_hover_text(tip).changed();
                    }
                });
                if self.s.enhancer != EnhancerKind::Off {
                    ui.label("Intensywność poprawy");
                    changed |= ui.add(egui::Slider::new(&mut self.s.enhancer_blend, 0.0..=1.0).show_value(false)).changed();
                }
                ui.label("Stabilizacja (mniej drgań)");
                changed |= ui.add(egui::Slider::new(&mut self.s.stabilization, 0.0..=0.9).show_value(false)).changed();
                changed |= ui.checkbox(&mut self.s.mirror, "Lustrzany podgląd").changed();
                changed |= ui.checkbox(&mut self.s.all_faces, "Podmieniaj wszystkie twarze w kadrze").changed();

                egui::CollapsingHeader::new(RichText::new("Zaawansowane").color(MUTED)).show(ui, |ui| {
                    changed |= ui.checkbox(&mut self.s.precise_landmarks, "Dokładne punkty twarzy (lepsza jakość)").changed();
                    ui.label("Czułość wykrywania twarzy");
                    changed |= ui.add(egui::Slider::new(&mut self.s.detector_threshold, 0.2..=0.9).show_value(true)).changed();
                    ui.label("Rozdzielczość kamery");
                    let mut res_changed = false;
                    ui.horizontal(|ui| {
                        for r in [(640, 480), (1280, 720), (1920, 1080)] {
                            res_changed |= ui.selectable_value(&mut self.s.resolution, r, format!("{}p", r.1)).changed();
                        }
                    });
                    if res_changed {
                        self.s.save();
                        if matches!(self.source, Source::Camera(_)) {
                            self.start_camera();
                        }
                    }
                    ui.label("Obliczenia");
                    let before = self.s.backend;
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.s.backend, Backend::DirectML, Backend::DirectML.label());
                        ui.selectable_value(&mut self.s.backend, Backend::Cpu, "Procesor");
                    });
                    if self.s.backend != before {
                        self.s.save();
                        self.toast("Zmiana zadziała po ponownym uruchomieniu programu.", false);
                    }
                    ui.checkbox(&mut self.s.auto_update, "Automatyczne aktualizacje").changed().then(|| self.s.save());
                    hint(ui, &format!("DFLive {}  ·  dane: {}", update::VERSION, crate::paths::root().display()));
                });
                if changed {
                    self.settings_changed();
                }
            });
        });
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        let (engine, source_state, fps, ms, nfaces, vcam_state) = self.engine_status();
        // bottom output bar
        egui::Panel::bottom("outbar").frame(egui::Frame::default().fill(PANEL).inner_margin(Margin::symmetric(14, 10))).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(bold("Wyjście:", 15.0));
                ui.toggle_value(&mut self.output_window, "🗔  Okno dla OBS").on_hover_text("Osobne okno z samym obrazem – w OBS dodaj „Przechwytywanie okna”");
                let mut vc = self.s.virtual_camera;
                if ui.toggle_value(&mut vc, "📷  Wirtualna kamera").on_hover_text("Obraz jako kamera w Discord, Zoom, Teams… (sterownik z OBS Studio)").changed() {
                    if vc && !vcam::driver_installed() {
                        self.toast("Wirtualna kamera wymaga zainstalowanego OBS Studio (obsproject.com). Samego OBS nie trzeba uruchamiać.", true);
                    } else {
                        self.s.virtual_camera = vc;
                        self.settings_changed();
                    }
                }
                match (&vcam_state, self.s.virtual_camera) {
                    (Some(Ok(())), true) => {
                        ui.colored_label(GREEN, format!("● nadaje jako kamera „{}”", self.vcam_name.clone().unwrap_or_default()));
                    }
                    (Some(Err(e)), true) => {
                        ui.colored_label(ERR, e);
                    }
                    _ => {}
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !matches!(self.source, Source::None) && engine == EngineState::Ready {
                        ui.label(RichText::new(format!("{fps:.0} kl/s  ·  {ms:.0} ms  ·  twarze: {nfaces}")).color(MUTED).monospace());
                    }
                });
            });
        });

        egui::CentralPanel::default().frame(egui::Frame::default().fill(BG).inner_margin(Margin::same(16))).show(ui, |ui| {
            let avail = ui.available_size();
            match &engine {
                EngineState::Downloading { label, done, total, file_index, file_count } => {
                    centered(ui, |ui| {
                        ui.label(bold("Pierwsze uruchomienie – pobieranie modeli", 22.0));
                        ui.label(RichText::new(format!("Plik {} z {}: {label}", file_index + 1, file_count)).color(MUTED));
                        ui.add(egui::ProgressBar::new(*done as f32 / (*total).max(1) as f32).desired_width(420.0).text(format!("{} / {}", fmt_mb(*done), fmt_mb(*total))));
                        hint(ui, "Robimy to tylko raz. Modele trafiają do folderu programu.");
                    });
                    return;
                }
                EngineState::Loading(t) | EngineState::Error(t) if !matches!(engine, EngineState::Ready) => {
                    let is_err = matches!(engine, EngineState::Error(_));
                    centered(ui, |ui| {
                        if is_err {
                            ui.label(bold("Coś poszło nie tak", 22.0).color(ERR));
                            ui.label(t);
                            hint(ui, "Sprawdź połączenie z internetem i uruchom program ponownie.");
                        } else {
                            ui.spinner();
                            ui.label(t);
                        }
                    });
                    return;
                }
                EngineState::Starting => {
                    centered(ui, |ui| {
                        ui.spinner();
                    });
                    return;
                }
                _ => {}
            }
            if let (Some(tex), true) = (&self.preview, !matches!(self.source, Source::None)) {
                let (w, h) = (self.preview_size.0 as f32, self.preview_size.1 as f32);
                let s = (avail.x / w).min(avail.y / h);
                let size = Vec2::new(w * s, h * s);
                ui.centered_and_justified(|ui| {
                    let uv = if self.s.mirror {
                        egui::Rect::from_min_max(egui::pos2(1.0, 0.0), egui::pos2(0.0, 1.0))
                    } else {
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0))
                    };
                    let resp = ui.add(egui::Image::new(tex).uv(uv).fit_to_exact_size(size).corner_radius(10).sense(Sense::click_and_drag()));
                    // hold the mouse button on the picture to see the original
                    let pressed = resp.is_pointer_button_down_on();
                    if pressed != self.compare {
                        self.compare = pressed;
                        self.last_frame = 0;
                    }
                    resp.on_hover_text("Przytrzymaj, aby zobaczyć oryginał");
                });
            } else {
                centered(ui, |ui| {
                    ui.label(RichText::new("🎭").size(56.0));
                    ui.label(bold("Gotowe do pracy", 24.0));
                    let msg = match (&source_state, self.faces.is_empty()) {
                        (_, true) => "Przeciągnij zdjęcie twarzy na to okno, a potem naciśnij Start.",
                        (SourceState::Ready(_), _) => "Naciśnij Start po lewej, aby włączyć kamerę.",
                        _ => "Wybierz twarz po lewej i naciśnij Start.",
                    };
                    ui.label(RichText::new(msg).color(MUTED).size(16.0));
                });
            }
        });
    }

    fn output_viewport(&mut self, ctx: &egui::Context) {
        if !self.output_window {
            return;
        }
        let tex = self.preview.clone();
        let size = self.preview_size;
        let mut close = false;
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("dflive-output"),
            egui::ViewportBuilder::default().with_title("DFLive – wyjście").with_inner_size([960.0, 540.0]),
            |ui, _| {
                egui::CentralPanel::default().frame(egui::Frame::default().fill(Color32::BLACK)).show(ui, |ui| {
                    if let Some(t) = &tex {
                        let avail = ui.available_size();
                        let s = (avail.x / size.0.max(1) as f32).min(avail.y / size.1.max(1) as f32);
                        ui.centered_and_justified(|ui| {
                            ui.add(egui::Image::new(t).fit_to_exact_size(Vec2::new(size.0 as f32 * s, size.1 as f32 * s)));
                        });
                    }
                });
                if ui.ctx().input(|i| i.viewport().close_requested()) {
                    close = true;
                }
            },
        );
        if close {
            self.output_window = false;
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        // ---- name a new face
        if let Some(d) = &mut self.name_dialog {
            if d.tex.is_none() {
                d.tex = Some(ctx.load_texture("new-face", to_color_image(&d.img.fit(300, 300)), TextureOptions::LINEAR));
            }
            let mut save = false;
            let mut cancel = false;
            egui::Modal::new(egui::Id::unique("name-dialog")).frame(dialog_frame()).show(ctx, |ui| {
                ui.set_width(360.0);
                ui.label(bold("Dodaj nową twarz", 20.0));
                ui.add_space(4.0);
                if let Some(t) = &d.tex {
                    ui.vertical_centered(|ui| {
                        ui.add(egui::Image::new(t).max_size(Vec2::splat(220.0)).corner_radius(12));
                    });
                }
                ui.add_space(4.0);
                ui.label("Jak nazwać tę twarz?");
                let resp = ui.add(egui::TextEdit::singleline(&mut d.name).desired_width(f32::INFINITY).hint_text("np. Anna").font(FontId::proportional(17.0)).margin(Margin::symmetric(10, 8)));
                if !d.opened {
                    resp.request_focus();
                    if let Some(mut st) = egui::TextEdit::load_state(ui.ctx(), resp.id) {
                        let range = egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(d.name.chars().count()));
                        st.cursor.set_char_range(Some(range));
                        st.store(ui.ctx(), resp.id);
                    }
                    d.opened = true;
                }
                if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    save = true;
                }
                if let Some(cleaned) = faces::clean_name(&d.name) {
                    if faces::exists(&cleaned) {
                        ui.colored_label(WARN, format!("Twarz „{cleaned}” już istnieje – zostanie zastąpiona."));
                    }
                }
                if let Some(e) = &d.error {
                    ui.colored_label(ERR, e);
                }
                hint(ui, "Enter – zapisz   ·   Esc – anuluj");
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    if ui.add_sized([120.0, 36.0], egui::Button::new(bold("Zapisz", 15.0).color(Color32::WHITE)).fill(ACCENT)).clicked() {
                        save = true;
                    }
                    if ui.add_sized([100.0, 36.0], egui::Button::new("Anuluj")).clicked() {
                        cancel = true;
                    }
                });
                if ui.input(|i| i.key_pressed(Key::Escape)) {
                    cancel = true;
                }
            });
            if save {
                match faces::add(&d.name, &d.img) {
                    Ok(entry) => {
                        self.face_tex.remove(&entry.name);
                        self.faces.retain(|f| f.name != entry.name);
                        self.faces.push(entry.clone());
                        self.faces.sort_by_key(|f| f.name.to_lowercase());
                        self.name_dialog = None;
                        self.select_face(Some(&entry));
                        self.toast(format!("Dodano twarz „{}” i wybrano ją.", entry.name), false);
                    }
                    Err(e) => d.error = Some(format!("{e:#}")),
                }
            } else if cancel {
                self.name_dialog = None;
            }
        }

        // ---- rename
        if let Some(d) = &mut self.rename_dialog {
            let mut ok = false;
            let mut cancel = false;
            egui::Modal::new(egui::Id::unique("rename-dialog")).frame(dialog_frame()).show(ctx, |ui| {
                ui.set_width(340.0);
                ui.label(bold("Zmień nazwę", 20.0));
                let resp = ui.add(egui::TextEdit::singleline(&mut d.name).desired_width(f32::INFINITY).font(FontId::proportional(17.0)).margin(Margin::symmetric(10, 8)));
                if !d.opened {
                    resp.request_focus();
                    d.opened = true;
                }
                if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                    ok = true;
                }
                if let Some(e) = &d.error {
                    ui.colored_label(ERR, e);
                }
                ui.horizontal(|ui| {
                    ok |= ui.add_sized([110.0, 34.0], egui::Button::new(bold("Zapisz", 15.0).color(Color32::WHITE)).fill(ACCENT)).clicked();
                    cancel |= ui.add_sized([100.0, 34.0], egui::Button::new("Anuluj")).clicked();
                });
                cancel |= ui.input(|i| i.key_pressed(Key::Escape));
            });
            if ok {
                if faces::clean_name(&d.name).as_deref() == Some(d.entry.name.as_str()) {
                    self.rename_dialog = None;
                } else {
                    match faces::rename(&d.entry, &d.name) {
                        Ok(new) => {
                            let was_selected = self.s.face.as_deref() == Some(d.entry.name.as_str());
                            let old = d.entry.name.clone();
                            self.faces.retain(|f| f.name != old);
                            self.face_tex.remove(&old);
                            self.faces.push(new.clone());
                            self.faces.sort_by_key(|f| f.name.to_lowercase());
                            self.rename_dialog = None;
                            if was_selected {
                                self.s.face = Some(new.name.clone());
                                self.s.save();
                            }
                        }
                        Err(e) => d.error = Some(format!("{e:#}")),
                    }
                }
            } else if cancel {
                self.rename_dialog = None;
            }
        }

        // ---- delete
        if let Some(f) = self.delete_confirm.clone() {
            let mut yes = false;
            let mut no = false;
            egui::Modal::new(egui::Id::unique("delete-dialog")).frame(dialog_frame()).show(ctx, |ui| {
                ui.set_width(320.0);
                ui.label(bold(format!("Usunąć twarz „{}”?", f.name), 18.0));
                hint(ui, "Zdjęcie zostanie usunięte z biblioteki DFLive.");
                ui.horizontal(|ui| {
                    yes |= ui.add_sized([110.0, 34.0], egui::Button::new(bold("Usuń", 15.0).color(Color32::WHITE)).fill(Color32::from_rgb(0xc9, 0x3c, 0x3c))).clicked();
                    no |= ui.add_sized([100.0, 34.0], egui::Button::new("Anuluj")).clicked();
                });
                no |= ui.input(|i| i.key_pressed(Key::Escape));
            });
            if yes {
                let _ = faces::remove(&f);
                self.faces.retain(|x| x.name != f.name);
                self.face_tex.remove(&f.name);
                if self.s.face.as_deref() == Some(f.name.as_str()) {
                    self.select_face(None);
                }
                self.delete_confirm = None;
            } else if no {
                self.delete_confirm = None;
            }
        }
    }

    fn drop_overlay(&self, ctx: &egui::Context) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if !hovering {
            return;
        }
        let screen = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop")));
        painter.rect_filled(screen, 0.0, Color32::from_black_alpha(190));
        let r = screen.shrink(28.0);
        painter.rect_stroke(r, 18.0, Stroke::new(3.0, ACCENT), egui::StrokeKind::Inside);
        painter.text(r.center() - Vec2::new(0.0, 18.0), egui::Align2::CENTER_CENTER, "Upuść zdjęcie tutaj", FontId::new(30.0, FontFamily::Name("bold".into())), Color32::WHITE);
        painter.text(r.center() + Vec2::new(0.0, 22.0), egui::Align2::CENTER_CENTER, "Dodamy je do Twoich twarzy", FontId::proportional(17.0), MUTED);
    }

    fn toast_ui(&mut self, ctx: &egui::Context) {
        let Some((text, at, err)) = &self.toast else { return };
        if at.elapsed() > Duration::from_secs(6) {
            self.toast = None;
            return;
        }
        egui::Area::new(egui::Id::unique("toast")).anchor(egui::Align2::CENTER_BOTTOM, [0.0, -70.0]).order(egui::Order::Foreground).show(ctx, |ui| {
            egui::Frame::default()
                .fill(if *err { Color32::from_rgb(0x4a, 0x22, 0x22) } else { Color32::from_rgb(0x1e, 0x3a, 0x2c) })
                .corner_radius(10)
                .inner_margin(Margin::symmetric(16, 10))
                .show(ui, |ui| {
                    ui.set_max_width(560.0);
                    ui.label(RichText::new(text).color(Color32::WHITE));
                });
        });
        ctx.request_repaint_after(Duration::from_millis(500));
    }

    // -------------------------------------------------------------- installer screens
    fn install_ui(&mut self, ui: &mut egui::Ui) {
        let Mode::Install { desktop, error } = &mut self.mode else { return };
        let mut do_install = false;
        let mut portable = false;
        egui::CentralPanel::default().frame(egui::Frame::default().fill(BG).inner_margin(Margin::same(36))).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(20.0);
                ui.label(RichText::new("🎭").size(54.0));
                ui.label(bold("DFLive", 32.0));
                ui.label(RichText::new(format!("Podmiana twarzy na żywo z jednego zdjęcia  ·  wersja {}", update::VERSION)).color(MUTED));
                ui.add_space(18.0);
                card(ui, |ui| {
                    ui.label("Program zainstaluje się dla Twojego konta (bez uprawnień administratora):");
                    ui.label(RichText::new(crate::paths::root().display().to_string()).monospace().color(MUTED));
                    ui.add_space(4.0);
                    ui.label("• działa na kartach NVIDIA, AMD i Intel (DirectX 12)");
                    ui.label("• przy pierwszym uruchomieniu pobierze modele (~650 MB)");
                    ui.label("• sam się aktualizuje z GitHuba");
                    ui.add_space(4.0);
                    ui.checkbox(desktop, "Skrót na pulpicie");
                });
                ui.add_space(14.0);
                if primary_button(ui, "Zainstaluj", ACCENT, 260.0).clicked() {
                    do_install = true;
                }
                if ui.link("Uruchom bez instalacji").clicked() {
                    portable = true;
                }
                if let Some(e) = error {
                    ui.colored_label(ERR, e.as_str());
                }
            });
        });
        if do_install {
            match install::install(*desktop) {
                Ok(exe) => {
                    let _ = std::process::Command::new(exe).arg("--installed").spawn();
                    std::process::exit(0);
                }
                Err(e) => *error = Some(format!("Instalacja nie powiodła się: {e:#}")),
            }
        }
        if portable {
            self.mode = Mode::Main;
            let ctx = ui.ctx().clone();
            self.start_main(&ctx);
        }
    }

    fn uninstall_ui(&mut self, ui: &mut egui::Ui) {
        let Mode::Uninstall { keep_faces, done, error } = &mut self.mode else { return };
        let mut go = false;
        let mut close = false;
        egui::CentralPanel::default().frame(egui::Frame::default().fill(BG).inner_margin(Margin::same(36))).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(30.0);
                if *done {
                    ui.label(bold("DFLive został odinstalowany", 24.0));
                    ui.add_space(12.0);
                    close = primary_button(ui, "Zamknij", ACCENT, 200.0).clicked();
                    return;
                }
                ui.label(bold("Odinstalować DFLive?", 26.0));
                ui.add_space(10.0);
                ui.label("Usunięte zostaną: program, skróty, pobrane modele i ustawienia.");
                ui.checkbox(keep_faces, "Zachowaj moje zdjęcia twarzy");
                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.add_space((ui.available_width() - 330.0).max(0.0) / 2.0);
                    go = primary_button(ui, "Odinstaluj", Color32::from_rgb(0xc9, 0x3c, 0x3c), 170.0).clicked();
                    close = ui.add_sized([150.0, 40.0], egui::Button::new("Anuluj")).clicked();
                });
                if let Some(e) = error {
                    ui.colored_label(ERR, e.as_str());
                }
            });
        });
        if go {
            match install::uninstall(*keep_faces) {
                Ok(()) => *done = true,
                Err(e) => *error = Some(format!("{e:#}")),
            }
        }
        if close {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

fn dialog_frame() -> egui::Frame {
    egui::Frame::default().fill(PANEL).corner_radius(16).inner_margin(Margin::same(22)).stroke(Stroke::new(1.0, CARD_HOVER))
}

fn centered(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    let h = ui.available_height();
    ui.vertical_centered(|ui| {
        ui.add_space((h / 2.0 - 90.0).max(0.0));
        add(ui);
    });
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        match self.mode {
            Mode::Install { .. } => return self.install_ui(ui),
            Mode::Uninstall { .. } => return self.uninstall_ui(ui),
            Mode::Main => {}
        }
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        self.update_banner(ui);
        egui::Panel::left("side")
            .resizable(false)
            .exact_size(330.0)
            .frame(egui::Frame::default().fill(PANEL).inner_margin(Margin::same(12)))
            .show(ui, |ui| self.sidebar(ui));
        self.central(ui);
        self.output_viewport(&ctx);
        self.dialogs(&ctx);
        self.drop_overlay(&ctx);
        self.toast_ui(&ctx);
    }

    fn on_exit(&mut self) {
        self.s.save();
        self.source = Source::None;
    }
}
