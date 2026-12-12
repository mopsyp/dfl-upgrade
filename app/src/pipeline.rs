//! Worker thread: downloads/loads the models, then turns camera frames into swapped frames.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, select};
use parking_lot::Mutex;

use crate::download::{self, ModelFile};
use crate::face::{Detector, Enhancer, Face, Landmarker, Lmk5, Recognizer, Swapper};
use crate::imgops::Img;
use crate::onnx::{self, Backend};
use crate::settings::{EnhancerKind, Settings};
use crate::vcam::VirtualCamera;

#[derive(Clone, Debug, PartialEq)]
pub enum EngineState {
    Starting,
    Downloading { label: String, done: u64, total: u64, file_index: usize, file_count: usize },
    Loading(String),
    Ready,
    Error(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SourceState {
    None,
    Analyzing,
    Ready(String),
    NoFace(String),
}

pub struct Shared {
    pub engine: EngineState,
    pub source: SourceState,
    /// processed frame + the camera frame it came from
    pub output: Option<(Img, Img)>,
    pub frame_id: u64,
    pub fps: f32,
    pub ms: f32,
    pub faces: usize,
    pub warning: Option<String>,
    pub vcam: Option<Result<(), String>>,
}

pub enum Cmd {
    Settings(Settings),
    SourcePhoto(Option<(String, Img)>),
}

pub struct Pipeline {
    pub shared: Arc<Mutex<Shared>>,
    pub cmd: Sender<Cmd>,
    pub frames: Sender<Img>,
}

struct Models {
    det: Detector,
    lmk: Landmarker,
    rec: Recognizer,
    swp: Swapper,
    enh_fast: Option<Enhancer>,
    enh_best: Option<Enhancer>,
}

const REQUIRED: [&ModelFile; 5] = [&download::DETECTOR, &download::LANDMARKS, &download::ARCFACE, &download::SWAPPER_FP16, &download::GPEN];

impl Pipeline {
    pub fn start(settings: Settings, repaint: impl Fn() + Send + 'static) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            engine: EngineState::Starting,
            source: SourceState::None,
            output: None,
            frame_id: 0,
            fps: 0.0,
            ms: 0.0,
            faces: 0,
            warning: None,
            vcam: None,
        }));
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let (frame_tx, frame_rx) = crossbeam_channel::bounded(1);
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("pipeline".into())
            .spawn(move || Worker::new(sh, settings, Box::new(repaint)).run(cmd_rx, frame_rx))
            .expect("pipeline thread");
        Self { shared, cmd: cmd_tx, frames: frame_tx }
    }
}

struct Worker {
    sh: Arc<Mutex<Shared>>,
    s: Settings,
    repaint: Box<dyn Fn() + Send>,
    models: Option<Models>,
    latent: Option<Vec<f32>>,
    pending_source: Option<Option<(String, Img)>>,
    smooth: Option<Lmk5>,
    vcam: Option<VirtualCamera>,
    last_frame: Instant,
    fps: f32,
}

impl Worker {
    fn new(sh: Arc<Mutex<Shared>>, s: Settings, repaint: Box<dyn Fn() + Send>) -> Self {
        Self { sh, s, repaint, models: None, latent: None, pending_source: None, smooth: None, vcam: None, last_frame: Instant::now(), fps: 0.0 }
    }

    fn set_engine(&self, st: EngineState) {
        self.sh.lock().engine = st;
        (self.repaint)();
    }

    fn run(mut self, cmd_rx: Receiver<Cmd>, frame_rx: Receiver<Img>) {
        if let Err(e) = self.prepare() {
            self.set_engine(EngineState::Error(format!("{e:#}")));
        }
        loop {
            select! {
                recv(cmd_rx) -> c => match c {
                    Ok(Cmd::Settings(s)) => self.apply_settings(s),
                    Ok(Cmd::SourcePhoto(p)) => self.pending_source = Some(p),
                    Err(_) => break,
                },
                recv(frame_rx) -> f => match f {
                    Ok(f) => self.process(f),
                    Err(_) => break,
                },
                default(Duration::from_millis(100)) => {}
            }
            if let Some(p) = self.pending_source.take() {
                self.set_source(p);
            }
        }
        if let Some(v) = self.vcam.as_mut() {
            v.close();
        }
    }

    // ---------------------------------------------------------- setup
    fn prepare(&mut self) -> anyhow::Result<()> {
        onnx::init(self.s.backend == Backend::Cuda).map_err(|e| anyhow::anyhow!("Nie udało się uruchomić ONNX Runtime: {e}"))?;
        let missing: Vec<&ModelFile> = REQUIRED.iter().copied().filter(|m| !m.present()).collect();
        for (i, m) in missing.iter().enumerate() {
            self.download(m, i, missing.len())?;
        }
        self.load_models()
    }

    fn download(&self, m: &ModelFile, i: usize, n: usize) -> anyhow::Result<()> {
        let mut last = Instant::now() - Duration::from_secs(1);
        download::download(m.url, &m.path(), Some(m.sha256), &mut |done, total| {
            if last.elapsed() > Duration::from_millis(100) {
                last = Instant::now();
                self.set_engine(EngineState::Downloading {
                    label: m.label.to_string(),
                    done,
                    total: if total > 0 { total } else { m.size },
                    file_index: i,
                    file_count: n,
                });
            }
        })
    }

    fn load_models(&mut self) -> anyhow::Result<()> {
        let b = self.s.backend;
        self.set_engine(EngineState::Loading("Ładowanie modeli na kartę graficzną…".into()));
        let mut m = Models {
            det: Detector::new(&download::DETECTOR, b)?,
            lmk: Landmarker::new(&download::LANDMARKS, b)?,
            rec: Recognizer::new(&download::ARCFACE, b)?,
            swp: Swapper::new(&download::SWAPPER_FP16, b)?,
            enh_fast: None,
            enh_best: None,
        };
        m.det.threshold = self.s.detector_threshold;
        self.models = Some(m);
        self.ensure_enhancer()?;
        self.set_engine(EngineState::Ready);
        Ok(())
    }

    fn ensure_enhancer(&mut self) -> anyhow::Result<()> {
        let b = self.s.backend;
        let kind = self.s.enhancer;
        let Some(m) = self.models.as_mut() else { return Ok(()) };
        match kind {
            EnhancerKind::Fast if m.enh_fast.is_none() => m.enh_fast = Some(Enhancer::new(&download::GPEN, 256, b)?),
            EnhancerKind::Best if m.enh_best.is_none() => {
                if !download::GFPGAN.present() {
                    self.download(&download::GFPGAN, 0, 1)?;
                    self.set_engine(EngineState::Ready);
                }
                let e = Enhancer::new(&download::GFPGAN, 512, b)?;
                self.models.as_mut().unwrap().enh_best = Some(e);
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_settings(&mut self, s: Settings) {
        let enh_changed = s.enhancer != self.s.enhancer;
        self.s = s;
        if let Some(m) = self.models.as_mut() {
            m.det.threshold = self.s.detector_threshold;
        }
        if enh_changed {
            if let Err(e) = self.ensure_enhancer() {
                self.sh.lock().warning = Some(format!("Poprawa jakości niedostępna: {e:#}"));
            }
        }
        if !self.s.virtual_camera {
            if let Some(mut v) = self.vcam.take() {
                v.close();
            }
            self.sh.lock().vcam = None;
        }
    }

    fn set_source(&mut self, p: Option<(String, Img)>) {
        self.latent = None;
        self.smooth = None;
        let Some((name, img)) = p else {
            self.sh.lock().source = SourceState::None;
            return;
        };
        self.sh.lock().source = SourceState::Analyzing;
        (self.repaint)();
        let Some(m) = self.models.as_mut() else {
            // models not ready yet: try again later
            self.pending_source = Some(Some((name, img)));
            std::thread::sleep(Duration::from_millis(200));
            return;
        };
        let res = (|| -> anyhow::Result<Option<Vec<f32>>> {
            let faces = m.det.detect(&img)?;
            let Some(f) = faces.iter().max_by(|a, b| a.area().total_cmp(&b.area())) else { return Ok(None) };
            let l5 = m.lmk.refine(&img, f)?;
            let emb = m.rec.embedding(&img, &l5)?;
            Ok(Some(m.swp.latent(&emb)))
        })();
        let st = match res {
            Ok(Some(lat)) => {
                self.latent = Some(lat);
                SourceState::Ready(name)
            }
            Ok(None) => SourceState::NoFace(name),
            Err(e) => SourceState::NoFace(format!("{name}: {e:#}")),
        };
        self.sh.lock().source = st;
        (self.repaint)();
    }

    // ---------------------------------------------------------- per frame
    fn process(&mut self, mut frame: Img) {
        let t = Instant::now();
        let input = frame.clone();
        let mut nfaces = 0;
        if let (Some(m), Some(lat), true) = (self.models.as_mut(), self.latent.as_ref(), self.s.swap_enabled) {
            let res = (|| -> anyhow::Result<usize> {
                let mut faces = m.det.detect(&frame)?;
                faces.sort_by(|a, b| b.area().total_cmp(&a.area()));
                if !self.s.all_faces {
                    faces.truncate(1);
                }
                for (i, f) in faces.iter().enumerate() {
                    let mut l5 = if self.s.precise_landmarks { m.lmk.refine(&frame, f)? } else { f.lmk5 };
                    if i == 0 {
                        l5 = smooth(&mut self.smooth, l5, f, self.s.stabilization);
                    }
                    m.swp.swap(&mut frame, &l5, lat, self.s.strength)?;
                    let enh = match self.s.enhancer {
                        EnhancerKind::Off => None,
                        EnhancerKind::Fast => m.enh_fast.as_mut(),
                        EnhancerKind::Best => m.enh_best.as_mut(),
                    };
                    if let Some(e) = enh {
                        e.enhance(&mut frame, &l5, self.s.enhancer_blend)?;
                    }
                }
                if faces.is_empty() {
                    self.smooth = None;
                }
                Ok(faces.len())
            })();
            match res {
                Ok(n) => nfaces = n,
                Err(e) => self.sh.lock().warning = Some(format!("{e:#}")),
            }
        }
        if self.s.virtual_camera {
            self.write_vcam(&frame);
        }
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        let dt = self.last_frame.elapsed().as_secs_f32().max(1e-3);
        self.last_frame = Instant::now();
        self.fps = if self.fps == 0.0 { 1.0 / dt } else { self.fps * 0.9 + 0.1 / dt };
        {
            let mut sh = self.sh.lock();
            sh.output = Some((frame, input));
            sh.frame_id += 1;
            sh.fps = self.fps;
            sh.ms = ms;
            sh.faces = nfaces;
        }
        (self.repaint)();
    }

    fn write_vcam(&mut self, frame: &Img) {
        let (w, h) = (frame.w & !1, frame.h & !1);
        if self.vcam.as_ref().map(|v| v.size() != (w, h)).unwrap_or(true) {
            if let Some(mut v) = self.vcam.take() {
                v.close();
            }
            match VirtualCamera::open(w, h, 30) {
                Ok(v) => {
                    self.vcam = Some(v);
                    self.sh.lock().vcam = Some(Ok(()));
                }
                Err(e) => {
                    let mut sh = self.sh.lock();
                    if sh.vcam.as_ref().map(|r| r.is_ok()).unwrap_or(true) {
                        sh.vcam = Some(Err(e));
                    }
                    return;
                }
            }
        }
        if let Some(v) = self.vcam.as_mut() {
            v.write(frame);
        }
    }
}

/// Exponential smoothing of the 5 points; resets when the face moves a lot (fast motion stays responsive).
fn smooth(prev: &mut Option<Lmk5>, cur: Lmk5, f: &Face, amount: f32) -> Lmk5 {
    let size = (f.bbox[2] - f.bbox[0]).max(1.0);
    let out = match prev {
        Some(p) if amount > 0.0 => {
            let dist = (0..5).map(|i| ((p[i][0] - cur[i][0]).powi(2) + (p[i][1] - cur[i][1]).powi(2)).sqrt()).sum::<f32>() / 5.0;
            // small jitter -> strong smoothing, big motion -> follow immediately
            let motion = (dist / (size * 0.05)).min(1.0);
            let a = amount.clamp(0.0, 0.95) * (1.0 - motion);
            let mut o = cur;
            for i in 0..5 {
                for k in 0..2 {
                    o[i][k] = p[i][k] * a + cur[i][k] * (1.0 - a);
                }
            }
            o
        }
        _ => cur,
    };
    *prev = Some(out);
    out
}
