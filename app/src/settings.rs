//! User settings, saved as JSON.

use serde::{Deserialize, Serialize};

use crate::onnx::Backend;
use crate::paths;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum EnhancerKind {
    Off,
    /// GPEN-BFR 256 - fast
    Fast,
    /// GFPGAN 1.4 - best quality, slower
    Best,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub backend: Backend,
    pub camera: u32,
    pub resolution: (u32, u32),
    pub face: Option<String>,
    pub swap_enabled: bool,
    /// 0..1 blend of the swapped face
    pub strength: f32,
    pub enhancer: EnhancerKind,
    /// 0..1
    pub enhancer_blend: f32,
    /// 0..0.9 landmark smoothing between frames
    pub stabilization: f32,
    pub all_faces: bool,
    pub mirror: bool,
    pub precise_landmarks: bool,
    pub detector_threshold: f32,
    pub virtual_camera: bool,
    pub auto_update: bool,
    pub skipped_version: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            backend: Backend::DirectML,
            camera: 0,
            resolution: (1280, 720),
            face: None,
            swap_enabled: true,
            strength: 1.0,
            enhancer: EnhancerKind::Fast,
            enhancer_blend: 0.8,
            stabilization: 0.5,
            all_faces: false,
            mirror: true,
            precise_landmarks: true,
            detector_threshold: 0.5,
            virtual_camera: false,
            auto_update: true,
            skipped_version: None,
        }
    }
}

impl Settings {
    pub fn load() -> Self {
        std::fs::read_to_string(paths::settings_file())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }
    pub fn save(&self) {
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(paths::settings_file(), s);
        }
    }
}
