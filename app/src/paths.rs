//! Where DFLive keeps its files. Everything lives in %LOCALAPPDATA%\DFLive.

use std::path::PathBuf;

pub const APP_NAME: &str = "DFLive";
pub const EXE_NAME: &str = "DFLive.exe";

pub fn root() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join(APP_NAME)
}
pub fn installed_exe() -> PathBuf {
    root().join(EXE_NAME)
}
pub fn runtime_dir() -> PathBuf {
    root().join("runtime")
}
pub fn cuda_dir() -> PathBuf {
    root().join("cuda")
}
pub fn models_dir() -> PathBuf {
    root().join("models")
}
pub fn faces_dir() -> PathBuf {
    root().join("faces")
}
pub fn settings_file() -> PathBuf {
    root().join("settings.json")
}
pub fn update_dir() -> PathBuf {
    root().join("update")
}
pub fn log_file() -> PathBuf {
    root().join("dflive.log")
}

pub fn ensure_dirs() {
    for d in [root(), runtime_dir(), models_dir(), faces_dir()] {
        let _ = std::fs::create_dir_all(d);
    }
}
