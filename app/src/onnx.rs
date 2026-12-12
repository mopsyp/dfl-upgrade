//! ONNX Runtime loading (DirectML build shipped with the app, optional CUDA pack) and sessions.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::paths;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Backend {
    /// DirectX 12 - any NVIDIA / AMD / Intel GPU
    DirectML,
    /// NVIDIA CUDA (needs the CUDA pack)
    Cuda,
    Cpu,
}

impl Backend {
    pub fn label(&self) -> &'static str {
        match self {
            Backend::DirectML => "GPU (DirectX 12)",
            Backend::Cuda => "GPU NVIDIA (CUDA)",
            Backend::Cpu => "Procesor (wolno)",
        }
    }
}

static RUNTIME: OnceLock<std::result::Result<RuntimeInfo, String>> = OnceLock::new();
static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct RuntimeInfo {
    pub dir: PathBuf,
    pub cuda: bool,
}

/// Folder holding onnxruntime.dll: the CUDA pack if installed and wanted, otherwise the DirectML runtime.
fn runtime_dir(prefer_cuda: bool) -> (PathBuf, bool) {
    let cuda = paths::cuda_dir();
    if prefer_cuda && cuda.join("onnxruntime.dll").exists() && cuda.join("onnxruntime_providers_cuda.dll").exists() {
        return (cuda, true);
    }
    (paths::runtime_dir(), false)
}

/// Load ONNX Runtime once per process. A process can only load one onnxruntime.dll,
/// so switching between DirectML and CUDA needs an app restart.
pub fn init(prefer_cuda: bool) -> std::result::Result<RuntimeInfo, String> {
    RUNTIME
        .get_or_init(|| {
            let (dir, cuda) = runtime_dir(prefer_cuda);
            let dll = dir.join("onnxruntime.dll");
            if !dll.exists() {
                return Err(format!("brak {}", dll.display()));
            }
            // dependent DLLs (DirectML.dll, cudnn...) are next to onnxruntime.dll
            add_dll_dir(&dir);
            let b = ort::init_from(&dll).map_err(|e| format!("onnxruntime: {e}"))?;
            let env = b.with_name("dflive").build().map_err(|e| format!("onnxruntime: {e}"))?;
            let _ = ENV.set(env);
            Ok(RuntimeInfo { dir, cuda })
        })
        .clone()
}

#[cfg(windows)]
fn add_dll_dir(dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    let w: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    unsafe extern "system" {
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }
    unsafe {
        SetDllDirectoryW(w.as_ptr());
    }
}
#[cfg(not(windows))]
fn add_dll_dir(_dir: &Path) {}

pub fn session(model: &Path, backend: Backend) -> Result<Session> {
    let bytes = std::fs::read(model).with_context(|| format!("czytanie {}", model.display()))?;
    session_from_memory(&bytes, backend).with_context(|| format!("model {}", model.display()))
}

pub fn session_from_memory(bytes: &[u8], backend: Backend) -> Result<Session> {
    let env = ENV.get().ok_or_else(|| anyhow!("onnxruntime nie jest załadowany"))?;
    let mut b = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    b = b.with_optimization_level(GraphOptimizationLevel::Level3).map_err(|e| anyhow!("{e}"))?;
    match backend {
        Backend::DirectML => {
            // DirectML needs sequential execution and no memory pattern
            b = b.with_memory_pattern(false).map_err(|e| anyhow!("{e}"))?;
            b = b
                .with_execution_providers([ep::DirectML::default().with_device_id(0).build().error_on_failure()])
                .map_err(|e| anyhow!("DirectML: {e}"))?;
        }
        Backend::Cuda => {
            b = b
                .with_execution_providers([ep::CUDA::default()
                    .with_device_id(0)
                    .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Exhaustive)
                    .with_conv_max_workspace(true)
                    .build()
                    .error_on_failure()])
                .map_err(|e| anyhow!("CUDA: {e}"))?;
        }
        Backend::Cpu => {
            let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            b = b.with_intra_threads(n).map_err(|e| anyhow!("{e}"))?;
        }
    }
    b.commit_from_memory(bytes).map_err(|e| anyhow!("{e}"))
}

/// Run a session with float32 inputs (name, shape, data), return the first `n_out` outputs as (shape, data).
pub fn run_f32(sess: &mut Session, inputs: Vec<(&str, Vec<i64>, Vec<f32>)>) -> Result<Vec<(Vec<i64>, Vec<f32>)>> {
    let mut vals = Vec::with_capacity(inputs.len());
    for (name, shape, data) in inputs {
        let t = Tensor::from_array((shape, data)).map_err(|e| anyhow!("{e}"))?;
        vals.push((std::borrow::Cow::Owned(name.to_string()), ort::session::SessionInputValue::from(t)));
    }
    let outs = sess.run(vals).map_err(|e| anyhow!("{e}"))?;
    let mut res = Vec::new();
    for (_, v) in outs.iter() {
        let (shape, data) = v.try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        res.push((shape.to_vec(), data.to_vec()));
    }
    Ok(res)
}
