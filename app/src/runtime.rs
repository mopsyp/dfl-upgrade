//! ONNX Runtime (DirectML build) is embedded in the exe and written to %LOCALAPPDATA%\DFLive\runtime.

use anyhow::Result;
use sha2::{Digest, Sha256};

use crate::paths;

const FILES: &[(&str, &[u8])] = &[
    ("onnxruntime.dll", include_bytes!("../vendor/onnxruntime.dll")),
    ("DirectML.dll", include_bytes!("../vendor/DirectML.dll")),
];

/// Write the embedded DLLs if missing or different (e.g. after an update).
pub fn ensure() -> Result<()> {
    let dir = paths::runtime_dir();
    std::fs::create_dir_all(&dir)?;
    for (name, bytes) in FILES {
        let p = dir.join(name);
        let same = std::fs::read(&p).map(|cur| cur.len() == bytes.len() && Sha256::digest(&cur) == Sha256::digest(bytes)).unwrap_or(false);
        if !same {
            // a running DFLive keeps the old DLL loaded; write next to it and swap
            let tmp = p.with_extension("new");
            std::fs::write(&tmp, bytes)?;
            if std::fs::rename(&tmp, &p).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    Ok(())
}
