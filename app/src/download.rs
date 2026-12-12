//! HTTP downloads with progress and SHA-256 check, and the list of models.

use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use sha2::{Digest, Sha256};

use crate::paths;

pub struct ModelFile {
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    pub label: &'static str,
}

const FF: &str = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/";

macro_rules! model {
    ($file:literal, $sha:literal, $size:literal, $label:literal) => {
        ModelFile { file: $file, url: concat!("https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/", $file), sha256: $sha, size: $size, label: $label }
    };
}

pub const DETECTOR: ModelFile = model!("yoloface_8n.onnx", "821cdbb1e65fbbabdde7dd0933f754797a343e56fd962729c61ffcefcd135929", 12659761, "wykrywanie twarzy");
pub const LANDMARKS: ModelFile = model!("2dfan4.onnx", "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285", 97904803, "punkty twarzy");
pub const ARCFACE: ModelFile = model!("arcface_w600k_r50.onnx", "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1", 174388474, "rozpoznawanie twarzy");
pub const SWAPPER: ModelFile = model!("inswapper_128.onnx", "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7", 555303150, "podmiana twarzy");
pub const SWAPPER_FP16: ModelFile = model!("inswapper_128_fp16.onnx", "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420", 277680829, "podmiana twarzy");
pub const GPEN: ModelFile = model!("gpen_bfr_256.onnx", "bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25", 75792988, "poprawa jakości GPEN");
pub const GFPGAN: ModelFile = model!("gfpgan_1.4.onnx", "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385", 340299087, "poprawa jakości GFPGAN");

#[allow(dead_code)]
const _FF: &str = FF;

impl ModelFile {
    pub fn path(&self) -> std::path::PathBuf {
        paths::models_dir().join(self.file)
    }
    pub fn present(&self) -> bool {
        std::fs::metadata(self.path()).map(|m| m.len() == self.size).unwrap_or(false)
    }
}

pub fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent("dflive")
        .timeout_connect(Some(std::time::Duration::from_secs(20)))
        .build()
        .into()
}

/// Download `url` to `dst` (via dst.part). `progress(done, total)` is called as data arrives.
pub fn download(url: &str, dst: &Path, sha256: Option<&str>, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    if let Some(p) = dst.parent() {
        std::fs::create_dir_all(p)?;
    }
    let part = dst.with_extension("part");
    let mut resp = agent().get(url).call().map_err(|e| anyhow!("{url}: {e}"))?;
    let total: u64 = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut reader = resp.body_mut().as_reader();
    let mut f = std::fs::File::create(&part)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        done += n as u64;
        progress(done, total);
    }
    f.flush()?;
    drop(f);
    if let Some(want) = sha256 {
        let got = hex::encode(hasher.finalize());
        if got != want {
            let _ = std::fs::remove_file(&part);
            bail!("zła suma kontrolna pobranego pliku {}", dst.display());
        }
    }
    std::fs::rename(&part, dst)?;
    Ok(())
}

pub fn get_json(url: &str) -> Result<serde_json::Value> {
    let mut resp = agent()
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| anyhow!("{url}: {e}"))?;
    let s = resp.body_mut().read_to_string()?;
    Ok(serde_json::from_str(&s)?)
}

pub fn get_text(url: &str) -> Result<String> {
    let mut resp = agent().get(url).call().map_err(|e| anyhow!("{url}: {e}"))?;
    Ok(resp.body_mut().read_to_string()?)
}

pub fn sha256_file(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}
