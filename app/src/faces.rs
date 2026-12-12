//! The user's face library: photos saved under a name in %LOCALAPPDATA%\DFLive\faces.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

use crate::imgops::Img;
use crate::paths;

#[derive(Clone)]
pub struct FaceEntry {
    pub name: String,
    pub path: PathBuf,
    /// small preview (max 160 px)
    pub thumb: Img,
}

/// A name that is safe as a file name. Empty -> None.
pub fn clean_name(name: &str) -> Option<String> {
    let s: String = name
        .trim()
        .chars()
        .map(|c| if c.is_alphanumeric() || " -_.()".contains(c) { c } else { '_' })
        .collect();
    let s = s.trim_matches(|c| c == '.' || c == ' ').to_string();
    if s.is_empty() { None } else { Some(s.chars().take(60).collect()) }
}

pub fn name_from_path(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
}

pub fn load_image(p: &Path) -> Result<Img> {
    let img = image::open(p)?.to_rgb8();
    let img = Img::from_image(&img);
    // very large photos only slow down detection
    Ok(if img.w.max(img.h) > 2048 { img.fit(2048, 2048) } else { img })
}

pub fn list() -> Vec<FaceEntry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(paths::faces_dir()) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().map(|x| x.eq_ignore_ascii_case("png")).unwrap_or(false) {
            if let Ok(img) = load_image(&p) {
                out.push(FaceEntry { name: name_from_path(&p), thumb: img.fit(160, 160), path: p });
            }
        }
    }
    out.sort_by_key(|f| f.name.to_lowercase());
    out
}

pub fn exists(name: &str) -> bool {
    paths::faces_dir().join(format!("{name}.png")).exists()
}

/// Save `img` as <name>.png in the library.
pub fn add(name: &str, img: &Img) -> Result<FaceEntry> {
    let Some(name) = clean_name(name) else { bail!("Podaj nazwę") };
    std::fs::create_dir_all(paths::faces_dir())?;
    let path = paths::faces_dir().join(format!("{name}.png"));
    img.to_image().save(&path)?;
    Ok(FaceEntry { name, thumb: img.fit(160, 160), path })
}

pub fn remove(entry: &FaceEntry) -> Result<()> {
    std::fs::remove_file(&entry.path)?;
    Ok(())
}

pub fn rename(entry: &FaceEntry, new_name: &str) -> Result<FaceEntry> {
    let Some(name) = clean_name(new_name) else { bail!("Podaj nazwę") };
    let path = paths::faces_dir().join(format!("{name}.png"));
    if path.exists() {
        bail!("Twarz o nazwie \"{name}\" już istnieje");
    }
    std::fs::rename(&entry.path, &path)?;
    Ok(FaceEntry { name, path, thumb: entry.thumb.clone() })
}
