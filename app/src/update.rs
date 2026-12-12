//! Auto-update from GitHub releases (tags "app-vX.Y.Z", asset DFLive-Setup.exe + .sha256).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use parking_lot::Mutex;

use crate::download;
use crate::paths;

pub const REPO: &str = "mopsyp/dfl-upgrade";
pub const TAG_PREFIX: &str = "app-v";
pub const ASSET: &str = "DFLive-Setup.exe";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug, PartialEq)]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate,
    Downloading { version: String, done: u64, total: u64 },
    /// downloaded and verified, waiting for "restart now"
    Ready { version: String, notes: String, file: PathBuf },
    Failed(String),
}

pub fn parse_version(v: &str) -> Vec<u32> {
    v.trim().trim_start_matches(TAG_PREFIX).trim_start_matches('v').split(['.', '-']).map(|p| p.parse().unwrap_or(0)).collect()
}

pub fn newer(a: &str, b: &str) -> bool {
    parse_version(a) > parse_version(b)
}

struct Release {
    version: String,
    notes: String,
    exe_url: String,
    sha_url: Option<String>,
}

fn latest_release() -> Result<Option<Release>> {
    // DFLIVE_RELEASES_URL: test server with the same JSON as the GitHub API
    let url = std::env::var("DFLIVE_RELEASES_URL").unwrap_or_else(|_| format!("https://api.github.com/repos/{REPO}/releases?per_page=30"));
    let list = download::get_json(&url)?;
    let mut best: Option<Release> = None;
    for r in list.as_array().into_iter().flatten() {
        let tag = r["tag_name"].as_str().unwrap_or("");
        if !tag.starts_with(TAG_PREFIX) || r["draft"].as_bool() == Some(true) || r["prerelease"].as_bool() == Some(true) {
            continue;
        }
        let version = tag.trim_start_matches(TAG_PREFIX).to_string();
        let mut exe_url = None;
        let mut sha_url = None;
        for a in r["assets"].as_array().into_iter().flatten() {
            let name = a["name"].as_str().unwrap_or("");
            let url = a["browser_download_url"].as_str().unwrap_or("").to_string();
            if name == ASSET {
                exe_url = Some(url);
            } else if name == format!("{ASSET}.sha256") {
                sha_url = Some(url);
            }
        }
        let Some(exe_url) = exe_url else { continue };
        if best.as_ref().map(|b| newer(&version, &b.version)).unwrap_or(true) {
            best = Some(Release { version, notes: r["body"].as_str().unwrap_or("").to_string(), exe_url, sha_url });
        }
    }
    Ok(best)
}

/// Check GitHub and download a newer version in the background.
pub fn check(state: Arc<Mutex<UpdateState>>, repaint: impl Fn() + Send + 'static) {
    {
        let mut s = state.lock();
        if matches!(*s, UpdateState::Checking | UpdateState::Downloading { .. } | UpdateState::Ready { .. }) {
            return;
        }
        *s = UpdateState::Checking;
    }
    std::thread::spawn(move || {
        let res = (|| -> Result<UpdateState> {
            let Some(rel) = latest_release()? else { return Ok(UpdateState::UpToDate) };
            if !newer(&rel.version, VERSION) {
                return Ok(UpdateState::UpToDate);
            }
            let sha = match &rel.sha_url {
                Some(u) => Some(download::get_text(u)?.split_whitespace().next().unwrap_or("").to_lowercase()),
                None => None,
            };
            let Some(sha) = sha.filter(|s| s.len() == 64) else { bail!("wydanie {} nie ma sumy kontrolnej", rel.version) };
            let file = paths::update_dir().join(format!("DFLive-{}.exe", rel.version));
            if !(file.exists() && download::sha256_file(&file).map(|h| h == sha).unwrap_or(false)) {
                let mut last = std::time::Instant::now();
                download::download(&rel.exe_url, &file, Some(&sha), &mut |done, total| {
                    if last.elapsed() > Duration::from_millis(200) {
                        last = std::time::Instant::now();
                        *state.lock() = UpdateState::Downloading { version: rel.version.clone(), done, total };
                        repaint();
                    }
                })?;
            }
            Ok(UpdateState::Ready { version: rel.version, notes: rel.notes, file })
        })();
        *state.lock() = res.unwrap_or_else(|e| UpdateState::Failed(format!("{e:#}")));
        repaint();
    });
}

/// Replace the running exe with the downloaded one and start it. Returns only on error.
pub fn apply_and_restart(new_exe: &PathBuf) -> Result<()> {
    let cur = std::env::current_exe().context("current exe")?;
    let old = cur.with_extension("old.exe");
    let _ = std::fs::remove_file(&old);
    // Windows lets a running exe be renamed, not overwritten
    std::fs::rename(&cur, &old).context("zmiana nazwy starej wersji")?;
    if let Err(e) = std::fs::copy(new_exe, &cur) {
        let _ = std::fs::rename(&old, &cur);
        return Err(e).context("kopiowanie nowej wersji");
    }
    std::process::Command::new(&cur).arg("--updated").spawn().context("uruchamianie nowej wersji")?;
    std::process::exit(0);
}

/// Remove leftovers of a previous update.
pub fn cleanup() {
    if let Ok(cur) = std::env::current_exe() {
        let old = cur.with_extension("old.exe");
        for _ in 0..20 {
            if !old.exists() || std::fs::remove_file(&old).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(250)); // the old process may still be exiting
        }
    }
    let _ = std::fs::remove_dir_all(paths::update_dir());
}
