//! The exe is its own installer: run from anywhere it offers to install itself into
//! %LOCALAPPDATA%\DFLive (no admin), with Start menu / desktop shortcuts and an entry in
//! Settings > Apps, from where it can be uninstalled.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};

use crate::paths;

const UNINSTALL_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\DFLive";

#[cfg(windows)]
fn hidden(cmd: &mut Command) -> &mut Command {
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(0x0800_0000)
}
#[cfg(not(windows))]
fn hidden(cmd: &mut Command) -> &mut Command {
    cmd
}

/// true if this process is the installed copy
pub fn running_installed() -> bool {
    let cur = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok());
    let inst = paths::installed_exe().canonicalize().ok();
    cur.is_some() && cur == inst
}

fn desktop() -> Option<PathBuf> {
    dirs::desktop_dir()
}
fn start_menu() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join(r"Microsoft\Windows\Start Menu\Programs"))
}
const LINK: &str = "DFLive.lnk";

fn make_shortcut(lnk: &Path, target: &Path) -> Result<()> {
    let ps = "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);$s.TargetPath=$env:TGT;\
              $s.WorkingDirectory=$env:WD;$s.IconLocation=$env:TGT+',0';$s.Description='DFLive - podmiana twarzy na żywo';$s.Save()";
    let st = hidden(Command::new("powershell").args(["-NoProfile", "-NonInteractive", "-Command", ps]))
        .env("LNK", lnk)
        .env("TGT", target)
        .env("WD", target.parent().unwrap_or(Path::new(".")))
        .status()?;
    anyhow::ensure!(st.success(), "nie udało się utworzyć skrótu");
    Ok(())
}

fn reg_add(name: &str, kind: &str, value: &str) {
    let _ = hidden(Command::new("reg").args(["add", UNINSTALL_KEY, "/v", name, "/t", kind, "/d", value, "/f"])).status();
}

pub fn install(desktop_shortcut: bool) -> Result<PathBuf> {
    paths::ensure_dirs();
    let src = std::env::current_exe()?;
    let dst = paths::installed_exe();
    if src.canonicalize().ok() != dst.canonicalize().ok() {
        if dst.exists() {
            // an older copy may be running; it can be renamed but not overwritten
            let old = dst.with_extension("old.exe");
            let _ = std::fs::remove_file(&old);
            let _ = std::fs::rename(&dst, &old);
        }
        std::fs::copy(&src, &dst).context("kopiowanie programu")?;
    }
    if let Some(sm) = start_menu() {
        let _ = make_shortcut(&sm.join(LINK), &dst);
    }
    if desktop_shortcut {
        if let Some(d) = desktop() {
            let _ = make_shortcut(&d.join(LINK), &dst);
        }
    }
    let exe = dst.display().to_string();
    reg_add("DisplayName", "REG_SZ", "DFLive");
    reg_add("DisplayVersion", "REG_SZ", crate::update::VERSION);
    reg_add("Publisher", "REG_SZ", "dfl-upgrade");
    reg_add("DisplayIcon", "REG_SZ", &exe);
    reg_add("InstallLocation", "REG_SZ", &paths::root().display().to_string());
    reg_add("UninstallString", "REG_SZ", &format!("\"{exe}\" --uninstall"));
    reg_add("NoModify", "REG_DWORD", "1");
    reg_add("NoRepair", "REG_DWORD", "1");
    Ok(dst)
}

/// Remove everything; `keep_faces` keeps the user's face photos.
pub fn uninstall(keep_faces: bool) -> Result<()> {
    for d in [start_menu(), desktop()].into_iter().flatten() {
        let _ = std::fs::remove_file(d.join(LINK));
    }
    let _ = hidden(Command::new("reg").args(["delete", UNINSTALL_KEY, "/f"])).status();
    let root = paths::root();
    for d in [paths::models_dir(), paths::runtime_dir(), paths::cuda_dir(), paths::update_dir()] {
        let _ = std::fs::remove_dir_all(d);
    }
    let _ = std::fs::remove_file(paths::settings_file());
    let _ = std::fs::remove_file(paths::log_file());
    if !keep_faces {
        let _ = std::fs::remove_dir_all(paths::faces_dir());
    }
    // the running exe cannot delete itself: a hidden PowerShell waits (up to 1 h) until DFLive is closed
    let script = "$end=(Get-Date).AddHours(1); \
        while ((Test-Path $env:EXE) -and (Get-Date) -lt $end) { Remove-Item -Force $env:EXE -ErrorAction SilentlyContinue; Start-Sleep 1 }; \
        Remove-Item -Force $env:OLD -ErrorAction SilentlyContinue; \
        if (-not (Get-ChildItem $env:ROOT -Force -ErrorAction SilentlyContinue)) { Remove-Item -Force $env:ROOT -ErrorAction SilentlyContinue }";
    hidden(Command::new("powershell").args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script]))
        .env("EXE", paths::installed_exe())
        .env("OLD", paths::installed_exe().with_extension("old.exe"))
        .env("ROOT", &root)
        .spawn()?;
    Ok(())
}
