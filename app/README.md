# DFLive (Rust)

## Build

Requirements:
- Rust stable (MSVC toolchain)
- Visual Studio Build Tools with the C++ workload

```powershell
cd dfl_upgrade\app
.\fetch_vendor.ps1          # onnxruntime.dll (DirectML) + DirectML.dll from NuGet, SHA-256 checked
cargo build --release       # target\release\dflive.exe
```

Run a built copy without installing it with `dflive.exe --portable`.

## Release

1. Bump `version` in `Cargo.toml`.
2. Build.
3. Upload the exe as `DFLive-Setup.exe` to a release tagged `app-vX.Y.Z`, together with
   `DFLive-Setup.exe.sha256`.
4. Publish app releases with `--latest=false`. The *latest* release stays the Python
   package, because its updater reads `releases/latest`.

```powershell
gh release create app-v1.0.1 DFLive-Setup.exe DFLive-Setup.exe.sha256 --latest=false --title "DFLive 1.0.1" --notes "..."
```

Installed apps pick the update up on their next check: at start, then every 6 hours.
The first line of the release notes is shown in the green bar.

## Layout

| file | what it does |
|---|---|
| `src/face.rs` | detector (YOLO face), 2DFAN4 landmarks, ArcFace, inswapper (emap read from the ONNX file), GPEN/GFPGAN |
| `src/imgops.rs` | affine warps, 5-point similarity, soft masks, paste-back |
| `src/pipeline.rs` | worker thread: model download and loading, per-frame swap, landmark smoothing |
| `src/camera.rs` | webcam capture (Media Foundation) and a still photo as a source |
| `src/vcam.rs` | virtual camera through the OBS Virtual Camera shared memory queue |
| `src/update.rs` | auto-update from GitHub releases |
| `src/install.rs` | self-install and uninstall |
| `src/ui.rs` | egui interface |

Diagnostics:
- `dflive.exe --selftest src.jpg dst.jpg out.png dml fp16` prints timings and identity similarity.
- `dflive.exe --vcam-test img.png` sends a picture to the virtual camera for 20 s.
