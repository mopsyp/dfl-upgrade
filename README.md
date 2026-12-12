# dfl-upgrade

## DFLive – new app in Rust (recommended)

Live face swap from a single photo, written from scratch in Rust, in one installer file.

**[Download DFLive-Setup.exe (1.0.0)](https://github.com/mopsyp/dfl-upgrade/releases/download/app-v1.0.0/DFLive-Setup.exe)**

- Run it and click **Zainstaluj** (Install). It installs for your account, no admin rights,
  into `%LOCALAPPDATA%\DFLive`, with Start menu and desktop shortcuts.
  Uninstall it from Windows Settings > Apps.
- Works on NVIDIA, AMD and Intel graphics cards (DirectX 12 / DirectML).
  The ONNX Runtime and DirectML libraries are built into the exe.
- On first start it downloads the face models (~640 MB, checked with SHA-256).
- It updates itself from this repository. When a new version is ready, a green bar
  appears at the top of the window with a **Restart now** button.
- Drag a photo onto the window, type a name and press Enter. The face is added to your library.
- Output goes to a clean window for OBS window capture, or to a virtual camera that
  Discord, Zoom and Teams can use. The virtual camera needs OBS Studio installed (its
  driver is used), but OBS does not have to run.
- Silent install for scripts: `DFLive-Setup.exe --install`.
  Silent uninstall: `DFLive.exe --uninstall --silent [--keep-faces]`.

Building from source: see [app/README.md](app/README.md).

The swap model (inswapper) and the face models come from InsightFace and are for
non-commercial use only.

---

## Python patch package for the original DeepFaceLive

Upgrade for [DeepFaceLive](https://github.com/iperov/DeepFaceLive) (archived since 2024), focused on
**Face swap (Insight)**, which swaps a face from a single photo, and on current NVIDIA and AMD GPUs.
Everything can be undone with one click.

## Install

Download `DFL_Setup.bat` and `DFL_Setup.ps1` from the
[latest release](https://github.com/mopsyp/dfl-upgrade/releases/latest), put them in one folder
and run `DFL_Setup.bat`. The installer:

1. installs Python 3.11 for the current user if Python 3.10 to 3.12 is missing
   (from python.org; SHA-256 and the PSF signature are checked),
2. downloads DeepFaceLive at commit `fc7b787` if it is not in the chosen folder,
3. downloads this package, applies the patches and creates a separate Python environment
   (`dfl_upgrade\venv`) with the GPU libraries and the enhancer models,
4. creates the desktop shortcut **DeepFaceLive (upgrade)**.

If you already have DeepFaceLive, run the installer from its folder, or pass
`-InstallDir <folder>`.

## Update and undo

| file in `dfl_upgrade` | what it does |
|---|---|
| `update.bat` | installs the newest release from this repository |
| `rollback.bat` | goes back to the previous version |
| `uninstall.bat` | restores the original DeepFaceLive files and removes the venv, the models and the shortcut |
| `status.bat` | shows the version, the patched files and the detected GPU |

## Changes

- Correct input for ArcFace and inswapper: RGB, with ArcFace normalized to [-1, 1]
  (the original fed BGR). Identity similarity rose from 0.78 to 0.91 on 30 test pairs.
- 5-point InsightFace alignment of the source and target faces, a soft mask instead of a hard square,
  and FP16 inswapper on NVIDIA (about 1.4x faster).
- Face enhancer GPEN-BFR 256 or GFPGAN 1.4, with a strength slider.
- Python 3.11, onnxruntime 1.22 (CUDA 12 with cuDNN 9, or DirectML), and fixes needed to run on
  newer Python, numpy and PyQt6.

Details (in Polish) are in [CZYTAJ_MNIE.txt](CZYTAJ_MNIE.txt).

License: GPL-3.0, like DeepFaceLive. The patched files are derived from DeepFaceLive.
