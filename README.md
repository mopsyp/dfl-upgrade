# dfl-upgrade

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
