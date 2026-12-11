"""
DeepFaceLive upgrade manager.

  install  --backend nvidia|amd   create a modern Python env + apply code patches (with backup)
  update   [--rollback]           get the newest dfl_upgrade release from GitHub and install it
  uninstall                       restore original files, delete the env and the launcher
  status                          show what is installed

Everything this tool creates lives in the dfl_upgrade folder, except the launcher
'DeepFaceLive_upgrade.bat' in the DeepFaceLive root and a desktop shortcut.
Your userdata folder is never touched.

Standard library only, so it runs on the system Python 3.9+.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE      = Path(__file__).resolve().parent
ROOT      = HERE.parent
PATCH_DIR = HERE / 'patch'
BACKUP_DIR= HERE / '_backup'
PREV_DIR  = HERE / '_prev'
VENV_DIR  = HERE / 'venv'
MANIFEST  = HERE / '_installed.json'
ORIGINALS = HERE / 'patch_originals.json'
SOURCE    = HERE / 'source.json'
VERSION   = HERE / 'VERSION'
LAUNCHER  = ROOT / 'DeepFaceLive_upgrade.bat'
SHORTCUT_NAME = 'DeepFaceLive (upgrade).lnk'
# local state that belongs to this machine, never replaced by an update
LOCAL_STATE = {'venv', '_backup', '_prev', '_installed.json', '__pycache__'}

_FF = 'https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/'
# models downloaded on install: path -> (url, sha256)
MODELS = {
    'modelhub/onnx/FaceEnhancer/gpen_bfr_256.onnx': (_FF + 'gpen_bfr_256.onnx', 'bad8bf0426873828df2dbf4e3b3d9ababba9da7965b8b72426569486f7ae5c25'),
    'modelhub/onnx/FaceEnhancer/gfpgan_1.4.onnx':   (_FF + 'gfpgan_1.4.onnx',   'accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385'),
}
# files DeepFaceLive creates at runtime because of the upgrade; deleted on uninstall
GENERATED = ['modelhub/onnx/InsightFaceSwap/inswapper_128_fp16.onnx'] + list(MODELS)
REQ_FILES = {'nvidia': HERE / 'requirements-nvidia.txt',
             'amd'   : HERE / 'requirements-amd.txt'}
ORT_FLAVOURS = {'nvidia': 'onnxruntime-gpu', 'amd': 'onnxruntime-directml'}


def sha256(p : Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def log(msg): print(f'[dfl_upgrade] {msg}', flush=True)

def read_json(p : Path, default=None):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

def load_manifest():
    return read_json(MANIFEST)

def save_manifest(m):
    MANIFEST.write_text(json.dumps(m, indent=2), encoding='utf-8')

def get_version(folder : Path = HERE) -> str:
    v = folder / 'VERSION'
    return v.read_text(encoding='utf-8').strip() if v.exists() else '0.0.0'

def version_tuple(v : str):
    v = v.strip().lstrip('vV')
    return tuple(int(x) if x.isdigit() else 0 for x in v.split('.'))

def venv_python() -> Path:
    return VENV_DIR / 'Scripts' / 'python.exe' if sys.platform == 'win32' else VENV_DIR / 'bin' / 'python'

def run(args, **kw):
    log('> ' + ' '.join(str(a) for a in args))
    r = subprocess.run([str(a) for a in args], **kw)
    if r.returncode != 0:
        raise SystemExit(f'command failed with code {r.returncode}')

def http_get(url : str, dst : Path = None, show_progress=False):
    req = urllib.request.Request(url, headers={'User-Agent': 'dfl-upgrade', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        if dst is None:
            return r.read()
        total = int(r.headers.get('Content-Length', 0) or 0); done = 0
        with open(dst, 'wb') as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b); done += len(b)
                if show_progress and total:
                    print(f'\r  {done/2**20:.0f}/{total/2**20:.0f} MB', end='', flush=True)
        if show_progress and total:
            print()


# ---------------------------------------------------------------- python env
def find_base_python() -> str:
    """Python 3.10-3.12 to build the venv from."""
    if (3,10) <= sys.version_info[:2] <= (3,12):
        return sys.executable
    for v in ('3.11', '3.12', '3.10'):
        try:
            out = subprocess.run(['py', f'-{v}', '-c', 'import sys;print(sys.executable)'],
                                 capture_output=True, text=True)
            if out.returncode == 0:
                return out.stdout.strip()
        except FileNotFoundError:
            break
    raise SystemExit('Python 3.10, 3.11 or 3.12 is required (run DFL_Setup.bat, it installs one).')

def install_env(backend : str, m : dict):
    py = venv_python()
    if not py.exists():
        base = find_base_python()
        log(f'creating venv with {base}')
        run([base, '-m', 'venv', VENV_DIR])
        m.pop('env', None)
    req = REQ_FILES[backend]
    env_key = f'{backend}:{sha256(req)}'
    if m.get('env') == env_key:
        log('Python packages already up to date')
        return
    run([py, '-m', 'pip', 'install', '--upgrade', 'pip'])
    # only one onnxruntime flavour may be installed
    others = [n for n in ('onnxruntime', 'onnxruntime-gpu', 'onnxruntime-directml') if n != ORT_FLAVOURS[backend]]
    run([py, '-m', 'pip', 'uninstall', '-y', *others])
    run([py, '-m', 'pip', 'install', '-r', req])
    m['env'] = env_key
    save_manifest(m)

def check_env(backend : str):
    py = venv_python()
    code = ("import onnxruntime as rt, numpy, cv2, PyQt6.QtCore as q;"
            "import xlib.onnxruntime as x;"
            "print('onnxruntime', rt.__version__, rt.get_available_providers());"
            "print('numpy', numpy.__version__, 'opencv', cv2.__version__, 'Qt', q.QT_VERSION_STR);"
            "print('devices:', [str(d) for d in x.get_available_devices_info()])")
    r = subprocess.run([str(py), '-c', code], cwd=str(ROOT), capture_output=True, text=True)
    print(r.stdout + r.stderr)
    want = 'CUDA' if backend == 'nvidia' else 'DirectX12'
    if r.returncode != 0 or want not in r.stdout:
        log(f'WARNING: no {want} device found, DeepFaceLive will only offer CPU.')
        return False
    return True


# ---------------------------------------------------------------- code patches
def patch_files():
    return sorted(p for p in PATCH_DIR.rglob('*') if p.is_file() and '__pycache__' not in p.parts)

def restore_one(rel : str, info : dict) -> bool:
    dst = ROOT / rel
    cur = sha256(dst) if dst.exists() else None
    if cur is not None and cur == info.get('orig_sha'):
        return True     # already original (e.g. an earlier uninstall was interrupted)
    if cur is not None and cur != info.get('patched_sha'):
        keep = dst.with_name(dst.name + f'.modified-{time.strftime("%Y%m%d-%H%M%S")}')
        shutil.copy2(dst, keep)
        log(f'{rel} was edited after install, your version saved as {keep.name}')
    if info['existed']:
        bk = BACKUP_DIR / rel
        if not bk.exists():
            log(f'ERROR: backup of {rel} is missing, file left as is')
            return False
        shutil.copy2(bk, dst)
        log(f'restored {rel}')
    elif dst.exists():
        dst.unlink()
        log(f'removed {rel}')
    return True

def check_originals(m):
    """Refuse to patch a DeepFaceLive that is not the version the patches were made for."""
    expected = read_json(ORIGINALS, {})
    files = m.get('files', {})
    wrong = []
    for src in patch_files():
        rel = src.relative_to(PATCH_DIR).as_posix()
        if rel in files or rel not in expected:
            continue
        dst = ROOT / rel
        cur = sha256(dst) if dst.exists() else None
        if cur != expected[rel] and cur != sha256(src):
            wrong.append(rel)
    if wrong:
        src = read_json(SOURCE, {})
        raise SystemExit('These DeepFaceLive files differ from the version the upgrade was made for:\n  '
                         + '\n  '.join(wrong) +
                         f"\nExpected {src.get('dfl_repo')} commit {src.get('dfl_commit')}. Nothing was changed.")

def apply_patches(m):
    check_originals(m)
    files = m.setdefault('files', {})
    current = set()
    for src in patch_files():
        rel = src.relative_to(PATCH_DIR).as_posix()
        current.add(rel)
        dst = ROOT / rel
        if rel not in files:
            existed = dst.exists()
            if existed:
                bk = BACKUP_DIR / rel
                bk.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bk)
            files[rel] = {'existed': existed, 'orig_sha': sha256(dst) if existed else None}
        if not dst.exists() or sha256(dst) != sha256(src):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            log(f'patched {rel}')
        files[rel]['patched_sha'] = sha256(dst)
        save_manifest(m)   # save after every file, so an interrupted install can still be undone
    # files patched by an older version but not by this one: put the originals back
    for rel in [r for r in files if r not in current]:
        if restore_one(rel, files[rel]):
            (BACKUP_DIR / rel).unlink(missing_ok=True)
            del files[rel]
            save_manifest(m)

def restore_files(m):
    ok = True
    for rel, info in m.get('files', {}).items():
        ok &= restore_one(rel, info)
    return ok


# ---------------------------------------------------------------- models
def download_models():
    for rel, (url, sha) in MODELS.items():
        dst = ROOT / rel
        if dst.exists() and sha256(dst) == sha:
            log(f'model ok: {rel}')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + '.part')
        log(f'downloading {url}')
        http_get(url, tmp, show_progress=True)
        if sha256(tmp) != sha:
            tmp.unlink()
            raise SystemExit(f'checksum mismatch for {rel}, download removed')
        tmp.replace(dst)


# ---------------------------------------------------------------- launcher + shortcut
def write_launcher(backend):
    no_cuda = '' if backend == 'nvidia' else ' --no-cuda'
    LAUNCHER.write_text(
        '@echo off\r\n'
        'rem created by dfl_upgrade - remove with dfl_upgrade\\uninstall.bat\r\n'
        'cd /d "%~dp0"\r\n'
        f'"%~dp0dfl_upgrade\\venv\\Scripts\\python.exe" main.py run DeepFaceLive --userdata-dir="%~dp0userdata"{no_cuda}\r\n'
        'if errorlevel 1 pause\r\n', encoding='utf-8')
    log(f'launcher: {LAUNCHER.name}')

def desktop_dir():
    if sys.platform != 'win32':
        return None
    r = subprocess.run(['powershell', '-NoProfile', '-Command', "[Environment]::GetFolderPath('Desktop')"],
                       capture_output=True, text=True)
    d = r.stdout.strip()
    return Path(d) if d and Path(d).exists() else None

def write_shortcut():
    d = desktop_dir()
    if d is None:
        return
    lnk = d / SHORTCUT_NAME
    icon = ROOT / 'resources' / 'gfx' / 'icons' / 'app_icon.ico'
    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);"
          "$s.TargetPath=$env:TGT;$s.WorkingDirectory=$env:WD;"
          "if (Test-Path $env:ICO) { $s.IconLocation=$env:ICO };$s.Save()")
    env = dict(os.environ, LNK=str(lnk), TGT=str(LAUNCHER), WD=str(ROOT), ICO=str(icon))
    subprocess.run(['powershell', '-NoProfile', '-Command', ps], env=env, capture_output=True)
    if lnk.exists():
        m = load_manifest() or {}
        m['shortcut'] = str(lnk)
        save_manifest(m)
        log(f'desktop shortcut: {lnk.name}')


# ---------------------------------------------------------------- update
def package_entries(folder : Path):
    return [p for p in folder.iterdir() if p.name not in LOCAL_STATE and not p.name.endswith('.part')]

def snapshot_package():
    """keep the current package (code, patches, requirements) for --rollback"""
    shutil.rmtree(PREV_DIR, ignore_errors=True)
    PREV_DIR.mkdir()
    for p in package_entries(HERE):
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, PREV_DIR / p.name)

def replace_package(new_dir : Path):
    # replace what the new package ships; your own extra files in dfl_upgrade stay
    for p in package_entries(new_dir):
        old = HERE / p.name
        if old.exists():
            shutil.rmtree(old) if old.is_dir() else old.unlink()
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, old)

def latest_release(repo : str):
    data = json.loads(http_get(f'https://api.github.com/repos/{repo}/releases/latest'))
    return data['tag_name'], data['zipball_url']

def fetch_release(zip_url_or_path : str, tmp : Path) -> Path:
    zpath = tmp / 'pkg.zip'
    if Path(zip_url_or_path).exists():
        shutil.copy2(zip_url_or_path, zpath)
    else:
        log(f'downloading {zip_url_or_path}')
        http_get(zip_url_or_path, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp / 'x')
    # GitHub zipballs have one top folder
    cands = [p.parent for p in (tmp / 'x').rglob('dfl_upgrade.py')]
    if not cands:
        raise SystemExit('downloaded package does not contain dfl_upgrade.py')
    new = min(cands, key=lambda p: len(p.parts))
    for req in ('VERSION', 'patch', 'patch_originals.json', 'requirements-nvidia.txt'):
        if not (new / req).exists():
            raise SystemExit(f'downloaded package is incomplete (missing {req})')
    return new

def reinstall(backend : str) -> bool:
    """run install with the (possibly new) code in a fresh process"""
    r = subprocess.run([sys.executable, str(HERE / 'dfl_upgrade.py'), 'install', '--backend', backend])
    return r.returncode == 0

def cmd_update(a):
    m = load_manifest() or {}
    backend = a.backend or m.get('backend')
    if a.rollback:
        if not PREV_DIR.exists():
            raise SystemExit('no previous version kept, nothing to roll back to')
        log(f'rolling back {get_version()} -> {get_version(PREV_DIR)}')
        with tempfile.TemporaryDirectory() as t:
            cur = Path(t) / 'cur'
            shutil.copytree(PREV_DIR, cur)
            snapshot_package()          # the version we leave becomes the new 'previous'
            replace_package(cur)
        if backend and not a.no_install:
            if not reinstall(backend):
                raise SystemExit('install after rollback failed')
        log(f'now at {get_version()}')
        return

    cur_v = get_version()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        if a.from_zip:
            new = fetch_release(a.from_zip, t)
        else:
            repo = read_json(SOURCE, {}).get('repo')
            tag, url = latest_release(repo)
            log(f'installed {cur_v}, newest release {tag} ({repo})')
            if version_tuple(tag) <= version_tuple(cur_v) and not a.force:
                log('already up to date.')
                if backend and m.get('files') and not a.no_install:
                    return
                new = None
            else:
                new = fetch_release(url, t)
        if new is not None:
            new_v = get_version(new)
            log(f'updating {cur_v} -> {new_v}')
            snapshot_package()
            replace_package(new)

    if backend and not a.no_install:
        if not reinstall(backend):
            if PREV_DIR.exists() and get_version(PREV_DIR) != get_version():
                log('install of the new version failed, rolling back automatically')
                with tempfile.TemporaryDirectory() as t:
                    cur = Path(t) / 'cur'
                    shutil.copytree(PREV_DIR, cur)
                    replace_package(cur)
                reinstall(backend)
            raise SystemExit('update failed, previous version restored')
    log(f'now at {get_version()}')


# ---------------------------------------------------------------- commands
def cmd_install(a):
    m = load_manifest() or {}
    if m.get('backend') and m['backend'] != a.backend:
        log(f"switching backend {m['backend']} -> {a.backend}")
        m.pop('env', None)
    m['backend'] = a.backend
    m['version'] = get_version()
    m['installed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save_manifest(m)
    if not a.env_only:
        apply_patches(m)
    if not a.code_only:
        install_env(a.backend, m)
    if not a.no_models:
        download_models()
    write_launcher(a.backend)
    if not a.no_shortcut:
        write_shortcut()
    if not a.code_only:
        check_env(a.backend)
    log(f'done (version {get_version()}). Start DeepFaceLive with DeepFaceLive_upgrade.bat')

def env_in_use() -> bool:
    """True if a running DeepFaceLive keeps files of the venv open (Windows refuses the rename)."""
    if not VENV_DIR.exists():
        return False
    probe = VENV_DIR.with_name(VENV_DIR.name + '_inuse_check')
    try:
        VENV_DIR.rename(probe)
        probe.rename(VENV_DIR)
        return False
    except OSError:
        if probe.exists() and not VENV_DIR.exists():
            probe.rename(VENV_DIR)
        return True

def cmd_uninstall(a):
    if not a.keep_env and env_in_use():
        raise SystemExit('DeepFaceLive is still running (or its worker processes are). '
                         'Close it and run uninstall again. Nothing was changed.')
    m = load_manifest()
    if m is None:
        log('nothing installed.')
    else:
        if not restore_files(m):
            raise SystemExit('some files could not be restored, kept _backup and _installed.json')
        if m.get('shortcut') and Path(m['shortcut']).exists():
            Path(m['shortcut']).unlink()
            log('removed desktop shortcut')
    for rel in GENERATED:
        if (ROOT / rel).exists():
            (ROOT / rel).unlink()
            log(f'removed generated {rel}')
    # remove folders that only existed because of the upgrade, if now empty
    for d in {(ROOT / rel).parent for rel in GENERATED}:
        shutil.rmtree(d / '__pycache__', ignore_errors=True)
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
    if not a.keep_env and VENV_DIR.exists():
        log('removing venv ...')
        shutil.rmtree(VENV_DIR)
    if LAUNCHER.exists():
        LAUNCHER.unlink()
    shutil.rmtree(BACKUP_DIR, ignore_errors=True)
    if MANIFEST.exists():
        MANIFEST.unlink()
    for p in ROOT.rglob('__pycache__'):
        shutil.rmtree(p, ignore_errors=True)
    log('uninstalled. DeepFaceLive is back to the original code.')

def cmd_status(a):
    log(f'dfl_upgrade version {get_version()}')
    m = load_manifest()
    if m is None:
        log('not installed.')
        return
    log(f"backend {m.get('backend')}, installed {m.get('installed_at')} (version {m.get('version')})")
    for rel, info in m.get('files', {}).items():
        dst = ROOT / rel
        state = 'patched' if dst.exists() and sha256(dst) == info.get('patched_sha') else 'CHANGED/RESTORED'
        log(f'  {state:16} {rel}')
    log(f"venv: {'present' if venv_python().exists() else 'missing'}")
    if PREV_DIR.exists():
        log(f'previous version kept for rollback: {get_version(PREV_DIR)}')
    if venv_python().exists():
        check_env(m.get('backend', 'nvidia'))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--version', action='version', version=get_version())
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('install')
    p.add_argument('--backend', choices=['nvidia','amd'], required=True)
    p.add_argument('--code-only', action='store_true', help='only apply code patches')
    p.add_argument('--env-only', action='store_true', help='only create/update the Python env')
    p.add_argument('--no-models', action='store_true', help='do not download face enhancer models')
    p.add_argument('--no-shortcut', action='store_true', help='do not create a desktop shortcut')
    p.set_defaults(func=cmd_install)
    p = sub.add_parser('update')
    p.add_argument('--backend', choices=['nvidia','amd'], help='default: the installed one')
    p.add_argument('--rollback', action='store_true', help='go back to the previous version')
    p.add_argument('--force', action='store_true', help='reinstall even if up to date')
    p.add_argument('--no-install', action='store_true', help='only replace the package files')
    p.add_argument('--from-zip', help=argparse.SUPPRESS)   # testing: use a local release zip
    p.set_defaults(func=cmd_update)
    p = sub.add_parser('uninstall')
    p.add_argument('--keep-env', action='store_true', help='keep the venv (faster reinstall)')
    p.set_defaults(func=cmd_uninstall)
    sub.add_parser('status').set_defaults(func=cmd_status)
    a = ap.parse_args()
    a.func(a)

if __name__ == '__main__':
    main()
