//! Virtual camera through the "OBS Virtual Camera" DirectShow driver.
//!
//! OBS Studio installs a camera device that reads NV12 frames from the shared memory queue
//! "OBSVirtualCamVideo". We write that queue ourselves, so OBS only has to be installed, not running.
//! Layout follows obs-studio plugins/win-dshow/shared-memory-queue.c.

use crate::imgops::Img;

const STATE_STARTING: u32 = 1;
const STATE_READY: u32 = 2;
const STATE_STOPPING: u32 = 3;
const FRAME_HEADER_SIZE: usize = 32;

#[repr(C)]
struct QueueHeader {
    write_idx: u32,
    read_idx: u32,
    state: u32,
    offsets: [u32; 3],
    kind: u32,
    cx: u32,
    cy: u32,
    interval: u64,
    reserved: [u32; 8],
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    pub type Handle = *mut c_void;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const FILE_MAP_ALL_ACCESS: u32 = 0xF001F;
    pub const FILE_MAP_READ: u32 = 0x0004;
    unsafe extern "system" {
        pub fn CreateFileMappingW(h: Handle, attr: *const c_void, protect: u32, size_hi: u32, size_lo: u32, name: *const u16) -> Handle;
        pub fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> Handle;
        pub fn MapViewOfFile(h: Handle, access: u32, off_hi: u32, off_lo: u32, bytes: usize) -> *mut c_void;
        pub fn UnmapViewOfFile(p: *const c_void) -> i32;
        pub fn CloseHandle(h: Handle) -> i32;
    }
}

pub struct VirtualCamera {
    #[cfg(windows)]
    handle: win::Handle,
    base: *mut u8,
    w: usize,
    h: usize,
    offsets: [usize; 3],
    nv12: Vec<u8>,
    start: std::time::Instant,
}

unsafe impl Send for VirtualCamera {}

fn align32(v: usize) -> usize {
    (v + 31) & !31
}

/// Name under which apps see the OBS virtual camera (it can be renamed), None if not installed.
pub fn driver_name() -> Option<String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let key = r"HKCR\CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}";
        let out = std::process::Command::new("reg").args(["query", key, "/ve"]).creation_flags(0x0800_0000).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        let name = text.lines().find_map(|l| l.split("REG_SZ").nth(1)).map(|v| v.trim().to_string()).unwrap_or_default();
        Some(if name.is_empty() { "OBS Virtual Camera".into() } else { name })
    }
    #[cfg(not(windows))]
    None
}

/// Is the OBS Virtual Camera driver registered?
pub fn driver_installed() -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CLSID of the OBS Virtual Camera DirectShow filter
        let key = r"HKCR\CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}";
        std::process::Command::new("reg")
            .args(["query", key])
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    false
}

impl VirtualCamera {
    #[cfg(windows)]
    pub fn open(w: usize, h: usize, fps: u32) -> Result<Self, String> {
        use std::mem::size_of;
        if !driver_installed() {
            return Err("Wirtualna kamera wymaga zainstalowanego OBS Studio (obsproject.com) – korzystamy z jego sterownika „OBS Virtual Camera”.".into());
        }
        let name: Vec<u16> = "OBSVirtualCamVideo".encode_utf16().chain(std::iter::once(0)).collect();
        let frame_size = w * h * 3 / 2;
        let mut size = align32(size_of::<QueueHeader>());
        let mut offsets = [0usize; 3];
        for o in offsets.iter_mut() {
            *o = size;
            size = align32(size + frame_size + FRAME_HEADER_SIZE);
        }
        unsafe {
            let existing = win::OpenFileMappingW(win::FILE_MAP_READ, 0, name.as_ptr());
            if !existing.is_null() {
                win::CloseHandle(existing);
                return Err("Wirtualna kamera jest już używana (czy w OBS jest włączona „Wirtualna kamera”?)".into());
            }
            let handle = win::CreateFileMappingW(-1isize as win::Handle, std::ptr::null(), win::PAGE_READWRITE, 0, size as u32, name.as_ptr());
            if handle.is_null() {
                return Err("Nie można utworzyć wirtualnej kamery".into());
            }
            let base = win::MapViewOfFile(handle, win::FILE_MAP_ALL_ACCESS, 0, 0, 0) as *mut u8;
            if base.is_null() {
                win::CloseHandle(handle);
                return Err("Nie można utworzyć wirtualnej kamery".into());
            }
            let hdr = QueueHeader {
                write_idx: 0,
                read_idx: 0,
                state: STATE_STARTING,
                offsets: offsets.map(|o| o as u32),
                kind: 0,
                cx: w as u32,
                cy: h as u32,
                interval: 10_000_000u64 / fps.max(1) as u64,
                reserved: [0; 8],
            };
            std::ptr::write_volatile(base as *mut QueueHeader, hdr);
            Ok(Self { handle, base, w, h, offsets, nv12: vec![0; frame_size], start: std::time::Instant::now() })
        }
    }

    #[cfg(not(windows))]
    pub fn open(_w: usize, _h: usize, _fps: u32) -> Result<Self, String> {
        Err("tylko Windows".into())
    }

    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    pub fn write(&mut self, frame: &Img) {
        if self.base.is_null() {
            return;
        }
        rgb_to_nv12(frame, self.w, self.h, &mut self.nv12);
        unsafe {
            let hdr = self.base as *mut QueueHeader;
            let inc = std::ptr::read_volatile(&(*hdr).write_idx).wrapping_add(1);
            std::ptr::write_volatile(&mut (*hdr).write_idx, inc);
            let idx = (inc % 3) as usize;
            let off = self.offsets[idx];
            let ts = self.start.elapsed().as_nanos() as u64;
            std::ptr::write_unaligned(self.base.add(off) as *mut u64, ts);
            std::ptr::copy_nonoverlapping(self.nv12.as_ptr(), self.base.add(off + FRAME_HEADER_SIZE), self.nv12.len());
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            std::ptr::write_volatile(&mut (*hdr).read_idx, inc);
            std::ptr::write_volatile(&mut (*hdr).state, STATE_READY);
        }
    }

    pub fn close(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.base.is_null() {
                let hdr = self.base as *mut QueueHeader;
                std::ptr::write_volatile(&mut (*hdr).state, STATE_STOPPING);
                win::UnmapViewOfFile(self.base as *const _);
                self.base = std::ptr::null_mut();
            }
            if !self.handle.is_null() {
                win::CloseHandle(self.handle);
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

impl Drop for VirtualCamera {
    fn drop(&mut self) {
        self.close();
    }
}

/// RGB -> NV12 (BT.601, limited range), cropping to w x h.
fn rgb_to_nv12(src: &Img, w: usize, h: usize, out: &mut [u8]) {
    let (y_plane, uv_plane) = out.split_at_mut(w * h);
    for y in 0..h {
        for x in 0..w {
            let o = (y * src.w + x) * 3;
            let (r, g, b) = (src.data[o] as f32, src.data[o + 1] as f32, src.data[o + 2] as f32);
            y_plane[y * w + x] = (16.0 + 0.257 * r + 0.504 * g + 0.098 * b).round().clamp(0.0, 255.0) as u8;
        }
    }
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let o = ((y + dy) * src.w + x + dx) * 3;
                r += src.data[o] as f32;
                g += src.data[o + 1] as f32;
                b += src.data[o + 2] as f32;
            }
            let (r, g, b) = (r / 4.0, g / 4.0, b / 4.0);
            let u = 128.0 - 0.148 * r - 0.291 * g + 0.439 * b;
            let v = 128.0 + 0.439 * r - 0.368 * g - 0.071 * b;
            let o = (y / 2) * w + x;
            uv_plane[o] = u.round().clamp(0.0, 255.0) as u8;
            uv_plane[o + 1] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}
