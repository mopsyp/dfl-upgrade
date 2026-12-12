//! Video sources: webcams (Media Foundation via nokhwa) and still photos.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use crossbeam_channel::Sender;
use nokhwa::Camera;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution};

use crate::imgops::Img;

#[derive(Clone, Debug)]
pub struct CameraDesc {
    pub index: u32,
    pub name: String,
}

pub fn list_cameras() -> Vec<CameraDesc> {
    match nokhwa::query(ApiBackend::Auto) {
        Ok(list) => list
            .into_iter()
            .filter_map(|c| match c.index() {
                CameraIndex::Index(i) => Some(CameraDesc { index: *i, name: c.human_name() }),
                _ => None,
            })
            .collect(),
        Err(_) => Vec::new(),
    }
}

pub struct CameraThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CameraThread {
    /// Capture frames into `tx` until stopped. Errors are sent as text through `err`.
    pub fn start(index: u32, width: u32, height: u32, tx: Sender<Img>, err: Sender<String>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let handle = std::thread::Builder::new()
            .name("camera".into())
            .spawn(move || {
                let want = CameraFormat::new(Resolution::new(width, height), FrameFormat::MJPEG, 30);
                let req = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(want));
                let mut cam = match Camera::new(CameraIndex::Index(index), req) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = err.send(format!("Nie można otworzyć kamery: {e}"));
                        return;
                    }
                };
                if let Err(e) = cam.open_stream() {
                    let _ = err.send(format!("Kamera nie startuje: {e}"));
                    return;
                }
                let mut fails = 0;
                while !st.load(Ordering::Relaxed) {
                    match cam.frame().and_then(|b| b.decode_image::<RgbFormat>()) {
                        Ok(img) => {
                            fails = 0;
                            let (w, h) = (img.width() as usize, img.height() as usize);
                            // only the newest frame matters: drop it if the worker is busy
                            let _ = tx.try_send(Img::from_rgb(w, h, img.into_raw()));
                        }
                        Err(e) => {
                            fails += 1;
                            if fails > 30 {
                                let _ = err.send(format!("Kamera przestała działać: {e}"));
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(30));
                        }
                    }
                }
                let _ = cam.stop_stream();
            })
            .ok();
        Self { stop, handle }
    }
}

impl Drop for CameraThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// A still photo used as the "camera" (to try the swap without a webcam).
pub struct PhotoThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl PhotoThread {
    pub fn start(img: Img, tx: Sender<Img>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let handle = std::thread::spawn(move || {
            while !st.load(Ordering::Relaxed) {
                let _ = tx.try_send(img.clone());
                std::thread::sleep(std::time::Duration::from_millis(33));
            }
        });
        Self { stop, handle: Some(handle) }
    }
}

impl Drop for PhotoThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
