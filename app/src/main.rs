#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod camera;
mod download;
mod face;
mod faces;
mod imgops;
mod install;
mod onnx;
mod paths;
mod pipeline;
mod runtime;
mod settings;
mod ui;
mod update;
mod vcam;

use std::time::Instant;

use anyhow::{Result, anyhow};
use eframe::egui;

fn selftest(args: &[String]) -> Result<()> {
    // dflive --selftest <source photo> <target photo> <out.png> [dml|cuda|cpu] [fp16]
    let backend = match args.get(3).map(|s| s.as_str()) {
        Some("cuda") => onnx::Backend::Cuda,
        Some("cpu") => onnx::Backend::Cpu,
        _ => onnx::Backend::DirectML,
    };
    paths::ensure_dirs();
    runtime::ensure()?;
    let rt = onnx::init(backend == onnx::Backend::Cuda).map_err(|e| anyhow!(e))?;
    println!("runtime {:?} backend {:?}", rt.dir, backend);
    let swapper_model = if args.get(4).map(|s| s == "fp16").unwrap_or(false) { &download::SWAPPER_FP16 } else { &download::SWAPPER };
    let t = Instant::now();
    let mut det = face::Detector::new(&download::DETECTOR, backend)?;
    let mut lmk = face::Landmarker::new(&download::LANDMARKS, backend)?;
    let mut rec = face::Recognizer::new(&download::ARCFACE, backend)?;
    let mut swp = face::Swapper::new(swapper_model, backend)?;
    let mut enh = face::Enhancer::new(&download::GPEN, 256, backend)?;
    println!("models loaded in {:?}", t.elapsed());

    let load = |p: &str| -> Result<imgops::Img> { Ok(imgops::Img::from_image(&image::open(p)?.to_rgb8())) };
    let src = load(&args[0])?;
    let dst = load(&args[1])?;
    let sface = det.detect(&src)?.into_iter().next().ok_or_else(|| anyhow!("no face in source"))?;
    let s5 = lmk.refine(&src, &sface)?;
    let semb = rec.embedding(&src, &s5)?;
    let latent = swp.latent(&semb);
    let dface = det.detect(&dst)?.into_iter().next().ok_or_else(|| anyhow!("no face in target"))?;
    println!("source score {:.2}, target score {:.2}", sface.score, dface.score);

    let mut out = dst.clone();
    for i in 0..12 {
        out = dst.clone();
        let t = Instant::now();
        let faces = det.detect(&out)?;
        let t_det = t.elapsed();
        let f = &faces[0];
        let l5 = lmk.refine(&out, f)?;
        let t_lmk = t.elapsed();
        swp.swap(&mut out, &l5, &latent, 1.0)?;
        let t_swp = t.elapsed();
        enh.enhance(&mut out, &l5, 0.8)?;
        let t_all = t.elapsed();
        if i >= 9 {
            println!("det {:?} +lmk {:?} +swap {:?} +gpen {:?}", t_det, t_lmk, t_swp, t_all);
        }
    }
    let l5 = lmk.refine(&out, &det.detect(&out)?[0])?;
    let oemb = rec.embedding(&out, &l5)?;
    let d5 = lmk.refine(&dst, &dface)?;
    let demb = rec.embedding(&dst, &d5)?;
    println!(
        "identity: result~source {:.3}  result~target {:.3}  source~target {:.3}",
        face::cosine(&oemb, &semb),
        face::cosine(&oemb, &demb),
        face::cosine(&semb, &demb)
    );
    out.to_image().save(&args[2])?;
    Ok(())
}

fn app_icon() -> egui::IconData {
    let bytes = include_bytes!("../assets/icon.png");
    match image::load_from_memory(bytes) {
        Ok(img) => {
            let img = img.to_rgba8();
            egui::IconData { width: img.width(), height: img.height(), rgba: img.into_raw() }
        }
        Err(_) => egui::IconData::default(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |a: &str| args.iter().any(|x| x == a);
    if has("--selftest") {
        let rest: Vec<String> = args.iter().skip_while(|a| *a != "--selftest").skip(1).cloned().collect();
        if let Err(e) = selftest(&rest) {
            eprintln!("error: {e:#}");
            std::process::exit(1);
        }
        return;
    }

    if has("--vcam-test") {
        // dflive --vcam-test <image> : send the image to the virtual camera for 20 s
        let p = args.iter().skip_while(|a| *a != "--vcam-test").nth(1).cloned().unwrap_or_default();
        let img = imgops::Img::from_image(&image::open(&p).expect("image").to_rgb8());
        let mut v = vcam::VirtualCamera::open(img.w & !1, img.h & !1, 30).expect("vcam");
        for _ in 0..600 {
            v.write(&img);
            std::thread::sleep(std::time::Duration::from_millis(33));
        }
        return;
    }
    paths::ensure_dirs();
    std::panic::set_hook(Box::new(|info| {
        let _ = std::fs::write(paths::log_file(), format!("panic: {info}\n{}", std::backtrace::Backtrace::force_capture()));
    }));

    // silent install / uninstall (for scripts): DFLive-Setup.exe --install [--no-desktop] [--no-launch]
    if has("--install") {
        match install::install(!has("--no-desktop")) {
            Ok(exe) => {
                if !has("--no-launch") {
                    let _ = std::process::Command::new(exe).arg("--installed").spawn();
                }
                std::process::exit(0)
            }
            Err(e) => {
                let _ = std::fs::write(paths::log_file(), format!("install: {e:#}"));
                std::process::exit(1)
            }
        }
    }
    if has("--uninstall") && has("--silent") {
        let r = install::uninstall(has("--keep-faces"));
        std::process::exit(if r.is_ok() { 0 } else { 1 });
    }
    let mode = if has("--uninstall") {
        ui::Mode::Uninstall { keep_faces: true, done: false, error: None }
    } else if install::running_installed() || has("--portable") || has("--installed") || has("--updated") {
        ui::Mode::Main
    } else {
        ui::Mode::Install { desktop: true, error: None }
    };
    if matches!(mode, ui::Mode::Main) {
        std::thread::spawn(update::cleanup);
        if let Err(e) = runtime::ensure() {
            let _ = std::fs::write(paths::log_file(), format!("runtime: {e:#}"));
        }
    }
    let (size, min) = match mode {
        ui::Mode::Main => ([1280.0, 800.0], [980.0, 640.0]),
        _ => ([640.0, 560.0], [560.0, 480.0]),
    };
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("DFLive")
            .with_inner_size(size)
            .with_min_inner_size(min)
            .with_drag_and_drop(true)
            .with_icon(app_icon()),
        ..Default::default()
    };
    let _ = eframe::run_native("DFLive", opts, Box::new(move |cc| Ok(Box::new(ui::App::new(cc, mode)))));
}
