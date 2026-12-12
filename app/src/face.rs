//! Face models: detector (YOLO face), 68 landmarks (2DFAN4), ArcFace embedding, inswapper, enhancer.

use anyhow::{Result, anyhow, bail};
use ort::session::Session;

use crate::download::ModelFile;
use crate::imgops::{self, Img, ImgF, Mat};
use crate::onnx::{self, Backend};

pub type Lmk5 = [[f32; 2]; 5];

#[derive(Clone, Debug)]
pub struct Face {
    pub bbox: [f32; 4], // x0 y0 x1 y1
    pub score: f32,
    pub lmk5: Lmk5,
}

impl Face {
    pub fn area(&self) -> f32 {
        (self.bbox[2] - self.bbox[0]).max(0.0) * (self.bbox[3] - self.bbox[1]).max(0.0)
    }
}

/// InsightFace ArcFace 5-point template for a 112x112 crop
const ARCFACE_112: Lmk5 = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
/// FFHQ template (fraction of crop size) used by GPEN / GFPGAN
const FFHQ: Lmk5 = [[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904], [0.39308822, 0.72541100], [0.61150205, 0.72490465]];

/// arcface template for a crop of `size` (112 -> as is, 128 -> shifted by 8 px, like insightface estimate_norm)
fn arcface_dst(size: usize) -> Lmk5 {
    let (ratio, dx) = if size % 112 == 0 { (size as f32 / 112.0, 0.0) } else { (size as f32 / 128.0, 8.0 * size as f32 / 128.0) };
    ARCFACE_112.map(|p| [p[0] * ratio + dx, p[1] * ratio])
}

fn open(m: &ModelFile, backend: Backend) -> Result<Session> {
    if !m.present() {
        bail!("brak modelu {}", m.file);
    }
    onnx::session(&m.path(), backend)
}

// ------------------------------------------------------------------ detector
pub struct Detector {
    sess: Session,
    pub threshold: f32,
}

impl Detector {
    const SIZE: usize = 640;
    pub fn new(m: &ModelFile, backend: Backend) -> Result<Self> {
        Ok(Self { sess: open(m, backend)?, threshold: 0.5 })
    }

    pub fn detect(&mut self, frame: &Img) -> Result<Vec<Face>> {
        let s = Self::SIZE;
        let scale = (s as f32 / frame.w as f32).min(s as f32 / frame.h as f32);
        let small = frame.fit(s, s);
        let n = s * s;
        let mut input = vec![0f32; 3 * n];
        for y in 0..small.h {
            for x in 0..small.w {
                let o = (y * small.w + x) * 3;
                for c in 0..3 {
                    input[c * n + y * s + x] = small.data[o + c] as f32 / 255.0;
                }
            }
        }
        let out = onnx::run_f32(&mut self.sess, vec![("input", vec![1, 3, s as i64, s as i64], input)])?;
        let (shape, d) = &out[0];
        let a = *shape.get(2).ok_or_else(|| anyhow!("detector output"))? as usize;
        let mut faces = Vec::new();
        for i in 0..a {
            let score = d[4 * a + i];
            if score < self.threshold {
                continue;
            }
            let (cx, cy, bw, bh) = (d[i], d[a + i], d[2 * a + i], d[3 * a + i]);
            let mut lmk5 = [[0f32; 2]; 5];
            for (j, p) in lmk5.iter_mut().enumerate() {
                *p = [d[(5 + 3 * j) * a + i] / scale, d[(6 + 3 * j) * a + i] / scale];
            }
            faces.push(Face {
                bbox: [(cx - bw / 2.0) / scale, (cy - bh / 2.0) / scale, (cx + bw / 2.0) / scale, (cy + bh / 2.0) / scale],
                score,
                lmk5,
            });
        }
        Ok(nms(faces, 0.4))
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    let ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if ua <= 0.0 { 0.0 } else { inter / ua }
}

fn nms(mut faces: Vec<Face>, thr: f32) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Face> = Vec::new();
    for f in faces {
        if keep.iter().all(|k| iou(&k.bbox, &f.bbox) < thr) {
            keep.push(f);
        }
    }
    keep
}

// ------------------------------------------------------------------ 68 landmarks
pub struct Landmarker {
    sess: Session,
}

impl Landmarker {
    pub fn new(m: &ModelFile, backend: Backend) -> Result<Self> {
        Ok(Self { sess: open(m, backend)? })
    }

    /// refine the 5 points of a detected face with 68 landmarks
    pub fn refine(&mut self, frame: &Img, face: &Face) -> Result<Lmk5> {
        let b = face.bbox;
        let scale = 195.0 / (b[2] - b[0]).max(b[3] - b[1]).max(1.0);
        let tx = (256.0 - (b[2] + b[0]) * scale) * 0.5;
        let ty = (256.0 - (b[3] + b[1]) * scale) * 0.5;
        let m: Mat = [scale, 0.0, tx, 0.0, scale, ty];
        let crop = imgops::warp_affine(frame, &m, 256, 256);
        let out = onnx::run_f32(&mut self.sess, vec![("input", vec![1, 3, 256, 256], crop.to_nchw(1.0 / 255.0, 0.0))])?;
        let (_, l) = &out[0];
        let inv = imgops::invert(&m);
        let p = |i: usize| imgops::apply(&inv, [l[i * 3] / 64.0 * 256.0, l[i * 3 + 1] / 64.0 * 256.0]);
        let mean = |r: std::ops::Range<usize>| {
            let n = r.len() as f32;
            let (mut x, mut y) = (0.0, 0.0);
            for i in r {
                let q = p(i);
                x += q[0];
                y += q[1];
            }
            [x / n, y / n]
        };
        Ok([mean(36..42), mean(42..48), p(30), p(48), p(54)])
    }
}

// ------------------------------------------------------------------ ArcFace
pub struct Recognizer {
    sess: Session,
}

impl Recognizer {
    pub fn new(m: &ModelFile, backend: Backend) -> Result<Self> {
        Ok(Self { sess: open(m, backend)? })
    }
    pub fn embedding(&mut self, frame: &Img, lmk5: &Lmk5) -> Result<Vec<f32>> {
        let m = imgops::similarity(lmk5, &arcface_dst(112));
        let crop = imgops::warp_affine(frame, &m, 112, 112);
        let out = onnx::run_f32(&mut self.sess, vec![("input", vec![1, 3, 112, 112], crop.to_nchw(1.0 / 127.5, -1.0))])?;
        Ok(out.into_iter().next().unwrap().1)
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    d / (na.sqrt() * nb.sqrt()).max(1e-9)
}

// ------------------------------------------------------------------ inswapper
pub struct Swapper {
    sess: Session,
    emap: Vec<f32>, // 512 x 512
    mask: Vec<f32>,
}

impl Swapper {
    pub const SIZE: usize = 128;

    pub fn new(m: &ModelFile, backend: Backend) -> Result<Self> {
        if !m.present() {
            bail!("brak modelu {}", m.file);
        }
        let bytes = std::fs::read(m.path())?;
        let emap = last_initializer_f32(&bytes).ok_or_else(|| anyhow!("inswapper: brak macierzy emap"))?;
        if emap.len() != 512 * 512 {
            bail!("inswapper: zły rozmiar emap {}", emap.len());
        }
        let sess = onnx::session_from_memory(&bytes, backend)?;
        Ok(Self { sess, emap, mask: imgops::soft_square_mask(Self::SIZE, 32, 8) })
    }

    /// ArcFace embedding -> inswapper source latent
    pub fn latent(&self, emb: &[f32]) -> Vec<f32> {
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        let mut out = vec![0f32; 512];
        for (i, e) in emb.iter().enumerate() {
            let row = &self.emap[i * 512..(i + 1) * 512];
            for (o, r) in out.iter_mut().zip(row) {
                *o += e * r;
            }
        }
        out.iter_mut().for_each(|v| *v /= norm);
        out
    }

    /// swap the face in place
    pub fn swap(&mut self, frame: &mut Img, lmk5: &Lmk5, latent: &[f32], strength: f32) -> Result<()> {
        let s = Self::SIZE;
        let m = imgops::similarity(lmk5, &arcface_dst(s));
        let crop = imgops::warp_affine(frame, &m, s, s);
        let out = onnx::run_f32(
            &mut self.sess,
            vec![("target", vec![1, 3, s as i64, s as i64], crop.to_nchw(1.0 / 255.0, 0.0)), ("source", vec![1, 512], latent.to_vec())],
        )?;
        let res = ImgF::from_nchw(&out[0].1, s, s, 1.0 / 255.0, 0.0);
        imgops::paste_back(frame, &res, &self.mask, &m, strength);
        Ok(())
    }
}

// ------------------------------------------------------------------ enhancer
pub struct Enhancer {
    sess: Session,
    size: usize,
    mask: Vec<f32>,
}

impl Enhancer {
    pub fn new(m: &ModelFile, size: usize, backend: Backend) -> Result<Self> {
        Ok(Self { sess: open(m, backend)?, size, mask: imgops::soft_square_mask(size, 16, 6) })
    }
    pub fn enhance(&mut self, frame: &mut Img, lmk5: &Lmk5, blend: f32) -> Result<()> {
        let s = self.size;
        let dst = FFHQ.map(|p| [p[0] * s as f32, p[1] * s as f32]);
        let m = imgops::similarity(lmk5, &dst);
        let crop = imgops::warp_affine(frame, &m, s, s);
        let out = onnx::run_f32(&mut self.sess, vec![("input", vec![1, 3, s as i64, s as i64], crop.to_nchw(1.0 / 127.5, -1.0))])?;
        let mut res = ImgF::from_nchw(&out[0].1, s, s, 1.0 / 127.5, -1.0);
        res.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 255.0));
        imgops::paste_back(frame, &res, &self.mask, &m, blend);
        Ok(())
    }
}

// ------------------------------------------------------------------ minimal ONNX protobuf reader
/// Returns the float data of the last initializer of the graph (inswapper keeps its emap there).
pub fn last_initializer_f32(model: &[u8]) -> Option<Vec<f32>> {
    let graph = pb_fields(model).filter(|(f, _)| *f == 7).last()?.1?;
    let tensor = pb_fields(graph).filter(|(f, _)| *f == 5).last()?.1?;
    let mut floats = Vec::new();
    for (f, v) in pb_fields(tensor) {
        match (f, v) {
            (9, Some(raw)) => {
                return Some(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            }
            (4, Some(packed)) => floats.extend(packed.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
            _ => {}
        }
    }
    if floats.is_empty() { None } else { Some(floats) }
}

/// iterate (field number, Some(bytes) for length-delimited / None otherwise)
fn pb_fields(mut b: &[u8]) -> impl Iterator<Item = (u32, Option<&[u8]>)> {
    fn varint(b: &mut &[u8]) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..10 {
            let (&byte, rest) = b.split_first()?;
            *b = rest;
            v |= ((byte & 0x7f) as u64) << (7 * i);
            if byte & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    std::iter::from_fn(move || {
        if b.is_empty() {
            return None;
        }
        let key = varint(&mut b)?;
        let (field, wt) = ((key >> 3) as u32, key & 7);
        match wt {
            0 => {
                varint(&mut b)?;
                Some((field, None))
            }
            1 => {
                b = b.get(8..)?;
                Some((field, None))
            }
            2 => {
                let len = varint(&mut b)? as usize;
                let (data, rest) = (b.get(..len)?, b.get(len..)?);
                b = rest;
                Some((field, Some(data)))
            }
            5 => {
                b = b.get(4..)?;
                Some((field, None))
            }
            _ => None,
        }
    })
}
