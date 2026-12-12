//! Small image toolkit: RGB8 frames, affine warps, 5-point similarity, soft masks.

/// RGB8 image, row-major, 3 bytes per pixel.
#[derive(Clone, Default)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Img {
    pub fn from_rgb(w: usize, h: usize, data: Vec<u8>) -> Self {
        debug_assert_eq!(data.len(), w * h * 3);
        Self { w, h, data }
    }
    pub fn from_image(img: &image::RgbImage) -> Self {
        Self::from_rgb(img.width() as usize, img.height() as usize, img.as_raw().clone())
    }
    pub fn to_image(&self) -> image::RgbImage {
        image::RgbImage::from_raw(self.w as u32, self.h as u32, self.data.clone()).unwrap()
    }
    /// Resize (bilinear) so the result fits into max_w x max_h, keeping the aspect ratio.
    pub fn fit(&self, max_w: usize, max_h: usize) -> Img {
        let s = (max_w as f32 / self.w as f32).min(max_h as f32 / self.h as f32);
        if (s - 1.0).abs() < 1e-3 {
            return self.clone();
        }
        let (nw, nh) = (((self.w as f32 * s).round() as usize).max(1), ((self.h as f32 * s).round() as usize).max(1));
        let m = [s, 0.0, 0.5 * s - 0.5, 0.0, s, 0.5 * s - 0.5];
        let f = warp_affine(self, &m, nw, nh);
        f.to_u8()
    }
}

/// Planar-free float image (interleaved RGB, any range).
#[derive(Clone)]
pub struct ImgF {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl ImgF {
    pub fn to_u8(&self) -> Img {
        Img::from_rgb(self.w, self.h, self.data.iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect())
    }
    /// NCHW tensor data with value = px * scale + offset
    pub fn to_nchw(&self, scale: f32, offset: f32) -> Vec<f32> {
        let n = self.w * self.h;
        let mut out = vec![0f32; n * 3];
        for i in 0..n {
            for c in 0..3 {
                out[c * n + i] = self.data[i * 3 + c] * scale + offset;
            }
        }
        out
    }
    /// from NCHW data, value = (t - offset) / scale  (inverse of to_nchw)
    pub fn from_nchw(t: &[f32], w: usize, h: usize, scale: f32, offset: f32) -> ImgF {
        let n = w * h;
        let mut data = vec![0f32; n * 3];
        for i in 0..n {
            for c in 0..3 {
                data[i * 3 + c] = (t[c * n + i] - offset) / scale;
            }
        }
        ImgF { w, h, data }
    }
}

/// 2x3 affine matrix [a, b, c, d, e, f]:  x' = a x + b y + c ; y' = d x + e y + f
pub type Mat = [f32; 6];

pub fn invert(m: &Mat) -> Mat {
    let det = m[0] * m[4] - m[1] * m[3];
    let det = if det.abs() < 1e-12 { 1e-12 } else { det };
    let (a, b, d, e) = (m[4] / det, -m[1] / det, -m[3] / det, m[0] / det);
    [a, b, -(a * m[2] + b * m[5]), d, e, -(d * m[2] + e * m[5])]
}

pub fn apply(m: &Mat, p: [f32; 2]) -> [f32; 2] {
    [m[0] * p[0] + m[1] * p[1] + m[2], m[3] * p[0] + m[4] * p[1] + m[5]]
}

/// Least-squares similarity transform (rotation + uniform scale + translation) mapping src -> dst.
pub fn similarity(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Mat {
    let n = src.len() as f32;
    let (mut sx, mut sy, mut dx, mut dy) = (0.0, 0.0, 0.0, 0.0);
    for (s, d) in src.iter().zip(dst) {
        sx += s[0]; sy += s[1]; dx += d[0]; dy += d[1];
    }
    let (sx, sy, dx, dy) = (sx / n, sy / n, dx / n, dy / n);
    let (mut num_a, mut num_b, mut den) = (0.0, 0.0, 0.0);
    for (s, d) in src.iter().zip(dst) {
        let (px, py, qx, qy) = (s[0] - sx, s[1] - sy, d[0] - dx, d[1] - dy);
        num_a += px * qx + py * qy;
        num_b += px * qy - py * qx;
        den += px * px + py * py;
    }
    let den = den.max(1e-9);
    let (a, b) = (num_a / den, num_b / den);
    [a, -b, dx - (a * sx - b * sy), b, a, dy - (b * sx + a * sy)]
}

#[inline]
fn sample(img: &Img, x: f32, y: f32) -> [f32; 3] {
    // bilinear, border replicate
    let x = x.clamp(0.0, (img.w - 1) as f32);
    let y = y.clamp(0.0, (img.h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: usize, yy: usize, c: usize| img.data[(yy * img.w + xx) * 3 + c] as f32;
    let mut out = [0f32; 3];
    for c in 0..3 {
        let top = p(x0, y0, c) * (1.0 - fx) + p(x1, y0, c) * fx;
        let bot = p(x0, y1, c) * (1.0 - fx) + p(x1, y1, c) * fx;
        out[c] = top * (1.0 - fy) + bot * fy;
    }
    out
}

/// Warp `src` with matrix `m` (src coords -> dst coords) into a dst_w x dst_h float image (0..255).
pub fn warp_affine(src: &Img, m: &Mat, dst_w: usize, dst_h: usize) -> ImgF {
    use rayon::prelude::*;
    let inv = invert(m);
    let mut data = vec![0f32; dst_w * dst_h * 3];
    data.par_chunks_mut(dst_w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..dst_w {
            let s = apply(&inv, [x as f32, y as f32]);
            let px = sample(src, s[0], s[1]);
            row[x * 3..x * 3 + 3].copy_from_slice(&px);
        }
    });
    ImgF { w: dst_w, h: dst_h, data }
}

/// Soft-edged square mask (values 0..1), like the Python upgrade.
pub fn soft_square_mask(size: usize, pad_div: usize, blur_div: usize) -> Vec<f32> {
    let pad = (size / pad_div).max(1);
    let mut m = vec![0f32; size * size];
    for y in pad..size - pad {
        for x in pad..size - pad {
            m[y * size + x] = 1.0;
        }
    }
    let k = (size / blur_div) | 1;
    let m = gaussian_blur(&m, size, size, k);
    m.into_iter().map(|v| ((v - 0.5) * 2.0).clamp(0.0, 1.0)).collect()
}

fn gaussian_blur(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    let sigma = 0.3 * ((k as f32 - 1.0) * 0.5 - 1.0) + 0.8;
    let r = (k / 2) as isize;
    let kern: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = kern.iter().sum();
    let kern: Vec<f32> = kern.iter().map(|v| v / sum).collect();
    let mut tmp = vec![0f32; w * h];
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, kv) in kern.iter().enumerate() {
                let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                acc += src[y * w + xx] * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, kv) in kern.iter().enumerate() {
                let yy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
                acc += tmp[yy * w + x] * kv;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Paste a processed crop (0..255 float, size cw x ch) back into `frame`.
/// `m` maps frame coords -> crop coords; `mask` (cw*ch, 0..1) is multiplied by `strength`.
pub fn paste_back(frame: &mut Img, crop: &ImgF, mask: &[f32], m: &Mat, strength: f32) {
    let inv = invert(m);
    let (cw, ch) = (crop.w as f32, crop.h as f32);
    // bounding box of the crop in frame coords
    let corners = [[0.0, 0.0], [cw, 0.0], [0.0, ch], [cw, ch]].map(|p| apply(&inv, p));
    let x0 = corners.iter().map(|p| p[0]).fold(f32::MAX, f32::min).floor().max(0.0) as usize;
    let y0 = corners.iter().map(|p| p[1]).fold(f32::MAX, f32::min).floor().max(0.0) as usize;
    let x1 = (corners.iter().map(|p| p[0]).fold(f32::MIN, f32::max).ceil() as usize).min(frame.w);
    let y1 = (corners.iter().map(|p| p[1]).fold(f32::MIN, f32::max).ceil() as usize).min(frame.h);
    let cwi = crop.w;
    if y1 <= y0 || x1 <= x0 {
        return;
    }
    use rayon::prelude::*;
    let fw = frame.w;
    frame.data[y0 * fw * 3..y1 * fw * 3].par_chunks_mut(fw * 3).enumerate().for_each(|(ry, row)| {
        let y = y0 + ry;
        for x in x0..x1 {
            let c = apply(m, [x as f32, y as f32]);
            if c[0] < 0.0 || c[1] < 0.0 || c[0] > cw - 1.0 || c[1] > ch - 1.0 {
                continue;
            }
            let (ix, iy) = (c[0].floor() as usize, c[1].floor() as usize);
            let (jx, jy) = ((ix + 1).min(crop.w - 1), (iy + 1).min(crop.h - 1));
            let (fx, fy) = (c[0] - ix as f32, c[1] - iy as f32);
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let a = (mask[iy * cwi + ix] * w00 + mask[iy * cwi + jx] * w10 + mask[jy * cwi + ix] * w01 + mask[jy * cwi + jx] * w11) * strength;
            if a <= 0.0 {
                continue;
            }
            let o = x * 3;
            for k in 0..3 {
                let v = crop.data[(iy * cwi + ix) * 3 + k] * w00
                    + crop.data[(iy * cwi + jx) * 3 + k] * w10
                    + crop.data[(jy * cwi + ix) * 3 + k] * w01
                    + crop.data[(jy * cwi + jx) * 3 + k] * w11;
                let f = row[o + k] as f32;
                row[o + k] = (f * (1.0 - a) + v * a).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn similarity_recovers_transform() {
        let m: Mat = [0.8, -0.6, 10.0, 0.6, 0.8, -5.0];
        let src = [[1.0, 2.0], [30.0, 4.0], [15.0, 20.0], [5.0, 33.0], [28.0, 31.0]];
        let dst: Vec<[f32; 2]> = src.iter().map(|p| apply(&m, *p)).collect();
        let r = similarity(&src, &dst);
        for i in 0..6 {
            assert!((r[i] - m[i]).abs() < 1e-3, "{r:?}");
        }
        let inv = invert(&m);
        let p = apply(&inv, apply(&m, [3.0, 7.0]));
        assert!((p[0] - 3.0).abs() < 1e-4 && (p[1] - 7.0).abs() < 1e-4);
    }
}
