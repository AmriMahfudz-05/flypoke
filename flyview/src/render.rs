//! Renderer braille: 2x4 piksel per sel terminal, z-buffer, kamera zoom/pan/orbit.

use crate::mesh::{face_normal, Mesh};
use crate::sprite::Sprite;

pub const RAMP_LEN: usize = 22;
pub const C_GRID: u16 = 22;
pub const C_EYE: u16 = 27;
pub const C_SUGAR: u16 = 29;
pub const C_BITTER: u16 = 30;
pub const C_PROB: u16 = 31;
pub const C_TEXT: u16 = 32;
pub const C_TITLE: u16 = 33;
pub const C_TONGUE: u16 = 43;
pub const C_GRASS1: u16 = 46;
pub const C_GRASS2: u16 = 47;
pub const C_GRASS3: u16 = 48;
pub const C_DIRT: u16 = 49;
pub const C_STONE: u16 = 50;
pub const C_HUNGER: u16 = 52;

const RAMP: [(u8, u8, u8); RAMP_LEN] = [
    (48, 48, 48), (0, 0, 95), (0, 0, 135), (0, 0, 175), (0, 0, 215), (0, 95, 215),
    (0, 135, 255), (0, 175, 255), (0, 215, 255), (0, 255, 215), (0, 255, 0),
    (95, 255, 0), (135, 255, 0), (175, 255, 0), (215, 255, 0), (255, 255, 0),
    (255, 215, 0), (255, 175, 0), (255, 135, 0), (255, 95, 0), (255, 0, 0),
    (255, 255, 255),
];
const FIXED: [(u8, u8, u8); 31] = [
    (68, 68, 68), (88, 88, 88), (215, 135, 0), (135, 95, 0), (128, 128, 128),
    (255, 0, 0), (175, 95, 0), (0, 255, 0), (255, 0, 0), (255, 135, 255),
    (188, 188, 188), (95, 215, 255), (255, 0, 255),
    (110, 70, 30), (35, 140, 50), (20, 90, 35), (30, 100, 40), (60, 160, 60),
    (150, 210, 120), (240, 240, 240), (10, 10, 10), (255, 100, 150),
    (255, 255, 255), (120, 120, 120),
    (58, 148, 58), (48, 128, 50), (70, 160, 66), (120, 85, 50), (130, 130, 130),
    (255, 215, 60), (255, 200, 40),
];

pub fn rgb(idx: u16) -> (u8, u8, u8) {
    let i = idx as usize;
    if i < RAMP_LEN { RAMP[i] } else { FIXED[(i - RAMP_LEN).min(FIXED.len() - 1)] }
}

/// Indeks palet terdekat untuk warna RGB (dipakai blit sprite braille).
pub fn nearest_palette(r: u8, g: u8, b: u8) -> u16 {
    let mut best = 0u16;
    let mut bd = i32::MAX;
    for i in 0..(RAMP_LEN + FIXED.len()) as u16 {
        let (pr, pg, pb) = rgb(i);
        let d = (pr as i32 - r as i32).pow(2) + (pg as i32 - g as i32).pow(2) + (pb as i32 - b as i32).pow(2);
        if d < bd { bd = d; best = i; }
    }
    best
}

/// Hz -> indeks warna RAMP (sqrt agar rentang lebar terlihat).
pub fn rate_color(rate: f32) -> u16 {
    let frac = (rate / 150.0).clamp(0.0, 1.0).sqrt();
    (frac * (RAMP_LEN - 1) as f32) as u16
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PovMode {
    ThirdPerson,
    FlyFpv,
    FrogFpv,
}

#[derive(Clone)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan_x: f32,   // piksel braille
    pub pan_y: f32,
    pub origin: [f32; 3], // titik dunia yang dipusatkan (follow) / posisi mata FPV
    pub persp: bool,      // true = proyeksi perspektif First-Person POV
}

impl Camera {
    pub fn new(yaw: f32, pitch: f32, zoom: f32) -> Self {
        Self { yaw, pitch, zoom, pan_x: 0.0, pan_y: 0.0, origin: [0.0; 3], persp: false }
    }

    /// Proyeksikan titik 3D ke layar (ortografik untuk 3rd-person/otak, perspektif untuk 1st-person POV).
    pub fn project_3d(&self, p: [f32; 3], w: f32, h: f32, fit: f32, cw: f32, ch: f32) -> Option<(f32, f32, f32)> {
        let (cy, sy) = (self.yaw.cos(), self.yaw.sin());
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        let (x0, y0, z0) = (p[0] - self.origin[0], p[1] - self.origin[1], p[2] - self.origin[2]);
        let x = x0 * cy + z0 * sy;
        let z1 = -x0 * sy + z0 * cy;
        let y = y0 * cp - z1 * sp;
        let z = y0 * sp + z1 * cp;
        let cx = w / 2.0 + self.pan_x * cw / 2.0;
        let cyx = h / 2.0 + self.pan_y * ch / 4.0;
        if self.persp {
            let depth = -z;
            if depth < 0.25 { return None; }
            let focal = w.min(h) * 0.65 * self.zoom;
            let s = focal / depth;
            Some((cx + x * s, cyx - y * s, z))
        } else {
            let s = w.min(h) * fit * self.zoom;
            Some((cx + x * s, cyx - y * s, z))
        }
    }
}

const DOT_W: [[u16; 2]; 4] = [[1, 8], [2, 16], [4, 32], [64, 128]];

/// Abstraksi kanvas: braille (teks) atau framebuffer raster 32-bit.
pub trait Canvas {
    fn clear(&mut self);
    fn points(&mut self, pts: &[f32], colors: &[u16], cam: &Camera, fit: f32, bias: f32);
    fn mesh(&mut self, m: &Mesh, cam: &Camera, fit: f32, bias: f32);
    fn sprite(&mut self, spr: &Sprite, cx: f32, cy: f32, scale: f32, z: f32, write_z: bool);
    fn project(&self, p: [f32; 3], cam: &Camera, fit: f32) -> (f32, f32, f32);
    fn pixels_per_unit(&self, cam: &Camera, fit: f32) -> f32;
}

/// Target piksel untuk rasterizer triangle (framebuffer 32-bit atau dot braille).
pub trait PixelTarget {
    fn dims(&self) -> (usize, usize);
    fn put(&mut self, x: usize, y: usize, z: f32, color: u16, shade: f32);
}

/// Rasterizer triangle terisi: z-buffer, double-sided, flat shading per wajah.
pub fn rasterize_mesh<T: PixelTarget>(tgt: &mut T, m: &Mesh, cam: &Camera, fit: f32, bias: f32, cw: f32, ch: f32) {
    let (w, h) = tgt.dims();
    if w == 0 || h == 0 { return; }
    let mut sv: Vec<Option<[f32; 3]>> = Vec::with_capacity(m.verts.len());
    for p in &m.verts {
        sv.push(cam.project_3d(*p, w as f32, h as f32, fit, cw, ch).map(|(sx, sy, z)| [sx, sy, z + bias]));
    }
    let light = [0.4f32, 0.85, 0.4];
    for (ti, t) in m.tris.iter().enumerate() {
        let (Some(a), Some(b), Some(c)) = (sv[t[0] as usize], sv[t[1] as usize], sv[t[2] as usize]) else { continue; };
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-6 { continue; }
        let minx = (a[0].min(b[0]).min(c[0]).floor().max(0.0)) as i64;
        let maxx = (a[0].max(b[0]).max(c[0]).ceil().min(w as f32 - 1.0)) as i64;
        let miny = (a[1].min(b[1]).min(c[1]).floor().max(0.0)) as i64;
        let maxy = (a[1].max(b[1]).max(c[1]).ceil().min(h as f32 - 1.0)) as i64;
        if minx > maxx || miny > maxy { continue; }
        let n = face_normal(m.verts[t[0] as usize], m.verts[t[1] as usize], m.verts[t[2] as usize]);
        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let dot = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / nl;
        let shade = 0.55 + 0.45 * dot.abs();
        let col = m.colors[ti];
        let inv = 1.0 / area;
        for py in miny..=maxy {
            let pyf = py as f32 + 0.5;
            for px in minx..=maxx {
                let pxf = px as f32 + 0.5;
                let wa = ((c[0] - b[0]) * (pyf - b[1]) - (c[1] - b[1]) * (pxf - b[0])) * inv;
                let wb = ((a[0] - c[0]) * (pyf - c[1]) - (a[1] - c[1]) * (pxf - c[0])) * inv;
                let wc = 1.0 - wa - wb;
                if (wa < 0.0 || wb < 0.0 || wc < 0.0) && (wa > 0.0 || wb > 0.0 || wc > 0.0) { continue; }
                let z = wa * a[2] + wb * b[2] + wc * c[2];
                tgt.put(px as usize, py as usize, z, col, shade);
            }
        }
    }
}

pub struct Braille {
    pub w: usize,
    pub h: usize,
    pw: usize,
    ph: usize,
    z: Vec<f32>,
    c: Vec<u16>,
    scratch: Vec<(u32, f32, u16)>,
}

impl Braille {
    pub fn new(w: usize, h: usize) -> Self {
        let (w, h) = (w.max(4), h.max(4));
        let (pw, ph) = (w * 2, h * 4);
        Self { w, h, pw, ph, z: vec![-1e9; pw * ph], c: vec![0; pw * ph], scratch: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.z.fill(-1e9);
    }

    /// Set satu piksel braille langsung (untuk chart).
    pub fn pixel(&mut self, x: i32, y: i32, color: u16) {
        if x >= 0 && x < self.pw as i32 && y >= 0 && y < self.ph as i32 {
            let idx = y as usize * self.pw + x as usize;
            self.z[idx] = 0.0;
            self.c[idx] = color;
        }
    }

    fn transform(&self, p: [f32; 3], cam: &Camera, fit: f32) -> (f32, f32, f32) {
        cam.project_3d(p, self.pw as f32, self.ph as f32, fit, 2.0, 4.0)
            .unwrap_or((-1e6, -1e6, -1e9))
    }

    /// Proyeksikan titik (flat xyz) dengan kamera; z-buffer menentukan oklusi.
    pub fn points(&mut self, pts: &[f32], colors: &[u16], cam: &Camera, fit: f32, bias: f32) {
        self.scratch.clear();
        for (i, p) in pts.chunks_exact(3).enumerate() {
            let (px, py, z) = self.transform([p[0], p[1], p[2]], cam, fit);
            let (px, py) = (px as i64, py as i64);
            if px >= 0 && px < self.pw as i64 && py >= 0 && py < self.ph as i64 {
                self.scratch.push(((py as usize * self.pw + px as usize) as u32, z + bias, colors[i]));
            }
        }
        self.scratch.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        for &(idx, z, c) in &self.scratch {
            let idx = idx as usize;
            self.z[idx] = z;
            self.c[idx] = c;
        }
    }



    /// -> sel braille + warna per sel (warna piksel terdekat).
    pub fn render(&self, chars: &mut [u32], colors: &mut [u16], lit: &mut [bool]) {
        for cell in 0..self.w * self.h {
            let cx = cell % self.w;
            let cy = cell / self.w;
            let mut bits: u16 = 0;
            let mut best_z = -1e9;
            let mut best_c = 0u16;
            for r in 0..4 {
                for k in 0..2 {
                    let idx = (cy * 4 + r) * self.pw + cx * 2 + k;
                    if self.z[idx] > -1e8 {
                        bits |= DOT_W[r][k];
                        if self.z[idx] > best_z {
                            best_z = self.z[idx];
                            best_c = self.c[idx];
                        }
                    }
                }
            }
            chars[cell] = 0x2800 + bits as u32;
            colors[cell] = best_c;
            lit[cell] = bits > 0;
        }
    }
}

impl Canvas for Braille {
    fn clear(&mut self) { Braille::clear(self) }
    fn points(&mut self, pts: &[f32], colors: &[u16], cam: &Camera, fit: f32, bias: f32) {
        Braille::points(self, pts, colors, cam, fit, bias)
    }
    fn mesh(&mut self, m: &Mesh, cam: &Camera, fit: f32, bias: f32) {
        rasterize_mesh(self, m, cam, fit, bias, 2.0, 4.0);
    }
    fn sprite(&mut self, spr: &Sprite, cx: f32, cy: f32, scale: f32, z: f32, write_z: bool) {
        if scale <= 0.0 || !write_z { return; }
        let sw = spr.w as f32 * scale;
        let sh = spr.h as f32 * scale;
        let (ox, oy) = (cx - sw / 2.0, cy - sh / 2.0);
        let x0 = ox.floor().max(0.0) as i64;
        let y0 = oy.floor().max(0.0) as i64;
        let x1 = (ox + sw).ceil().min(self.pw as f32) as i64;
        let y1 = (oy + sh).ceil().min(self.ph as f32) as i64;
        for dy in y0..y1 {
            for dx in x0..x1 {
                let sx = ((dx as f32 - ox) / scale).floor() as i64;
                let sy = ((dy as f32 - oy) / scale).floor() as i64;
                if sx < 0 || sx >= spr.w as i64 || sy < 0 || sy >= spr.h as i64 { continue; }
                let si = (sy as usize * spr.w + sx as usize) * 4;
                if spr.px[si + 3] == 0 { continue; }
                let idx = dy as usize * self.pw + dx as usize;
                if z > self.z[idx] {
                    self.z[idx] = z;
                    self.c[idx] = nearest_palette(spr.px[si], spr.px[si + 1], spr.px[si + 2]);
                }
            }
        }
    }
    fn project(&self, p: [f32; 3], cam: &Camera, fit: f32) -> (f32, f32, f32) {
        self.transform(p, cam, fit)
    }
    fn pixels_per_unit(&self, cam: &Camera, fit: f32) -> f32 {
        let f = if cam.persp { 0.65 } else { fit };
        self.pw.min(self.ph) as f32 * f * cam.zoom
    }
}

impl PixelTarget for Braille {
    fn dims(&self) -> (usize, usize) { (self.pw, self.ph) }
    fn put(&mut self, x: usize, y: usize, z: f32, color: u16, _shade: f32) {
        let idx = y * self.pw + x;
        if z > self.z[idx] {
            self.z[idx] = z;
            self.c[idx] = color;
        }
    }
}

/// Layar teks berwarna: sel = (char, indeks palet); serialisasi ke ANSI truecolor.
pub struct Screen {
    pub w: usize,
    pub h: usize,
    ch: Vec<u32>,
    co: Vec<u16>,
}

impl Screen {
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, ch: vec![b' ' as u32; w * h], co: vec![C_TEXT; w * h] }
    }

    pub fn put_text(&mut self, x: usize, y: usize, s: &str, color: u16) {
        if y >= self.h { return; }
        for (i, c) in s.chars().enumerate() {
            let x = x + i;
            if x >= self.w { break; }
            let idx = y * self.w + x;
            self.ch[idx] = c as u32;
            self.co[idx] = color;
        }
    }

    pub fn blit(&mut self, ox: usize, oy: usize, w: usize, h: usize,
                chars: &[u32], colors: &[u16], lit: &[bool]) {
        for y in 0..h {
            let ty = oy + y;
            if ty >= self.h { break; }
            for x in 0..w {
                let tx = ox + x;
                if tx >= self.w { break; }
                let s = y * w + x;
                if lit[s] {
                    let t = ty * self.w + tx;
                    self.ch[t] = chars[s];
                    self.co[t] = colors[s];
                }
            }
        }
    }

    pub fn to_ansi(&self) -> String {
        let mut out = String::with_capacity(self.w * self.h * 4);
        out.push_str("\x1b[H\x1b[0m");
        let mut cur = u16::MAX;
        for y in 0..self.h {
            for x in 0..self.w {
                let idx = y * self.w + x;
                let c = self.ch[idx];
                let col = if c == b' ' as u32 { C_TEXT } else { self.co[idx] };
                if col != cur {
                    let (r, g, b) = rgb(col);
                    out.push_str(&format!("\x1b[38;2;{r};{g};{b}m"));
                    cur = col;
                }
                out.push(char::from_u32(c).unwrap_or(' '));
            }
            out.push_str("\x1b[0m");
            if y + 1 < self.h { out.push_str("\r\n"); }
            cur = u16::MAX;
        }
        out
    }
}
