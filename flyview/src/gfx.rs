//! Grafik raster 32-bit: framebuffer RGBA + rasterizer 3D (z-buffer per piksel),
//! encoder PNG, dan transmisi protokol grafik kitty.

use crate::mesh::Mesh;
use crate::render::{rasterize_mesh, rgb, Camera, Canvas, PixelTarget};
use crate::sprite::Sprite;
use std::io::Write;

pub struct Framebuffer {
    pub w: usize,
    pub h: usize,
    px: Vec<u8>, // RGB24 (alpha implisit 255)
    z: Vec<f32>,
    cw: f32, // piksel per sel terminal (untuk konversi pan kamera)
    ch: f32,
}

impl Framebuffer {
    pub fn new(w: usize, h: usize, cw: f32, ch: f32) -> Self {
        let (w, h) = (w.max(8), h.max(8));
        Self { w, h, px: vec![0; w * h * 3], z: vec![-1e9; w * h], cw, ch }
    }

    fn splat(&mut self, x: i64, y: i64, z: f32, r: i64, col: (u8, u8, u8)) {
        for dy in -r..=r {
            for dx in -r..=r {
                let (px, py) = (x + dx, y + dy);
                if px >= 0 && px < self.w as i64 && py >= 0 && py < self.h as i64 {
                    let idx = py as usize * self.w + px as usize;
                    if z > self.z[idx] {
                        self.z[idx] = z;
                        self.px[idx * 3] = col.0;
                        self.px[idx * 3 + 1] = col.1;
                        self.px[idx * 3 + 2] = col.2;
                    }
                }
            }
        }
    }

    fn draw(&mut self, pts: &[f32], colors: &[u16], cam: &Camera, fit: f32, bias: f32, r: i64) {
        for (i, p) in pts.chunks_exact(3).enumerate() {
            if let Some((px, py, z)) = cam.project_3d([p[0], p[1], p[2]], self.w as f32, self.h as f32, fit, self.cw, self.ch) {
                let (px, py) = (px as i64, py as i64);
                if px >= -r && px < self.w as i64 + r && py >= -r && py < self.h as i64 + r {
                    self.splat(px, py, z + bias, r, rgb(colors[i]));
                }
            }
        }
    }

    /// Encode PNG (RGB8) dengan kompresi zlib.
    pub fn to_png(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(self.h * (1 + self.w * 3));
        for y in 0..self.h {
            raw.push(0u8); // filter none
            raw.extend_from_slice(&self.px[y * self.w * 3..(y + 1) * self.w * 3]);
        }
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(&raw).unwrap();
        let idat = enc.finish().unwrap();

        let mut out = Vec::with_capacity(idat.len() + 64);
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &idat);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Proyeksi titik dunia ke koordinat piksel layar + kedalaman.
    pub fn project_point(&self, p: [f32; 3], cam: &Camera, fit: f32) -> (f32, f32, f32) {
        cam.project_3d(p, self.w as f32, self.h as f32, fit, self.cw, self.ch)
            .unwrap_or((-1e6, -1e6, -1e9))
    }

    /// Blit sprite pixel-art (nearest-neighbor) di layar; write_z=false untuk bayangan.
    pub fn blit_sprite(&mut self, spr: &Sprite, cx: f32, cy: f32, scale: f32, z: f32, write_z: bool) {
        if scale <= 0.0 { return; }
        let sw = spr.w as f32 * scale;
        let sh = spr.h as f32 * scale;
        let (ox, oy) = (cx - sw / 2.0, cy - sh / 2.0);
        let x0 = ox.floor().max(0.0) as i64;
        let y0 = oy.floor().max(0.0) as i64;
        let x1 = (ox + sw).ceil().min(self.w as f32) as i64;
        let y1 = (oy + sh).ceil().min(self.h as f32) as i64;
        for dy in y0..y1 {
            for dx in x0..x1 {
                let sx = ((dx as f32 - ox) / scale).floor() as i64;
                let sy = ((dy as f32 - oy) / scale).floor() as i64;
                if sx < 0 || sx >= spr.w as i64 || sy < 0 || sy >= spr.h as i64 { continue; }
                let si = (sy as usize * spr.w + sx as usize) * 4;
                let a = spr.px[si + 3];
                if a == 0 { continue; }
                let idx = dy as usize * self.w + dx as usize;
                if write_z {
                    if z <= self.z[idx] { continue; }
                    self.z[idx] = z;
                    self.px[idx * 3] = spr.px[si];
                    self.px[idx * 3 + 1] = spr.px[si + 1];
                    self.px[idx * 3 + 2] = spr.px[si + 2];
                } else {
                    let af = a as f32 / 255.0;
                    for k in 0..3 {
                        self.px[idx * 3 + k] = (spr.px[si + k] as f32 * af
                            + self.px[idx * 3 + k] as f32 * (1.0 - af)) as u8;
                    }
                }
            }
        }
    }
}

impl Canvas for Framebuffer {
    fn clear(&mut self) {
        self.px.fill(0);
        self.z.fill(-1e9);
    }
    fn points(&mut self, pts: &[f32], colors: &[u16], cam: &Camera, fit: f32, bias: f32) {
        self.draw(pts, colors, cam, fit, bias, 1);
    }
    fn mesh(&mut self, m: &Mesh, cam: &Camera, fit: f32, bias: f32) {
        rasterize_mesh(self, m, cam, fit, bias, self.cw, self.ch);
    }
    fn sprite(&mut self, spr: &Sprite, cx: f32, cy: f32, scale: f32, z: f32, write_z: bool) {
        self.blit_sprite(spr, cx, cy, scale, z, write_z);
    }
    fn project(&self, p: [f32; 3], cam: &Camera, fit: f32) -> (f32, f32, f32) {
        self.project_point(p, cam, fit)
    }
    fn pixels_per_unit(&self, cam: &Camera, fit: f32) -> f32 {
        let f = if cam.persp { 0.65 } else { fit };
        self.w.min(self.h) as f32 * f * cam.zoom
    }
}

impl PixelTarget for Framebuffer {
    fn dims(&self) -> (usize, usize) { (self.w, self.h) }
    fn put(&mut self, x: usize, y: usize, z: f32, color: u16, shade: f32) {
        let idx = y * self.w + x;
        if z > self.z[idx] {
            self.z[idx] = z;
            let (r, g, b) = rgb(color);
            self.px[idx * 3] = (r as f32 * shade) as u8;
            self.px[idx * 3 + 1] = (g as f32 * shade) as u8;
            self.px[idx * 3 + 2] = (b as f32 * shade) as u8;
        }
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    c ^ 0xFFFF_FFFF
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for c in data.chunks(3) {
        let b0 = c[0] as u32;
        let b1 = c.get(1).copied().unwrap_or(0) as u32;
        let b2 = c.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    out
}

/// Transmisi gambar kitty: tampilkan PNG pada posisi kursor, ukuran cols×rows sel.
pub fn kitty_image(png: &[u8], id: u32, cols: usize, rows: usize) -> Vec<u8> {
    let b64 = base64(png);
    let bytes = b64.as_bytes();
    let chunks: Vec<&[u8]> = bytes.chunks(4096).collect();
    let n = chunks.len();
    let mut out = Vec::with_capacity(b64.len() + n * 40);
    for (i, c) in chunks.iter().enumerate() {
        let more = if i + 1 < n { 1 } else { 0 };
        if i == 0 {
            out.extend_from_slice(
                format!("\x1b_Ga=T,f=100,i={id},p=1,q=2,c={cols},r={rows},m={more};").as_bytes());
        } else {
            out.extend_from_slice(format!("\x1b_Gm={more};").as_bytes());
        }
        out.extend_from_slice(c);
        out.extend_from_slice(b"\x1b\\");
    }
    out
}

pub fn kitty_delete(ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    for id in ids {
        out.extend_from_slice(format!("\x1b_Ga=d,d=i,i={id},q=2\x1b\\").as_bytes());
    }
    out
}
