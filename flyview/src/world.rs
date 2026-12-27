//! Dunia voxel ala Minecraft: chunk 16x16, terrain noise deterministik.
//! Ground dirender sebagai mesh terisi; pohon & makanan jadi posisi sprite
//! (billboard pixel-art 2.5D). Chunk di-stream mengikuti lalat.

use crate::mesh::Mesh;
use crate::render::{Camera, Canvas, C_DIRT, C_GRASS1, C_GRASS2, C_GRASS3, C_STONE};
use std::collections::HashMap;

pub const CHUNK: i32 = 16;
pub const VIEW_CHUNKS: i32 = 3;

fn hash2i(x: i32, z: i32) -> u32 {
    let mut h = (x as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (z as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D049BB133111EB);
    (h ^ (h >> 31)) as u32
}

fn vnoise(x: f32, z: f32) -> f32 {
    let (xi, zi) = (x.floor() as i32, z.floor() as i32);
    let (fx, fz) = (x - xi as f32, z - zi as f32);
    let (sx, sz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let c = |dx: i32, dz: i32| (hash2i(xi + dx, zi + dz) & 0xFFFF) as f32 / 65535.0;
    let a = c(0, 0) + (c(1, 0) - c(0, 0)) * sx;
    let b = c(0, 1) + (c(1, 1) - c(0, 1)) * sx;
    a + (b - a) * sz
}

/// Tinggi permukaan tanah (blok) pada koordinat blok dunia.
pub fn terrain_h(x: i32, z: i32) -> i32 {
    let n = vnoise(x as f32 / 24.0, z as f32 / 24.0) * 0.7
        + vnoise(x as f32 / 9.0 + 100.0, z as f32 / 9.0 + 100.0) * 0.3;
    ((n * 4.99).floor() as i32).clamp(0, 4)
}

pub struct Food {
    pub pos: [f32; 3],
    pub eaten: bool,
}

pub struct Chunk {
    mesh: Mesh,               // ground saja
    pub trees: Vec<[f32; 3]>, // posisi pohon (untuk sprite)
    pub food: Vec<Food>,
}

pub struct World {
    pub chunks: HashMap<(i32, i32), Chunk>,
    pub density: usize,
}

fn gen_food(cx: i32, cz: i32, density: usize) -> Vec<Food> {
    let mut out = Vec::new();
    for k in 0..density {
        let h = hash2i(cx * 31 + k as i32 * 7 + 3, cz * 17 + k as i32 * 13 + 5);
        let lx = (h % 16) as i32;
        let lz = ((h >> 8) % 16) as i32;
        let (wx, wz) = (cx * CHUNK + lx, cz * CHUNK + lz);
        let y = terrain_h(wx, wz) as f32;
        let pos = [wx as f32 + 0.5, y, wz as f32 + 0.5];
        out.push(Food { pos, eaten: false });
    }
    out
}

fn gen_chunk(cx: i32, cz: i32, density: usize) -> Chunk {
    let mut mesh = Mesh::new();
    let mut trees = Vec::new();
    for lx in 0..CHUNK {
        for lz in 0..CHUNK {
            let (wx, wz) = (cx * CHUNK + lx, cz * CHUNK + lz);
            let h = terrain_h(wx, wz);
            let top = h as f32;
            let hv = hash2i(wx, wz);
            let grass = match hv % 3 { 0 => C_GRASS1, 1 => C_GRASS2, _ => C_GRASS3 };
            let topc = if h == 4 { C_STONE } else { grass };
            let (x, z) = (wx as f32, wz as f32);
            mesh.quad([x, top, z], [x + 1.0, top, z], [x + 1.0, top, z + 1.0], [x, top, z + 1.0], topc);
            for (dx, dz) in [(1i32, 0i32), (-1, 0), (0, 1), (0, -1)] {
                let hn = terrain_h(wx + dx, wz + dz) as f32;
                if hn < top {
                    let (ax, az, bx, bz) = match (dx, dz) {
                        (1, _) => (x + 1.0, z, x + 1.0, z + 1.0),
                        (-1, _) => (x, z + 1.0, x, z),
                        (_, 1) => (x + 1.0, z + 1.0, x, z + 1.0),
                        _ => (x, z, x + 1.0, z),
                    };
                    mesh.quad([ax, hn, az], [bx, hn, bz], [bx, top, bz], [ax, top, az], C_DIRT);
                }
            }
            if hv % 100 < 2 {
                trees.push([x + 0.5, top, z + 0.5]);
            }
        }
    }
    Chunk { mesh, trees, food: gen_food(cx, cz, density) }
}

impl World {
    pub fn new(density: usize) -> Self {
        Self { chunks: HashMap::new(), density }
    }

    pub fn ground_y(&self, x: f32, z: f32) -> f32 {
        terrain_h(x.floor() as i32, z.floor() as i32) as f32
    }

    pub fn update(&mut self, fly: [f32; 3]) {
        let (ccx, ccz) = ((fly[0] / CHUNK as f32).floor() as i32,
                          (fly[2] / CHUNK as f32).floor() as i32);
        for dx in -VIEW_CHUNKS..=VIEW_CHUNKS {
            for dz in -VIEW_CHUNKS..=VIEW_CHUNKS {
                let key = (ccx + dx, ccz + dz);
                self.chunks.entry(key).or_insert_with(|| gen_chunk(key.0, key.1, self.density));
            }
        }
        self.chunks.retain(|&(x, z), _| (x - ccx).abs() <= VIEW_CHUNKS + 1 && (z - ccz).abs() <= VIEW_CHUNKS + 1);
    }

    pub fn set_density(&mut self, d: usize) {
        self.density = d.min(12);
        for (&(cx, cz), ch) in &mut self.chunks {
            ch.food = gen_food(cx, cz, self.density);
        }
    }

    /// Render ground saja (mesh terisi). Pohon/makanan dirender sebagai sprite.
    pub fn render_ground(&self, cv: &mut impl Canvas, cam: &Camera, fit: f32) {
        for ch in self.chunks.values() {
            cv.mesh(&ch.mesh, cam, fit, 0.0);
        }
    }

    pub fn nearest_food(&self, pos: [f32; 3], radius: f32) -> Option<((i32, i32), usize, f32)> {
        let mut best: Option<((i32, i32), usize, f32)> = None;
        for (&key, ch) in &self.chunks {
            for (i, f) in ch.food.iter().enumerate() {
                if f.eaten { continue; }
                let d = ((f.pos[0] - pos[0]).powi(2) + (f.pos[2] - pos[2]).powi(2)).sqrt();
                if d < radius && best.map_or(true, |(_, _, bd)| d < bd) {
                    best = Some((key, i, d));
                }
            }
        }
        best
    }

    /// Cari makanan terdekat yang berada di dalam sudut penglihatan (FOV) pengamat.
    pub fn nearest_food_in_fov(&self, pos: [f32; 3], heading: f32, radius: f32, half_fov: f32) -> Option<((i32, i32), usize, f32)> {
        let mut best: Option<((i32, i32), usize, f32)> = None;
        for (&key, ch) in &self.chunks {
            for (i, f) in ch.food.iter().enumerate() {
                if f.eaten { continue; }
                let dx = f.pos[0] - pos[0];
                let dz = f.pos[2] - pos[2];
                let d = (dx * dx + dz * dz).sqrt();
                if d >= radius { continue; }
                if d > 1e-4 {
                    let ang = (-dz).atan2(dx);
                    let mut diff = ang - heading;
                    while diff > std::f32::consts::PI { diff -= std::f32::consts::TAU; }
                    while diff < -std::f32::consts::PI { diff += std::f32::consts::TAU; }
                    if diff.abs() > half_fov { continue; }
                }
                if best.map_or(true, |(_, _, bd)| d < bd) {
                    best = Some((key, i, d));
                }
            }
        }
        best
    }

    pub fn eat(&mut self, key: (i32, i32), idx: usize) {
        if let Some(ch) = self.chunks.get_mut(&key) {
            if let Some(f) = ch.food.get_mut(idx) {
                f.eaten = true;
            }
        }
    }

    pub fn food_count(&self) -> usize {
        self.chunks.values().map(|ch| ch.food.iter().filter(|f| !f.eaten).count()).sum()
    }
}
