//! Dunia 3D: dunia chunk voxel, lalat otonom + lapar, katak pemburu.

use crate::brain::{Motor, SensoryIn};
use crate::data::{load_brain_volume, BrainVolume, N_NEURONS};
use crate::render::{rate_color, Camera, Canvas, PovMode, C_EYE, C_GRID, C_HUNGER, C_TITLE, C_TONGUE};
use crate::world::World;
use crate::sprite::{Sprite, Sprites};
use std::path::Path;
use std::f32::consts::{PI, TAU};

pub const MN9_CAP: f32 = 40.0;
pub const CATCH_DIST: f32 = 0.75;
pub const TONGUE_DIST: f32 = 1.8;
pub const HUNGER_SECS: f32 = 300.0; // 5 menit tanpa makan -> mati
pub const FROG_HUNGER_SECS: f32 = 90.0; // katak: kenyang -> lapar lagi dalam ~90 detik
pub const WORLD_FIT: f32 = 0.03;

// Belajar asosiasi (conditioning): makan = appetitive, ancaman = aversive.
pub const ODOR_RADIUS: f32 = 12.0;
pub const THREAT_CUE_RADIUS: f32 = 9.0;
// Sudut penglihatan nyata (Field of View / FOV):
// - Lalat (mata majemuk): 280° horizontal (±140°, titik buta belakang 80°), binokular depan 30° (±15°).
// - Katak (mata lateral-dorsal): 240° perifer (±120°, titik buta belakang 120°), binokular sergap depan 70° (±35°).
pub const FLY_FOV_HALF: f32 = 140.0 * PI / 180.0;
pub const FLY_BINOC_HALF: f32 = 15.0 * PI / 180.0;
pub const FROG_FOV_HALF: f32 = 120.0 * PI / 180.0;
pub const FROG_BINOC_HALF: f32 = 35.0 * PI / 180.0;
// belajar kini via plastisitas sinaptik mushroom body (KC->MBON), bukan asosiasi perilaku
pub const ASSOC_THRESH: f32 = 0.15;

/// Mode perilaku terbang lalat (ethogram).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum FlyMode { Perched, Flying, Grooming }

pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed) }
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    pub fn range(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.unit() }
}

pub fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Sudut horizontal relatif target terhadap arah hadap pengamat (-PI..PI).
pub fn rel_angle(obs: [f32; 3], heading: f32, target: [f32; 3]) -> f32 {
    let dx = target[0] - obs[0];
    let dz = target[2] - obs[2];
    if dx * dx + dz * dz < 1e-8 { return 0.0; }
    let ang = (-dz).atan2(dx);
    let mut diff = ang - heading;
    while diff > PI { diff -= TAU; }
    while diff < -PI { diff += TAU; }
    diff
}

/// Cek apakah target berada dalam jarak & kerucut sudut penglihatan (FOV) pengamat.
pub fn in_fov(obs: [f32; 3], heading: f32, target: [f32; 3], max_dist: f32, half_fov: f32) -> bool {
    let d = dist3(obs, target);
    d <= max_dist && rel_angle(obs, heading, target).abs() <= half_fov
}

/// Drive proyeksi visual mata [kiri, kanan] (0..1) dari sudut relatif & zona binokular.
pub fn stereo_drive(obs: [f32; 3], heading: f32, target: [f32; 3], max_dist: f32, half_fov: f32, binoc_half: f32) -> (f32, f32) {
    let d = dist3(obs, target);
    if d > max_dist { return (0.0, 0.0); }
    let rel = rel_angle(obs, heading, target);
    if rel.abs() > half_fov { return (0.0, 0.0); }
    let prox = (1.0 - d / max_dist * 0.6).clamp(0.25, 1.0);
    if rel.abs() <= binoc_half {
        (prox, prox)
    } else if rel > 0.0 {
        (prox, prox * 0.2)
    } else {
        (prox * 0.2, prox)
    }
}

fn fov_ray(out: &mut Vec<f32>, pos: [f32; 3], heading: f32, off: f32, len: f32) {
    let a = heading + off;
    let end = [pos[0] + a.cos() * len, pos[1], pos[2] - a.sin() * len];
    segment(out, pos, end, 10);
}

/// Arah sprite (0 depan, 1 belakang, 2 samping) + flip kiri, dari heading vs kamera.
fn facing_dir(heading: f32, yaw: f32) -> (usize, bool) {
    let (fx, fz) = (heading.cos(), -heading.sin());
    let sx = fx * yaw.cos() + fz * yaw.sin();
    let dp = -fx * yaw.sin() + fz * yaw.cos();
    if sx.abs() > dp.abs() {
        (2, sx < 0.0)
    } else if dp > 0.0 {
        (1, false)
    } else {
        (0, false)
    }
}

fn segment(out: &mut Vec<f32>, a: [f32; 3], b: [f32; 3], n: usize) {
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        for ax in 0..3 {
            out.push(a[ax] * (1.0 - t) + b[ax] * t);
        }
    }
}



pub struct Frog {
    pub pos: [f32; 3],
    from: [f32; 3],
    to: [f32; 3],
    from_g: f32,
    to_g: f32,
    hop_t: f32,
    hop_dur: f32,
    hop_h: f32,
    pub tongue_t: f32,
    pub heading: f32,
    ground_t: f32,
    pub hunger: f32,   // 0 kenyang .. 1 lapar (mengatur motivasi berburu)
    pub missed_t: f32, // sisa sinyal gagal sergap -> punishment PPL1 di otak katak
    rest_target: f32,  // jeda antar-lompatan (variabel, ambush)
    seed: u64,         // PRNG per-katak untuk pola tak terduga
}

impl Frog {
    pub fn new(pos: [f32; 3]) -> Self {
        let seed = (pos[0].to_bits() as u64).wrapping_mul(0x9E3779B97F4A7C15)
            ^ (pos[2].to_bits() as u64).wrapping_mul(0xC2B2AE3D27D4EB4F) | 1;
        let heading = if pos[0].abs() + pos[2].abs() > 1e-4 { pos[2].atan2(-pos[0]) } else { 0.0 };
        Self { pos, from: pos, to: pos, from_g: pos[1], to_g: pos[1],
               hop_t: 0.0, hop_dur: 0.55, hop_h: 0.5, tongue_t: 0.0, heading, ground_t: 0.0,
               hunger: 0.45, missed_t: 0.0, rest_target: 0.3, seed }
    }

    /// Jarak deteksi visual lalat terhadap katak: katak diam di tanah berkamuflase (Ambush Stealth).
    pub fn fly_detect_radius(&self, ambush_assoc: f32, fly_vigilance: f32) -> f32 {
        if self.airborne() || self.tongue_t > 0.0 {
            (6.0 - 1.2 * ambush_assoc + 2.8 * fly_vigilance).clamp(4.0, 9.0)
        } else {
            // Kamuflase katak diam (3.2m -> 2.3m), tapi lalat berpengalaman (fly_vigilance)
            // belajar mengenali siluet katak diam hingga 4.5m (di luar jangkauan lidah 2.3m)
            (3.2 - 1.0 * ambush_assoc + 1.8 * fly_vigilance).clamp(2.3, 4.5)
        }
    }

    /// Jangkauan visual efektif katak (detektor gerak retina: lalat terbang terlihat jauh).
    pub fn vision_range(fly_vel: [f32; 3], fly_mode: FlyMode) -> f32 {
        let speed2 = fly_vel[0] * fly_vel[0] + fly_vel[1] * fly_vel[1] + fly_vel[2] * fly_vel[2];
        if fly_mode == FlyMode::Flying || speed2 > 0.06 {
            10.0
        } else {
            6.5
        }
    }

    /// Apakah katak melihat lalat dalam FOV 240° (di luar titik buta belakang 120°)?
    pub fn sees_fly(&self, fly: [f32; 3], fly_vel: [f32; 3], fly_mode: FlyMode) -> bool {
        in_fov(self.pos, self.heading, fly, Self::vision_range(fly_vel, fly_mode), FROG_FOV_HALF)
    }

    /// Apakah lalat berada di zona binokular stereoskopik depan katak (70°, ±35°)?
    pub fn in_binocular(&self, fly: [f32; 3], fly_vel: [f32; 3], fly_mode: FlyMode) -> bool {
        in_fov(self.pos, self.heading, fly, Self::vision_range(fly_vel, fly_mode), FROG_BINOC_HALF)
    }

    pub fn mouth(&self) -> [f32; 3] {
        let (c, s) = (self.heading.cos(), self.heading.sin());
        [self.pos[0] + 0.66 * c, self.pos[1] + 0.28, self.pos[2] - 0.66 * s]
    }

    fn rand(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed >> 11) as f32 / (1u64 << 53) as f32
    }

    pub fn update(&mut self, dt: f32, fly: [f32; 3], fly_vel: [f32; 3], fly_mode: FlyMode,
                  world: &World, motor: &Motor, hunt_assoc: f32, ambush_assoc: f32) {
        let prev_tongue = self.tongue_t;
        self.tongue_t = (self.tongue_t - dt).max(0.0);
        self.missed_t = (self.missed_t - dt).max(0.0);
        self.hunger = (self.hunger + dt / FROG_HUNGER_SECS).min(1.0);
        if prev_tongue > 0.0 && self.tongue_t <= 0.0 && dist3(self.pos, fly) >= CATCH_DIST {
            self.missed_t = 0.5;
        }
        let skill = (hunt_assoc + ambush_assoc).clamp(0.0, 1.5);
        let mn9_drive = ((motor.mn9[0] + motor.mn9[1]) * 0.5 / MN9_CAP).clamp(0.0, 1.0);
        let strike_reach = TONGUE_DIST * (1.0 + 0.15 * mn9_drive + 0.15 * hunt_assoc + 0.10 * ambush_assoc);
        let v_reach = 1.3 + 0.55 * skill + 0.35 * mn9_drive;
        if self.hop_t > 0.0 {
            self.ground_t = 0.0;
            self.hop_t -= dt;
            let k = (1.0 - self.hop_t / self.hop_dur).clamp(0.0, 1.0);
            for ax in [0, 2] {
                self.pos[ax] = self.from[ax] + (self.to[ax] - self.from[ax]) * k;
            }
            self.pos[1] = self.from_g + (self.to_g - self.from_g) * k
                + self.hop_h * 4.0 * k * (1.0 - k);
            // sergap lidah di udara pada puncak lompatan vertikal bila lalat dalam binokular
            let d_air = dist3(self.pos, fly);
            if self.tongue_t <= 0.0 && d_air < strike_reach
                && (fly[1] - self.pos[1]).abs() < v_reach
                && self.in_binocular(fly, fly_vel, fly_mode)
            {
                self.tongue_t = 0.22 + 0.08 * mn9_drive;
            }
            if self.hop_t <= 0.0 {
                self.pos = self.to;
                self.pos[1] = self.to_g;
            }
        } else {
            self.ground_t += dt;
            if self.ground_t < self.rest_target { return; }
            self.ground_t = 0.0;
            let sees = self.sees_fly(fly, fly_vel, fly_mode);
            let in_binoc = self.in_binocular(fly, fly_vel, fly_mode);
            let d_now = dist3(self.pos, fly);
            let ambush_ready = sees && ambush_assoc > 0.15 && d_now > 3.0 && d_now < 9.0;
            let r = self.rand();
            self.rest_target = if self.hunger < 0.25 {
                1.6 + r * 2.5
            } else if !sees {
                0.45 + r * 0.6
            } else if ambush_ready && r < 0.35 {
                0.5 + self.rand() * 0.9
            } else {
                let speedup = (1.0 - 0.45 * hunt_assoc - 0.25 * motor.forward).clamp(0.35, 1.0);
                (0.10 + self.rand() * 0.28) * speedup
            };
            if self.hunger < 0.25 && self.rand() < 0.7 { return; }
            if !sees {
                // lalat di titik buta / luar FOV -> orientasi akustik arah dengungan sayap (~200 Hz)
                let buzz_ang = (-(fly[2] - self.pos[2])).atan2(fly[0] - self.pos[0]);
                self.heading = buzz_ang + (self.rand() - 0.5) * 1.1 + motor.turn * 0.25;
                let step = 2.2;
                self.from = self.pos;
                self.from_g = world.ground_y(self.pos[0], self.pos[2]);
                self.to = [self.pos[0] + self.heading.cos() * step, 0.0, self.pos[2] - self.heading.sin() * step];
                self.to_g = world.ground_y(self.to[0], self.to[2]);
                self.hop_h = 0.50;
                self.hop_t = self.hop_dur * 0.85;
                return;
            }
            let lead = 0.35 * ambush_assoc;
            let tx = fly[0] + fly_vel[0] * lead;
            let tz = fly[2] + fly_vel[2] * lead;
            let dx = tx - self.pos[0];
            let dz = tz - self.pos[2];
            let d = (dx * dx + dz * dz).sqrt().max(1e-6);
            let base_ang = (-dz).atan2(dx);
            self.heading = base_ang;
            if !in_binoc {
                // terdeteksi di penglihatan perifer (35°..120°): putar cepat menghadap mangsa
                let step = (3.4 * self.hop_dur).min(d);
                self.from = self.pos;
                self.from_g = world.ground_y(self.pos[0], self.pos[2]);
                self.to = [self.pos[0] + base_ang.cos() * step, 0.0, self.pos[2] - base_ang.sin() * step];
                self.to_g = world.ground_y(self.to[0], self.to[2]);
                self.hop_h = 0.50;
                self.hop_t = self.hop_dur * 0.55;
                return;
            }
            // di dalam zona binokular depan (±35°): lompatan sergap vertikal & lidah terlatih
            let spread = 0.55 * (1.0 - 0.75 * hunt_assoc);
            let ang = base_ang + (self.rand() - 0.5) * spread + motor.turn * 0.20;
            let boost = 1.0 + 0.25 * hunt_assoc + 0.15 * ambush_assoc + 0.15 * motor.forward;
            let step = (4.2 * boost * self.hop_dur).min(d);
            self.from = self.pos;
            self.from_g = world.ground_y(self.pos[0], self.pos[2]);
            self.to = [self.pos[0] + ang.cos() * step, 0.0, self.pos[2] - ang.sin() * step];
            self.to_g = world.ground_y(self.to[0], self.to[2]);
            let fly_agl = (fly[1] - self.to_g).max(0.0);
            let v_gain = 0.55 + 0.30 * skill + 0.25 * motor.climb;
            self.hop_h = 0.5 + (fly_agl * v_gain).min(2.6);
            self.hop_t = self.hop_dur;
            if d_now < strike_reach && fly[1] < self.to_g + v_reach {
                self.tongue_t = 0.20 + 0.08 * mn9_drive;
            } else if d_now < strike_reach * 1.4 && fly[1] >= self.to_g + v_reach {
                self.missed_t = 0.4;
            }
        }
    }

    pub fn airborne(&self) -> bool { self.hop_t > 0.0 }

}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum FlyState {
    Alive,
    Eaten { t: f32, frog: usize },
    Starved { t: f32 },
    Dead { t: f32 },
}

#[derive(Clone, Copy)]
pub struct Eating {
    pub key: (i32, i32),
    pub idx: usize,
    pub t: f32,
    pub target_hunger: f32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum WorldEvent {
    None,
    Caught,
    Starved,
    Ate,
    Respawned,
    MealStart,
    MealInterrupted,
}

#[derive(Clone, Debug)]
pub struct DeathRecord {
    pub death_no: u32,
    pub cause: &'static str,
    pub survival_secs: f32,
    pub fly_learn_food: f32,
    pub fly_learn_threat: f32,
    pub frog_learn_hunt: f32,
    pub frog_learn_ambush: f32,
    pub fly_hunger: f32,
}

pub struct Scene {
    pub brain: BrainVolume,
    shell_cols: Vec<u16>,
    vol_cols: Vec<u16>,
    pub world: World,
    pub rates: Vec<f32>,
    pub frog_rates: Vec<f32>,
    pub frog_motor: Motor,
    pub fly_pos: [f32; 3],
    pub fly_vel: [f32; 3],
    pub heading: f32,
    pub fly_bank: f32,
    pub fly_pitch: f32,
    pub fly_state: FlyState,
    pub hunger: f32,     // 0 kenyang .. 1 mati kelaparan
    pub eating_t: f32,   // sisa durasi stimulasi gula saat makan
    pub eating: Option<Eating>,
    pub frogs: Vec<Frog>,
    pub scared: bool,
    rng: Rng,
    sprites: Sprites,
    pub fly_mode: FlyMode,
    mode_t: f32,
    saccade_t: f32,
    saccade_target: f32,
    saccading: f32,
    flight_bout: f32,
    landing: bool,
    pub food_assoc: f32,
    pub threat_assoc: f32,
    pub food_cue: bool,
    pub threat_cue: bool,
    threat_seen_t: f32,
    pub hunt_assoc: f32,
    pub ambush_assoc: f32,
    pub prey_cue: bool,
    pub alive_since_respawn: f32,
    pub last_survival_secs: f32,
    pub death_log: Vec<DeathRecord>,
}

impl Scene {
    pub fn load(data_dir: &Path) -> Result<Self, String> {
        let brain = load_brain_volume(data_dir)?;
        let rng = Rng::new(7);
        let shell_cols = vec![0u16; brain.shell.len() / 3];
        let vol_cols = vec![1u16; brain.vol.len() / 3];
        let mut world = World::new(2);
        let fly_pos = [0.0, world.ground_y(0.0, 0.0) + 1.6, 0.0];
        world.update(fly_pos);
        Ok(Self {
            brain, shell_cols, vol_cols, world,
            rates: vec![0.0; N_NEURONS],
            frog_rates: vec![0.0; N_NEURONS],
            frog_motor: Motor::default(),
            fly_pos, fly_vel: [0.0; 3], heading: 0.0, fly_bank: 0.0, fly_pitch: 0.0,
            fly_state: FlyState::Alive, hunger: 0.4, eating_t: 0.0, eating: None,
            frogs: Vec::new(), scared: false, rng, sprites: Sprites::new(),
            fly_mode: FlyMode::Flying, mode_t: 0.0, saccade_t: 0.5, saccade_target: 0.0,
            saccading: 0.0, flight_bout: 6.0, landing: false,
            food_assoc: 0.0, threat_assoc: 0.0, food_cue: false, threat_cue: false, threat_seen_t: 0.0,
            hunt_assoc: 0.0, ambush_assoc: 0.0, prey_cue: false,
            alive_since_respawn: 0.0, last_survival_secs: 0.0, death_log: Vec::new(),
        })
    }

    pub fn brain_frame(&self, cv: &mut impl Canvas, cam: &Camera) {
        self.render_brain_rates(&self.rates, cv, cam);
    }

    pub fn frog_brain_frame(&self, cv: &mut impl Canvas, cam: &Camera) {
        self.render_brain_rates(&self.frog_rates, cv, cam);
    }

    fn render_brain_rates(&self, rates: &[f32], cv: &mut impl Canvas, cam: &Camera) {
        cv.clear();
        cv.points(&self.brain.shell, &self.shell_cols, cam, 0.47, 0.0);
        cv.points(&self.brain.vol, &self.vol_cols, cam, 0.47, 0.0005);
        let (mut act, mut cols) = (Vec::new(), Vec::new());
        for (i, &r) in rates.iter().enumerate() {
            if r > 0.5 {
                act.extend_from_slice(&self.brain.shell[i * 3..i * 3 + 3]);
                cols.push(rate_color(r));
            }
        }
        cv.points(&act, &cols, cam, 0.47, 0.002);
        let (mut vact, mut vcols) = (Vec::new(), Vec::new());
        for (j, &pre) in self.brain.vol_pre.iter().enumerate() {
            let r = rates[pre as usize];
            if r > 0.5 {
                vact.extend_from_slice(&self.brain.vol[j * 3..j * 3 + 3]);
                vcols.push(rate_color(r));
            }
        }
        cv.points(&vact, &vcols, cam, 0.47, 0.003);
    }

    /// Input sensorik berbasis penglihatan FOV 280° untuk otak lalat (mangsa).
    pub fn fly_sensory(&self, manual: Option<usize>) -> SensoryIn {
        let alive = self.fly_state == FlyState::Alive;
        let dying = matches!(self.fly_state, FlyState::Eaten { .. } | FlyState::Dead { .. });
        let mut fear = 0.0f32;
        let (mut vis_l, mut vis_r) = (0.0f32, 0.0f32);
        if alive {
            for f in &self.frogs {
                let r_det = f.fly_detect_radius(self.ambush_assoc, self.threat_assoc);
                if in_fov(self.fly_pos, self.heading, f.pos, r_det, FLY_FOV_HALF) {
                    let d = dist3(f.pos, self.fly_pos);
                    fear = fear.max(((r_det - d) / r_det).clamp(0.0, 1.0));
                    let (vl, vr) = stereo_drive(self.fly_pos, self.heading, f.pos, r_det, FLY_FOV_HALF, FLY_BINOC_HALF);
                    vis_l = vis_l.max(vl);
                    vis_r = vis_r.max(vr);
                }
            }
            if let Some((key, idx, _)) = self.world.nearest_food_in_fov(self.fly_pos, self.heading, ODOR_RADIUS, FLY_FOV_HALF) {
                let fpos = self.world.chunks[&key].food[idx].pos;
                let (vl, vr) = stereo_drive(self.fly_pos, self.heading, fpos, ODOR_RADIUS, FLY_FOV_HALF, FLY_BINOC_HALF);
                vis_l = vis_l.max(vl * 0.7);
                vis_r = vis_r.max(vr * 0.7);
            }
        }
        SensoryIn {
            sugar: self.eating_t > 0.0,
            bitter: false,
            hunger: if self.eating_t > 0.0 { 0.0 } else { self.hunger },
            fear: if alive { fear } else { 0.0 },
            manual,
            food_cue: self.food_cue && alive,
            threat_cue: (self.threat_cue && alive) || dying,
            reward: if self.eating_t > 0.0 { 1.0 } else { 0.0 },
            punishment: if matches!(self.fly_state, FlyState::Eaten { .. }) { 0.85 } else if dying { 0.20 } else { 0.0 },
            vis_left: vis_l,
            vis_right: vis_r,
        }
    }

    /// Input sensorik berbasis penglihatan (FOV 240° & binokular 70°) untuk otak katak (predator).
    pub fn frog_sensory(&self) -> SensoryIn {
        if self.frogs.is_empty() {
            return SensoryIn::default();
        }
        let alive = self.fly_state == FlyState::Alive;
        let eating_fly = matches!(self.fly_state, FlyState::Eaten { .. } | FlyState::Dead { .. });
        let f = self.frogs.iter()
            .min_by(|a, b| {
                let sa = a.sees_fly(self.fly_pos, self.fly_vel, self.fly_mode);
                let sb = b.sees_fly(self.fly_pos, self.fly_vel, self.fly_mode);
                sb.cmp(&sa).then_with(|| dist3(a.pos, self.fly_pos).total_cmp(&dist3(b.pos, self.fly_pos)))
            })
            .unwrap();
        let d = dist3(f.pos, self.fly_pos);
        let vrange = Frog::vision_range(self.fly_vel, self.fly_mode);
        let sees = alive && f.sees_fly(self.fly_pos, self.fly_vel, self.fly_mode);
        let in_binoc = alive && f.in_binocular(self.fly_pos, self.fly_vel, self.fly_mode);
        let (vis_l, vis_r) = if sees {
            stereo_drive(f.pos, f.heading, self.fly_pos, vrange, FROG_FOV_HALF, FROG_BINOC_HALF)
        } else {
            (0.0, 0.0)
        };
        let in_strike = in_binoc && d < TONGUE_DIST * 1.35 && f.hunger > 0.25;
        let striking = eating_fly || in_strike || f.tongue_t > 0.0;
        let prey_evading = (sees && (self.scared || d > 3.5)) || f.missed_t > 0.0;
        let stalk_arousal = if sees && f.hunger > 0.2 {
            ((10.0 - d) / 10.0).clamp(0.0, 1.0) * f.hunger
        } else {
            0.0
        };
        SensoryIn {
            sugar: striking,
            bitter: f.missed_t > 0.0,
            hunger: if striking { 0.0 } else { f.hunger },
            fear: if striking { 0.0 } else { stalk_arousal },
            manual: None,
            food_cue: sees || eating_fly,
            threat_cue: prey_evading,
            reward: if eating_fly { 1.0 } else { 0.0 },
            punishment: if f.missed_t > 0.0 { 1.0 } else if sees && self.scared { 0.85 } else if sees && d > 4.0 { 0.45 } else { 0.0 },
            vis_left: vis_l,
            vis_right: vis_r,
        }
    }

    pub fn world_frame(&mut self, cv: &mut impl Canvas, cam: &Camera, e: f32, t: f32) {
        self.world_frame_pov(cv, cam, e, t, PovMode::ThirdPerson);
    }

    pub fn world_frame_pov(&mut self, cv: &mut impl Canvas, cam: &Camera, e: f32, t: f32, pov: PovMode) {
        self.world.update(self.fly_pos);
        cv.clear();
        self.world.render_ground(cv, cam, WORLD_FIT);
        let ppu = cv.pixels_per_unit(cam, WORLD_FIT);
        let sh = &self.sprites.shadow;
        let depth_scale = |z: f32| -> Option<f32> {
            if cam.persp {
                let d = -z;
                if d < 0.30 { None } else { Some(1.0 / d) }
            } else if z < -1e8 {
                None
            } else {
                Some(1.0)
            }
        };
        let mut bills: Vec<(f32, f32, f32, Sprite, f32)> = Vec::new();
        for ch in self.world.chunks.values() {
            for &tp in &ch.trees {
                let (sx, sy, z) = cv.project(tp, cam, WORLD_FIT);
                if let Some(ds) = depth_scale(z) {
                    cv.sprite(sh, sx, sy, ppu * ds * 1.8 / sh.w as f32, z, false);
                    bills.push((z, sx, sy, self.sprites.tree.clone(), 4.0 * ds));
                }
            }
            for f in &ch.food {
                if f.eaten { continue; }
                let (sx, sy, z) = cv.project(f.pos, cam, WORLD_FIT);
                if let Some(ds) = depth_scale(z) {
                    cv.sprite(sh, sx, sy, ppu * ds * 0.6 / sh.w as f32, z, false);
                    bills.push((z, sx, sy, self.sprites.food.clone(), 0.4 * ds));
                }
            }
        }
        for (idx, frog) in self.frogs.iter().enumerate() {
            let is_fpv_self = pov == PovMode::FrogFpv && idx == 0;
            if !is_fpv_self {
                let g = self.world.ground_y(frog.pos[0], frog.pos[2]);
                let (gsx, gsy, gz) = cv.project([frog.pos[0], g, frog.pos[2]], cam, WORLD_FIT);
                if let Some(ds) = depth_scale(gz) {
                    cv.sprite(sh, gsx, gsy, ppu * ds * 1.3 / sh.w as f32, gz, false);
                }
                let (sx, sy, z) = cv.project(frog.pos, cam, WORLD_FIT);
                if let Some(ds) = depth_scale(z) {
                    let (dir, flip) = facing_dir(frog.heading, cam.yaw);
                    let frame = if frog.airborne() { 1 } else { 0 };
                    let spr = if flip { self.sprites.frog[dir][frame].flip_x() }
                              else { self.sprites.frog[dir][frame].clone() };
                    bills.push((z, sx, sy, spr, 0.9 * ds));
                }
            }
            // visualisasi kerucut penglihatan katak: binokular sergap (±35°) & perifer (±120°)
            let mut f_fov = Vec::new();
            let fp_eye = [frog.pos[0], frog.pos[1] + 0.25, frog.pos[2]];
            fov_ray(&mut f_fov, fp_eye, frog.heading, FROG_BINOC_HALF, TONGUE_DIST * 1.4);
            fov_ray(&mut f_fov, fp_eye, frog.heading, -FROG_BINOC_HALF, TONGUE_DIST * 1.4);
            let bcol = if frog.in_binocular(self.fly_pos, self.fly_vel, self.fly_mode) { C_EYE } else { C_HUNGER };
            let fc = vec![bcol; f_fov.len() / 3];
            cv.points(&f_fov, &fc, cam, WORLD_FIT, 0.003);
            if !is_fpv_self {
                let mut f_per = Vec::new();
                fov_ray(&mut f_per, fp_eye, frog.heading, FROG_FOV_HALF, 1.4);
                fov_ray(&mut f_per, fp_eye, frog.heading, -FROG_FOV_HALF, 1.4);
                let pc = vec![C_GRID; f_per.len() / 3];
                cv.points(&f_per, &pc, cam, WORLD_FIT, 0.002);
            }
            if frog.tongue_t > 0.0 {
                let mut tongue = Vec::new();
                segment(&mut tongue, frog.mouth(), self.fly_pos, 20);
                let tc = vec![C_TONGUE; tongue.len() / 3];
                cv.points(&tongue, &tc, cam, WORLD_FIT, 0.005);
            }
        }
        if !matches!(self.fly_state, FlyState::Dead { .. }) && pov != PovMode::FlyFpv {
            let g = self.world.ground_y(self.fly_pos[0], self.fly_pos[2]);
            let (gsx, gsy, gz) = cv.project([self.fly_pos[0], g, self.fly_pos[2]], cam, WORLD_FIT);
            if let Some(ds) = depth_scale(gz) {
                cv.sprite(sh, gsx, gsy, ppu * ds * 0.9 / sh.w as f32, gz, false);
            }
            let (mut sx, sy, z) = cv.project(self.fly_pos, cam, WORLD_FIT);
            if let Some(ds) = depth_scale(z) {
                let (dir, flip) = facing_dir(self.heading, cam.yaw);
                let grooming = self.fly_mode == FlyMode::Grooming;
                let frame = if grooming { (t * 20.0) as usize % 2 } else { (t * 10.0) as usize % 2 };
                if grooming { sx += (t * 30.0).sin() * 1.5; }
                let spr = if flip { self.sprites.fly[dir][frame].flip_x() }
                          else { self.sprites.fly[dir][frame].clone() };
                bills.push((z, sx, sy, spr, 1.0 * ds));
            }
            let mut fly_fov = Vec::new();
            fov_ray(&mut fly_fov, self.fly_pos, self.heading, FLY_FOV_HALF, 1.5);
            fov_ray(&mut fly_fov, self.fly_pos, self.heading, -FLY_FOV_HALF, 1.5);
            let flc = vec![if self.scared { C_EYE } else { C_TITLE }; fly_fov.len() / 3];
            cv.points(&fly_fov, &flc, cam, WORLD_FIT, 0.003);
        }
        bills.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (z, sx, sy, spr, wh) in bills {
            let scale = ppu * wh / spr.h as f32;
            let cy = sy - spr.h as f32 * scale / 2.0;
            cv.sprite(&spr, sx, cy, scale, z + 0.01, true);
        }
        let _ = e;
    }

    /// Penerbangan otonom + lapar + pencarian makan; return event dunia.
    pub fn update_world(&mut self, dt: f32, manual: [f32; 3], motor: &Motor) -> WorldEvent {
        let ground = self.world.ground_y(self.fly_pos[0], self.fly_pos[2]);
        self.prey_cue = self.frogs.iter().any(|f| f.sees_fly(self.fly_pos, self.fly_vel, self.fly_mode));
        let fk = (dt * 3.0).min(1.0);
        self.hunt_assoc += ((self.frog_motor.approach / 20.0).clamp(0.0, 1.0).max(self.frog_motor.learn_app) - self.hunt_assoc) * fk;
        self.ambush_assoc += ((self.frog_motor.avoidance / 20.0).clamp(0.0, 1.0).max(self.frog_motor.learn_av) - self.ambush_assoc) * fk;
        match self.fly_state {
            FlyState::Eaten { t, frog } => {
                let nt = t + dt;
                if let Some(f) = self.frogs.get(frog) {
                    let m = f.mouth();
                    let k = (dt * 8.0).min(1.0);
                    for ax in 0..3 {
                        self.fly_pos[ax] += (m[ax] - self.fly_pos[ax]) * k;
                    }
                }
                self.fly_state = if nt > 0.5 { FlyState::Dead { t: 0.0 } }
                                 else { FlyState::Eaten { t: nt, frog } };
                return WorldEvent::None;
            }
            FlyState::Starved { t } => {
                let nt = t + dt;
                let k = (dt * 4.0).min(1.0);
                self.fly_pos[1] += (ground + 0.05 - self.fly_pos[1]) * k;
                self.fly_state = if nt > 0.8 { FlyState::Dead { t: 0.0 } }
                                 else { FlyState::Starved { t: nt } };
                return WorldEvent::None;
            }
            FlyState::Dead { t } => {
                let nt = t + dt;
                if nt > 1.2 {
                    self.respawn_fly();
                    return WorldEvent::Respawned;
                }
                self.fly_state = FlyState::Dead { t: nt };
                return WorldEvent::None;
            }
            FlyState::Alive => {}
        }

        // metabolisme: 5 menit tanpa makan -> mati
        self.alive_since_respawn += dt;
        self.hunger = (self.hunger + dt / HUNGER_SECS).min(1.0);
        self.eating_t = (self.eating_t - dt).max(0.0);
        if self.hunger >= 1.0 {
            self.last_survival_secs = self.alive_since_respawn;
            let death_no = self.death_log.len() as u32 + 1;
            self.death_log.push(DeathRecord {
                death_no,
                cause: "kelaparan",
                survival_secs: self.alive_since_respawn,
                fly_learn_food: motor.learn_app,
                fly_learn_threat: motor.learn_av,
                frog_learn_hunt: self.frog_motor.learn_app,
                frog_learn_ambush: self.frog_motor.learn_av,
                fly_hunger: self.hunger,
            });
            self.fly_state = FlyState::Starved { t: 0.0 };
            self.fly_vel = [0.0; 3];
            return WorldEvent::Starved;
        }

        // ---- isyarat sensorik & belajar asosiasi (conditioning) ----
        self.food_cue = self.eating.is_some()
            || self.world.nearest_food_in_fov(self.fly_pos, self.heading, ODOR_RADIUS, FLY_FOV_HALF).is_some();
        let sees_threat = self.frogs.iter().any(|f| {
            in_fov(self.fly_pos, self.heading, f.pos, f.fly_detect_radius(self.ambush_assoc, self.threat_assoc), FLY_FOV_HALF)
        });
        if sees_threat {
            self.threat_seen_t = 1.2;
        } else {
            self.threat_seen_t = (self.threat_seen_t - dt).max(0.0);
        }
        self.threat_cue = self.threat_seen_t > 0.0
            && self.frogs.iter().any(|f| dist3(f.pos, self.fly_pos) < THREAT_CUE_RADIUS);
        // asosiasi = maks(readout MBON seketika, memori sinaptik tersimpan).
        // Memori (learn_app/learn_av) membuat respons terpelajar robust meski readout
        // per-window berisik; low-pass (~0.3 s) menstabilkan perilaku.
        let k = (dt * 3.0).min(1.0);
        self.food_assoc += ((motor.approach / 20.0).clamp(0.0, 1.0).max(motor.learn_app) - self.food_assoc) * k;
        self.threat_assoc += ((motor.avoidance / 20.0).clamp(0.0, 1.0).max(motor.learn_av) - self.threat_assoc) * k;
        // takut = respons TERPELAJAR; lapar menekan rasa takut (lalat lapar lebih berani
        // mengambil risiko makan meski ada katak) — konflik lapar vs ancaman.
        let fear = self.threat_assoc * (1.0 - self.hunger * 0.55);
        self.scared = self.threat_cue && fear > ASSOC_THRESH;

        // ---- makan: refleks gustatori (innate) + reinforcement appetitive ----
        if let Some(m) = self.eating {
            if self.scared {
                self.eating = None;
                return WorldEvent::MealInterrupted;
            }
            // reinforcement appetitive kini via dopamine PAM -> plastisitas KC->MBON di otak
            // 1 kali makan mengisi 10% kekenyangan (hunger turun 0.10 dalam ~1.25 dtk)
            let nt = m.t + dt;
            self.hunger = (self.hunger - dt * 0.08).max(m.target_hunger);
            self.eating_t = 0.2;
            if let Some(ch) = self.world.chunks.get(&m.key) {
                if let Some(f) = ch.food.get(m.idx) {
                    let k = (dt * 6.0).min(1.0);
                    self.fly_pos[0] += (f.pos[0] - self.fly_pos[0]) * k;
                    self.fly_pos[2] += (f.pos[2] - self.fly_pos[2]) * k;
                    let fy = f.pos[1] + 0.5;
                    self.fly_pos[1] += (fy - self.fly_pos[1]) * k;
                }
            }
            self.fly_vel = [0.0; 3];
            self.fly_mode = FlyMode::Perched;
            if self.hunger <= m.target_hunger + 1e-4 || nt >= 1.25 {
                self.hunger = m.target_hunger;
                self.eating = None;
                return WorldEvent::Ate;
            }
            self.eating = Some(Eating { t: nt, ..m });
            return WorldEvent::None;
        }

        // kontak makanan -> refleks makan (innate, hanya saat lapar); pengalaman memperkuat asosiasi
        if self.hunger > 0.1 {
            if let Some((key, idx, d)) = self.world.nearest_food(self.fly_pos, 1.2) {
                let fpos = self.world.chunks[&key].food[idx].pos;
                let fg = self.world.ground_y(fpos[0], fpos[2]);
                if d < 0.9 && self.fly_pos[1] < fg + 1.2 {
                    self.world.eat(key, idx);
                    let target_hunger = (self.hunger - 0.10).max(0.0);
                    self.eating = Some(Eating { key, idx, t: 0.0, target_hunger });
                    self.fly_mode = FlyMode::Perched;
                    return WorldEvent::MealStart;
                }
            }
        }

        // ---- state machine perilaku terbang (ethogram) ----
        let mut sp = 0.0f32;
        let mut vy = 0.0f32;
        let mut saccade_turn = 0.0f32;
        match self.fly_mode {
            FlyMode::Perched | FlyMode::Grooming => {
                if self.scared {
                    // takut: lepas landas darurat, jangan diam di tanah menunggu katak
                    self.fly_mode = FlyMode::Flying;
                    self.fly_vel[1] = 5.0;
                    self.flight_bout = self.rng.range(4.0, 9.0) as f32;
                    self.landing = false;
                    self.mode_t = 0.0;
                    self.saccade_t = 0.3;
                } else {
                    self.fly_pos[1] = ground + 0.15;
                    self.fly_vel = [0.0; 3];
                    self.mode_t += dt;
                    let dur = if self.fly_mode == FlyMode::Grooming { 1.6 } else { 3.0 };
                    if self.mode_t > dur {
                        self.mode_t = 0.0;
                        if self.fly_mode == FlyMode::Perched && self.rng.unit() < 0.35 {
                            self.fly_mode = FlyMode::Grooming;
                        } else {
                            self.fly_mode = FlyMode::Flying;
                            self.fly_vel[1] = 4.0;
                            self.flight_bout = self.rng.range(4.0, 9.0) as f32;
                            self.landing = false;
                            self.saccade_t = 0.3;
                        }
                    }
                }
            }
            FlyMode::Flying => {
                // saccade: belok cepat berkala (khas lalat)
                self.saccade_t -= dt;
                if self.saccade_t <= 0.0 {
                    self.saccade_target = self.heading + self.rng.range(-1.5, 1.5) as f32;
                    self.saccading = 0.12;
                    self.saccade_t = self.rng.range(0.4, 1.4) as f32;
                }
                if self.saccading > 0.0 {
                    self.saccading -= dt;
                    saccade_turn = 1.0;
                    let mut diff = self.saccade_target - self.heading;
                    while diff > PI { diff -= TAU; }
                    while diff < -PI { diff += TAU; }
                    self.heading += diff * (dt * 18.0).min(1.0);
                }
                self.heading += motor.turn * 1.2 * dt;
                sp = 2.0 + motor.forward * 2.5;
                vy = motor.climb * 2.0 - 0.2 + (ground + 1.8 - self.fly_pos[1]) * 0.4;

                // cari makan: kemotaksis bawaan saat lapar + penguatan TERPELAJAR (MBON).
                // Dorongan bawaan kecil mem-bootstrap makan pertama; plastisitas KC->MBON memperkuat.
                let innate = if self.hunger > 0.35 { 0.25 } else { 0.0 };
                let food_drive = self.food_assoc.max(innate);
                if !self.scared && self.hunger > 0.35 && food_drive > ASSOC_THRESH && self.food_cue {
                    if let Some((key, idx, _)) = self.world.nearest_food_in_fov(self.fly_pos, self.heading, ODOR_RADIUS, FLY_FOV_HALF) {
                        let fpos = self.world.chunks[&key].food[idx].pos;
                        let target = (-(fpos[2] - self.fly_pos[2])).atan2(fpos[0] - self.fly_pos[0]);
                        let mut diff = target - self.heading;
                        while diff > PI { diff -= TAU; }
                        while diff < -PI { diff += TAU; }
                        self.heading += diff * (dt * 3.0 * food_drive).min(1.0);
                        let fg = self.world.ground_y(fpos[0], fpos[2]);
                        vy = (fg + 0.6 - self.fly_pos[1]) * 1.5;
                        sp = 2.5;
                    }
                }
                // kabur TERPELAJAR (aversive): hanya bila sudah belajar isyarat->bahaya
                if self.scared {
                    if let Some(f) = self.frogs.iter().min_by(|a, b| {
                        dist3(a.pos, self.fly_pos).total_cmp(&dist3(b.pos, self.fly_pos))
                    }) {
                        let away = (-(self.fly_pos[2] - f.pos[2])).atan2(self.fly_pos[0] - f.pos[0]);
                        let mut diff = away - self.heading;
                        while diff > PI { diff -= TAU; }
                        while diff < -PI { diff += TAU; }
                        self.heading += diff * (dt * 6.0).min(1.0);
                    }
                    sp = 3.4 + 3.6 * self.threat_assoc;
                    vy = 1.8 + 2.6 * self.threat_assoc;
                }
                // bout terbang berakhir -> mendarat (tapi jangan saat takut)
                self.flight_bout -= dt;
                if self.scared {
                    self.flight_bout = self.flight_bout.max(2.0);
                    self.landing = false;
                } else if self.flight_bout <= 0.0 { self.landing = true; }
                if self.landing {
                    vy = (ground + 0.15 - self.fly_pos[1]) * 3.0;
                    sp *= 0.4;
                    if self.fly_pos[1] < ground + 0.35 {
                        self.fly_mode = FlyMode::Perched;
                        self.mode_t = 0.0;
                        self.landing = false;
                    }
                }
            }
        }
        // sikap: banking saat saccade/belok + pitch saat naik/turun
        let bank_t = (saccade_turn * 0.6 + motor.turn * 0.4).clamp(-0.6, 0.6);
        self.fly_bank += (bank_t - self.fly_bank) * (dt * 4.0).min(1.0);
        let pitch_t = (-self.fly_vel[1] * 0.15).clamp(-0.5, 0.5);
        self.fly_pitch += (pitch_t - self.fly_pitch) * (dt * 4.0).min(1.0);

        let (dx, dz) = (self.heading.cos(), -self.heading.sin());
        let desired = [
            dx * sp + manual[0] * 3.0,
            vy + manual[1] * 2.5,
            dz * sp + manual[2] * 3.0,
        ];
        let k = (dt * if self.scared { 6.0 } else { 3.0 }).min(1.0);
        for ax in 0..3 {
            self.fly_vel[ax] += (desired[ax] - self.fly_vel[ax]) * k;
            self.fly_pos[ax] += self.fly_vel[ax] * dt;
        }
        let g2 = self.world.ground_y(self.fly_pos[0], self.fly_pos[2]);
        self.fly_pos[1] = self.fly_pos[1].clamp(g2 + 0.15, g2 + 25.0);

        let mut caught_by = None;
        for (idx, f) in self.frogs.iter_mut().enumerate() {
            f.update(dt, self.fly_pos, self.fly_vel, self.fly_mode, &self.world, &self.frog_motor, self.hunt_assoc, self.ambush_assoc);
            let d = dist3(f.pos, self.fly_pos);
            let skill = (self.hunt_assoc + self.ambush_assoc).clamp(0.0, 1.5);
            let mn9_drive = ((self.frog_motor.mn9[0] + self.frog_motor.mn9[1]) * 0.5 / MN9_CAP).clamp(0.0, 1.0);
            let reach = TONGUE_DIST * (1.0 + 0.15 * mn9_drive + 0.15 * self.hunt_assoc + 0.10 * self.ambush_assoc);
            let v_reach = 1.3 + 0.55 * skill + 0.35 * mn9_drive;
            if d < CATCH_DIST || (f.tongue_t > 0.0 && d < reach && (self.fly_pos[1] - f.pos[1]).abs() < v_reach && f.in_binocular(self.fly_pos, self.fly_vel, self.fly_mode)) {
                caught_by = Some(idx);
            }
        }
        if let Some(idx) = caught_by {
            // punishment kini via dopamine PPL1 (sinyal takut) -> plastisitas KC->MBON di otak
            self.last_survival_secs = self.alive_since_respawn;
            let death_no = self.death_log.len() as u32 + 1;
            self.death_log.push(DeathRecord {
                death_no,
                cause: "dimakan_katak",
                survival_secs: self.alive_since_respawn,
                fly_learn_food: motor.learn_app,
                fly_learn_threat: motor.learn_av,
                frog_learn_hunt: self.frog_motor.learn_app,
                frog_learn_ambush: self.frog_motor.learn_av,
                fly_hunger: self.hunger,
            });
            self.fly_state = FlyState::Eaten { t: 0.0, frog: idx };
            self.frogs[idx].hunger = 0.0; // kenyang setelah memakan lalat
            self.frogs[idx].missed_t = 0.0;
            self.fly_vel = [0.0; 3];
            return WorldEvent::Caught;
        }
        WorldEvent::None
    }

    pub fn spawn_frog(&mut self) {
        let a = self.rng.range(0.0, std::f64::consts::TAU) as f32;
        let r = self.rng.range(9.0, 13.0) as f32;
        let (x, z) = (self.fly_pos[0] + r * a.cos(), self.fly_pos[2] + r * a.sin());
        let y = self.world.ground_y(x, z);
        self.frogs.push(Frog::new([x, y, z]));
    }

    pub fn respawn_fly(&mut self) {
        // lalat baru terbang masuk dari tepi pandangan
        let a = self.rng.range(0.0, std::f64::consts::TAU) as f32;
        let (x, z) = (self.fly_pos[0] + 12.0 * a.cos(), self.fly_pos[2] + 12.0 * a.sin());
        let y = self.world.ground_y(x, z) + 3.0;
        self.fly_pos = [x, y, z];
        // masuk secara tangensial (tidak lurus menabrak katak) agar ada jendela aman
        let tang = a + std::f32::consts::FRAC_PI_2;
        self.fly_vel = [tang.cos() * 3.0, 0.0, -tang.sin() * 3.0];
        self.heading = tang;
        self.fly_state = FlyState::Alive;
        self.hunger = 0.45;
        self.eating = None;
        self.fly_mode = FlyMode::Flying;
        self.flight_bout = 6.0;
        self.landing = false;
        self.mode_t = 0.0;
        self.threat_seen_t = 0.0;
        self.alive_since_respawn = 0.0;
        // food_assoc & threat_assoc DIPERTAHANKAN: memori belajar lintas-respawn
    }

    /// Ekspor riwayat waktu bertahan hidup lalat setelah respawn ke file CSV.
    pub fn export_death_csv(&self, path: &Path) -> Result<(), String> {
        let mut csv = String::from(
            "death_no,cause,survival_after_respawn_s,fly_learn_food_pct,fly_learn_threat_pct,frog_learn_hunt_pct,frog_learn_ambush_pct,fly_hunger_pct\n"
        );
        for r in &self.death_log {
            csv.push_str(&format!(
                "{},{},{:.2},{:.1},{:.1},{:.1},{:.1},{:.1}\n",
                r.death_no,
                r.cause,
                r.survival_secs,
                r.fly_learn_food * 100.0,
                r.fly_learn_threat * 100.0,
                r.frog_learn_hunt * 100.0,
                r.frog_learn_ambush * 100.0,
                r.fly_hunger * 100.0,
            ));
        }
        std::fs::write(path, csv).map_err(|e| format!("{path:?}: {e}"))
    }
}
