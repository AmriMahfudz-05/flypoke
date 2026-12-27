//! Simulasi LIF live di Rust — port setia sim.py flypoke (Shiu et al. 2024).
//! Event-driven: hanya neuron aktif diintegrasikan; spike menyentuh baris CSR
//! matriks sinapsis bertanda. Input sensorik dari dunia, output motorik ke tubuh.

use crate::data::{npz_entry, read_f32, read_i32, read_i64, N_NEURONS};
use crate::scene::Rng;
use crate::mushroom::MushroomBody;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const DT: f32 = 0.1; // ms
const V_REST: f32 = -52.0;
const V_TH: f32 = -45.0;
const W_SYN: f32 = 0.275;

#[derive(Default)]
pub struct Classes {
    pub desc_left: Vec<u32>,
    pub desc_right: Vec<u32>,
    pub ascending: Vec<u32>,
    pub sugar: Vec<u32>,
    pub bitter: Vec<u32>,
    pub noise: Vec<u32>,
    pub dopamine: Vec<u32>,  // modulasi lapar
    pub octopamine: Vec<u32>, // modulasi takut (adrenalin lalat)
    pub vis_left: Vec<u32>,   // proyeksi visual mata kiri (optic lobe -> central)
    pub vis_right: Vec<u32>,  // proyeksi visual mata kanan
    pub mn9: [usize; 2],
}

pub fn load_classes(data_dir: &Path) -> Result<Classes, String> {
    let path = data_dir.join("Supplemental_file1_neuron_annotations.tsv");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("TSV kosong")?;
    let cols: Vec<&str> = header.split('\t').collect();
    let col = |n: &str| cols.iter().position(|c| *c == n).ok_or(format!("kolom {n} hilang"));
    let (i_root, i_sc, i_side, i_sub, i_nt) = (col("root_id")?, col("super_class")?, col("side")?, col("cell_sub_class")?, col("top_nt")?);
    let mut rows: Vec<(i64, String, String, String, String)> = Vec::with_capacity(N_NEURONS);
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        rows.push((
            f[i_root].parse().map_err(|_| "root_id buruk")?,
            f[i_sc].to_string(), f[i_side].to_string(), f[i_sub].to_string(), f[i_nt].to_string(),
        ));
    }
    if rows.len() != N_NEURONS { return Err(format!("anotasi {} baris", rows.len())); }
    rows.sort_unstable_by_key(|r| r.0);
    let mut c = Classes::default();
    for (i, (_, sc, side, sub, nt)) in rows.iter().enumerate() {
        let i = i as u32;
        match sc.as_str() {
            "descending" => {
                if side == "left" { c.desc_left.push(i); } else { c.desc_right.push(i); }
            }
            "ascending" => c.ascending.push(i),
            "sensory" => { if i % 11 == 0 { c.noise.push(i); } }
            "visual_projection" => {
                if side == "left" { c.vis_left.push(i); } else { c.vis_right.push(i); }
            }
            _ => {}
        }
        if sub == "sugar" || sub == "water" { c.sugar.push(i); }
        if sub == "bitter" { c.bitter.push(i); }
        if nt == "dopamine" && i % 1500 == 0 { c.dopamine.push(i); }
        if nt == "octopamine" && i % 70 == 0 { c.octopamine.push(i); }
    }
    for (k, id) in [720575940660219265i64, 720575940618238523].iter().enumerate() {
        c.mn9[k] = rows.binary_search_by_key(id, |r| r.0).map_err(|_| "MN9 hilang")?;
    }
    Ok(c)
}

#[derive(Clone, Copy, Default)]
pub struct Motor {
    pub forward: f32,   // 0..1 dorongan maju (descending)
    pub turn: f32,      // -1..1 belok (kanan - kiri)
    pub climb: f32,     // 0..1 naik (ascending)
    pub mn9: [f32; 2],
    pub active: usize,
    pub spike_rate: f32,
    pub da: f32,  // rata-rata Hz dopamin (respons lapar)
    pub oa: f32,  // rata-rata Hz oktopamin (respons takut)
    pub approach: f32,  // MBON approach (belajar makan, dari plastisitas)
    pub avoidance: f32, // MBON avoidance (belajar ancaman)
    pub learn_app: f32,  // bobot tersimpan KC->MBON app (0..1, persisten)
    pub learn_av: f32,   // bobot tersimpan KC->MBON av (0..1, persisten)
    pub vis: [f32; 2],   // rata-rata Hz proyeksi visual [kiri, kanan]
}

pub struct BrainOut {
    pub rates: Vec<f32>,
    pub motor: Motor,
    pub speed_factor: f32,
    pub time_ms: f64,
}

#[derive(Clone, Copy)]
pub struct SensoryIn {
    pub sugar: bool,
    pub bitter: bool,
    pub hunger: f32, // 0..1 -> drive dopamin
    pub fear: f32,   // 0..1 -> drive oktopamin
    pub manual: Option<usize>, // 0 gula, 1 pahit, 2 keduanya
    pub food_cue: bool,     // bau makanan -> KC food
    pub threat_cue: bool,   // isyarat predator -> KC threat
    pub reward: f32,        // dopamine reward (PAM, makan)
    pub punishment: f32,    // dopamine punishment (PPL1, lapar/ancaman)
    pub vis_left: f32,      // 0..1 aktivasi penglihatan mata kiri
    pub vis_right: f32,     // 0..1 aktivasi penglihatan mata kanan
}

impl Default for SensoryIn {
    fn default() -> Self { Self { sugar: false, bitter: false, hunger: 0.0, fear: 0.0, manual: None, food_cue: false, threat_cue: false, reward: 0.0, punishment: 0.0, vis_left: 0.0, vis_right: 0.0 } }
}

pub struct BrainSim {
    indptr: Vec<i32>,
    indices: Vec<i32>,
    w: Vec<f32>,
    pub classes: Classes,
    v: Vec<f32>,
    g: Vec<f32>,
    refr: Vec<i32>,
    in_active: Vec<bool>,
    active: Vec<u32>,
    keep: Vec<u32>,
    spike_buf: Vec<u32>,
    stim_stamp: Vec<u32>,
    ring: Vec<Vec<u32>>,
    ring_pos: usize,
    counts: Vec<u32>,
    pub rates: Vec<f32>,
    step: u32,
    rng: Rng,
    base_seed: u64,
    decay_m: f32,
    decay_s: f32,
    gain: f32,
    refr_steps: i32,
    delay_steps: usize,
    window_spikes: u64,
    adapt: f32, // guard homeostatik: ambang naik saat aktivitas runaway
    mb: MushroomBody,
    last_reward: f32,
    last_punishment: f32,
}

impl BrainSim {
    pub fn new(data_dir: &Path) -> Result<Self, String> {
        Self::new_with_seed(data_dir, 42)
    }

    pub fn new_with_seed(data_dir: &Path, seed: u64) -> Result<Self, String> {
        let wpath = data_dir.join("cache").join("W_min5.npz");
        let indptr = read_i32(&npz_entry(&wpath, "indptr.npy")?)?;
        let indices = read_i32(&npz_entry(&wpath, "indices.npy")?)?;
        let w: Vec<f32> = read_f32(&npz_entry(&wpath, "data.npy")?)?.into_iter().map(|x| x * 0.8).collect();
        let shape = read_i64(&npz_entry(&wpath, "shape.npy")?)?;
        if shape.len() != 2 || shape[0] as usize != N_NEURONS || shape[1] as usize != N_NEURONS {
            return Err(format!("shape W salah: {shape:?}"));
        }
        if indptr.len() != N_NEURONS + 1 || indices.len() != w.len() {
            return Err("CSR tidak konsisten".into());
        }
        let mut classes = load_classes(data_dir)?;
        // neuron modulasi berfan-out terkecil: sinyal lapar/takut tanpa destabilkan jaringan
        let pick_low = |v: &mut Vec<u32>, n: usize| {
            v.sort_by_key(|&i| indptr[i as usize + 1] - indptr[i as usize]);
            v.truncate(n);
        };
        pick_low(&mut classes.dopamine, 4);
        pick_low(&mut classes.octopamine, 3);
        pick_low(&mut classes.vis_left, 16);
        pick_low(&mut classes.vis_right, 16);
        let mb = MushroomBody::load(data_dir, &w)?;
        let delay_steps = (1.8 / DT).round() as usize;
        Ok(Self {
            indptr, indices, w, classes,
            v: vec![V_REST; N_NEURONS], g: vec![0.0; N_NEURONS],
            refr: vec![-1; N_NEURONS],
            in_active: vec![false; N_NEURONS],
            active: Vec::new(), keep: Vec::new(), spike_buf: Vec::new(),
            stim_stamp: vec![0; N_NEURONS],
            ring: vec![Vec::new(); delay_steps], ring_pos: 0,
            counts: vec![0; N_NEURONS], rates: vec![0.0; N_NEURONS],
            step: 1, rng: Rng::new(seed), base_seed: seed,
            decay_m: (-DT / 20.0f32).exp(), decay_s: (-DT / 5.0f32).exp(),
            gain: 1.0 - (-DT / 20.0f32).exp(),
            refr_steps: (2.2 / DT).round() as i32,
            delay_steps, window_spikes: 0, adapt: 0.0,
            mb, last_reward: 0.0, last_punishment: 0.0,
        })
    }

    fn mark(&mut self, i: u32) {
        if !self.in_active[i as usize] {
            self.in_active[i as usize] = true;
            self.active.push(i);
        }
    }

    fn stim_group(&mut self, which: usize, rate: f32, spikes: &mut Vec<u32>) {
        let group: &[u32] = match which {
            0 => &self.classes.noise,
            1 => &self.classes.sugar,
            2 => &self.classes.bitter,
            3 => &self.classes.dopamine,
            4 => &self.classes.octopamine,
            5 => &self.classes.vis_left,
            6 => &self.classes.vis_right,
            _ => &self.classes.noise,
        };
        let p = rate * DT / 1000.0;
        let stamp = self.step;
        for &i in group {
            self.stim_stamp[i as usize] = stamp;
            if self.rng.unit() < p as f64 {
                self.v[i as usize] = V_REST;
                self.g[i as usize] = 0.0;
                self.refr[i as usize] = stamp as i32 + self.refr_steps;
                self.counts[i as usize] += 1;
                self.window_spikes += 1;
                spikes.push(i);
                if !self.in_active[i as usize] {
                    self.in_active[i as usize] = true;
                    self.active.push(i);
                }
            }
        }
    }

    fn stim_slice(&mut self, group: &[u32], rate: f32, spikes: &mut Vec<u32>) {
        let p = rate * DT / 1000.0;
        let stamp = self.step;
        for &i in group {
            self.stim_stamp[i as usize] = stamp;
            if self.rng.unit() < p as f64 {
                self.v[i as usize] = V_REST;
                self.g[i as usize] = 0.0;
                self.refr[i as usize] = stamp as i32 + self.refr_steps;
                self.counts[i as usize] += 1;
                self.window_spikes += 1;
                spikes.push(i);
                if !self.in_active[i as usize] {
                    self.in_active[i as usize] = true;
                    self.active.push(i);
                }
            }
        }
    }

    pub fn step(&mut self, input: &SensoryIn) {
        let step = self.step;
        let mut spikes = std::mem::take(&mut self.spike_buf);
        spikes.clear();

        // spike tiba setelah delay 1.8 ms
        let mut arriving = std::mem::take(&mut self.ring[self.ring_pos]);
        for pre in &arriving {
            let (a, b) = (self.indptr[*pre as usize] as usize, self.indptr[*pre as usize + 1] as usize);
            for k in a..b {
                let post = self.indices[k] as u32;
                self.g[post as usize] += self.w[k] * W_SYN;
                self.mark(post);
            }
        }

        // input sensorik + noise spontan (aktivitas latar ala lalat nyata)
        let manual = input.manual;
        self.stim_group(0, 0.3, &mut spikes);
        if input.sugar || manual == Some(0) || manual == Some(2) {
            self.stim_group(1, 150.0, &mut spikes);
        }
        if input.bitter || manual == Some(1) || manual == Some(2) {
            self.stim_group(2, 150.0, &mut spikes);
        }
        // neuromodulasi keadaan internal: dopamin = lapar, oktopamin = takut
        if input.hunger > 0.01 {
            self.stim_group(3, input.hunger * 10.0, &mut spikes);
        }
        if input.fear > 0.01 {
            self.stim_group(4, input.fear * 12.0, &mut spikes);
        }
        // proyeksi visual mata kiri & kanan dari sudut penglihatan (FOV)
        if input.vis_left > 0.01 && !input.sugar {
            self.stim_group(5, input.vis_left * 20.0, &mut spikes);
        }
        if input.vis_right > 0.01 && !input.sugar {
            self.stim_group(6, input.vis_right * 20.0, &mut spikes);
        }
        // mushroom body: isyarat bau makanan / predator + dopamine reward/punishment
        self.last_reward = input.reward;
        self.last_punishment = input.punishment;
        let pam_rate = if input.sugar { 12.0 } else { 40.0 };
        if input.food_cue {
            let g = self.mb.kc_food.clone();
            self.stim_slice(&g, 30.0, &mut spikes);
        }
        if input.threat_cue {
            let g = self.mb.kc_threat.clone();
            self.stim_slice(&g, 30.0, &mut spikes);
        }
        if input.reward > 0.01 {
            let g = self.mb.pam.clone();
            self.stim_slice(&g, input.reward * pam_rate, &mut spikes);
        }
        if input.punishment > 0.01 {
            let g = self.mb.ppl1.clone();
            self.stim_slice(&g, input.punishment * 40.0, &mut spikes);
        }

        // integrasi exponential Euler hanya untuk neuron aktif
        self.keep.clear();
        for &i in &self.active {
            let j = i as usize;
            if self.refr[j] > step as i32 {
                self.g[j] *= self.decay_s; // g tetap luruh saat refrakter (sesuai Python)
                self.keep.push(i);
                continue;
            }
            self.v[j] = V_REST + (self.v[j] - V_REST) * self.decay_m + self.g[j] * self.gain;
            self.g[j] *= self.decay_s;
            if self.v[j] > V_TH + self.adapt && self.stim_stamp[j] != step {
                self.v[j] = V_REST;
                self.g[j] = 0.0;
                self.refr[j] = step as i32 + self.refr_steps;
                self.counts[j] += 1;
                self.window_spikes += 1;
                spikes.push(i);
            }
            if self.g[j] > 1e-4 || self.v[j] > V_REST + 1e-3 || self.refr[j] > step as i32 {
                self.keep.push(i);
            } else {
                self.in_active[j] = false;
            }
        }
        std::mem::swap(&mut self.active, &mut self.keep);

        arriving.clear();
        arriving.extend_from_slice(&spikes);
        self.ring[self.ring_pos] = arriving;
        self.spike_buf = spikes;
        self.ring_pos = (self.ring_pos + 1) % self.delay_steps;
        self.step += 1;
    }

    /// Tutup jendela 10 ms: rates + pembacaan motorik.
    pub fn finish_window(&mut self) -> Motor {
        let win = 0.01f32;
        for i in 0..N_NEURONS {
            self.rates[i] = self.counts[i] as f32 / win;
        }
        self.counts.fill(0);
        let mean = |idx: &[u32]| -> f32 {
            if idx.is_empty() { return 0.0; }
            idx.iter().map(|&i| self.rates[i as usize]).sum::<f32>() / idx.len() as f32
        };
        let dl = mean(&self.classes.desc_left);
        let dr = mean(&self.classes.desc_right);
        let asc = mean(&self.classes.ascending);
        let da = mean(&self.classes.dopamine);
        let oa = mean(&self.classes.octopamine);
        let vl = mean(&self.classes.vis_left);
        let vr = mean(&self.classes.vis_right);
        self.mb.plasticity(&mut self.w, &self.rates, self.last_reward, self.last_punishment);
        let (approach, avoidance) = self.mb.readout(&self.rates);
        let (learn_app, learn_av) = self.mb.learned();
        let motor = Motor {
            forward: ((dl + dr) / 2.0 / 30.0).clamp(0.0, 1.0),
            turn: ((dr - dl) / (dr + dl + 1.0)).clamp(-1.0, 1.0),
            climb: (asc / 20.0).clamp(0.0, 1.0),
            mn9: [self.rates[self.classes.mn9[0]], self.rates[self.classes.mn9[1]]],
            active: self.rates.iter().filter(|&&r| r > 1.0).count(),
            spike_rate: {
                let rate = self.window_spikes as f32 / win;
                // jaga jaringan subkritis saat keadaan patologis; noise spontan rendah
                // (0.3 Hz) menjaga laju basal jauh di bawah ambang agar respons stimulus tak tertekan
                if rate > 40_000.0 {
                    self.adapt = (self.adapt + (rate - 40_000.0) / 40_000.0 * 1.5).min(25.0);
                } else {
                    self.adapt *= 0.99;
                }
                rate
            },
            da,
            oa,
            approach,
            avoidance,
            vis: [vl, vr],
            learn_app,
            learn_av,
        };
        self.window_spikes = 0;
        motor
    }

    pub fn run_ms(&mut self, ms: f32, input: &SensoryIn) {
        let steps = (ms / DT).round() as usize;
        for _ in 0..steps {
            self.step(input);
        }
    }

    /// Rata-rata perubahan bobot plastis KC->MBON (diagnostik belajar).
    pub fn mb_delta(&self) -> f32 { self.mb.mean_delta() }

    /// Reset state membran agar jaringan responsif (dipanggil saat mulai makan).
    pub fn reset_state(&mut self) {
        self.v.fill(V_REST);
        self.g.fill(0.0);
        self.refr.fill(-1);
        self.adapt = 0.0;
        self.active.clear();
        self.in_active.fill(false);
        self.counts.fill(0);
        self.window_spikes = 0;
        self.stim_stamp.fill(0);
        for b in &mut self.ring { b.clear(); }
        self.rng = Rng::new(self.base_seed);
        self.step = 1;
    }
}

pub struct BrainHandle {
    pub out: Arc<Mutex<BrainOut>>,
    pub cmd: Sender<SensoryIn>,
    pub stop: Sender<()>,
}

/// Jalankan otak di thread latar, pace maksimum 1x waktu nyata.
pub fn spawn(data_dir: PathBuf) -> Result<BrainHandle, String> {
    spawn_with_seed(data_dir, "fly-brain", 42)
}

pub fn spawn_with_seed(data_dir: PathBuf, name: &str, seed: u64) -> Result<BrainHandle, String> {
    let mut sim = BrainSim::new_with_seed(&data_dir, seed)?;
    let out = Arc::new(Mutex::new(BrainOut {
        rates: vec![0.0; N_NEURONS], motor: Motor::default(), speed_factor: 0.0, time_ms: 0.0,
    }));
    let (cmd_tx, cmd_rx) = mpsc::channel::<SensoryIn>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let out2 = out.clone();
    std::thread::Builder::new().name(name.into()).spawn(move || {
        let mut input = SensoryIn::default();
        let mut prev_sugar = false;
        let mut last = Instant::now();
        let mut sim_ms: f64 = 0.0;
        let mut factor: f32 = 1.0;
        loop {
            if stop_rx.try_recv().is_ok() { break; }
            while let Ok(m) = cmd_rx.try_recv() { input = m; }
            if input.sugar && !prev_sugar { sim.reset_state(); }
            prev_sugar = input.sugar;
            let wall_ms = last.elapsed().as_secs_f64() * 1000.0;
            last = Instant::now();
            let target = wall_ms.min(50.0); // kejar waktu nyata, maks 50 ms/iterasi
            let steps = (target / DT as f64) as usize;
            if steps == 0 {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let t0 = Instant::now();
            for k in 0..steps {
                sim.step(&input);
                sim_ms += DT as f64;
                if k % 100 == 99 {
                    let motor = sim.finish_window();
                    if let Ok(mut o) = out2.lock() {
                        o.rates.copy_from_slice(&sim.rates);
                        o.motor = motor;
                        o.time_ms = sim_ms;
                        o.speed_factor = factor;
                    }
                }
            }
            let cost = t0.elapsed().as_secs_f64() * 1000.0;
            let f = (target / cost.max(0.01)) as f32;
            factor = factor * 0.9 + f.min(1.0) * 0.1;
            if cost < target {
                std::thread::sleep(Duration::from_secs_f64((target - cost) / 1000.0));
            }
        }
    }).map_err(|e| e.to_string())?;
    Ok(BrainHandle { out, cmd: cmd_tx, stop: stop_tx })
}
