//! Plastisitas three-factor dopamine-gated di mushroom body (KC->MBON).
//!
//! dW = eta * pre * post * dopamine - decay * W, di sinapsis KC->MBON asli.
//!   grp 0 (appetitive): kc_food -> mbon_app, dopamine = reward (PAM, makan).
//!   grp 1 (aversive):   kc_threat -> mbon_av, dopamine = punishment (PPL1).
//! Perilaku approach/avoidance dibaca dari firing MBON (bukan asosiasi terpisah).

use crate::data::{npz_entry, read_i64};
use std::path::Path;

const ETA: f32 = 0.3;
const DECAY: f32 = 0.00001; // konstanta waktu ~1000 s: memori dari kematian bertahan sangat lama
const MAX_DELTA: f32 = 2.5;

pub struct MushroomBody {
    pub kc_food: Vec<u32>,
    pub kc_threat: Vec<u32>,
    pub mbon_app: Vec<u32>,
    pub mbon_av: Vec<u32>,
    pub pam: Vec<u32>,
    pub ppl1: Vec<u32>,
    syn_widx: Vec<usize>,
    syn_pre: Vec<usize>,
    syn_post: Vec<usize>,
    syn_grp: Vec<u8>,
    base_w: Vec<f32>,
    delta: Vec<f32>,
}

fn to_u32(v: Vec<i64>) -> Vec<u32> { v.into_iter().map(|x| x as u32).collect() }

impl MushroomBody {
    pub fn load(data_dir: &Path, w: &[f32]) -> Result<Self, String> {
        let p = data_dir.join("mushroom_body.npz");
        let kc_food = to_u32(read_i64(&npz_entry(&p, "kc_food.npy")?)?);
        let kc_threat = to_u32(read_i64(&npz_entry(&p, "kc_threat.npy")?)?);
        let mbon_app = to_u32(read_i64(&npz_entry(&p, "mbon_app.npy")?)?);
        let mbon_av = to_u32(read_i64(&npz_entry(&p, "mbon_av.npy")?)?);
        let pam = to_u32(read_i64(&npz_entry(&p, "pam.npy")?)?);
        let ppl1 = to_u32(read_i64(&npz_entry(&p, "ppl1.npy")?)?);
        let syn_widx: Vec<usize> = read_i64(&npz_entry(&p, "syn_widx.npy")?)?.into_iter().map(|x| x as usize).collect();
        let syn_pre: Vec<usize> = read_i64(&npz_entry(&p, "syn_pre.npy")?)?.into_iter().map(|x| x as usize).collect();
        let syn_post: Vec<usize> = read_i64(&npz_entry(&p, "syn_post.npy")?)?.into_iter().map(|x| x as usize).collect();
        let syn_grp: Vec<u8> = read_i64(&npz_entry(&p, "syn_grp.npy")?)?.into_iter().map(|x| x as u8).collect();
        if syn_widx.iter().any(|&i| i >= w.len()) {
            return Err("syn_widx di luar rentang W".into());
        }
        let base_w: Vec<f32> = syn_widx.iter().map(|&i| w[i]).collect();
        let delta = vec![0.0; syn_widx.len()];
        Ok(Self { kc_food, kc_threat, mbon_app, mbon_av, pam, ppl1,
                  syn_widx, syn_pre, syn_post, syn_grp, base_w, delta })
    }

    /// Plastisitas three-factor: perkuat/lemahkan sinapsis KC->MBON sesuai dopamine.
    pub fn plasticity(&mut self, w: &mut [f32], rates: &[f32], reward: f32, punishment: f32) {
        for i in 0..self.syn_widx.len() {
            let pre = rates[self.syn_pre[i]] / 100.0;
            let post = rates[self.syn_post[i]] / 100.0;
            let dopamine = if self.syn_grp[i] == 0 { reward } else { punishment };
            // Dopamin memodulasi terminal pra-sinaptik KC aktif (pre) + ko-aktivasi MBON (post),
            // sehingga MBON yang awalnya sub-ambang ikut terpotensiasi (tidak mentok di 47%).
            let dw = ETA * pre * (post + 0.04) * dopamine - DECAY * self.delta[i];
            self.delta[i] = (self.delta[i] + dw).clamp(-MAX_DELTA, MAX_DELTA);
            w[self.syn_widx[i]] = self.base_w[i] + self.delta[i];
        }
    }

    /// Readout perilaku terpelajar: (approach, avoidance) = rata-rata Hz MBON.
    pub fn readout(&self, rates: &[f32]) -> (f32, f32) {
        let mean = |g: &[u32]| -> f32 {
            if g.is_empty() { return 0.0; }
            g.iter().map(|&i| rates[i as usize]).sum::<f32>() / g.len() as f32
        };
        (mean(&self.mbon_app), mean(&self.mbon_av))
    }

    /// Bobot tersimpan per jalur (0..1): potentiation KC->MBON app & av.
    /// Ini belajar yang PERSISTEN (tidak ter-gate isyarat), untuk HUD.
    pub fn learned(&self) -> (f32, f32) {
        let (mut sa, mut na, mut sv, mut nv) = (0.0f32, 0u32, 0.0f32, 0u32);
        for i in 0..self.delta.len() {
            if self.syn_grp[i] == 0 { sa += self.delta[i]; na += 1; }
            else { sv += self.delta[i]; nv += 1; }
        }
        let app = if na > 0 { sa / na as f32 / MAX_DELTA } else { 0.0 };
        let av = if nv > 0 { sv / nv as f32 / MAX_DELTA } else { 0.0 };
        (app.clamp(0.0, 1.0), av.clamp(0.0, 1.0))
    }

    /// Rata-rata perubahan bobot plastis (untuk HUD/diagnostik).
    pub fn mean_delta(&self) -> f32 {
        if self.delta.is_empty() { return 0.0; }
        self.delta.iter().sum::<f32>() / self.delta.len() as f32
    }
}
