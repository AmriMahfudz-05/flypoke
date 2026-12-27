//! Chart deret waktu aktivitas neuron (braille):
//! laju spike total, MN9, dopamin (lapar), oktopamin (takut).

use crate::render::{Braille, C_EYE, C_GRID, C_HUNGER, C_PROB, C_TITLE};
use std::collections::VecDeque;

const COLORS: [u16; 4] = [C_TITLE, C_EYE, C_HUNGER, C_PROB];

pub struct Chart {
    samples: VecDeque<[f32; 4]>, // [spike/s, MN9 Hz, DA Hz, OA Hz]
    cap: usize,
    accum: f32,
}

impl Chart {
    pub fn new(cap: usize) -> Self {
        Self { samples: VecDeque::with_capacity(cap), cap, accum: 0.0 }
    }

    /// Panggil tiap frame; sampel disimpan tiap 0.25 dtk.
    pub fn push(&mut self, dt: f32, spike_rate: f32, mn9: f32, da: f32, oa: f32) {
        self.accum += dt;
        if self.accum >= 0.25 {
            self.accum = 0.0;
            if self.samples.len() >= self.cap {
                self.samples.pop_front();
            }
            self.samples.push_back([spike_rate, mn9, da, oa]);
        }
    }

    pub fn render(&self, cv: &mut Braille) {
        cv.clear();
        let (pw, ph) = (cv.w * 2, cv.h * 4);
        for x in 0..pw {
            cv.pixel(x as i32, (ph - 1) as i32, C_GRID);
        }
        let n = self.samples.len();
        if n < 2 { return; }
        for s in 0..4 {
            let max = self.samples.iter().map(|v| v[s]).fold(1.0f32, f32::max);
            let pt = |i: usize| -> (f32, f32) {
                let x = i as f32 / (self.cap - 1) as f32 * (pw - 1) as f32;
                let y = (ph - 2) as f32 * (1.0 - self.samples[i][s] / max);
                (x, y)
            };
            for i in 1..n {
                let (x0, y0) = pt(i - 1);
                let (x1, y1) = pt(i);
                let steps = ((x1 - x0).abs().max((y1 - y0).abs()) as usize).max(1);
                for k in 0..=steps {
                    let t = k as f32 / steps as f32;
                    cv.pixel((x0 + (x1 - x0) * t) as i32, (y0 + (y1 - y0) * t) as i32, COLORS[s]);
                }
            }
        }
    }

    pub fn max_spike(&self) -> f32 {
        self.samples.iter().map(|v| v[0]).fold(0.0, f32::max)
    }
}
