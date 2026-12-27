//! flyview — TUI 3D: otak lalat FlyWire v783 LIVE (LIF Rust) + dunia chunk
//! voxel ala Minecraft. Lalat terbang otonom, lapar, mencari makan di tanah;
//! katak pemburu; chart aktivitas neuron; bar kelaparan (5 menit -> mati).
//! Belajar makan & ancaman via plastisitas three-factor dopamine di mushroom body
//! (KC->MBON asli FlyWire): reward PAM saat makan, punishment PPL1 saat mati dimakan.
//! Takut katak dipelajari dari kematian sebelumnya; memori sinaptik persisten lintas-respawn.
//!
//! Jalankan:  cargo run --release
//! Selftest:  cargo run --release -- --selftest

mod brain;
mod chart;
mod data;
mod mesh;
mod mushroom;
mod render;
mod scene;
mod sprite;
mod world;

use brain::{BrainSim, BrainHandle, Motor, SensoryIn};
use chart::Chart;
use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode,
                       KeyEventKind, MouseButton, MouseEventKind};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, size, EnterAlternateScreen,
                          LeaveAlternateScreen};
use render::{Braille, Camera, PovMode, Screen, C_BITTER, C_HUNGER, C_SUGAR, C_TEXT, C_TITLE};
use scene::{dist3, Frog, Scene, WorldEvent, MN9_CAP};
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};
mod gfx;
use gfx::Framebuffer;
use crossterm::cursor::MoveTo;
use crossterm::terminal::window_size;
use std::sync::atomic::{AtomicBool, Ordering};

static GFX_KITTY: AtomicBool = AtomicBool::new(false);
const VOICE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/mamah_aku_takut.wav");
const DEATH_CSV: &str = "death_log.csv";

#[derive(Clone, Copy, PartialEq, Debug)]
enum FollowTarget {
    Fly,
    Frog,
    Free,
}

struct State {
    paused: bool,
    rotate_brain: bool,
    follow: FollowTarget,
    pov: PovMode,
    e: f32,
    thrust: [f32; 3],
    manual: Option<usize>,
    manual_until: Instant,
    msg: String,
    msg_until: Instant,
    cam_brain: Camera,
    cam_world: Camera,
    last_mouse: (u16, u16),
    last_voice: Instant,
    children: Vec<std::process::Child>,
}

impl State {
    fn new() -> Self {
        Self {
            paused: false, rotate_brain: false, follow: FollowTarget::Fly, pov: PovMode::ThirdPerson, e: 0.0,
            thrust: [0.0; 3], manual: None, manual_until: Instant::now(),
            msg: String::new(), msg_until: Instant::now(),
            cam_brain: Camera::new(0.6, 0.35, 1.0),
            cam_world: Camera::new(0.9, 0.42, 2.0),
            last_mouse: (0, 0), last_voice: Instant::now() - Duration::from_secs(10),
            children: Vec::new(),
        }
    }
    fn say(&mut self, m: String) {
        self.msg = m;
        self.msg_until = Instant::now() + Duration::from_secs(3);
    }
}

fn play_voice() -> Option<std::process::Child> {
    for (cmd, args) in [
        ("paplay", vec![VOICE]),
        ("aplay", vec!["-q", VOICE]),
        ("ffplay", vec!["-nodisp", "-autoexit", "-loglevel", "quiet", VOICE]),
    ] {
        if let Ok(c) = std::process::Command::new(cmd)
            .args(&args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            return Some(c);
        }
    }
    None
}

struct TermGuard;
impl Drop for TermGuard {
    fn drop(&mut self) {
        if GFX_KITTY.load(Ordering::Relaxed) {
            let _ = std::io::stdout().write_all(&gfx::kitty_delete(&[1, 2]));
            let _ = std::io::stdout().flush();
        }
        let _ = execute!(std::io::stdout(), Show, DisableMouseCapture, LeaveAlternateScreen);
        let _ = disable_raw_mode();
    }
}

fn border(s: &mut Screen, x: usize, y: usize, w: usize, h: usize, label: &str) {
    let inner = w.saturating_sub(2);
    let lab: String = label.chars().take(inner).collect();
    let pad = inner.saturating_sub(lab.chars().count()) / 2;
    let top = format!("┌{}{}{}┐", "─".repeat(pad), lab,
                      "─".repeat(inner.saturating_sub(pad + lab.chars().count())));
    s.put_text(x, y, &top, C_TEXT);
    for yy in y + 1..y + h - 1 {
        s.put_text(x, yy, "│", C_TEXT);
        s.put_text(x + w - 1, yy, "│", C_TEXT);
    }
    s.put_text(x, y + h - 1, &format!("└{}┘", "─".repeat(inner)), C_TEXT);
}

fn zoom(cam: &mut Camera, factor: f32) {
    cam.zoom = (cam.zoom * factor).clamp(0.25, 12.0);
}

struct Layout {
    bw: usize,
    bw_fly: usize,
    bw_frog: usize,
    fw: usize,
    vh: usize,
    brain_h: usize,
    chart_h: usize,
    cb: Braille,
    cb_frog: Braille,
    cc: Braille,
    cc_frog: Braille,
    cf: Braille,
    b_ch: Vec<u32>, b_co: Vec<u16>, b_lit: Vec<bool>,
    bf_ch: Vec<u32>, bf_co: Vec<u16>, bf_lit: Vec<bool>,
    c_ch: Vec<u32>, c_co: Vec<u16>, c_lit: Vec<bool>,
    cf_ch: Vec<u32>, cf_co: Vec<u16>, cf_lit: Vec<bool>,
    f_ch: Vec<u32>, f_co: Vec<u16>, f_lit: Vec<bool>,
    fb_brain: Option<Framebuffer>,
    fb_frog_brain: Option<Framebuffer>,
    fb_world: Option<Framebuffer>,
}

impl Layout {
    fn compute(w: usize, h: usize, kitty: bool) -> Self {
        let vh = h.saturating_sub(7).max(8);
        let chart_h = (vh / 3).clamp(5, 9);
        let brain_h = vh - chart_h;
        let bw = (w * 56 / 100).max(24);
        let bw_fly = (bw / 2).max(12);
        let bw_frog = bw.saturating_sub(bw_fly).max(12);
        let fw = w.saturating_sub(bw + 1).max(10);
        let cb = Braille::new(bw_fly.saturating_sub(2), brain_h.saturating_sub(2));
        let cb_frog = Braille::new(bw_frog.saturating_sub(2), brain_h.saturating_sub(2));
        let cc = Braille::new(bw_fly.saturating_sub(2), chart_h.saturating_sub(2));
        let cc_frog = Braille::new(bw_frog.saturating_sub(2), chart_h.saturating_sub(2));
        let cf = Braille::new(fw.saturating_sub(2), vh.saturating_sub(2));
        let mk = |cv: &Braille| (vec![0u32; cv.w * cv.h], vec![0u16; cv.w * cv.h], vec![false; cv.w * cv.h]);
        let (b_ch, b_co, b_lit) = mk(&cb);
        let (bf_ch, bf_co, bf_lit) = mk(&cb_frog);
        let (c_ch, c_co, c_lit) = mk(&cc);
        let (cf_ch, cf_co, cf_lit) = mk(&cc_frog);
        let (f_ch, f_co, f_lit) = mk(&cf);
        let (fb_brain, fb_frog_brain, fb_world) = if kitty {
            let (cw, ch) = match window_size() {
                Ok(ws) if ws.width > 0 && ws.columns > 0 => {
                    (ws.width as f32 / ws.columns as f32, ws.height as f32 / ws.rows as f32)
                }
                _ => (10.0, 20.0),
            };
            let mkfb = |wc: usize, hc: usize, cap: usize| {
                let mut pw = (wc as f32 * cw) as usize;
                let mut ph = (hc as f32 * ch) as usize;
                if pw > cap { ph = ph * cap / pw; pw = cap; }
                Framebuffer::new(pw.max(8), ph.max(8), cw, ch)
            };
            (
                Some(mkfb(bw_fly.saturating_sub(2), brain_h.saturating_sub(2), 600)),
                Some(mkfb(bw_frog.saturating_sub(2), brain_h.saturating_sub(2), 600)),
                Some(mkfb(fw.saturating_sub(2), vh.saturating_sub(2), 1100)),
            )
        } else { (None, None, None) };
        Self {
            bw, bw_fly, bw_frog, fw, vh, brain_h, chart_h,
            cb, cb_frog, cc, cc_frog, cf,
            b_ch, b_co, b_lit, bf_ch, bf_co, bf_lit,
            c_ch, c_co, c_lit, cf_ch, cf_co, cf_lit,
            f_ch, f_co, f_lit,
            fb_brain, fb_frog_brain, fb_world,
        }
    }
}

fn run_tui(data_dir: PathBuf, max_frames: Option<u64>, kitty: bool) -> Result<(), String> {
    GFX_KITTY.store(kitty, Ordering::Relaxed);
    let mut scene = Scene::load(&data_dir)?;
    scene.spawn_frog(); // mulai dengan 1 katak berotak predator aktif
    let brain: BrainHandle = brain::spawn(data_dir.clone())?;
    let frog_brain: BrainHandle = brain::spawn_with_seed(data_dir.clone(), "frog-brain", 1337)?;
    let mut chart = Chart::new(240);
    let mut frog_chart = Chart::new(240);
    let mut st = State::new();
    st.say("Ekosistem saraf: otak lalat (mangsa) dan otak katak (predator) aktif.".into());
    enable_raw_mode().map_err(|e| e.to_string())?;
    let _guard = TermGuard;
    execute!(std::io::stdout(), EnterAlternateScreen, Hide, EnableMouseCapture)
        .map_err(|e| e.to_string())?;
    let (mut w, mut h) = size().map_err(|e| e.to_string())?;
    let mut out = std::io::BufWriter::new(std::io::stdout());
    let mut frames: u64 = 0;
    let mut last = Instant::now();
    let mut layout = Layout::compute(w as usize, h as usize, kitty);
    let mut motor = Motor::default();
    let mut frog_motor = Motor::default();
    let mut brain_factor = 0.0f32;
    let mut frog_factor = 0.0f32;
    let mut brain_time = 0.0f64;
    let result = loop {
        let now = Instant::now();
        let dt = (now - last).as_secs_f32().min(0.1);
        last = now;

        // ---- input ----------------------------------------------------------
        let mut wait = Duration::from_millis(25);
        let mut quit = false;
        for _ in 0..32 {
            if !event::poll(wait).map_err(|e| e.to_string())? { break; }
            wait = Duration::ZERO;
            match event::read().map_err(|e| e.to_string())? {
                Event::Key(k) if k.kind == KeyEventKind::Press => match k.code {
                    KeyCode::Char('q') | KeyCode::Esc => { quit = true; }
                    KeyCode::Char('1') => { st.manual = Some(0); st.manual_until = now + Duration::from_secs(2); st.say("Stimulasi manual: gula (2 detik)".into()); }
                    KeyCode::Char('2') => { st.manual = Some(1); st.manual_until = now + Duration::from_secs(2); st.say("Stimulasi manual: pahit (2 detik)".into()); }
                    KeyCode::Char('3') => { st.manual = Some(2); st.manual_until = now + Duration::from_secs(2); st.say("Stimulasi manual: gula dan pahit (2 detik)".into()); }
                    KeyCode::Char('f') => {
                        scene.spawn_frog();
                        st.say(format!("Katak ditambahkan. Jumlah: {}", scene.frogs.len()));
                    }
                    KeyCode::Char('g') => {
                        scene.frogs.pop();
                        st.say(format!("Katak dihapus. Sisa: {}", scene.frogs.len()));
                    }
                    KeyCode::Char('G') => {
                        scene.frogs.clear();
                        st.say("Semua katak dihapus.".into());
                    }
                    KeyCode::Char('[') => {
                        let d = scene.world.density.saturating_sub(1);
                        scene.world.set_density(d);
                        st.say(format!("Kepadatan makanan: {d} per chunk"));
                    }
                    KeyCode::Char(']') => {
                        let d = (scene.world.density + 1).min(12);
                        scene.world.set_density(d);
                        st.say(format!("Kepadatan makanan: {d} per chunk"));
                    }
                    KeyCode::Char('p') => st.paused = !st.paused,
                    KeyCode::Char('r') => st.rotate_brain = !st.rotate_brain,
                    KeyCode::Char('c') | KeyCode::Char('C') => {
                        st.pov = PovMode::ThirdPerson;
                        st.follow = match st.follow {
                            FollowTarget::Fly => {
                                if scene.frogs.is_empty() { scene.spawn_frog(); }
                                FollowTarget::Frog
                            }
                            FollowTarget::Frog => FollowTarget::Free,
                            FollowTarget::Free => FollowTarget::Fly,
                        };
                        let msg = match st.follow {
                            FollowTarget::Fly => "Kamera 3rd-person mengikuti lalat",
                            FollowTarget::Frog => "Kamera 3rd-person mengikuti katak",
                            FollowTarget::Free => "Kamera 3rd-person bebas (geser dengan mouse)",
                        };
                        st.say(msg.into());
                    }
                    KeyCode::Char('e') | KeyCode::Char('E') => {
                        match scene.export_death_csv(std::path::Path::new(DEATH_CSV)) {
                            Ok(()) => st.say(format!(
                                "Diekspor {} data kematian ke {DEATH_CSV} (hidup sejak respawn: {:.1} dtk).",
                                scene.death_log.len(), scene.alive_since_respawn
                            )),
                            Err(e) => st.say(format!("Gagal ekspor CSV: {e}")),
                        }
                    }
                    KeyCode::Char('v') | KeyCode::Char('V') => {
                        st.pov = match st.pov {
                            PovMode::ThirdPerson => PovMode::FlyFpv,
                            PovMode::FlyFpv => {
                                if scene.frogs.is_empty() { scene.spawn_frog(); }
                                PovMode::FrogFpv
                            }
                            PovMode::FrogFpv => {
                                st.cam_world = Camera::new(0.9, 0.42, 2.0);
                                st.cam_world.origin = scene.fly_pos;
                                PovMode::ThirdPerson
                            }
                        };
                        let label = match st.pov {
                            PovMode::ThirdPerson => "Sudut pandang: Kamera 3rd-Person",
                            PovMode::FlyFpv => "Sudut pandang: POV First-Person Lalat (Mata Majemuk 280°)",
                            PovMode::FrogFpv => "Sudut pandang: POV First-Person Katak (Binokular 70°)",
                        };
                        st.say(label.into());
                    }
                    KeyCode::Char('z') => zoom(&mut st.cam_world, 1.0 / 1.2),
                    KeyCode::Char('x') => zoom(&mut st.cam_world, 1.2),
                    KeyCode::Left => st.thrust[0] = -1.0,
                    KeyCode::Right => st.thrust[0] = 1.0,
                    KeyCode::Up => st.thrust[2] = -1.0,
                    KeyCode::Down => st.thrust[2] = 1.0,
                    KeyCode::Char('w') => st.thrust[1] = 1.0,
                    KeyCode::Char('s') => st.thrust[1] = -1.0,
                    _ => {}
                },
                Event::Mouse(me) => {
                    let brain_side = (me.column as usize) < layout.bw;
                    let cam = if brain_side { &mut st.cam_brain } else { &mut st.cam_world };
                    match me.kind {
                        MouseEventKind::ScrollUp => zoom(cam, 1.15),
                        MouseEventKind::ScrollDown => zoom(cam, 1.0 / 1.15),
                        MouseEventKind::Down(_) => st.last_mouse = (me.column, me.row),
                        MouseEventKind::Drag(btn) => {
                            let dx = me.column as f32 - st.last_mouse.0 as f32;
                            let dy = me.row as f32 - st.last_mouse.1 as f32;
                            st.last_mouse = (me.column, me.row);
                            match btn {
                                MouseButton::Left => {
                                    cam.yaw += dx * 0.012;
                                    cam.pitch = (cam.pitch + dy * 0.012).clamp(-1.3, 1.3);
                                }
                                _ => {
                                    cam.pan_x += dx * 2.0;
                                    cam.pan_y += dy * 4.0;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Event::Resize(nw, nh) => {
                    w = nw;
                    h = nh;
                    layout = Layout::compute(w as usize, h as usize, kitty);
                }
                _ => {}
            }
        }
        if quit { break Ok(()); }

        // ---- update ---------------------------------------------------------
        if st.rotate_brain {
            st.cam_brain.yaw += dt * 0.30;
        }
        for v in &mut st.thrust {
            *v *= 0.85;
        }
        if st.manual.is_some() && now >= st.manual_until {
            st.manual = None;
        }
        let alive = scene.fly_state == scene::FlyState::Alive;
        let sensory = scene.fly_sensory(st.manual);
        let _ = brain.cmd.send(sensory);
        if let Ok(o) = brain.out.lock() {
            scene.rates.copy_from_slice(&o.rates);
            motor = o.motor;
            brain_factor = o.speed_factor;
            brain_time = o.time_ms;
        }
        let _ = frog_brain.cmd.send(scene.frog_sensory());
        if let Ok(fo) = frog_brain.out.lock() {
            scene.frog_rates.copy_from_slice(&fo.rates);
            frog_motor = fo.motor;
            scene.frog_motor = frog_motor;
            frog_factor = fo.speed_factor;
        }
        chart.push(dt, motor.spike_rate, (motor.mn9[0] + motor.mn9[1]) / 2.0, motor.da, motor.oa);
        frog_chart.push(dt, frog_motor.spike_rate, (frog_motor.mn9[0] + frog_motor.mn9[1]) / 2.0, frog_motor.da, frog_motor.oa);
        if !st.paused {
            match scene.update_world(dt, st.thrust, &motor) {
                WorldEvent::Caught => {
                    let _ = scene.export_death_csv(std::path::Path::new(DEATH_CSV));
                    st.say(format!(
                        "Lalat dimakan katak (#{}, bertahan {:.1} dtk setelah respawn -> {DEATH_CSV}).",
                        scene.death_log.len(), scene.last_survival_secs
                    ));
                }
                WorldEvent::Starved => {
                    let _ = scene.export_death_csv(std::path::Path::new(DEATH_CSV));
                    st.say(format!(
                        "Lalat mati kelaparan (#{}, bertahan {:.1} dtk setelah respawn -> {DEATH_CSV}).",
                        scene.death_log.len(), scene.last_survival_secs
                    ));
                }
                WorldEvent::Ate => st.say("Kenyang. Makan selesai.".into()),
                WorldEvent::MealStart => st.say("Mulai makan. Kenyang bertahap; dapat diganggu katak.".into()),
                WorldEvent::MealInterrupted => st.say("Makan terganggu katak. Lalat menghindar.".into()),
                WorldEvent::Respawned => st.say("Lalat baru tiba di dunia.".into()),
                WorldEvent::None => {}
            }
        }
        // suara "mamah aku takut" saat takut (audio dipertahankan; teks gelembung dihapus)
        if scene.scared && alive && now.duration_since(st.last_voice) >= Duration::from_secs(5) {
            st.last_voice = now;
            if let Some(c) = play_voice() {
                st.children.push(c);
            }
        }
        st.children.retain_mut(|c| c.try_wait().map(|s| s.is_none()).unwrap_or(false));
        match st.pov {
            PovMode::ThirdPerson => {
                st.cam_world.persp = false;
                let target_pos = match st.follow {
                    FollowTarget::Fly => Some(scene.fly_pos),
                    FollowTarget::Frog => scene.frogs.first().map(|f| f.pos),
                    FollowTarget::Free => None,
                };
                if let Some(tp) = target_pos {
                    let k = (dt * 4.0).min(1.0);
                    for ax in 0..3 {
                        st.cam_world.origin[ax] += (tp[ax] - st.cam_world.origin[ax]) * k;
                    }
                }
            }
            PovMode::FlyFpv => {
                st.cam_world.persp = true;
                st.cam_world.zoom = 1.0;
                st.cam_world.pan_x = 0.0;
                st.cam_world.pan_y = 0.0;
                st.cam_world.origin = [scene.fly_pos[0], scene.fly_pos[1] + 0.12, scene.fly_pos[2]];
                st.cam_world.yaw = std::f32::consts::FRAC_PI_2 - scene.heading;
                st.cam_world.pitch = (-scene.fly_pitch * 0.8 - 0.08).clamp(-0.8, 0.8);
            }
            PovMode::FrogFpv => {
                st.cam_world.persp = true;
                st.cam_world.zoom = 1.0;
                st.cam_world.pan_x = 0.0;
                st.cam_world.pan_y = 0.0;
                if let Some(f) = scene.frogs.first() {
                    let eye = [f.pos[0], f.pos[1] + 0.38, f.pos[2]];
                    st.cam_world.origin = eye;
                    st.cam_world.yaw = std::f32::consts::FRAC_PI_2 - f.heading;
                    let d = dist3(eye, scene.fly_pos).max(1.2);
                    let pitch_to_fly = ((scene.fly_pos[1] - eye[1]) / d).atan().clamp(-0.35, 0.55);
                    let target_p = if f.sees_fly(scene.fly_pos, scene.fly_vel, scene.fly_mode) { pitch_to_fly } else { -0.05 };
                    st.cam_world.pitch += (target_p - st.cam_world.pitch) * (dt * 5.0).min(1.0);
                }
            }
        }
        let mn9_drive = ((motor.mn9[0] + motor.mn9[1]) / 2.0 / MN9_CAP).min(1.0);
        let target = if scene.eating.is_some() { mn9_drive.max(0.9) } else { mn9_drive };
        st.e += (target - st.e) * 0.25;

        // ---- render ---------------------------------------------------------
        let mut screen = Screen::new(w as usize, h as usize);
        let mut imgs: Vec<(u16, u16, Vec<u8>)> = Vec::new();
        if w < 90 || h < 32 {
            screen.put_text(0, 0, "Terminal minimal 90x32. Perbesar ukuran terminal.", C_TITLE);
        } else {
            let title = " FLYPOKE 3D — Otak Lalat (Mangsa) vs Otak Katak (Predator) · Dunia Chunk ";
            let tx = (w as usize).saturating_sub(title.chars().count()) / 2;
            screen.put_text(tx, 0, title, C_TITLE);

            if kitty {
                if let Some(fb) = &mut layout.fb_brain {
                    scene.brain_frame(fb, &st.cam_brain);
                    let png = fb.to_png();
                    imgs.push((2, 1, gfx::kitty_image(&png, 1, layout.bw_fly - 2, layout.brain_h - 2)));
                }
                if let Some(fb) = &mut layout.fb_frog_brain {
                    scene.frog_brain_frame(fb, &st.cam_brain);
                    let png = fb.to_png();
                    imgs.push((2, (layout.bw_fly + 1) as u16, gfx::kitty_image(&png, 3, layout.bw_frog - 2, layout.brain_h - 2)));
                }
                if let Some(fb) = &mut layout.fb_world {
                    scene.world_frame_pov(fb, &st.cam_world, st.e, brain_time as f32 / 1000.0, st.pov);
                    let png = fb.to_png();
                    imgs.push((2, (layout.bw + 1) as u16, gfx::kitty_image(&png, 2, layout.fw - 2, layout.vh - 2)));
                }
                chart.render(&mut layout.cc);
                frog_chart.render(&mut layout.cc_frog);
                layout.cc.render(&mut layout.c_ch, &mut layout.c_co, &mut layout.c_lit);
                layout.cc_frog.render(&mut layout.cf_ch, &mut layout.cf_co, &mut layout.cf_lit);
            } else {
                scene.brain_frame(&mut layout.cb, &st.cam_brain);
                scene.frog_brain_frame(&mut layout.cb_frog, &st.cam_brain);
                chart.render(&mut layout.cc);
                frog_chart.render(&mut layout.cc_frog);
                scene.world_frame_pov(&mut layout.cf, &st.cam_world, st.e, brain_time as f32 / 1000.0, st.pov);
                layout.cb.render(&mut layout.b_ch, &mut layout.b_co, &mut layout.b_lit);
                layout.cb_frog.render(&mut layout.bf_ch, &mut layout.bf_co, &mut layout.bf_lit);
                layout.cc.render(&mut layout.c_ch, &mut layout.c_co, &mut layout.c_lit);
                layout.cc_frog.render(&mut layout.cf_ch, &mut layout.cf_co, &mut layout.cf_lit);
                layout.cf.render(&mut layout.f_ch, &mut layout.f_co, &mut layout.f_lit);
            }

            border(&mut screen, 0, 1, layout.bw_fly, layout.brain_h, " OTAK LALAT · Mangsa (139k LIF) ");
            border(&mut screen, layout.bw_fly, 1, layout.bw_frog, layout.brain_h, " OTAK KATAK · Predator (139k LIF) ");
            border(&mut screen, 0, 1 + layout.brain_h, layout.bw_fly, layout.chart_h,
                   " GRAFIK LALAT · spk/MN9/DA/OA ");
            border(&mut screen, layout.bw_fly, 1 + layout.brain_h, layout.bw_frog, layout.chart_h,
                   " GRAFIK KATAK · spk/lidah/DA/OA ");
            let world_title = match st.pov {
                PovMode::ThirdPerson => match st.follow {
                    FollowTarget::Fly => " DUNIA CHUNK · 3rd-Person Ikuti Lalat (c katak/bebas, v POV) ",
                    FollowTarget::Frog => " DUNIA CHUNK · 3rd-Person Ikuti Katak (c bebas/lalat, v POV) ",
                    FollowTarget::Free => " DUNIA CHUNK · 3rd-Person Kamera Bebas (c lalat/katak, v POV) ",
                },
                PovMode::FlyFpv => " POV FIRST-PERSON LALAT · Mata Majemuk 280° (v ganti POV) ",
                PovMode::FrogFpv => " POV FIRST-PERSON KATAK · Binokular Sergap 70° (v ganti POV) ",
            };
            border(&mut screen, layout.bw, 1, layout.fw, layout.vh, world_title);
            if !kitty {
                screen.blit(1, 2, layout.cb.w, layout.cb.h, &layout.b_ch, &layout.b_co, &layout.b_lit);
                screen.blit(layout.bw_fly + 1, 2, layout.cb_frog.w, layout.cb_frog.h, &layout.bf_ch, &layout.bf_co, &layout.bf_lit);
                screen.blit(layout.bw + 1, 2, layout.cf.w, layout.cf.h, &layout.f_ch, &layout.f_co, &layout.f_lit);
            }
            screen.blit(1, 2 + layout.brain_h, layout.cc.w, layout.cc.h, &layout.c_ch, &layout.c_co, &layout.c_lit);
            screen.blit(layout.bw_fly + 1, 2 + layout.brain_h, layout.cc_frog.w, layout.cc_frog.h, &layout.cf_ch, &layout.cf_co, &layout.cf_lit);
            let mx = format!("{:.0}/s", chart.max_spike());
            screen.put_text(layout.bw_fly.saturating_sub(mx.len() + 2), 2 + layout.brain_h, &mx, C_TEXT);
            let fmx = format!("{:.0}/s", frog_chart.max_spike());
            screen.put_text(layout.bw.saturating_sub(fmx.len() + 2), 2 + layout.brain_h, &fmx, C_TEXT);
            if st.pov != PovMode::ThirdPerson {
                let rx = layout.bw + layout.fw / 2;
                let ry = 1 + layout.vh / 2;
                let r_label = match st.pov {
                    PovMode::FlyFpv => "◁ ── + ── ▷ [FOV 280°]",
                    PovMode::FrogFpv => "⟦ ── ⊕ ── ⟧ [Binokular 70°]",
                    PovMode::ThirdPerson => "",
                };
                screen.put_text(layout.bw + 2, 2, r_label, C_TITLE);
                if !kitty && rx > 2 && ry > 2 {
                    screen.put_text(rx.saturating_sub(1), ry, "┼", C_TITLE);
                }
            }

            let mode_str = match scene.fly_mode {
                scene::FlyMode::Flying => "terbang",
                scene::FlyMode::Perched => "mendarat",
                scene::FlyMode::Grooming => "merapikan diri",
            };
            let mood = if !alive { "mati" } else if scene.scared { "takut" }
                       else if scene.hunger > 0.35 && scene.food_cue { "cari makan" }
                       else if scene.hunger > 0.35 { "lapar" } else { "kenyang" };
            let msg = if Instant::now() < st.msg_until { st.msg.as_str() } else { "" };
            let hh = h as usize;
            screen.put_text(0, hh - 6, &format!(
                " otak lalat(FOV 280°): {:.2}x  aktif {:4}  {:5.0} spk/s  MN9 {:4.1}Hz  vis L/R {:3.0}/{:3.0}  DA {:4.1}  OA {:4.1}  MB {:4.1}/{:4.1}",
                brain_factor, motor.active, motor.spike_rate, (motor.mn9[0] + motor.mn9[1]) * 0.5,
                motor.vis[0], motor.vis[1], motor.da, motor.oa, motor.approach, motor.avoidance), C_TEXT);
            screen.put_text(0, hh - 5, &format!(
                " otak katak(FOV 240°): {:.2}x  aktif {:4}  {:5.0} spk/s  MN9 {:4.1}Hz  vis L/R {:3.0}/{:3.0}  DA {:4.1}  OA {:4.1}  MB {:4.1}/{:4.1}",
                frog_factor, frog_motor.active, frog_motor.spike_rate, (frog_motor.mn9[0] + frog_motor.mn9[1]) * 0.5,
                frog_motor.vis[0], frog_motor.vis[1], frog_motor.da, frog_motor.oa, frog_motor.approach, frog_motor.avoidance), C_TEXT);
            // bar kelaparan lalat
            let filled = ((1.0 - scene.hunger) * 12.0).round() as usize;
            let bar: String = "█".repeat(filled) + &"░".repeat(12 - filled);
            let secs = ((1.0 - scene.hunger) * scene::HUNGER_SECS) as u32;
            let hcol = if scene.hunger < 0.5 { C_SUGAR } else if scene.hunger < 0.75 { C_HUNGER } else { C_BITTER };
            screen.put_text(0, hh - 4, " energi lalat [", C_TEXT);
            screen.put_text(15, hh - 4, &bar, hcol);
            let alive_s = scene.alive_since_respawn as u32;
            screen.put_text(27, hh - 4, &format!(
                "] {:3.0}%  hidup {:02}:{:02}  mati {:02}:{:02}  [{}]  tinggi {:.1}m  makanan {}/chunk  {}",
                (1.0 - scene.hunger) * 100.0, alive_s / 60, alive_s % 60, secs / 60, secs % 60,
                mode_str, scene.fly_pos[1], scene.world.density, mood), C_TEXT);
            // bar kelaparan & memori sinaptik katak (predator)
            let fh = scene.frogs.first().map(|f| f.hunger).unwrap_or(0.0);
            let f_filled = (fh * 12.0).round() as usize;
            let f_bar: String = "█".repeat(f_filled) + &"░".repeat(12 - f_filled);
            let f_col = if fh < 0.25 { C_SUGAR } else if fh < 0.7 { C_HUNGER } else { C_BITTER };
            let f_binoc = scene.frogs.iter().any(|f| f.in_binocular(scene.fly_pos, scene.fly_vel, scene.fly_mode));
            let frog_mood = if scene.frogs.is_empty() { "tidak ada" }
                else if matches!(scene.fly_state, scene::FlyState::Eaten { .. }) { "menelan mangsa" }
                else if fh < 0.25 { "kenyang/istirahat" }
                else if f_binoc && scene.ambush_assoc > 0.15 { "binokular sergap" }
                else if f_binoc { "binokular kejar" }
                else if scene.prey_cue { "perifer->putar" }
                else { "titik buta/patroli" };
            let hb = (frog_motor.learn_app * 8.0).round() as usize;
            let ab = (frog_motor.learn_av * 8.0).round() as usize;
            let hbar: String = "█".repeat(hb) + &"░".repeat(8 - hb);
            let abar: String = "█".repeat(ab) + &"░".repeat(8 - ab);
            screen.put_text(0, hh - 3, " lapar katak  [", C_TEXT);
            screen.put_text(15, hh - 3, &f_bar, f_col);
            screen.put_text(27, hh - 3, &format!(
                "] {:3.0}%  katak {} [{}]  sinapsis buru [{}] {:3.0}%  sergap [{}] {:3.0}%",
                fh * 100.0, scene.frogs.len(), frog_mood,
                hbar, frog_motor.learn_app * 100.0, abar, frog_motor.learn_av * 100.0), C_TEXT);
            // memori sinaptik lalat & pesan
            let fb = (motor.learn_app * 10.0).round() as usize;
            let tb = (motor.learn_av * 10.0).round() as usize;
            let fbar: String = "█".repeat(fb) + &"░".repeat(10 - fb);
            let tbar: String = "█".repeat(tb) + &"░".repeat(10 - tb);
            screen.put_text(0, hh - 2, &format!(
                " sinapsis lalat: makan [{}] {:3.0}%  ancaman [{}] {:3.0}%  mati {}x(akhir {:.1}s)  {}",
                fbar, motor.learn_app * 100.0, tbar, motor.learn_av * 100.0,
                scene.death_log.len(), scene.last_survival_secs, msg), C_TEXT);
            screen.put_text(0, hh - 1,
                " v POV(3rd/Lalat/Katak) c ikuti(lalat/katak/bebas) e ekspor CSV f katak g/G hapus [ ] makanan 1-3 stim z/x zoom p jeda q keluar ",
                C_TITLE);
        }
        out.write_all(screen.to_ansi().as_bytes()).map_err(|e| e.to_string())?;
        for (row, col, bytes) in &imgs {
            execute!(out, MoveTo(*col, *row)).map_err(|e| e.to_string())?;
            out.write_all(bytes).map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        frames += 1;
        if let Some(n) = max_frames {
            if frames >= n { break Ok(()); }
        }
        let elapsed = now.elapsed().as_secs_f32();
        let budget = if kitty { 0.05 } else { 0.033 };
        if elapsed < budget {
            std::thread::sleep(Duration::from_secs_f32(budget - elapsed));
        }
    };
    let _ = brain.stop.send(());
    let _ = frog_brain.stop.send(());
    drop(_guard);
    match result {
        Ok(()) => {
            if !scene.death_log.is_empty() {
                let _ = scene.export_death_csv(std::path::Path::new(DEATH_CSV));
                println!("flyview: {} data kematian diekspor ke {DEATH_CSV}:", scene.death_log.len());
                for r in &scene.death_log {
                    println!(
                        "  mati #{}: {} | bertahan {:.2} dtk setelah respawn | sinapsis makan {:.1}% ancaman {:.1}% | katak buru {:.1}% sergap {:.1}%",
                        r.death_no, r.cause, r.survival_secs,
                        r.fly_learn_food * 100.0, r.fly_learn_threat * 100.0,
                        r.frog_learn_hunt * 100.0, r.frog_learn_ambush * 100.0
                    );
                }
            }
            println!("flyview: {frames} frame dirender, keluar normal");
            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn selftest(data_dir: PathBuf) -> Result<(), String> {
    // 1. Validasi port LIF Rust terhadap hasil Python (gula -> MN9 ~85 Hz)
    let mut sim = BrainSim::new(&data_dir)?;
    let sugar_in = SensoryIn { sugar: true, ..Default::default() };
    let (mut sr, mut sl, mut n) = (0.0f32, 0.0f32, 0);
    for k in 0..200 {
        sim.run_ms(10.0, &sugar_in);
        let m = sim.finish_window();
        if k >= 100 { sr += m.mn9[0]; sl += m.mn9[1]; n += 1; }
    }
    let (r_r, r_l) = (sr / n as f32, sl / n as f32);
    assert!(r_r > 20.0 && r_r < 200.0, "MN9 kanan di luar rentang wajar: {r_r}");
    let mut spont_active = 0;
    for _ in 0..50 {
        sim.run_ms(10.0, &SensoryIn::default());
        spont_active = sim.finish_window().active;
    }
    assert!(spont_active > 0, "otak sunyi tanpa stimulasi — noise gagal");
    // respons neuromodulasi: lapar -> dopamin, takut -> oktopamin, tetap stabil
    let state_in = SensoryIn { hunger: 1.0, fear: 1.0, sugar: true, ..Default::default() };
    let (mut da_sum, mut oa_sum) = (0.0f32, 0.0f32);
    for _ in 0..100 {
        sim.run_ms(10.0, &state_in);
        let m = sim.finish_window();
        da_sum += m.da;
        oa_sum += m.oa;
    }
    assert!(da_sum / 100.0 > 3.0, "dopamin harus merespons lapar");
    assert!(oa_sum / 100.0 > 3.0, "oktopamin harus merespons takut");
    // makan (gula + lapar) harus menghasilkan output motorik MN9
    let meal_in = SensoryIn { sugar: true, ..Default::default() }; // drive lapar ditekan saat makan
    let mut sim3 = BrainSim::new(&data_dir)?;
    let mut mn9_meal = 0.0f32;
    for k in 0..600 {
        sim3.run_ms(10.0, &meal_in);
        let m = sim3.finish_window();
        if k >= 500 { mn9_meal += (m.mn9[0] + m.mn9[1]) / 2.0; }
    }
    assert!(mn9_meal / 100.0 > 15.0, "MN9 harus aktif saat makan: {}", mn9_meal / 100.0);
    // MN9 setelah riwayat noise+lapar, dengan reset saat mulai makan (perilaku thread live)
    let mut sh = BrainSim::new(&data_dir)?;
    let pre = SensoryIn { hunger: 0.4, ..Default::default() };
    for _ in 0..1000 { sh.run_ms(10.0, &pre); sh.finish_window(); }
    sh.reset_state();
    let meal2 = SensoryIn { sugar: true, ..Default::default() };
    let mut mn9h = 0.0f32;
    for k in 0..300 {
        sh.run_ms(10.0, &meal2);
        let m = sh.finish_window();
        if k >= 200 { mn9h += (m.mn9[0] + m.mn9[1]) / 2.0; }
    }
    assert!(mn9h / 100.0 > 15.0, "MN9 harus aktif saat makan setelah riwayat: {}", mn9h / 100.0);
    // stabilitas jangka panjang keadaan patologis (lapar+takut+gula)
    let mut tail = 0.0f32;
    for k in 0..200 {
        sim.run_ms(10.0, &state_in);
        let m = sim.finish_window();
        if k >= 150 { tail += m.spike_rate; }
    }
    assert!(tail / 50.0 < 100_000.0, "jaringan kejang berkepanjangan: {}", tail / 50.0);

    // 2. Dunia chunk: streaming, determinisme, kepadatan makanan
    let mut scene = Scene::load(&data_dir)?;
    assert_eq!(scene.world.chunks.len(), 49, "chunk 7x7 harus termuat");
    assert_eq!(world::terrain_h(5, 7), world::terrain_h(5, 7));
    let fc2 = scene.world.food_count();
    assert!(fc2 > 0, "makanan default harus ada");
    scene.world.set_density(0);
    assert_eq!(scene.world.food_count(), 0, "density 0 harus kosong");
    scene.world.set_density(4);
    assert!(scene.world.food_count() > fc2, "density 4 harus lebih banyak");
    scene.world.set_density(2);

    // 3. Makan: lapar turun, stimulasi gula aktif
    let (key, idx, _) = scene.world.nearest_food(scene.fly_pos, 60.0).expect("ada makanan");
    let fpos = scene.world.chunks[&key].food[idx].pos;
    scene.fly_pos = [fpos[0], fpos[1] + 0.4, fpos[2]];
    scene.hunger = 0.5;
    let ev = scene.update_world(0.016, [0.0; 3], &Motor::default());
    assert_eq!(ev, WorldEvent::MealStart, "kontak makanan harus mulai makan");
    assert!(scene.hunger > 0.4, "kenyang tidak boleh instan");
    for _ in 0..60 { scene.update_world(0.016, [0.0; 3], &Motor::default()); }
    assert!(scene.hunger < 0.5 && scene.hunger > 0.0, "kenyang harus bertahap");
    let mut done = false;
    for _ in 0..400 {
        if scene.update_world(0.016, [0.0; 3], &Motor::default()) == WorldEvent::Ate { done = true; break; }
    }
    assert!(done && (scene.hunger - 0.40).abs() < 1e-3, "1 kali makan harus mengisi 10% kekenyangan (0.50 -> 0.40): {}", scene.hunger);

    // 4. Kelaparan: mati lalu respawn
    scene.hunger = 0.9999;
    let ev = scene.update_world(0.1, [0.0; 3], &Motor::default());
    assert_eq!(ev, WorldEvent::Starved);
    let mut respawned = false;
    for _ in 0..200 {
        if scene.update_world(0.016, [0.0; 3], &Motor::default()) == WorldEvent::Respawned {
            respawned = true;
            break;
        }
    }
    assert!(respawned && (scene.hunger - 0.45).abs() < 1e-3, "respawn harus dalam kondisi lapar 0.45: {}", scene.hunger);

    // 5. Kematian oleh katak: halus, tanpa teleport
    let g = scene.world.ground_y(scene.fly_pos[0], scene.fly_pos[2]);
    scene.fly_pos[1] = g + 0.3;
    scene.frogs.push(Frog::new([scene.fly_pos[0] + 0.3, g, scene.fly_pos[2]]));
    let ev = scene.update_world(0.016, [0.0; 3], &Motor::default());
    assert_eq!(ev, WorldEvent::Caught, "katak 0.5 unit harus menangkap");
    let mut prev = scene.fly_pos;
    let mut max_step = 0.0f32;
    let mut respawned2 = false;
    for _ in 0..240 {
        let ev = scene.update_world(0.016, [0.0; 3], &Motor::default());
        if ev == WorldEvent::Respawned { respawned2 = true; break; }
        if !matches!(scene.fly_state, scene::FlyState::Dead { .. }) {
            max_step = max_step.max(dist3(prev, scene.fly_pos));
        }
        prev = scene.fly_pos;
    }
    assert!(max_step < 0.3, "gerakan tersentak: {max_step} m/frame");
    assert!(respawned2);

    // 6. Plastisitas mushroom body: belajar makan & ancaman via dopamine KC->MBON
    let mut pb = BrainSim::new(&data_dir)?;
    // baseline: bau makanan tanpa reward -> approach rendah, bobot tak berubah
    let food_only = SensoryIn { food_cue: true, ..Default::default() };
    let mut base_app = 0.0f32;
    for k in 0..100 { pb.run_ms(10.0, &food_only); let m = pb.finish_window(); if k >= 50 { base_app += m.approach; } }
    base_app /= 50.0;
    let delta_before = pb.mb_delta();
    // training: bau makanan + reward (makan) -> potentiation KC->MBON_app
    let food_reward = SensoryIn { food_cue: true, reward: 1.0, ..Default::default() };
    let mut trained_app = 0.0f32;
    for k in 0..300 { pb.run_ms(10.0, &food_reward); let m = pb.finish_window(); if k >= 250 { trained_app += m.approach; } }
    trained_app /= 50.0;
    assert!(pb.mb_delta() > delta_before + 0.05, "reward harus mempotensiasi KC->MBON (delta {})", pb.mb_delta());
    assert!(trained_app > base_app, "approach terpelajar harus naik: {base_app} -> {trained_app}");
    // aversive: isyarat predator + punishment -> avoidance naik
    let threat_pun = SensoryIn { threat_cue: true, punishment: 1.0, ..Default::default() };
    let mut av = 0.0f32;
    for k in 0..300 { pb.run_ms(10.0, &threat_pun); let m = pb.finish_window(); if k >= 250 { av += m.avoidance; } }
    av /= 50.0;
    assert!(av > 0.5, "avoidance terpelajar harus muncul: {av}");
    println!("plastisitas MB: approach {:.1}->{:.1} Hz (reward), avoidance {:.1} Hz (punishment), deltaW {:.3}",
             base_app, trained_app, av, pb.mb_delta());
    // scene membaca MBON: approach tinggi -> asosiasi makanan; avoidance + isyarat -> takut
    let mut sl = Scene::load(&data_dir)?;
    sl.fly_pos = [0.0, sl.world.ground_y(0.0, 0.0) + 1.0, 0.0];
    sl.frogs.push(Frog::new([3.0, sl.world.ground_y(3.0, 0.0), 0.0]));
    let learned_motor = Motor { approach: 10.0, avoidance: 10.0, ..Default::default() };
    for _ in 0..20 { sl.update_world(0.016, [0.0; 3], &learned_motor); } // konvergensi low-pass
    assert!(sl.food_assoc > scene::ASSOC_THRESH, "MBON approach -> asosiasi makanan");
    assert!(sl.scared, "MBON avoidance + isyarat katak -> takut");
    // naive (MBON nol) tidak takut
    let mut sn = Scene::load(&data_dir)?;
    sn.fly_pos = [0.0, sn.world.ground_y(0.0, 0.0) + 1.0, 0.0];
    sn.frogs.push(Frog::new([1.0, sn.world.ground_y(1.0, 0.0), 0.0]));
    sn.update_world(0.016, [0.0; 3], &Motor::default());
    assert!(!sn.scared, "lalat naive (MBON nol) belum takut");

    // 6b. Integrasi otak+scene: sesi makan nyata menumbuhkan sinapsis KC->MBON
    let mut ib = BrainSim::new(&data_dir)?;
    let mut is = Scene::load(&data_dir)?;
    is.hunger = 0.5;
    if let Some((key, idx, _)) = is.world.nearest_food(is.fly_pos, 60.0) {
        let fp = is.world.chunks[&key].food[idx].pos;
        is.fly_pos = [fp[0], fp[1] + 0.4, fp[2]];
    }
    let mut meal_started = false;
    let mut learn_after = 0.0f32;
    for _ in 0..1200 {
        let alive = is.fly_state == scene::FlyState::Alive;
        let sensory = SensoryIn {
            sugar: is.eating_t > 0.0,
            hunger: if is.eating_t > 0.0 { 0.0 } else { is.hunger },
            food_cue: is.food_cue && alive,
            reward: if is.eating_t > 0.0 { 1.0 } else { 0.0 },
            punishment: if alive { is.hunger } else { 0.0 },
            ..Default::default()
        };
        ib.run_ms(16.0, &sensory);
        let motor = ib.finish_window();
        if is.update_world(0.016, [0.0; 3], &motor) == WorldEvent::MealStart { meal_started = true; }
        learn_after = motor.learn_app;
    }
    assert!(meal_started, "lalat harus mulai makan saat di atas makanan");
    assert!(learn_after > 0.02, "makan nyata harus menumbuhkan sinapsis KC->MBON: {learn_after}");
    println!("integrasi makan->plastisitas: learn_app {learn_after:.3} setelah sesi makan");

    // 6c. Integrasi ancaman: belajar takut DARI KEMATIAN (punishment PPL1 saat dimakan)
    let mut tb = BrainSim::new(&data_dir)?;
    let mut ts = Scene::load(&data_dir)?;
    ts.fly_pos = [0.0, ts.world.ground_y(0.0, 0.0) + 1.0, 0.0];
    ts.frogs.push(Frog::new([2.0, ts.world.ground_y(2.0, 0.0), 0.0]));
    let (mut learn_av, mut deaths) = (0.0f32, 0u32);
    for _ in 0..2000 {
        let sensory = ts.fly_sensory(None);
        tb.run_ms(16.0, &sensory);
        let motor = tb.finish_window();
        if ts.update_world(0.016, [0.0; 3], &motor) == WorldEvent::Caught { deaths += 1; }
        learn_av = motor.learn_av;
    }
    assert!(deaths >= 1, "lalat naive harus mati dulu untuk belajar: {deaths}");
    assert!(learn_av > 0.02, "kematian harus menumbuhkan sinapsis avoidance: {learn_av}");
    // setelah belajar dari kematian, hadapkan lalat ke katak -> harus takut
    ts.fly_state = scene::FlyState::Alive;
    let fp = ts.frogs[0].pos;
    ts.fly_pos = [fp[0] + 3.0, ts.world.ground_y(fp[0] + 3.0, fp[2]) + 1.0, fp[2]];
    ts.heading = std::f32::consts::PI; // menghadap ke arah katak di fp[0]
    ts.hunger = 0.0; // kenyang -> takut penuh (tanpa penekanan lapar)
    let mut scared_after = false;
    for _ in 0..60 {
        let sensory = ts.fly_sensory(None);
        tb.run_ms(16.0, &sensory);
        let motor = tb.finish_window();
        ts.update_world(0.016, [0.0; 3], &motor);
        if ts.scared { scared_after = true; }
    }
    assert!(scared_after, "lalat harus takut saat menghadapi katak setelah belajar dari kematian");
    println!("integrasi kematian->plastisitas: {deaths} mati, learn_av {learn_av:.3}, takut setelah belajar={scared_after}");

    // 6d. Regresi: lalat hinggap yang takut harus lepas landas (bukan diam di tanah)
    let mut ts2 = Scene::load(&data_dir)?;
    ts2.fly_pos = [0.0, ts2.world.ground_y(0.0, 0.0) + 0.15, 0.0];
    ts2.fly_mode = scene::FlyMode::Perched;
    ts2.frogs.push(Frog::new([4.0, ts2.world.ground_y(4.0, 0.0), 0.0]));
    let fear_motor = Motor { avoidance: 15.0, ..Default::default() };
    for _ in 0..30 { ts2.update_world(0.016, [0.0; 3], &fear_motor); }
    assert!(ts2.scared, "lalat hinggap harus takut saat katak dekat");
    assert_eq!(ts2.fly_mode, scene::FlyMode::Flying, "lalat takut harus lepas landas, bukan diam di tanah");

    // 6e. Tradeoff lapar vs takut: ancaman sama, lalat lapar berani, kenyang takut
    let threat_motor = Motor { avoidance: 4.5, learn_av: 0.25, ..Default::default() };
    let mut hungry = Scene::load(&data_dir)?;
    hungry.fly_pos = [0.0, hungry.world.ground_y(0.0, 0.0) + 1.0, 0.0];
    hungry.frogs.push(Frog::new([5.0, hungry.world.ground_y(5.0, 0.0), 0.0]));
    hungry.hunger = 0.9;
    for _ in 0..30 { hungry.update_world(0.016, [0.0; 3], &threat_motor); }
    assert!(!hungry.scared, "lalat sangat lapar harus berani makan meski ada katak");
    let mut full = Scene::load(&data_dir)?;
    full.fly_pos = [0.0, full.world.ground_y(0.0, 0.0) + 1.0, 0.0];
    full.frogs.push(Frog::new([5.0, full.world.ground_y(5.0, 0.0), 0.0]));
    full.hunger = 0.0;
    for _ in 0..30 { full.update_world(0.016, [0.0; 3], &threat_motor); }
    assert!(full.scared, "lalat kenyang harus takut pada ancaman yang sama");
    // pastikan plafon belajar sinaptik ancaman tembus >60% (tidak mentok di 47%)
    let high_pun = SensoryIn { threat_cue: true, punishment: 1.0, ..Default::default() };
    let mut max_av_learn = 0.0f32;
    for _ in 0..300 {
        pb.run_ms(10.0, &high_pun);
        max_av_learn = max_av_learn.max(pb.finish_window().learn_av);
    }
    assert!(max_av_learn > 0.60, "sinapsis ancaman harus bisa menembus 47% (aktual: {max_av_learn:.3})");

    // 6f. Otak katak (predator): menangkap lalat -> MN9 lidah & sinapsis buru; lalat lolos -> sinapsis sergap
    let mut fb = BrainSim::new_with_seed(&data_dir, 1337)?;
    let mut fs = Scene::load(&data_dir)?;
    fs.fly_pos = [0.0, fs.world.ground_y(0.0, 0.0) + 0.3, 0.0];
    fs.frogs.push(Frog::new([0.4, fs.world.ground_y(0.4, 0.0), 0.0]));
    let (mut frog_mn9, mut hunt_learn, mut ambush_learn) = (0.0f32, 0.0f32, 0.0f32);
    for _ in 0..80 {
        let f_in = fs.frog_sensory();
        fb.run_ms(16.0, &f_in);
        let fm = fb.finish_window();
        fs.frog_motor = fm;
        fs.update_world(0.016, [0.0; 3], &Motor::default());
        frog_mn9 = frog_mn9.max((fm.mn9[0] + fm.mn9[1]) * 0.5);
        hunt_learn = hunt_learn.max(fm.learn_app);
    }
    assert!(frog_mn9 > 10.0, "MN9 otak katak harus aktif menggerakkan lidah saat menangkap: {frog_mn9}");
    assert!(hunt_learn > 0.02, "menangkap lalat harus memperkuat sinapsis buru katak: {hunt_learn}");
    // simulasi gagal sergap (lalat mengelak) -> memperkuat sinapsis sergap
    fs.fly_state = scene::FlyState::Alive;
    fs.scared = true;
    fs.fly_pos = [fs.frogs[0].pos[0] + 3.0, fs.world.ground_y(0.0, 0.0) + 1.5, fs.frogs[0].pos[2]];
    fs.frogs[0].hunger = 0.8;
    fs.frogs[0].missed_t = 0.5;
    for _ in 0..80 {
        fs.frogs[0].missed_t = 0.5;
        let f_in = fs.frog_sensory();
        fb.run_ms(16.0, &f_in);
        let fm = fb.finish_window();
        fs.frog_motor = fm;
        ambush_learn = ambush_learn.max(fm.learn_av);
    }
    assert!(ambush_learn > 0.02, "gagal sergap harus memperkuat sinapsis sergap katak: {ambush_learn}");
    println!("otak katak predator: MN9 lidah {frog_mn9:.1} Hz, sinapsis buru {hunt_learn:.3}, sergap {ambush_learn:.3}");

    // 6g. Penglihatan FOV dunia nyata & titik buta (lalat 280° vs katak 240°/binokular 70°)
    let mut sv = Scene::load(&data_dir)?;
    sv.world.set_density(0); // isolasi sensor visual terhadap katak
    sv.fly_pos = [0.0, sv.world.ground_y(0.0, 0.0) + 0.15, 0.0];
    sv.fly_mode = scene::FlyMode::Perched;
    sv.heading = 0.0; // lalat menghadap +X
    sv.hunger = 0.0;
    let learned_fear = Motor { avoidance: 12.0, learn_av: 0.4, ..Default::default() };
    // katak di titik buta belakang lalat (-X, 180° > 140°): lalat TIDAK melihat katak
    let mut f_blind = Frog::new([-3.0, sv.world.ground_y(-3.0, 0.0), 0.0]);
    f_blind.hunger = 0.0; // diam agar posisi terukur
    sv.frogs.push(f_blind);
    for _ in 0..20 { sv.update_world(0.016, [0.0; 3], &learned_fear); }
    let s_blind = sv.fly_sensory(None);
    assert!(!sv.threat_cue && !sv.scared, "katak di titik buta belakang lalat (180°) tidak boleh terlihat");
    assert!(s_blind.vis_left == 0.0 && s_blind.vis_right == 0.0, "neuron visual lalat harus 0 saat katak di titik buta");
    // lalat berbalik menghadap katak (heading = PI -> sudut 0°): langsung terlihat di binokular depan & takut
    sv.heading = std::f32::consts::PI;
    let s_front = sv.fly_sensory(None);
    assert!(s_front.vis_left > 0.2 && s_front.vis_right > 0.2, "binokular depan lalat harus mengaktifkan kedua mata");
    sv.update_world(0.016, [0.0; 3], &learned_fear);
    assert!(sv.threat_cue && sv.scared, "katak di dalam FOV lalat harus terlihat & memicu takut");
    // katak: binokular depan (0° <= 35°) vs perifer samping (80° <= 120°) vs titik buta belakang (180° > 120°)
    let mut sf = Scene::load(&data_dir)?;
    let mut frog = Frog::new([0.0, sf.world.ground_y(0.0, 0.0), 0.0]);
    frog.heading = 0.0; // katak menghadap +X
    frog.hunger = 0.8;
    sf.frogs.push(frog);
    // 1) lalat di titik buta belakang katak (-X, 180°)
    sf.fly_pos = [-1.2, sf.world.ground_y(-1.2, 0.0) + 0.5, 0.0];
    let fs_blind = sf.frog_sensory();
    assert!(!fs_blind.food_cue && !fs_blind.sugar, "lalat di titik buta belakang katak (180°) tidak boleh terlihat");
    // 2) lalat di penglihatan perifer kiri katak (~80°, di luar binokular ±35° tapi di dalam ±120°)
    sf.fly_pos = [0.2, sf.world.ground_y(0.2, -1.2) + 0.5, -1.2];
    let fs_periph = sf.frog_sensory();
    assert!(fs_periph.food_cue && !fs_periph.sugar, "perifer katak (80°) mendeteksi mangsa tapi belum bisa sergap lidah");
    assert!(fs_periph.vis_left > fs_periph.vis_right * 2.0, "objek di kiri harus mendominasi proyeksi visual kiri");
    // 3) lalat di zona binokular depan katak (+X, 0° <= 35°): terkunci stereoskopik & memicu sergap lidah
    sf.fly_pos = [1.2, sf.world.ground_y(1.2, 0.0) + 0.5, 0.0];
    let fs_binoc = sf.frog_sensory();
    assert!(fs_binoc.food_cue && fs_binoc.sugar, "binokular depan katak (0°) harus memicu refleks sergap lidah");
    assert!(fs_binoc.vis_left > 0.2 && fs_binoc.vis_right > 0.2, "binokular katak mengaktifkan kedua mata");
    println!("penglihatan FOV: lalat 280° (titik buta 80°) & katak 240° (binokular 70°) OK");
    // 6h. Kamuflase Katak Mengintai (Ambush Stealth) & First-Person POV (Lalat + Katak)
    let mut sc_st = Scene::load(&data_dir)?;
    sc_st.fly_pos = [0.0, sc_st.world.ground_y(0.0, 0.0) + 1.0, 0.0];
    sc_st.heading = 0.0;
    sc_st.hunger = 0.0;
    let mut f_stealth = Frog::new([4.8, sc_st.world.ground_y(4.8, 0.0), 0.0]);
    f_stealth.hunger = 0.0; // diam mengintai di tanah (tidak melompat) pada jarak 4.8 m (> 3.5 m)
    sc_st.frogs.push(f_stealth);
    for _ in 0..10 { sc_st.update_world(0.016, [0.0; 3], &learned_fear); }
    assert!(!sc_st.threat_cue && !sc_st.scared, "katak diam mengintai di 4.8m harus terkamuflase (Ambush Stealth)");
    // uji render First-Person POV Lalat dan Katak
    let mut cam_fpv = Camera::new(std::f32::consts::FRAC_PI_2 - sc_st.heading, -0.1, 1.0);
    cam_fpv.persp = true;
    cam_fpv.origin = [sc_st.fly_pos[0], sc_st.fly_pos[1] + 0.12, sc_st.fly_pos[2]];
    let mut cv_fpv = Braille::new(60, 20);
    sc_st.world_frame_pov(&mut cv_fpv, &cam_fpv, 0.0, 0.0, PovMode::FlyFpv);
    let (mut ch_p, mut co_p, mut lit_p) = (vec![0u32; cv_fpv.w * cv_fpv.h], vec![0u16; cv_fpv.w * cv_fpv.h], vec![false; cv_fpv.w * cv_fpv.h]);
    cv_fpv.render(&mut ch_p, &mut co_p, &mut lit_p);
    assert!(lit_p.iter().any(|&b| b), "render First-Person POV Lalat tidak boleh kosong");
    cam_fpv.origin = [sc_st.frogs[0].pos[0], sc_st.frogs[0].pos[1] + 0.38, sc_st.frogs[0].pos[2]];
    cam_fpv.yaw = std::f32::consts::FRAC_PI_2 - sc_st.frogs[0].heading;
    sc_st.world_frame_pov(&mut cv_fpv, &cam_fpv, 0.0, 0.0, PovMode::FrogFpv);
    cv_fpv.render(&mut ch_p, &mut co_p, &mut lit_p);
    assert!(lit_p.iter().any(|&b| b), "render First-Person POV Katak tidak boleh kosong");
    assert!(!ts.death_log.is_empty() && ts.last_survival_secs > 0.0, "death_log harus mencatat waktu bertahan hidup setelah respawn");
    let csv_tmp = std::path::Path::new("death_log_test.csv");
    ts.export_death_csv(csv_tmp)?;
    let csv_txt = std::fs::read_to_string(csv_tmp).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(csv_tmp);
    assert!(csv_txt.contains("survival_after_respawn_s") && csv_txt.lines().count() >= 2, "ekspor CSV kematian tidak valid");
    println!("ekosistem: makan +10% OK, respawn lapar 0.45 OK, kamuflase mengintai OK, POV 1st-person & ekspor CSV kematian OK");

    // 6. Chart + screenshot
    let mut chart = Chart::new(240);
    for i in 0..240 {
        chart.push(0.25, 15000.0 + (i as f32 * 137.0).sin() * 5000.0, 60.0, 12.0, 8.0);
    }
    let mut cc = Braille::new(80, 7);
    chart.render(&mut cc);
    let shot = |cv: &Braille| -> String {
        let (mut ch, mut co, mut lit) = (vec![0u32; cv.w * cv.h], vec![0u16; cv.w * cv.h], vec![false; cv.w * cv.h]);
        cv.render(&mut ch, &mut co, &mut lit);
        (0..cv.h).map(|y| {
            (0..cv.w).map(|x| {
                let i = y * cv.w + x;
                if lit[i] { char::from_u32(ch[i]).unwrap() } else { ' ' }
            }).collect::<String>() + "\n"
        }).collect()
    };
    let chart_text = shot(&cc);
    assert!(chart_text.chars().any(|c| c != ' ' && c != '\n'), "chart kosong");
    std::fs::write("view_chart.txt", chart_text).map_err(|e| e.to_string())?;

    scene.rates.copy_from_slice(&sim.rates);
    let cam = Camera::new(0.6, 0.35, 1.0);
    let mut cb = Braille::new(100, 26);
    scene.brain_frame(&mut cb, &cam);
    let brain_lit = shot(&cb).chars().filter(|c| *c != ' ' && *c != '\n').count();
    std::fs::write("view_brain.txt", shot(&cb)).map_err(|e| e.to_string())?;
    scene.frogs.clear();
    scene.heading = 0.0;
    let g = scene.world.ground_y(scene.fly_pos[0], scene.fly_pos[2]);
    scene.frogs.push(Frog::new([scene.fly_pos[0] + 2.0, g, scene.fly_pos[2]]));
    for _ in 0..20 { scene.update_world(0.016, [0.0; 3], &Motor { avoidance: 10.0, ..Default::default() }); }
    assert!(scene.scared, "lalat harus takut saat katak dekat");
    let mut camw = Camera::new(0.9, 0.42, 2.0);
    camw.origin = scene.fly_pos;
    let mut cf = Braille::new(72, 30);
    scene.world_frame(&mut cf, &camw, 0.8, 0.7);
    std::fs::write("view_world.txt", shot(&cf)).map_err(|e| e.to_string())?;
    assert!(std::path::Path::new(VOICE).exists(), "aset suara hilang");

    println!("LIF Rust: gula -> MN9 R={r_r:.1} L={r_l:.1} Hz (Python: 85.4/52.8)");
    println!("noise spontan: {spont_active} neuron aktif; chunk 7x7 OK; makanan density OK");
    println!("makan OK (lapar reset), kelaparan->mati->respawn OK, kematian katak halus {max_step:.3} m/frame");
    // 7. Grafik raster 32-bit -> PNG
    let mut fbb = gfx::Framebuffer::new(640, 400, 10.0, 20.0);
    scene.brain_frame(&mut fbb, &cam);
    let png_b = fbb.to_png();
    assert_eq!(&png_b[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    std::fs::write("view_brain.png", &png_b).map_err(|e| e.to_string())?;
    let mut fbw = gfx::Framebuffer::new(720, 480, 10.0, 20.0);
    scene.world_frame(&mut fbw, &camw, 0.8, 0.7);
    let png_w = fbw.to_png();
    std::fs::write("view_world.png", &png_w).map_err(|e| e.to_string())?;
    println!("brain render: {brain_lit} sel; screenshot: view_brain.txt, view_world.txt, view_chart.txt");
    Ok(())
}

fn export_deaths_cli(data_dir: PathBuf, secs: f32, out_path: PathBuf) -> Result<(), String> {
    let mut fly_b = BrainSim::new(&data_dir)?;
    let mut frog_b = BrainSim::new_with_seed(&data_dir, 1337)?;
    let mut scene = Scene::load(&data_dir)?;
    scene.spawn_frog();
    let dt = 0.016f32;
    let mut t = 0.0f32;
    while t < secs {
        let f_in = scene.fly_sensory(None);
        let g_in = scene.frog_sensory();
        fly_b.run_ms(16.0, &f_in);
        frog_b.run_ms(16.0, &g_in);
        let fm = fly_b.finish_window();
        scene.frog_motor = frog_b.finish_window();
        scene.update_world(dt, [0.0; 3], &fm);
        t += dt;
    }
    scene.export_death_csv(&out_path)?;
    println!("Diekspor {} data kematian (simulasi {:.0} dtk) ke {:?}:", scene.death_log.len(), secs, out_path);
    for r in &scene.death_log {
        println!(
            "  mati #{}: {} | bertahan {:.2} dtk setelah respawn | sinapsis makan {:.1}% ancaman {:.1}% | katak buru {:.1}% sergap {:.1}%",
            r.death_no, r.cause, r.survival_secs,
            r.fly_learn_food * 100.0, r.fly_learn_threat * 100.0,
            r.frog_learn_hunt * 100.0, r.frog_learn_ambush * 100.0
        );
    }
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut selftest_mode = false;
    let mut max_frames = None;
    let mut export_deaths: Option<(f32, PathBuf)> = None;
    let mut gfx_mode = String::from("auto");
    let mut data_dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../data"));
    while let Some(a) = args.next() {
        match a.as_str() {
            "--selftest" => selftest_mode = true,
            "--frames" => {
                max_frames = args.next().and_then(|s| s.parse().ok());
                if max_frames.is_none() {
                    eprintln!("--frames butuh angka");
                    std::process::exit(2);
                }
            }
            "--export-deaths" => {
                let secs: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(120.0);
                let out_p = PathBuf::from(DEATH_CSV);
                export_deaths = Some((secs, out_p));
            }
            "--data" => {
                if let Some(p) = args.next() { data_dir = PathBuf::from(p); }
            }
            "--gfx" => {
                if let Some(m) = args.next() { gfx_mode = m; }
            }
            other => {
                eprintln!("argumen tidak dikenal: {other}");
                std::process::exit(2);
            }
        }
    }
    let kitty = match gfx_mode.as_str() {
        "kitty" => true,
        "braille" => false,
        _ => std::env::var_os("KITTY_WINDOW_ID").is_some() || std::env::var_os("KITTY_PID").is_some(),
    };
    let result = if let Some((secs, out_p)) = export_deaths {
        export_deaths_cli(data_dir, secs, out_p)
    } else if selftest_mode {
        selftest(data_dir)
    } else {
        run_tui(data_dir, max_frames, kitty)
    };
    if let Err(e) = result {
        eprintln!("flyview: {e}");
        std::process::exit(1);
    }
}
