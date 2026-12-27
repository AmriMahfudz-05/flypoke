//! Aset sprite pixel-art ala Minish Cap (2.5D), multi-arah (depan/belakang/samping).
//! Sprite di-generate sekali (persisten/cache) dari grid karakter.
//! Arah: 0 = depan (menghadap kamera), 1 = belakang, 2 = samping kanan.
//! Samping kiri = cermin samping kanan (flip_x).

#[derive(Clone)]
pub struct Sprite {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>, // RGBA
}

impl Sprite {
    /// Cermin horizontal (untuk arah kiri dari sprite kanan).
    pub fn flip_x(&self) -> Sprite {
        let mut px = vec![0u8; self.w * self.h * 4];
        for y in 0..self.h {
            for x in 0..self.w {
                let src = (y * self.w + x) * 4;
                let dst = (y * self.w + (self.w - 1 - x)) * 4;
                px[dst..dst + 4].copy_from_slice(&self.px[src..src + 4]);
            }
        }
        Sprite { w: self.w, h: self.h, px }
    }
}

fn color_of(c: char) -> Option<[u8; 4]> {
    let rgb = match c {
        'o' => [24, 20, 28],
        'b' => [214, 148, 52],
        'B' => [150, 96, 32],
        'h' => [242, 198, 100],
        'w' => [198, 216, 234],
        'W' => [246, 246, 250],
        'e' => [226, 54, 54],
        'E' => [150, 28, 28],
        'p' => [255, 122, 182],
        'l' => [70, 48, 34],
        'g' => [74, 170, 74],
        'G' => [36, 116, 44],
        'F' => [124, 214, 112],
        'k' => [16, 16, 20],
        't' => [118, 76, 36],
        'T' => [86, 54, 26],
        'L' => [52, 150, 60],
        'd' => [30, 104, 40],
        'y' => [255, 214, 70],
        'Y' => [206, 152, 36],
        _ => return None,
    };
    Some([rgb[0], rgb[1], rgb[2], 255])
}

fn from_grid(rows: &[&str]) -> Sprite {
    let h = rows.len();
    let w = rows.iter().map(|r| r.chars().count()).max().unwrap_or(0);
    let mut px = vec![0u8; w * h * 4];
    for (y, row) in rows.iter().enumerate() {
        for (x, c) in row.chars().enumerate() {
            if let Some(col) = color_of(c) {
                let i = (y * w + x) * 4;
                px[i..i + 4].copy_from_slice(&col);
            }
        }
    }
    Sprite { w, h, px }
}

// ---- LALAT -----------------------------------------------------------------

fn fly_front(frame: usize) -> Sprite {
    let wings = if frame == 0 {
        ["..oo........oo..", ".owwo......owwo.", "owwwwo....owwwwo", "owWwwoooooowWwwo"]
    } else {
        ["...oo......oo...", "..owwo....owwo..", ".owwwwo..owwwwo.", ".owWwoooooowWwo."]
    };
    from_grid(&[
        wings[0], wings[1], wings[2], wings[3],
        ".owwoeEoeEowwo..",
        "..oooeEoeEooo...",
        "....obbbbbo.....",
        "...obhbbbhbo....",
        "...obBbbbBbo....",
        "....obBbBbo.....",
        ".....obBbo......",
        ".....oppo.......",
        "......pp........",
    ])
}

fn fly_back(frame: usize) -> Sprite {
    let wings = if frame == 0 {
        ["..oo........oo..", ".owwo......owwo.", "owwwwo....owwwwo", "owWwwoooooowWwwo"]
    } else {
        ["...oo......oo...", "..owwo....owwo..", ".owwwwo..owwwwo.", ".owWwoooooowWwo."]
    };
    from_grid(&[
        wings[0], wings[1], wings[2], wings[3],
        ".owwoobbbboowwo.",
        "..ooobBbBbooo...",
        "....obbbbbo.....",
        "...obBbbbBbo....",
        "...obhbbbhbo....",
        "...obBbbbBbo....",
        "....obBbBbo.....",
        ".....obBbo......",
        "......oo........",
    ])
}

fn fly_side(frame: usize) -> Sprite {
    let wing = if frame == 0 {
        ["......ooooo.......", ".....owWWwwo......", "....owWWwwwwo.....", "...oobwwwwwbo....."]
    } else {
        [".......oooo.......", "......owWwwo......", ".....owWWwwwo.....", "...oobwwwwwbo....."]
    };
    from_grid(&[
        wing[0], wing[1], wing[2], wing[3],
        "..obbbboowwbo.....",
        ".obBbbboeeobo.....",
        ".obBbbboEeo.po....",
        "..obBbbooo..ppo...",
        "...obbo.....po....",
        "....oo......o.....",
        "...l.l.l..........",
        "..l..l..l.........",
    ])
}

pub fn fly_dir(dir: usize, frame: usize) -> Sprite {
    match dir {
        0 => fly_front(frame),
        1 => fly_back(frame),
        _ => fly_side(frame),
    }
}

// ---- KATAK -----------------------------------------------------------------

fn frog_front(frame: usize) -> Sprite {
    let legs = if frame == 0 {
        [".oGgo......oGgo.", "oGGgo......oGGgo", ".ooo........ooo."]
    } else {
        [".oGgo......oGgo.", "oGGgo......oGGgo", "oGgo........oGgo"]
    };
    from_grid(&[
        "..oo........oo..",
        ".oWWo......oWWo.",
        ".oWko......oWko.",
        ".oooooggggooooo.",
        "..ogFggggggFgo..",
        ".oggggggggggggo.",
        "oggggooooooggggo",
        "ogGggggggggggGgo",
        ".ogGggggggggGgo.",
        legs[0], legs[1], legs[2],
    ])
}

fn frog_back(frame: usize) -> Sprite {
    let legs = if frame == 0 {
        [".oGgo......oGgo.", "oGGgo......oGGgo", ".ooo........ooo."]
    } else {
        [".oGgo......oGgo.", "oGGgo......oGGgo", "oGgo........oGgo"]
    };
    from_grid(&[
        "..oo........oo..",
        ".oWWo......oWWo.",
        ".oWko......oWko.",
        ".oooooggggooooo.",
        "..oggggggggggo..",
        ".ogGggggggggGgo.",
        "ogGggggggggggGgo",
        "ogGggggggggggGgo",
        ".oggggggggggggo.",
        legs[0], legs[1], legs[2],
    ])
}

fn frog_side(frame: usize) -> Sprite {
    let hind = if frame == 0 {
        [".oGgoooooggo....", "oGGgo...oGgo....", ".ooo.....ooo...."]
    } else {
        [".oGgooooooggo...", "oGGgo....oGgo...", "oGgo......ooo..."]
    };
    from_grid(&[
        "..........oo....",
        ".........oWWo...",
        ".........oWko...",
        "....ooooooogo...",
        "...ogFgggggggo..",
        "..oggggggggggo..",
        ".oggggggggggggo.",
        "ogGgggggggggggo.",
        "ogGgggggggggooo.",
        "oggggggggggo....",
        hind[0], hind[1], hind[2],
    ])
}

pub fn frog_dir(dir: usize, frame: usize) -> Sprite {
    match dir {
        0 => frog_front(frame),
        1 => frog_back(frame),
        _ => frog_side(frame),
    }
}

// ---- OBJEK -----------------------------------------------------------------

pub fn tree() -> Sprite {
    from_grid(&[
        "....oooooo....",
        "..ooLLLLLLoo..",
        ".oLLLLLLLLLLo.",
        "oLLLddLLLLddLo",
        "oLLddLLLLLLdLo",
        "oLLLLLddLLLLLo",
        "oLddLLLLLLddLo",
        ".oLLLLLLLLLLo.",
        "..ooLLLLLLoo..",
        "....oooooo....",
        ".....oTTo.....",
        ".....oTTo.....",
        ".....oTTo.....",
        ".....oTTo.....",
        "....ooTTToo...",
    ])
}

pub fn food() -> Sprite {
    from_grid(&[
        ".oooooo.",
        "oyyyyyYo",
        "oyWyyyYo",
        "oyyyyyYo",
        "oyyyyyYo",
        "oYYYYYYo",
        ".oooooo.",
    ])
}

pub fn shadow(w: usize, h: usize) -> Sprite {
    let mut px = vec![0u8; w * h * 4];
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let (rx, ry) = (w as f32 / 2.0, h as f32 / 2.0);
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let dy = (y as f32 + 0.5 - cy) / ry;
            let d = dx * dx + dy * dy;
            if d <= 1.0 {
                let a = ((1.0 - d) * 110.0) as u8;
                let i = (y * w + x) * 4;
                px[i] = 10; px[i + 1] = 14; px[i + 2] = 10; px[i + 3] = a;
            }
        }
    }
    Sprite { w, h, px }
}

/// Kumpulan sprite persisten (di-generate sekali, di-cache di Scene).
pub struct Sprites {
    pub fly: [[Sprite; 2]; 3],  // [arah][frame]
    pub frog: [[Sprite; 2]; 3],
    pub tree: Sprite,
    pub food: Sprite,
    pub shadow: Sprite,
}

impl Sprites {
    pub fn new() -> Self {
        let fly = [
            [fly_dir(0, 0), fly_dir(0, 1)],
            [fly_dir(1, 0), fly_dir(1, 1)],
            [fly_dir(2, 0), fly_dir(2, 1)],
        ];
        let frog = [
            [frog_dir(0, 0), frog_dir(0, 1)],
            [frog_dir(1, 0), frog_dir(1, 1)],
            [frog_dir(2, 0), frog_dir(2, 1)],
        ];
        Self { fly, frog, tree: tree(), food: food(), shadow: shadow(24, 10) }
    }
}
