//! Pembaca data: volume otak 3D (FVB1) + array npy/npz (CSR sinapsis).

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const N_NEURONS: usize = 139_248;

/// Otak 3D: shell soma asli + volume aproksimasi sinapsis (lihat make_brain_volume.py).
pub struct BrainVolume {
    pub shell: Vec<f32>,     // xyz ternormalisasi [-1,1], urut root_id
    pub vol: Vec<f32>,       // titik volume (aproksimasi posisi sinapsis)
    pub vol_pre: Vec<u32>,   // indeks neuron presinaptik per titik volume
}

pub fn load_brain_volume(data_dir: &Path) -> Result<BrainVolume, String> {
    let path = data_dir.join("brain_volume.bin");
    let buf = std::fs::read(&path)
        .map_err(|e| format!("{path:?}: {e} (buat dulu: uv run python ../make_brain_volume.py)"))?;
    if buf.len() < 12 || &buf[..4] != b"FVB1" {
        return Err("brain_volume.bin bukan format FVB1".into());
    }
    let n_shell = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let n_vol = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    if n_shell != N_NEURONS {
        return Err(format!("shell {n_shell} != {N_NEURONS}"));
    }
    let need = 12 + n_shell * 12 + n_vol * 12 + n_vol * 4;
    if buf.len() < need {
        return Err("brain_volume.bin terpotong".into());
    }
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let mut off = 12;
    let shell = f32s(&buf[off..off + n_shell * 12]);
    off += n_shell * 12;
    let vol = f32s(&buf[off..off + n_vol * 12]);
    off += n_vol * 12;
    let vol_pre: Vec<u32> = buf[off..off + n_vol * 4].chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if vol_pre.iter().any(|&i| i as usize >= N_NEURONS) {
        return Err("vol_pre di luar rentang neuron".into());
    }
    Ok(BrainVolume { shell, vol, vol_pre })
}

// ---- npy minimal (dtype <f4 / <i4 / <i8, C order) ----------------------------
fn npy_parts(buf: &[u8]) -> Result<(String, Vec<usize>, &[u8]), String> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        return Err("bukan file npy".into());
    }
    let (hlen, start) = match buf[6] {
        1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10),
        2 | 3 => (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12),
        v => return Err(format!("versi npy {v} tidak didukung")),
    };
    let header = std::str::from_utf8(&buf[start..start + hlen]).map_err(|_| "header bukan utf8")?;
    let descr = header.split("'descr': '").nth(1).and_then(|s| s.split('\'').next())
        .ok_or("descr tidak ditemukan")?.to_string();
    let shape_s = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next())
        .ok_or("shape tidak ditemukan")?;
    let shape: Vec<usize> = shape_s.split(',')
        .map(|s| s.trim()).filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("shape buruk: {s}")))
        .collect::<Result<_, _>>()?;
    if header.contains("'fortran_order': True") {
        return Err("fortran_order tidak didukung".into());
    }
    Ok((descr, shape, &buf[start + hlen..]))
}

pub fn read_f32(buf: &[u8]) -> Result<Vec<f32>, String> {
    let (descr, shape, data) = npy_parts(buf)?;
    if descr != "<f4" { return Err(format!("dtype {descr} != <f4")); }
    let n: usize = shape.iter().product();
    if data.len() < n * 4 { return Err("data npy terpotong".into()); }
    Ok(data[..n * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

pub fn read_i64(buf: &[u8]) -> Result<Vec<i64>, String> {
    let (descr, shape, data) = npy_parts(buf)?;
    if descr != "<i8" { return Err(format!("dtype {descr} != <i8")); }
    let n: usize = shape.iter().product();
    if data.len() < n * 8 { return Err("data npy terpotong".into()); }
    Ok(data[..n * 8].chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect())
}

pub fn read_i32(buf: &[u8]) -> Result<Vec<i32>, String> {
    let (descr, shape, data) = npy_parts(buf)?;
    if descr != "<i4" { return Err(format!("dtype {descr} != <i4")); }
    let n: usize = shape.iter().product();
    if data.len() < n * 4 { return Err("data npy terpotong".into()); }
    Ok(data[..n * 4].chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

pub fn npz_entry(path: &Path, name: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut ar = zip::ZipArchive::new(file).map_err(|e| format!("npz: {e}"))?;
    let mut f = ar.by_name(name).map_err(|e| format!("{name}: {e}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| format!("{name}: {e}"))?;
    Ok(buf)
}

