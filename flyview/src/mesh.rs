//! Mesh triangle untuk rasterizer terisi (ground voxel).

#[derive(Clone, Default)]
pub struct Mesh {
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub colors: Vec<u16>, // warna per triangle
}

impl Mesh {
    pub fn new() -> Self { Self::default() }

    fn vert(&mut self, p: [f32; 3]) -> u32 {
        let i = self.verts.len() as u32;
        self.verts.push(p);
        i
    }

    pub fn tri(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], col: u16) {
        let (ia, ib, ic) = (self.vert(a), self.vert(b), self.vert(c));
        self.tris.push([ia, ib, ic]);
        self.colors.push(col);
    }

    /// Quad a-b-c-d (urutan melingkar) = 2 triangle.
    pub fn quad(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], col: u16) {
        self.tri(a, b, c, col);
        self.tri(a, c, d, col);
    }
}

/// Normal triangle (world space, belum dinormalisasi).
pub fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}
