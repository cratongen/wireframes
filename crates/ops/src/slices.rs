use rayon::prelude::*;
use wireframes_core::vec3::sub;
use wireframes_core::{Aabb, Error, Mesh, Result};

use crate::measure::{CHUNK, check_closed_oriented, neumaier_add, sum_by};

/// A triangle clipped by at most 6 box planes has at most 9 vertices.
const MAX_POLY: usize = 12;

/// Zero-allocation ping-pong stack buffer for Sutherland-Hodgman clipping.
struct ClipScratch {
    a: [[f64; 3]; MAX_POLY],
    b: [[f64; 3]; MAX_POLY],
    len: usize,
    in_b: bool,
}

impl ClipScratch {
    #[inline]
    fn new() -> Self {
        Self {
            a: [[0.0; 3]; MAX_POLY],
            b: [[0.0; 3]; MAX_POLY],
            len: 0,
            in_b: false,
        }
    }

    #[inline]
    fn reset(&mut self, tri: [[f64; 3]; 3]) {
        self.a[0] = tri[0];
        self.a[1] = tri[1];
        self.a[2] = tri[2];
        self.len = 3;
        self.in_b = false;
    }

    #[inline]
    fn slice(&self) -> &[[f64; 3]] {
        if self.in_b {
            &self.b[..self.len]
        } else {
            &self.a[..self.len]
        }
    }

    #[inline]
    fn clip(&mut self, axis: usize, at: f64, keep: impl Fn(f64) -> bool) {
        if self.len == 0 {
            return;
        }
        if self.in_b {
            self.len = clip_into(&self.b[..self.len], &mut self.a, axis, at, keep);
            self.in_b = false;
        } else {
            self.len = clip_into(&self.a[..self.len], &mut self.b, axis, at, keep);
            self.in_b = true;
        }
    }
}

/// Sutherland-Hodgman keeping the part where `keep(p[axis])`; `at` is the cut.
#[inline]
fn clip_into(
    src: &[[f64; 3]],
    dst: &mut [[f64; 3]; MAX_POLY],
    axis: usize,
    at: f64,
    keep: impl Fn(f64) -> bool,
) -> usize {
    let n = src.len();
    if n == 0 {
        return 0;
    }
    let mut out = 0usize;
    let mut a = src[0];
    let mut ia = keep(a[axis]);
    for i in 0..n {
        let b = src[if i + 1 < n { i + 1 } else { 0 }];
        let ib = keep(b[axis]);
        if ia {
            dst[out] = a;
            out += 1;
        }
        if ia != ib {
            let t = (at - a[axis]) / (b[axis] - a[axis]);
            let mut p = [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ];
            p[axis] = at;
            dst[out] = p;
            out += 1;
        }
        a = b;
        ia = ib;
    }
    out
}

/// Twice the signed clamped-column volume under a polygon lying in `z in [0, dz]`.
#[inline]
fn fan_inside(poly: &[[f64; 3]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let p0 = poly[0];
    let mut sum = 0.0;
    for i in 1..n - 1 {
        let p1 = poly[i];
        let p2 = poly[i + 1];
        let a2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        sum += a2 * ((p0[2] + p1[2] + p2[2]) / 3.0);
    }
    sum
}

/// Twice the signed plan area of a polygon.
#[inline]
fn fan_plan_area2(poly: &[[f64; 3]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let p0 = poly[0];
    let mut sum = 0.0;
    for i in 1..n - 1 {
        let p1 = poly[i];
        let p2 = poly[i + 1];
        sum += (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
    }
    sum
}

/// Z-clip the polygon currently in `scratch` (with `z` in `[min_z, max_z]`) against `[0, dz]`
/// and return its clamped-column volume contribution.
#[inline]
fn z_clip_volume(scratch: &mut ClipScratch, min_z: f64, max_z: f64, dz: f64) -> f64 {
    if min_z < 0.0 {
        scratch.clip(2, 0.0, |z| z >= 0.0);
        if scratch.len < 3 {
            return 0.0;
        }
    }
    if max_z <= dz {
        return 0.5 * fan_inside(scratch.slice());
    }
    let mut mid = [[0.0; 3]; MAX_POLY];
    let mut top = [[0.0; 3]; MAX_POLY];
    let src = scratch.slice();
    let mid_len = clip_into(src, &mut mid, 2, dz, |z| z <= dz);
    // Strict, so a piece lying in the plane `z = zmax` counts once.
    let top_len = clip_into(src, &mut top, 2, dz, |z| z > dz);
    0.5 * (fan_inside(&mid[..mid_len]) + fan_plan_area2(&top[..top_len]) * dz)
}

#[inline]
fn face_box_volume(raw_c: [[f64; 3]; 3], bmin: [f64; 3], d: [f64; 3]) -> f64 {
    let c = [
        sub(raw_c[0], bmin),
        sub(raw_c[1], bmin),
        sub(raw_c[2], bmin),
    ];
    let min_x = c[0][0].min(c[1][0]).min(c[2][0]);
    let max_x = c[0][0].max(c[1][0]).max(c[2][0]);
    if max_x < 0.0 || min_x > d[0] {
        return 0.0;
    }
    let min_y = c[0][1].min(c[1][1]).min(c[2][1]);
    let max_y = c[0][1].max(c[1][1]).max(c[2][1]);
    if max_y < 0.0 || min_y > d[1] {
        return 0.0;
    }
    let min_z = c[0][2].min(c[1][2]).min(c[2][2]);
    let max_z = c[0][2].max(c[1][2]).max(c[2][2]);
    if max_z <= 0.0 {
        return 0.0;
    }

    if min_x >= 0.0 && max_x <= d[0] && min_y >= 0.0 && max_y <= d[1] {
        let a2 =
            (c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[1][1] - c[0][1]) * (c[2][0] - c[0][0]);
        if a2 == 0.0 {
            return 0.0;
        }
        if min_z >= d[2] {
            return 0.5 * a2 * d[2];
        }
        if min_z >= 0.0 && max_z <= d[2] {
            return 0.5 * a2 * ((c[0][2] + c[1][2] + c[2][2]) / 3.0);
        }
        let mut scratch = ClipScratch::new();
        scratch.reset(c);
        return z_clip_volume(&mut scratch, min_z, max_z, d[2]);
    }

    let mut scratch = ClipScratch::new();
    scratch.reset(c);
    if min_x < 0.0 {
        scratch.clip(0, 0.0, |x| x >= 0.0);
    }
    if max_x > d[0] && scratch.len >= 3 {
        scratch.clip(0, d[0], |x| x <= d[0]);
    }
    if min_y < 0.0 && scratch.len >= 3 {
        scratch.clip(1, 0.0, |y| y >= 0.0);
    }
    if max_y > d[1] && scratch.len >= 3 {
        scratch.clip(1, d[1], |y| y <= d[1]);
    }
    if scratch.len < 3 {
        return 0.0;
    }
    let poly = scratch.slice();
    let mut p_min_z = poly[0][2];
    let mut p_max_z = p_min_z;
    for p in &poly[1..] {
        p_min_z = p_min_z.min(p[2]);
        p_max_z = p_max_z.max(p[2]);
    }
    if p_max_z <= 0.0 {
        return 0.0;
    }
    if p_min_z >= d[2] {
        return 0.5 * fan_plan_area2(poly) * d[2];
    }
    if p_min_z >= 0.0 && p_max_z <= d[2] {
        return 0.5 * fan_inside(poly);
    }
    z_clip_volume(&mut scratch, p_min_z, p_max_z, d[2])
}

/// Whether any of `faces` has a point in the closed box.
pub fn box_meets(mesh: &Mesh, faces: &[u32], b: &Aabb) -> bool {
    let d = sub(b.max, b.min);
    if d[0] < 0.0 || d[1] < 0.0 || d[2] < 0.0 {
        return false;
    }
    let mut scratch = ClipScratch::new();
    for &f in faces {
        let c = mesh.corners(f).map(|p| sub(p, b.min));
        let min_x = c[0][0].min(c[1][0]).min(c[2][0]);
        let max_x = c[0][0].max(c[1][0]).max(c[2][0]);
        if max_x < 0.0 || min_x > d[0] {
            continue;
        }
        let min_y = c[0][1].min(c[1][1]).min(c[2][1]);
        let max_y = c[0][1].max(c[1][1]).max(c[2][1]);
        if max_y < 0.0 || min_y > d[1] {
            continue;
        }
        let min_z = c[0][2].min(c[1][2]).min(c[2][2]);
        let max_z = c[0][2].max(c[1][2]).max(c[2][2]);
        if max_z < 0.0 || min_z > d[2] {
            continue;
        }
        // Any corner inside the closed box survives all 6 half-space clips.
        for p in &c {
            if p[0] >= 0.0
                && p[0] <= d[0]
                && p[1] >= 0.0
                && p[1] <= d[1]
                && p[2] >= 0.0
                && p[2] <= d[2]
            {
                return true;
            }
        }
        scratch.reset(c);
        if min_x < 0.0 {
            scratch.clip(0, 0.0, |x| x >= 0.0);
        }
        if max_x > d[0] && scratch.len > 0 {
            scratch.clip(0, d[0], |x| x <= d[0]);
        }
        if min_y < 0.0 && scratch.len > 0 {
            scratch.clip(1, 0.0, |y| y >= 0.0);
        }
        if max_y > d[1] && scratch.len > 0 {
            scratch.clip(1, d[1], |y| y <= d[1]);
        }
        if min_z < 0.0 && scratch.len > 0 {
            scratch.clip(2, 0.0, |z| z >= 0.0);
        }
        if max_z > d[2] && scratch.len > 0 {
            scratch.clip(2, d[2], |z| z <= d[2]);
        }
        if scratch.len > 0 {
            return true;
        }
    }
    false
}

/// Volume of the solid inside an axis-aligned box, by clamped-column integration.
pub fn box_volume(mesh: &Mesh, faces: &[u32], b: &Aabb) -> f64 {
    let d = sub(b.max, b.min);
    if faces.is_empty() || d[0] <= 0.0 || d[1] <= 0.0 || d[2] <= 0.0 {
        return 0.0;
    }
    let s = sum_by(faces.len(), |k| {
        [face_box_volume(mesh.corners(faces[k]), b.min, d)]
    });
    s[0]
}

fn elevation_chunk(
    verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    ox: f64,
    oy: f64,
    active_edges: &[f64],
    start: usize,
    end: usize,
) -> Vec<f64> {
    let active_len = active_edges.len() - 1;
    let mut straddle_s = vec![0.0f64; active_len];
    let mut straddle_c = vec![0.0f64; active_len];
    let mut above_diff_s = vec![0.0f64; active_len];
    let mut above_diff_c = vec![0.0f64; active_len];
    let mut scratch = ClipScratch::new();

    for &[i0, i1, i2] in &tris[start..end] {
        let p0 = verts[i0 as usize];
        let p1 = verts[i1 as usize];
        let p2 = verts[i2 as usize];
        let x0 = p0[0] - ox;
        let y0 = p0[1] - oy;
        let z0 = p0[2];
        let x1 = p1[0] - ox;
        let y1 = p1[1] - oy;
        let z1 = p1[2];
        let x2 = p2[0] - ox;
        let y2 = p2[1] - oy;
        let z2 = p2[2];
        let a2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if a2 == 0.0 {
            continue;
        }
        let z_min = z0.min(z1).min(z2);
        let z_max = z0.max(z1).max(z2);

        // Slabs `0..lo_slab` have `e_hi <= z_min` (pure above: `0.5 * a2 * dz`).
        // Slabs `lo_slab..hi_slab` straddle `[z_min, z_max]`.
        // Slabs `hi_slab..` have `e_lo >= z_max` (contribute 0).
        let lo_slab = active_edges
            .partition_point(|&e| e <= z_min)
            .saturating_sub(1);
        let hi_slab = active_edges.partition_point(|&e| e < z_max).min(active_len);

        if lo_slab > 0 {
            neumaier_add(
                &mut above_diff_s[lo_slab - 1],
                &mut above_diff_c[lo_slab - 1],
                0.5 * a2,
            );
        }
        for s in lo_slab..hi_slab {
            let e_lo = active_edges[s];
            let e_hi = active_edges[s + 1];
            let v = if z_min >= e_lo && z_max <= e_hi {
                0.5 * a2 * (((z0 - e_lo) + (z1 - e_lo) + (z2 - e_lo)) / 3.0)
            } else {
                scratch.reset([
                    [x0, y0, z0 - e_lo],
                    [x1, y1, z1 - e_lo],
                    [x2, y2, z2 - e_lo],
                ]);
                z_clip_volume(&mut scratch, z_min - e_lo, z_max - e_lo, e_hi - e_lo)
            };
            neumaier_add(&mut straddle_s[s], &mut straddle_c[s], v);
        }
    }

    let mut out = vec![0.0f64; active_len];
    let mut run_s = 0.0;
    let mut run_c = 0.0;
    for s in (0..active_len).rev() {
        neumaier_add(&mut run_s, &mut run_c, above_diff_s[s] + above_diff_c[s]);
        let above_v = (run_s + run_c) * (active_edges[s + 1] - active_edges[s]);
        let mut ss = straddle_s[s];
        let mut sc = straddle_c[s];
        neumaier_add(&mut ss, &mut sc, above_v);
        out[s] = ss + sc;
    }
    out
}

/// Solid volume between consecutive `edges` (strictly increasing, at least 2).
pub fn volume_by_elevation(mesh: &Mesh, edges: &[f64]) -> Result<Vec<f64>> {
    if edges.len() < 2 {
        return Err(Error::invalid(format!(
            "edges needs at least 2 values, got {}",
            edges.len()
        )));
    }
    if let Some(i) = (0..edges.len()).find(|&i| !edges[i].is_finite()) {
        return Err(Error::invalid(format!(
            "edges must be finite: edge {i} is {}",
            edges[i]
        )));
    }
    if let Some(i) = (1..edges.len()).find(|&i| edges[i] <= edges[i - 1]) {
        return Err(Error::invalid(format!(
            "edges must be strictly increasing: edge {i} is {} after {}",
            edges[i],
            edges[i - 1]
        )));
    }
    check_closed_oriented(mesh, "volume_by_elevation")?;
    let n_slabs = edges.len() - 1;
    let nf = mesh.n_faces();
    if nf == 0 {
        return Ok(vec![0.0; n_slabs]);
    }
    let bounds = mesh.bounds().expect("a closed mesh has vertices");
    let first_active = edges
        .partition_point(|&e| e <= bounds.min[2])
        .saturating_sub(1)
        .min(n_slabs);
    let last_active = edges.partition_point(|&e| e < bounds.max[2]).min(n_slabs);
    if first_active >= last_active {
        return Ok(vec![0.0; n_slabs]);
    }

    let active_edges = &edges[first_active..=last_active];
    let active_len = last_active - first_active;
    let verts = mesh.vertices();
    let tris = mesh.triangles();
    let (ox, oy) = (bounds.min[0], bounds.min[1]);

    let mut result = vec![0.0; n_slabs];
    let n_chunks = nf.div_ceil(CHUNK);
    if n_chunks == 1 {
        let single = elevation_chunk(verts, tris, ox, oy, active_edges, 0, nf);
        result[first_active..last_active].copy_from_slice(&single);
        return Ok(result);
    }

    let mut total_s = vec![0.0f64; active_len];
    let mut total_c = vec![0.0f64; active_len];
    let wave_chunks = (4_000_000 / active_len).clamp(1, n_chunks);
    let mut c0 = 0;
    while c0 < n_chunks {
        let c1 = (c0 + wave_chunks).min(n_chunks);
        let partials: Vec<Vec<f64>> = (c0..c1)
            .into_par_iter()
            .map(|c| {
                elevation_chunk(
                    verts,
                    tris,
                    ox,
                    oy,
                    active_edges,
                    c * CHUNK,
                    nf.min((c + 1) * CHUNK),
                )
            })
            .collect();
        for p in partials {
            for s in 0..active_len {
                neumaier_add(&mut total_s[s], &mut total_c[s], p[s]);
            }
        }
        c0 = c1;
    }
    for s in 0..active_len {
        result[first_active + s] = total_s[s] + total_c[s];
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::volume;
    use proptest::prelude::*;
    use wireframes_core::fixtures;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * 1f64.max(a.abs()).max(b.abs())
    }

    fn all(m: &Mesh) -> Vec<u32> {
        (0..m.n_faces() as u32).collect()
    }

    #[test]
    fn the_empty_solid_has_no_volume_per_elevation() {
        let v = volume_by_elevation(&Mesh::empty(), &[0.0, 1.0, 2.0]).unwrap();
        assert_eq!(v, [0.0, 0.0]);
    }

    #[test]
    fn box_volume_of_a_cube_part() {
        let m = fixtures::cube();
        let b = Aabb {
            min: [0.5, -1.0, 0.25],
            max: [2.0, 0.5, 0.75],
        };
        assert!(close(box_volume(&m, &all(&m), &b), 0.5 * 0.5 * 0.5));
        let t = fixtures::tetrahedron();
        let b = Aabb {
            min: [-1.0; 3],
            max: [2.0, 2.0, 0.5],
        };
        assert!(close(box_volume(&t, &all(&t), &b), 1.0 / 6.0 - 1.0 / 48.0));
    }

    #[test]
    fn faces_in_the_box_top_count_once() {
        let m = fixtures::cube();
        let b = Aabb {
            min: [0.0; 3],
            max: [1.0; 3],
        };
        assert!(close(box_volume(&m, &all(&m), &b), 1.0));
    }

    #[test]
    fn elevation_slabs_sum_to_the_volume() {
        let s = fixtures::translated(&fixtures::sphere(3), [500000.0, 7500000.0, 300.0]);
        let edges: Vec<f64> = (0..=9).map(|i| 298.5 + 0.3125 * i as f64).collect();
        let slabs = volume_by_elevation(&s, &edges).unwrap();
        let total: f64 = slabs.iter().sum();
        assert!(close(total, volume(&s).unwrap()), "{total}");
        assert!(slabs[0] == 0.0 && slabs[1] > 0.0);
        assert!(volume_by_elevation(&s, &[1.0]).is_err());
        assert!(volume_by_elevation(&s, &[1.0, 1.0]).is_err());
        assert!(volume_by_elevation(&fixtures::open_cube(), &[0.0, 1.0]).is_err());
    }

    #[test]
    fn volume_by_elevation_does_not_depend_on_thread_count() {
        let s = fixtures::translated(&fixtures::sphere(5), [500000.25, 7500000.5, 800.0]);
        let edges: Vec<f64> = (0..=16).map(|i| 798.5 + 0.1875 * i as f64).collect();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| volume_by_elevation(&s, &edges).unwrap());
        let many = rayon::ThreadPoolBuilder::new()
            .num_threads(7)
            .build()
            .unwrap()
            .install(|| volume_by_elevation(&s, &edges).unwrap());
        assert_eq!(one.len(), many.len());
        for (a, b) in one.iter().zip(&many) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        #[test]
        fn box_grid_sums_to_volume(n in 1usize..5, sub in 0u32..3) {
            let s = fixtures::sphere(sub);
            let b = s.bounds().unwrap();
            let step: [f64; 3] = std::array::from_fn(|k| (b.max[k] - b.min[k]) / n as f64);
            let mut total = 0.0;
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        let lo = [
                            b.min[0] + step[0] * i as f64,
                            b.min[1] + step[1] * j as f64,
                            b.min[2] + step[2] * k as f64,
                        ];
                        let hi = [lo[0] + step[0], lo[1] + step[1], lo[2] + step[2]];
                        total += box_volume(&s, &all(&s), &Aabb { min: lo, max: hi });
                    }
                }
            }
            let v = volume(&s).unwrap();
            prop_assert!((total - v).abs() <= 1e-9 * v, "{} {}", total, v);
        }
    }
}
