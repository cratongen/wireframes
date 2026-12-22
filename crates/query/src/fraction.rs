use rayon::prelude::*;
use wireframes_core::tolerance::check_finite;
use wireframes_core::vec3::{det3, dot};
use wireframes_core::{Aabb, Bvh, Error, Result};

use crate::{Location, SolidIndex};

#[derive(Clone, Debug, PartialEq)]
pub struct Blocks {
    pub centroids: Vec<[f64; 3]>,
    /// Positive and finite.
    pub size: [f64; 3],
    /// `rotation[i][k]` is row `i`, column `k`. Columns are the block axes in
    /// world coordinates; orthonormal with determinant +1 (checked to 1e-12).
    pub rotation: Option<[[f64; 3]; 3]>,
}

fn check(blocks: &Blocks) -> Result<()> {
    check_finite(&blocks.centroids, "centroids")?;
    if blocks.size.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(Error::invalid(format!(
            "size must be positive and finite: size is {:?}",
            blocks.size
        )));
    }
    if let Some(r) = blocks.rotation {
        let col = |k: usize| [r[0][k], r[1][k], r[2][k]];
        let orthonormal = (0..3).all(|i| {
            (0..3).all(|j| (dot(col(i), col(j)) - if i == j { 1.0 } else { 0.0 }).abs() <= 1e-12)
        });
        let det = det3(r);
        if !orthonormal || (det - 1.0).abs() > 1e-12 || r.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::invalid(format!(
                "rotation must be orthonormal with determinant +1: rotation is {r:?}"
            )));
        }
    }
    Ok(())
}

/// Fixed-capacity stack polygon for zero-allocation Sutherland-Hodgman clipping.
/// Clipping a triangle against 4 XY planes and 2 Z planes yields at most 9 vertices.
const POLY_CAP: usize = 16;

#[derive(Clone, Copy)]
struct Poly {
    pts: [[f64; 3]; POLY_CAP],
    len: usize,
}

impl Poly {
    #[inline]
    fn empty() -> Self {
        Poly {
            pts: [[0.0; 3]; POLY_CAP],
            len: 0,
        }
    }

    #[inline]
    fn from_tri(tri: [[f64; 3]; 3]) -> Self {
        let mut pts = [[0.0; 3]; POLY_CAP];
        pts[0] = tri[0];
        pts[1] = tri[1];
        pts[2] = tri[2];
        Poly { pts, len: 3 }
    }
}

/// Zero-allocation Sutherland-Hodgman clip keeping `keep(p[axis])`; `at` is the cut.
#[inline]
fn clip_axis(src: &Poly, axis: usize, at: f64, keep: impl Fn(f64) -> bool) -> Poly {
    let n = src.len;
    if n == 0 {
        return Poly::empty();
    }
    let mut dst = Poly::empty();
    for i in 0..n {
        let a = src.pts[i];
        let b = src.pts[if i + 1 == n { 0 } else { i + 1 }];
        let in_a = keep(a[axis]);
        let in_b = keep(b[axis]);
        if in_a && dst.len < POLY_CAP {
            dst.pts[dst.len] = a;
            dst.len += 1;
        }
        if in_a != in_b && dst.len < POLY_CAP {
            let t = (at - a[axis]) / (b[axis] - a[axis]);
            let mut p = [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ];
            p[axis] = at;
            dst.pts[dst.len] = p;
            dst.len += 1;
        }
    }
    dst
}

/// Clips a triangle in column-local coordinates against `[-0.5, 0.5] x [-0.5, 0.5]`.
#[inline]
fn clip_xy_unit(tri: [[f64; 3]; 3]) -> Poly {
    let min_x = tri[0][0].min(tri[1][0]).min(tri[2][0]);
    let max_x = tri[0][0].max(tri[1][0]).max(tri[2][0]);
    if max_x < -0.5 || min_x > 0.5 {
        return Poly::empty();
    }
    let min_y = tri[0][1].min(tri[1][1]).min(tri[2][1]);
    let max_y = tri[0][1].max(tri[1][1]).max(tri[2][1]);
    if max_y < -0.5 || min_y > 0.5 {
        return Poly::empty();
    }
    let mut p = Poly::from_tri(tri);
    if min_x < -0.5 {
        p = clip_axis(&p, 0, -0.5, |x| x >= -0.5);
        if p.len == 0 {
            return p;
        }
    }
    if max_x > 0.5 {
        p = clip_axis(&p, 0, 0.5, |x| x <= 0.5);
        if p.len == 0 {
            return p;
        }
    }
    if min_y < -0.5 {
        p = clip_axis(&p, 1, -0.5, |y| y >= -0.5);
        if p.len == 0 {
            return p;
        }
    }
    if max_y > 0.5 {
        p = clip_axis(&p, 1, 0.5, |y| y <= 0.5);
    }
    p
}

/// Twice the signed XY plan area of `poly`.
#[inline]
fn poly_area2(poly: &Poly) -> f64 {
    if poly.len < 3 {
        return 0.0;
    }
    let p0 = poly.pts[0];
    let mut sum = 0.0;
    for i in 1..(poly.len - 1) {
        let p1 = poly.pts[i];
        let p2 = poly.pts[i + 1];
        sum += (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
    }
    sum
}

/// Twice the signed volume under `poly` relative to `z_lo`.
#[inline]
fn poly_vol2_inside(poly: &Poly, z_lo: f64) -> f64 {
    if poly.len < 3 {
        return 0.0;
    }
    let p0 = poly.pts[0];
    let z0 = p0[2] - z_lo;
    let mut sum = 0.0;
    for i in 1..(poly.len - 1) {
        let p1 = poly.pts[i];
        let p2 = poly.pts[i + 1];
        let a2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        sum += a2 * ((z0 + (p1[2] - z_lo) + (p2[2] - z_lo)) / 3.0);
    }
    sum
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

#[inline]
fn norm_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

struct ColPoly {
    poly: Poly,
    zmin: f64,
    zmax: f64,
    a2: f64,
    face: u32,
}

struct ColScratch {
    faces: Vec<u32>,
    polys: Vec<ColPoly>,
    max_zmax_suffix: Vec<f64>,
}

impl ColScratch {
    fn new() -> Self {
        ColScratch {
            faces: Vec::new(),
            polys: Vec::new(),
            max_zmax_suffix: Vec::new(),
        }
    }
}

/// Sweeps a column's blocks (sorted by descending `z_local`) against its
/// XY-clipped polygons (sorted by descending `zmin`).
fn integrate_column(
    polys: &mut [ColPoly],
    max_zmax_suffix: &mut Vec<f64>,
    col_blocks: &[(f64, [f64; 3])],
    col_out: &mut [f64],
    mut locate_centroid: impl FnMut([f64; 3]) -> Location,
) {
    polys.sort_unstable_by(|a, b| b.zmin.total_cmp(&a.zmin).then(a.face.cmp(&b.face)));
    let m = polys.len();
    max_zmax_suffix.resize(m, f64::NEG_INFINITY);
    let mut run_max = f64::NEG_INFINITY;
    for i in (0..m).rev() {
        run_max = run_max.max(polys[i].zmax);
        max_zmax_suffix[i] = run_max;
    }

    let mut above_ptr = 0usize;
    let mut above_a2 = 0.0f64;
    let mut above_comp = 0.0f64;

    for (slot, &(z_local, world_c)) in col_blocks.iter().enumerate() {
        let z_lo = z_local - 0.5;
        let z_hi = z_local + 0.5;
        while above_ptr < m && polys[above_ptr].zmin > z_hi {
            neumaier_add(&mut above_a2, &mut above_comp, polys[above_ptr].a2);
            above_ptr += 1;
        }
        let mut meets = false;
        let mut local_vol2 = 0.0f64;
        let mut local_comp = 0.0f64;
        for j in above_ptr..m {
            if max_zmax_suffix[j] < z_lo {
                break;
            }
            let cp = &polys[j];
            if cp.zmax < z_lo {
                continue;
            }
            if cp.zmin >= z_lo && cp.zmax <= z_hi {
                meets = true;
                if cp.poly.len >= 3 {
                    let v2 = poly_vol2_inside(&cp.poly, z_lo);
                    neumaier_add(&mut local_vol2, &mut local_comp, v2);
                }
            } else {
                let poly = if cp.zmin < z_lo {
                    clip_axis(&cp.poly, 2, z_lo, |z| z >= z_lo)
                } else {
                    cp.poly
                };
                if poly.len == 0 {
                    continue;
                }
                let mid = if cp.zmax > z_hi {
                    clip_axis(&poly, 2, z_hi, |z| z <= z_hi)
                } else {
                    poly
                };
                if mid.len > 0 {
                    meets = true;
                    if mid.len >= 3 {
                        let v2 = poly_vol2_inside(&mid, z_lo);
                        neumaier_add(&mut local_vol2, &mut local_comp, v2);
                    }
                }
                if cp.zmax > z_hi {
                    let top = clip_axis(&poly, 2, z_hi, |z| z > z_hi);
                    if top.len >= 3 {
                        let a2 = poly_area2(&top);
                        neumaier_add(&mut local_vol2, &mut local_comp, a2);
                    }
                }
            }
        }
        if !meets {
            match locate_centroid(world_c) {
                Location::Inside => {
                    col_out[slot] = 1.0;
                    continue;
                }
                Location::Outside => {
                    col_out[slot] = 0.0;
                    continue;
                }
                Location::Boundary => {}
            }
        }
        let total_vol2 = (above_a2 + above_comp) + (local_vol2 + local_comp);
        col_out[slot] = (0.5 * total_vol2).clamp(0.0, 1.0);
    }
}

/// Splits sorted `(kx, ky, z, orig_idx)` entries and parallel output slice into
/// contiguous column chunks so each column runs independently in parallel.
fn split_columns<'a>(
    order: &'a [(u64, u64, f64, usize)],
    sorted_out: &'a mut [f64],
) -> Vec<(&'a [(u64, u64, f64, usize)], &'a mut [f64])> {
    let mut slices = Vec::new();
    let mut rem_ord = order;
    let mut rem_out = sorted_out;
    while !rem_ord.is_empty() {
        let (kx, ky, _, _) = rem_ord[0];
        let mut len = 1;
        while len < rem_ord.len() && rem_ord[len].0 == kx && rem_ord[len].1 == ky {
            len += 1;
        }
        let (ord_chunk, rest_ord) = rem_ord.split_at(len);
        let (out_chunk, rest_out) = rem_out.split_at_mut(len);
        slices.push((ord_chunk, out_chunk));
        rem_ord = rest_ord;
        rem_out = rest_out;
    }
    slices
}

/// Fractions are integrated in the block frame scaled to unit blocks, so the
/// block volume is 1 and tiny sizes do not underflow.
pub(crate) fn fractions(solid: &SolidIndex, blocks: &Blocks) -> Result<Vec<f64>> {
    let surface = &solid.surface;
    check(blocks)?;
    let Some(&c0) = blocks.centroids.first() else {
        return Ok(vec![]);
    };
    let n = blocks.centroids.len();
    let size = blocks.size;
    if surface.mesh.n_faces() == 0 {
        return Ok(vec![0.0; n]);
    }

    match blocks.rotation {
        None => {
            if let Some(mb) = surface.mesh.bounds() {
                for k in 0..3 {
                    if !((mb.min[k] - c0[k]) / size[k]).is_finite()
                        || !((mb.max[k] - c0[k]) / size[k]).is_finite()
                    {
                        return Err(Error::invalid(format!(
                            "size is too small for the extent of the solid: size is {size:?}"
                        )));
                    }
                }
            }
            Ok(fractions_axis_aligned(solid, &blocks.centroids, size))
        }
        Some(r) => {
            let local = |v: &[f64; 3]| {
                let d = [v[0] - c0[0], v[1] - c0[1], v[2] - c0[2]];
                [0, 1, 2].map(|k| (r[0][k] * d[0] + r[1][k] * d[1] + r[2][k] * d[2]) / size[k])
            };
            let verts = surface.mesh.vertices();
            let local_verts: Vec<[f64; 3]> = if verts.len() >= 4096 {
                verts.par_iter().map(local).collect()
            } else {
                verts.iter().map(local).collect()
            };
            if local_verts.iter().flatten().any(|x| !x.is_finite()) {
                return Err(Error::invalid(format!(
                    "size is too small for the extent of the solid: size is {size:?}"
                )));
            }
            let tris = surface.mesh.triangles();
            let boxes: Vec<Aabb> = if tris.len() >= 4096 {
                tris.par_iter()
                    .map(|&[a, b, c]| {
                        Aabb::from_triangle(
                            local_verts[a as usize],
                            local_verts[b as usize],
                            local_verts[c as usize],
                        )
                    })
                    .collect()
            } else {
                tris.iter()
                    .map(|&[a, b, c]| {
                        Aabb::from_triangle(
                            local_verts[a as usize],
                            local_verts[b as usize],
                            local_verts[c as usize],
                        )
                    })
                    .collect()
            };
            let bvh = Bvh::from_owned(boxes);
            let local_centroids: Vec<[f64; 3]> = if n >= 4096 {
                blocks.centroids.par_iter().map(local).collect()
            } else {
                blocks.centroids.iter().map(local).collect()
            };
            Ok(fractions_rotated(
                solid,
                &local_verts,
                tris,
                &bvh,
                &local_centroids,
                &blocks.centroids,
            ))
        }
    }
}

fn fractions_axis_aligned(solid: &SolidIndex, world: &[[f64; 3]], size: [f64; 3]) -> Vec<f64> {
    let surface = &solid.surface;
    let n = world.len();
    let Some(sb) = surface.bvh.bounds() else {
        return vec![0.0; n];
    };
    let [sx, sy, sz] = size;
    let half = [0.5 * sx, 0.5 * sy, 0.5 * sz];

    let mut order: Vec<(u64, u64, f64, usize)> = Vec::with_capacity(n);
    for (i, c) in world.iter().enumerate() {
        if (c[0] + half[0]).next_up() < sb.min[0]
            || (c[0] - half[0]).next_down() > sb.max[0]
            || (c[1] + half[1]).next_up() < sb.min[1]
            || (c[1] - half[1]).next_down() > sb.max[1]
            || (c[2] + half[2]).next_up() < sb.min[2]
            || (c[2] - half[2]).next_down() > sb.max[2]
        {
            continue;
        }
        order.push((norm_f64_bits(c[0]), norm_f64_bits(c[1]), c[2], i));
    }
    if order.is_empty() {
        return vec![0.0; n];
    }

    let cmp = |a: &(u64, u64, f64, usize), b: &(u64, u64, f64, usize)| {
        a.0.cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(b.2.total_cmp(&a.2))
            .then(a.3.cmp(&b.3))
    };
    if order.len() >= 16384 {
        order.par_sort_unstable_by(cmp);
    } else {
        order.sort_unstable_by(cmp);
    }

    let mut sorted_out = vec![0.0f64; order.len()];
    let slices = split_columns(&order, &mut sorted_out);

    slices.into_par_iter().for_each_init(
        || (ColScratch::new(), Vec::<(f64, [f64; 3])>::new()),
        |(scratch, col_blocks), (ord_chunk, col_out)| {
            let first_c = world[ord_chunk[0].3];
            let cx = first_c[0];
            let cy = first_c[1];
            let z_ref = first_c[2];
            let z_min_world = ord_chunk[ord_chunk.len() - 1].2;

            let col_box = Aabb {
                min: [
                    (cx - half[0]).next_down(),
                    (cy - half[1]).next_down(),
                    (z_min_world - half[2]).next_down(),
                ],
                max: [
                    (cx + half[0]).next_up(),
                    (cy + half[1]).next_up(),
                    f64::INFINITY,
                ],
            };
            scratch.faces.clear();
            surface.bvh.query(&col_box, |f| scratch.faces.push(f));
            if scratch.faces.is_empty() {
                return;
            }

            scratch.polys.clear();
            let mut faces_max_z = f64::NEG_INFINITY;
            for &f in &scratch.faces {
                let c = surface.faces[f as usize];
                let fmax_z = c[0][2].max(c[1][2]).max(c[2][2]);
                faces_max_z = faces_max_z.max(fmax_z);
                let tri_local =
                    c.map(|v| [(v[0] - cx) / sx, (v[1] - cy) / sy, (v[2] - z_ref) / sz]);
                let poly = clip_xy_unit(tri_local);
                if poly.len == 0 {
                    continue;
                }
                let mut zmin = poly.pts[0][2];
                let mut zmax = poly.pts[0][2];
                for i in 1..poly.len {
                    let z = poly.pts[i][2];
                    zmin = zmin.min(z);
                    zmax = zmax.max(z);
                }
                let a2 = poly_area2(&poly);
                scratch.polys.push(ColPoly {
                    poly,
                    zmin,
                    zmax,
                    a2,
                    face: f,
                });
            }

            col_blocks.clear();
            col_blocks.extend(
                ord_chunk
                    .iter()
                    .map(|&(_, _, z, idx)| ((z - z_ref) / sz, world[idx])),
            );

            let use_slice_locate = scratch.faces.len() <= 64;
            let faces_slice = &scratch.faces;
            integrate_column(
                &mut scratch.polys,
                &mut scratch.max_zmax_suffix,
                col_blocks,
                col_out,
                |w| {
                    if w[2] > faces_max_z {
                        return Location::Outside;
                    }
                    if use_slice_locate {
                        solid.locate_in_faces(w, faces_slice)
                    } else {
                        solid.locate(w)
                    }
                },
            );
        },
    );

    let mut out = vec![0.0f64; n];
    for (i, &(_, _, _, orig_idx)) in order.iter().enumerate() {
        out[orig_idx] = sorted_out[i];
    }
    out
}

fn fractions_rotated(
    solid: &SolidIndex,
    local_verts: &[[f64; 3]],
    tris: &[[u32; 3]],
    bvh: &Bvh,
    local_centroids: &[[f64; 3]],
    world: &[[f64; 3]],
) -> Vec<f64> {
    let n = local_centroids.len();
    let Some(sb) = bvh.bounds() else {
        return vec![0.0; n];
    };
    let mut order: Vec<(u64, u64, f64, usize)> = Vec::with_capacity(n);
    for (i, c) in local_centroids.iter().enumerate() {
        if (c[0] + 0.5).next_up() < sb.min[0]
            || (c[0] - 0.5).next_down() > sb.max[0]
            || (c[1] + 0.5).next_up() < sb.min[1]
            || (c[1] - 0.5).next_down() > sb.max[1]
            || (c[2] + 0.5).next_up() < sb.min[2]
            || (c[2] - 0.5).next_down() > sb.max[2]
        {
            continue;
        }
        order.push((norm_f64_bits(c[0]), norm_f64_bits(c[1]), c[2], i));
    }
    if order.is_empty() {
        return vec![0.0; n];
    }
    let cmp = |a: &(u64, u64, f64, usize), b: &(u64, u64, f64, usize)| {
        a.0.cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(b.2.total_cmp(&a.2))
            .then(a.3.cmp(&b.3))
    };
    if order.len() >= 16384 {
        order.par_sort_unstable_by(cmp);
    } else {
        order.sort_unstable_by(cmp);
    }

    let mut sorted_out = vec![0.0f64; order.len()];
    let slices = split_columns(&order, &mut sorted_out);

    slices.into_par_iter().for_each_init(
        || (ColScratch::new(), Vec::<(f64, [f64; 3])>::new()),
        |(scratch, col_blocks), (ord_chunk, col_out)| {
            let first_lc = local_centroids[ord_chunk[0].3];
            let cx = first_lc[0];
            let cy = first_lc[1];
            let z_min_local = ord_chunk[ord_chunk.len() - 1].2;

            let col_box = Aabb {
                min: [cx - 0.5, cy - 0.5, z_min_local - 0.5],
                max: [cx + 0.5, cy + 0.5, f64::INFINITY],
            };
            scratch.faces.clear();
            bvh.query(&col_box, |f| scratch.faces.push(f));
            if scratch.faces.is_empty() {
                return;
            }

            scratch.polys.clear();
            for &f in &scratch.faces {
                let [a, b, c] = tris[f as usize];
                let tri = [
                    local_verts[a as usize],
                    local_verts[b as usize],
                    local_verts[c as usize],
                ]
                .map(|v| [v[0] - cx, v[1] - cy, v[2]]);
                let poly = clip_xy_unit(tri);
                if poly.len == 0 {
                    continue;
                }
                let mut zmin = poly.pts[0][2];
                let mut zmax = poly.pts[0][2];
                for i in 1..poly.len {
                    let z = poly.pts[i][2];
                    zmin = zmin.min(z);
                    zmax = zmax.max(z);
                }
                let a2 = poly_area2(&poly);
                scratch.polys.push(ColPoly {
                    poly,
                    zmin,
                    zmax,
                    a2,
                    face: f,
                });
            }

            col_blocks.clear();
            col_blocks.extend(ord_chunk.iter().map(|&(_, _, z, idx)| (z, world[idx])));

            integrate_column(
                &mut scratch.polys,
                &mut scratch.max_zmax_suffix,
                col_blocks,
                col_out,
                |w| solid.locate(w),
            );
        },
    );

    let mut out = vec![0.0f64; n];
    for (i, &(_, _, _, orig_idx)) in order.iter().enumerate() {
        out[orig_idx] = sorted_out[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SolidIndex;
    use wireframes_core::fixtures;
    use wireframes_ops::box_meets;

    #[test]
    fn unit_cube_fractions() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let blocks = Blocks {
            centroids: vec![
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 1.0],
                [1.0, 1.0, 1.0],
                [3.0, 0.5, 0.5],
                [0.5, 0.5, 0.25],
                [0.5, 0.5, -0.5],
            ],
            size: [1.0, 1.0, 1.0],
            rotation: None,
        };
        let f = s.block_fraction(&blocks).unwrap();
        assert_eq!(f, [1.0, 0.5, 0.125, 0.0, 0.75, 0.0]);
        let tiny = Blocks {
            centroids: vec![[0.5; 3]],
            size: [0.1; 3],
            rotation: None,
        };
        assert_eq!(s.block_fraction(&tiny).unwrap(), [1.0]);
    }

    #[test]
    fn blocks_no_face_meets_are_exactly_zero_or_one() {
        let sphere = fixtures::sphere(3);
        let s = SolidIndex::new(&sphere).unwrap();
        let centroids = vec![[0.13, 0.07, -2.5], [0.13, 0.07, 2.5], [0.0, 0.0, 0.0]];
        let blocks = Blocks {
            centroids: centroids.clone(),
            size: [0.7, 0.7, 0.7],
            rotation: None,
        };
        let f = s.block_fraction(&blocks).unwrap();
        assert_eq!(f, [0.0, 0.0, 1.0]);
        let faces: Vec<u32> = (0..sphere.n_faces() as u32).collect();
        let b = Aabb {
            min: centroids[0].map(|x| x - 0.35),
            max: centroids[0].map(|x| x + 0.35),
        };
        assert!(!box_meets(&sphere, &faces, &b));
    }

    #[test]
    fn rotation_about_z_by_45_degrees() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let h = 0.5f64.sqrt();
        let blocks = Blocks {
            centroids: vec![[0.5, 0.5, 0.5]],
            size: [1.0, 1.0, 1.0],
            rotation: Some([[h, -h, 0.0], [h, h, 0.0], [0.0, 0.0, 1.0]]),
        };
        let f = s.block_fraction(&blocks).unwrap()[0];
        let want = 2.0 * 2f64.sqrt() - 2.0;
        assert!((f - want).abs() < 1e-12, "{f} vs {want}");
    }

    #[test]
    fn bad_blocks_are_refused() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let mut b = Blocks {
            centroids: vec![[0.0; 3]],
            size: [1.0, 0.0, 1.0],
            rotation: None,
        };
        assert!(s.block_fraction(&b).is_err());
        b.size = [1.0; 3];
        b.rotation = Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
        assert!(s.block_fraction(&b).is_err());
        b.rotation = Some([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        assert!(s.block_fraction(&b).is_err());
        b.rotation = None;
        b.size = [1e-310; 3];
        assert!(s.block_fraction(&b).is_err());
        b.size = [1.0; 3];
        b.centroids = vec![[f64::NAN; 3]];
        assert!(s.block_fraction(&b).is_err());
    }
}
