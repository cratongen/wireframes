use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use rayon::prelude::*;
use wireframes_core::predicates::{Sign, collinear3, side_of_plane};
use wireframes_core::tolerance::{self, check_finite};
use wireframes_core::{Error, HalfEdges, Mesh, Result};

use crate::edit::{EditMesh, SmallFaces, SmallVerts};
use crate::geom::{
    add, check_distinct_corners, cross, dot, ekey, face_normal, normalize, scale, sub,
};

#[derive(Clone, Debug, Default)]
pub struct DecimateOptions {
    pub target_faces: Option<usize>,
    pub max_error: Option<f64>,
    pub preserve_boundary: bool,
}

type Quadric = [f64; 10];

#[inline]
fn plane_quadric(n: [f64; 3], p: [f64; 3]) -> Quadric {
    let d = -dot(n, p);
    let [a, b, c] = n;
    [
        a * a,
        a * b,
        a * c,
        a * d,
        b * b,
        b * c,
        b * d,
        c * c,
        c * d,
        d * d,
    ]
}

#[inline]
fn qadd(a: &mut Quadric, b: &Quadric) {
    for k in 0..10 {
        a[k] += b[k];
    }
}

#[inline]
fn qeval(q: &Quadric, p: [f64; 3]) -> f64 {
    let [x, y, z] = p;
    let v = q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9];
    v.max(0.0)
}

#[inline]
fn qsolve(q: &Quadric) -> Option<[f64; 3]> {
    let (a, b, c, d, e, f) = (q[0], q[1], q[2], q[4], q[5], q[7]);
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let det = a * c00 + b * c01 + c * c02;
    let s = a
        .abs()
        .max(b.abs())
        .max(c.abs())
        .max(d.abs())
        .max(e.abs())
        .max(f.abs());
    if det.is_nan() || det.abs() <= 1e-10 * s * s * s {
        return None;
    }
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    let (r0, r1, r2) = (-q[3], -q[6], -q[8]);
    let x = [
        (c00 * r0 + c01 * r1 + c02 * r2) / det,
        (c01 * r0 + c11 * r1 + c12 * r2) / det,
        (c02 * r0 + c12 * r1 + c22 * r2) / det,
    ];
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[inline]
fn in_fast_range(p: [f64; 3]) -> bool {
    p[0].abs().max(p[1].abs()).max(p[2].abs()) <= 1e9
}

#[inline]
fn max_edge2(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let e1 = sub(a, p);
    let e2 = sub(b, p);
    dot(e1, e1).max(dot(e2, e2))
}

struct State {
    mesh: EditMesh,
    origin: [f64; 3],
    q: Vec<Quadric>,
    stamp: Vec<u32>,
}

struct Collapse {
    keep: u32,
    gone: u32,
    target: [f64; 3],
    cost: f64,
}

impl State {
    fn plan(&self, a: u32, b: u32, preserve: bool) -> Option<Collapse> {
        let (pa, pb) = (self.mesh.pos[a as usize], self.mesh.pos[b as usize]);
        let mut q = self.q[a as usize];
        qadd(&mut q, &self.q[b as usize]);
        let origin = self.origin;
        let at = |keep: u32, gone: u32, target: [f64; 3]| Collapse {
            keep,
            gone,
            target,
            cost: qeval(&q, sub(target, origin)),
        };
        if preserve && (self.mesh.is_boundary[a as usize] || self.mesh.is_boundary[b as usize]) {
            let mut ba = SmallVerts::new();
            let mut bb = SmallVerts::new();
            if self.mesh.is_boundary[a as usize] {
                self.mesh.boundary_neighbours_into(a, &mut ba);
            }
            if self.mesh.is_boundary[b as usize] {
                self.mesh.boundary_neighbours_into(b, &mut bb);
            }
            match (ba.is_empty(), bb.is_empty()) {
                (false, true) => return Some(at(a, b, pa)),
                (true, false) => return Some(at(b, a, pb)),
                (false, false) => {
                    let on_line = |v: u32, nb: &[u32], other: u32| {
                        nb.len() == 2
                            && nb.contains(&other)
                            && nb.iter().all(|&w| {
                                w == other
                                    || collinear3(
                                        self.mesh.pos[w as usize],
                                        self.mesh.pos[v as usize],
                                        self.mesh.pos[other as usize],
                                    )
                            })
                    };
                    let mut best: Option<Collapse> = None;
                    for (keep, gone, nb, p) in [(a, b, &*bb, pa), (b, a, &*ba, pb)] {
                        if on_line(gone, nb, keep) {
                            let c = at(keep, gone, p);
                            if best.as_ref().is_none_or(|x| c.cost < x.cost) {
                                best = Some(c);
                            }
                        }
                    }
                    return best;
                }
                (true, true) => {}
            }
        }
        let mut best = at(a, b, pa);
        let other = at(b, a, pb);
        if other.cost < best.cost {
            best = other;
        }
        let d = sub(pa, pb);
        let slack = 1e-12 * (q[0] + q[4] + q[7]) * dot(d, d);
        if let Some(x) = qsolve(&q) {
            let opt = at(a, b, add(x, origin));
            return Some(if best.cost <= opt.cost + slack {
                best
            } else {
                opt
            });
        }
        let mid = at(a, b, scale(add(pa, pb), 0.5));
        Some(if best.cost <= mid.cost + slack {
            best
        } else {
            mid
        })
    }

    #[inline]
    fn make_entry(&self, a: u32, b: u32, preserve: bool) -> Option<Entry> {
        let (a, b) = ekey(a, b);
        let c = self.plan(a, b, preserve)?;
        Some(Entry {
            cost: c.cost.to_bits(),
            a,
            b,
            sa: self.stamp[a as usize],
            sb: self.stamp[b as usize],
            keep: c.keep,
            gone: c.gone,
            target: c.target,
        })
    }

    fn allowed(&self, c: &Collapse) -> Option<SmallFaces> {
        let (u, v) = (c.keep, c.gone);
        let shared = self.mesh.edge_faces(u, v);
        if shared.is_empty() || shared.len() > 2 || !self.mesh.link_ok(u, v, &shared) {
            return None;
        }
        let target_in_range = in_fast_range(c.target);
        for x in [u, v] {
            let moved = self.mesh.pos[x as usize];
            let moved_in_range = target_in_range && in_fast_range(moved);
            for f in self.mesh.faces_of(x) {
                if shared.contains(&f) {
                    continue;
                }
                let t = self.mesh.faces[f as usize];
                let k = t.iter().position(|&w| w == x).unwrap();
                let a = self.mesh.pos[t[(k + 1) % 3] as usize];
                let b = self.mesh.pos[t[(k + 2) % 3] as usize];
                let n_before = face_normal([moved, a, b]);
                let n_after = face_normal([c.target, a, b]);
                if moved_in_range && in_fast_range(a) && in_fast_range(b) {
                    let nb2 = dot(n_before, n_before);
                    let na2 = dot(n_after, n_after);
                    let d_old = max_edge2(moved, a, b);
                    let d_new = max_edge2(c.target, a, b);
                    if nb2 > 1e-20 * d_old * d_old
                        && nb2 > 1e-140
                        && na2 > 1e-20 * d_new * d_new
                        && na2 > 1e-140
                    {
                        let d = dot(n_before, n_after);
                        if d * d > 1e-4 * nb2 * na2 {
                            if d > 0.0 {
                                continue;
                            }
                            return None;
                        }
                    }
                }
                if collinear3(c.target, a, b) {
                    return None;
                }
                let n = normalize(n_before);
                let aux = add(a, n);
                let before = side_of_plane(moved, a, b, aux);
                let after = side_of_plane(c.target, a, b, aux);
                if before == Sign::Zero || before != after {
                    return None;
                }
            }
        }
        Some(shared)
    }

    fn apply(&mut self, c: &Collapse, shared: &[u32]) -> usize {
        let (u, v) = (c.keep, c.gone);
        self.mesh.collapse(u, v, c.target, shared);
        let qv = self.q[v as usize];
        qadd(&mut self.q[u as usize], &qv);
        self.stamp[u as usize] += 1;
        shared.len()
    }
}

struct Entry {
    cost: u64,
    a: u32,
    b: u32,
    sa: u32,
    sb: u32,
    keep: u32,
    gone: u32,
    target: [f64; 3],
}

impl Entry {
    #[inline]
    fn key(&self) -> (u64, u32, u32, u32, u32) {
        (self.cost, self.a, self.b, self.sa, self.sb)
    }
}

impl PartialEq for Entry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for Entry {}

impl PartialOrd for Entry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Entry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}

pub fn decimate(mesh: &Mesh, opts: &DecimateOptions) -> Result<Mesh> {
    check_finite(mesh.vertices(), "mesh vertices")?;
    let max_error = opts
        .max_error
        .map(|e| tolerance::check("max_error", e))
        .transpose()?;
    if opts.target_faces.is_none() && max_error.is_none() {
        return Err(Error::invalid("decimate needs target_faces or max_error"));
    }
    check_distinct_corners(mesh.triangles())?;
    let he = HalfEdges::new(mesh)?;
    let origin = mesh.bounds().map_or([0.0; 3], |b| b.min);
    let n = mesh.n_vertices();
    let mut st = State {
        mesh: EditMesh::from_mesh(mesh),
        origin,
        q: vec![[0.0; 10]; n],
        stamp: vec![0; n],
    };
    for (f, t) in mesh.triangles().iter().enumerate() {
        let c = t.map(|i| sub(st.mesh.pos[i as usize], origin));
        let nf = normalize(face_normal(c));
        let pq = plane_quadric(nf, c[0]);
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            qadd(&mut st.q[a as usize], &pq);
            if he.twin[3 * f + k] == u32::MAX {
                let side = normalize(cross(sub(c[(k + 1) % 3], c[k]), nf));
                let bpq = plane_quadric(side, c[k]);
                qadd(&mut st.q[a as usize], &bpq);
                qadd(&mut st.q[b as usize], &bpq);
            }
        }
    }
    let edges = st.mesh.edges();
    let entries: Vec<Reverse<Entry>> = if edges.len() >= 1024 {
        edges
            .par_iter()
            .filter_map(|&(a, b)| st.make_entry(a, b, opts.preserve_boundary).map(Reverse))
            .collect()
    } else {
        edges
            .iter()
            .filter_map(|&(a, b)| st.make_entry(a, b, opts.preserve_boundary).map(Reverse))
            .collect()
    };
    let mut heap = BinaryHeap::from(entries);
    let mut faces_left = mesh.n_faces();
    let target = opts.target_faces.unwrap_or(0);
    let limit = max_error.map(|e| e * e);
    let mut nb = SmallVerts::new();
    while faces_left > target {
        let Some(Reverse(e)) = heap.pop() else { break };
        if !st.mesh.alive[e.a as usize]
            || !st.mesh.alive[e.b as usize]
            || st.stamp[e.a as usize] != e.sa
            || st.stamp[e.b as usize] != e.sb
        {
            continue;
        }
        if limit.is_some_and(|l| f64::from_bits(e.cost) > l) {
            break;
        }
        let c = if opts.preserve_boundary
            && (st.mesh.is_boundary[e.a as usize] || st.mesh.is_boundary[e.b as usize])
        {
            let Some(c) = st.plan(e.a, e.b, true) else {
                continue;
            };
            c
        } else {
            Collapse {
                keep: e.keep,
                gone: e.gone,
                target: e.target,
                cost: f64::from_bits(e.cost),
            }
        };
        let Some(shared) = st.allowed(&c) else {
            continue;
        };
        faces_left -= st.apply(&c, &shared);
        st.mesh.neighbours_into(c.keep, &mut nb);
        for &w in &*nb {
            if let Some(entry) = st.make_entry(c.keep, w, opts.preserve_boundary) {
                heap.push(Reverse(entry));
            }
        }
    }
    let (verts, tris, kept, live) = st.mesh.compact(false);
    Ok(Mesh::new(verts, tris)?
        .with_attributes(
            mesh.vertex_attributes().take(&kept),
            mesh.face_attributes().take(&live),
        )?
        .with_meta_from(mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::close_to_elevation;
    use proptest::prelude::*;
    use wireframes_core::fixtures::{sphere, torus};
    use wireframes_ops::area;

    fn plate(n: u32) -> Mesh {
        let mut v = vec![];
        for j in 0..n {
            for i in 0..n {
                v.push([
                    500_000.0 + i as f64 * 2.0,
                    7_000_000.0 + j as f64 * 3.0,
                    812.5,
                ]);
            }
        }
        let id = |i: u32, j: u32| j * n + i;
        let mut f = vec![];
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                f.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                f.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        Mesh::new(v, f).unwrap()
    }

    #[test]
    fn sphere_stays_closed_and_reports_volume_change() {
        let m = sphere(3);
        let max_error = 0.02;
        let d = decimate(
            &m,
            &DecimateOptions {
                target_faces: Some(200),
                max_error: Some(max_error),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d.n_faces() < m.n_faces());
        let report = d.validate(0.0).unwrap();
        assert!(report.summary.is_solid(), "{:?}", report.summary);
        let (v0, v1) = (
            wireframes_ops::volume(&m).unwrap(),
            wireframes_ops::volume(&d).unwrap(),
        );
        let change = (v1 - v0).abs();
        println!(
            "sphere decimation {} -> {} faces, volume change {change:e} of {v0}",
            m.n_faces(),
            d.n_faces()
        );
        assert!(
            change <= area(&m) * max_error,
            "volume change {change} exceeds area times max_error"
        );
    }

    #[test]
    fn torus_target_reached_and_closed() {
        let m = torus(32, 16);
        let d = decimate(
            &m,
            &DecimateOptions {
                target_faces: Some(300),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(d.n_faces() <= 300 && d.n_faces() >= 298, "{}", d.n_faces());
        assert!(d.is_closed());
        assert!(d.validate(0.0).unwrap().summary.is_solid());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn planar_inputs_keep_volume_and_boundary(n in 3u32..10, preserve: bool) {
            let top = plate(n);
            let solid = close_to_elevation(&top, 700.0).unwrap();
            let opts = DecimateOptions { max_error: Some(1e-6), preserve_boundary: preserve, ..Default::default() };
            let d = decimate(&solid, &opts).unwrap();
            prop_assert!(d.validate(0.0).unwrap().summary.is_solid());
            let (v0, v1) = (wireframes_ops::volume(&solid).unwrap(), wireframes_ops::volume(&d).unwrap());
            prop_assert!((v1 - v0).abs() <= 1e-9 * v0, "{} vs {}", v0, v1);
            prop_assert!(d.n_faces() < solid.n_faces() || n == 2);

            let p = decimate(&top, &opts).unwrap();
            prop_assert!((area(&p) - area(&top)).abs() <= 1e-9 * area(&top));
            let corners = [[0, 0], [n - 1, 0], [0, n - 1], [n - 1, n - 1]];
            for [i, j] in corners {
                let c = top.vertices()[(j * n + i) as usize];
                prop_assert!(p.vertices().contains(&c));
            }
            for v in p.vertices() {
                prop_assert!(top.vertices().contains(v), "vertex {:?} moved", v);
            }
        }
    }

    #[test]
    fn needs_a_stop_rule() {
        assert!(decimate(&sphere(1), &DecimateOptions::default()).is_err());
    }
}
