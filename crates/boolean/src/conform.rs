//! Conforming two inputs whose surfaces agree only to rounding, before the
//! exact arrangement (section 8 of `docs/design/rounding.md`). A vertex of one
//! input whose hot box meets a face of the other, not at a corner, is inserted
//! into that face; then each face of one input whose three corners are all
//! vertices of the other, lying within reach of its plane, has its edges
//! recovered in the other by flips in the projection of that face. Where the
//! two surfaces agree to rounding they then share vertices and faces exactly,
//! and the exact arrangement treats them as coincident. No input vertex moves;
//! every insertion and flip replaces faces across a tetrahedron, whose exact
//! volume bounds how far the input changed.

use std::collections::{HashMap, HashSet, VecDeque};

use wireframes_core::exact::shell_volume_sign;
use wireframes_core::intersect::{SegTri, TriTri, seg_tri, tri_tri};
use wireframes_core::predicates::{Sign, collinear3, orient2d_axis, orient3d};
use wireframes_core::topology::Shells;
use wireframes_core::{Aabb, Bvh, EdgeMap, Mesh, Result, vec3};

use crate::round::{RoundingReport, box_meets, facing, half_ulp, hot_box, shell_within_tube, up};
use crate::util::{compact_verts, coord_key, rot_min, sort_dedup};

/// One input under conforming.
#[derive(Default)]
struct Sheet {
    v: Vec<[f64; 3]>,
    rows: Vec<Option<u32>>,
    t: Vec<[u32; 3]>,
    alive: Vec<bool>,
    /// Input face each face came from.
    src: Vec<u32>,
    /// Side of each face: the two walls of a slot under closing lie on
    /// opposite sides, and edges and clashes are kept per side.
    side: Vec<bool>,
    edge: HashMap<(u32, u32, bool), usize>,
    at: HashMap<[u64; 3], u32>,
    inc: Vec<Vec<usize>>,
    /// Current faces per input face, and the input faces' boxes.
    kids: Vec<Vec<usize>>,
    boxes: Bvh,
    /// Faces killed and made since the last commit, to undo.
    log: Vec<(usize, bool)>,
    live: usize,
    /// Flip attempts edge recovery has made.
    attempts: usize,
    /// Per input face, whether it is a wall of a slot under closing.
    wall: Vec<bool>,
    /// Commits test faces of different sides unless both are walls, and skip
    /// made faces that cancel a live face with the face they cancel.
    strict: bool,
    /// With `strict`, also refuses a made face that overlaps a face of the
    /// opposite wall in their common plane.
    coplanar: bool,
}

/// Whether faces `a` and `b`, with corners equal by coordinates counted as
/// shared, cross or overlap: `validate`'s test for a pair of faces.
fn clash(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> bool {
    if coplanar_overlap(a, b) {
        return true;
    }
    let shared: Vec<(usize, usize)> = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .filter(|&(i, j)| coord_key(a[i]) == coord_key(b[j]))
        .collect();
    match shared[..] {
        [] => tri_tri(a, b) != TriTri::Disjoint,
        [(i, j)] => {
            let opp = |t: [[f64; 3]; 3], c: usize| (t[(c + 1) % 3], t[(c + 2) % 3]);
            let ((p, q), (r, s)) = (opp(a, i), opp(b, j));
            seg_tri(p, q, b).0 != SegTri::Miss || seg_tri(r, s, a).0 != SegTri::Miss
        }
        _ => false,
    }
}

/// Whether faces `a` and `b` lie in one plane, exactly, and overlap there
/// without holding the same three corners.
fn coplanar_overlap(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> bool {
    b.iter().all(|&p| orient3d(a[0], a[1], a[2], p) == 0.0)
        && tri_tri(a, b) == TriTri::CoplanarOverlap
        && !a
            .iter()
            .all(|p| b.iter().any(|q| coord_key(*p) == coord_key(*q)))
}

/// `|det(b - a, c - a, d - a)| / 6`, the volume of tetrahedron `a b c d`,
/// rounded up.
fn tet(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    up(orient3d(a, b, c, d).abs() / 6.0)
}

impl Sheet {
    fn new(m: &Mesh, side: &[bool]) -> Sheet {
        let mut s = Sheet {
            v: m.vertices().to_vec(),
            rows: (0..m.n_vertices() as u32).map(Some).collect(),
            inc: vec![vec![]; m.n_vertices()],
            kids: vec![vec![]; m.n_faces()],
            boxes: Bvh::new(&m.face_aabbs()),
            ..Default::default()
        };
        for (i, p) in m.vertices().iter().enumerate() {
            s.at.entry(coord_key(*p)).or_insert(i as u32);
        }
        for (f, t) in m.triangles().iter().enumerate() {
            s.push(*t, f as u32, side.get(f).copied().unwrap_or(false));
        }
        s.log.clear();
        s
    }

    /// Keeps the faces made since the last commit when none is flat and none
    /// crosses or overlaps a live face near it; otherwise undoes them.
    fn commit(&mut self) -> bool {
        let made: Vec<usize> = self
            .log
            .iter()
            .filter(|(f, new)| *new && self.alive[*f])
            .map(|(f, _)| *f)
            .collect();
        let flat = |c: [[f64; 3]; 3]| collinear3(c[0], c[1], c[2]);
        let cancels: HashSet<usize> = if self.strict {
            made.iter()
                .filter_map(|&f| self.twin(f).map(|g| [f, g]))
                .flatten()
                .collect()
        } else {
            HashSet::new()
        };
        let wall = |s: &Sheet, f: usize| s.wall.get(s.src[f] as usize).copied().unwrap_or(false);
        let apart = |s: &Sheet, f: usize, g: usize| {
            s.side[g] != s.side[f]
                && (!s.strict
                    || wall(s, f)
                        && wall(s, g)
                        && !(s.coplanar && coplanar_overlap(s.corners(f), s.corners(g))))
        };
        let ok = !made.iter().any(|&f| flat(self.corners(f)))
            && made.iter().all(|&f| {
                if cancels.contains(&f) {
                    return true;
                }
                let c = self.corners(f);
                let mut near = vec![];
                self.boxes
                    .query(&Aabb::from_points(&c), |o| near.push(o as usize));
                near.iter().all(|&o| {
                    self.kids[o].iter().all(|&g| {
                        g == f
                            || !self.alive[g]
                            || apart(self, f, g)
                            || cancels.contains(&g)
                            || flat(self.corners(g))
                            || !clash(c, self.corners(g))
                    })
                })
            });
        if !ok {
            for (f, new) in std::mem::take(&mut self.log).into_iter().rev() {
                if new {
                    self.kill(f);
                } else {
                    self.revive(f);
                }
            }
        }
        self.log.clear();
        ok
    }

    /// A live face other than `f` on the same three vertices in the opposite
    /// orientation.
    fn twin(&self, f: usize) -> Option<usize> {
        let [a, b, c] = self.t[f];
        let back = [[a, c, b], [c, b, a], [b, a, c]];
        self.inc[a as usize]
            .iter()
            .copied()
            .find(|&g| g != f && self.alive[g] && back.contains(&self.t[g]))
    }

    fn revive(&mut self, f: usize) {
        self.alive[f] = true;
        self.live += 1;
        let t = self.t[f];
        for k in 0..3 {
            self.edge.insert((t[k], t[(k + 1) % 3], self.side[f]), f);
        }
    }

    fn push(&mut self, t: [u32; 3], src: u32, side: bool) -> usize {
        let f = self.t.len();
        self.t.push(t);
        self.alive.push(true);
        self.src.push(src);
        self.side.push(side);
        self.kids[src as usize].push(f);
        self.log.push((f, true));
        self.live += 1;
        for k in 0..3 {
            self.edge.insert((t[k], t[(k + 1) % 3], side), f);
            self.inc[t[k] as usize].push(f);
        }
        f
    }

    fn kill(&mut self, f: usize) {
        if self.alive[f] {
            self.log.push((f, false));
            self.live -= 1;
        }
        self.alive[f] = false;
        let t = self.t[f];
        for k in 0..3 {
            let e = (t[k], t[(k + 1) % 3], self.side[f]);
            if self.edge.get(&e) == Some(&f) {
                self.edge.remove(&e);
            }
        }
    }

    fn corners(&self, f: usize) -> [[f64; 3]; 3] {
        self.t[f].map(|i| self.v[i as usize])
    }

    fn vertex(&mut self, p: [f64; 3]) -> u32 {
        if let Some(&i) = self.at.get(&coord_key(p)) {
            return i;
        }
        self.v.push(p);
        self.rows.push(None);
        self.inc.push(vec![]);
        let i = self.v.len() as u32 - 1;
        self.at.insert(coord_key(p), i);
        i
    }

    /// [`Sheet::place`], kept only when [`Sheet::commit`] accepts it.
    fn insert(&mut self, p: [f64; 3], f: usize, e: Option<usize>) -> Option<f64> {
        let fresh = !self.at.contains_key(&coord_key(p));
        let vol = self.place(p, f, e);
        if vol.is_some() && self.commit() {
            return vol;
        }
        self.log.clear();
        if fresh {
            self.at.remove(&coord_key(p));
        }
        None
    }

    fn insert_into_cand(
        &mut self,
        p: [f64; 3],
        lo: [f64; 3],
        hi: [f64; 3],
        bvh: &Bvh,
        faces: &[usize],
    ) -> Option<f64> {
        let mut cand = vec![];
        bvh.query(&Aabb { min: lo, max: hi }, |i| cand.push(faces[i as usize]));
        cand.sort_unstable();
        for f in cand {
            if !self.alive[f] {
                continue;
            }
            let c = self.corners(f);
            if !box_meets(&c, lo, hi) || c.iter().any(|&x| box_meets(&[x], lo, hi)) {
                continue;
            }
            let e = (0..3).find(|&e| box_meets(&[c[e], c[(e + 1) % 3]], lo, hi));
            if let Some(vol) = self.insert(p, f, e) {
                return Some(vol);
            }
        }
        None
    }

    fn recover_face_edges(
        &mut self,
        ids: [u32; 3],
        c: [[f64; 3]; 3],
        scale: f64,
        on: bool,
        stats: &mut ConformStats,
    ) {
        let k = dominant(c);
        let reach = c
            .iter()
            .flatten()
            .map(|x| scale * half_ulp(*x))
            .fold(0.0, f64::max);
        for e in 0..3 {
            stats.steps += 1;
            if let Some(vol) = self.recover(ids[e], ids[(e + 1) % 3], k, c, reach, on) {
                if vol > 0.0 {
                    stats.flips += 1;
                }
                stats.volume += vol;
            }
        }
    }

    /// Inserts point `p` into face `f`, on its edge `e` (splitting the face
    /// across that edge too) or inside it; returns the volume of the
    /// tetrahedra between the old and new faces, or `None` when the edge has
    /// no face across it.
    fn place(&mut self, p: [f64; 3], f: usize, e: Option<usize>) -> Option<f64> {
        let t = self.t[f];
        let c = self.corners(f);
        match e {
            None => {
                let h = self.vertex(p);
                self.kill(f);
                for k in 0..3 {
                    self.push([t[k], t[(k + 1) % 3], h], self.src[f], self.side[f]);
                }
                Some(tet(c[0], c[1], c[2], p))
            }
            Some(e) => {
                let (a, b, x) = (t[e], t[(e + 1) % 3], t[(e + 2) % 3]);
                let sf = self.side[f];
                let &g = self
                    .edge
                    .get(&(b, a, sf))
                    .or_else(|| self.edge.get(&(b, a, !sf)))?;
                let sg = self.side[g];
                let d = *self.t[g].iter().find(|&&k| k != a && k != b)?;
                let h = self.vertex(p);
                self.kill(f);
                self.kill(g);
                self.push([a, h, x], self.src[f], sf);
                self.push([h, b, x], self.src[f], sf);
                if h == d && self.strict {
                    return Some(tet(c[0], c[1], c[2], p));
                }
                self.push([b, h, d], self.src[g], sg);
                self.push([h, a, d], self.src[g], sg);
                let vol = tet(c[0], c[1], c[2], p)
                    + tet(
                        self.v[b as usize],
                        self.v[a as usize],
                        self.v[d as usize],
                        p,
                    );
                Some(up(vol))
            }
        }
    }

    fn live_faces(&self) -> Vec<usize> {
        (0..self.t.len()).filter(|&f| self.alive[f]).collect()
    }

    fn live_faces_on(&self, side: bool) -> Vec<usize> {
        (0..self.t.len())
            .filter(|&f| self.alive[f] && self.side[f] == side)
            .collect()
    }

    fn bvh(&self, faces: &[usize]) -> Bvh {
        let boxes: Vec<Aabb> = faces
            .iter()
            .map(|&f| Aabb::from_points(&self.corners(f)))
            .collect();
        Bvh::new(&boxes)
    }

    fn mesh_faces(
        &self,
        faces: &[usize],
        like: &Mesh,
        map_row: impl Fn(u32) -> u32,
    ) -> Result<(Mesh, Vec<u32>)> {
        let (kept, tris, _) = compact_verts(self.v.len(), faces.iter().map(|&f| self.t[f]));
        let v = kept.iter().map(|&i| self.v[i as usize]).collect();
        let rows: Vec<Option<u32>> = kept
            .iter()
            .map(|&i| self.rows[i as usize].map(&map_row))
            .collect();
        let src: Vec<u32> = faces.iter().map(|&f| self.src[f]).collect();
        let m = Mesh::new(v, tris)?
            .with_attributes(
                like.vertex_attributes().take_or_null(&rows),
                like.face_attributes().take(&src),
            )?
            .with_meta_from(like);
        Ok((m, src))
    }

    fn mesh(&self, like: &Mesh) -> Result<(Mesh, Vec<u32>)> {
        self.mesh_faces(&self.live_faces(), like, |r| r)
    }

    /// Recovers edge `u w` by flipping the edges that cross it in the
    /// projection dropping axis `k` (Sloan 1993), each flip only on a strictly
    /// convex quad whose corners lie within `reach` of `plane`. Returns the
    /// volume of the flipped tetrahedra, or `None` when the walk from `u`
    /// meets a vertex on the segment, leaves the plane, or does not end.
    #[allow(clippy::too_many_arguments)]
    fn recover(
        &mut self,
        u: u32,
        w: u32,
        k: usize,
        plane: [[f64; 3]; 3],
        reach: f64,
        on: bool,
    ) -> Option<f64> {
        let has = |s: &Sheet, a: u32, b: u32| s.edge.contains_key(&(a, b, on));
        if has(self, u, w) || has(self, w, u) {
            return Some(0.0);
        }
        let len = vec3::norm(vec3::face_normal(plane));
        let near = |p: [f64; 3]| {
            len > 0.0 && orient3d(plane[0], plane[1], plane[2], p).abs() <= reach * len
        };
        let (pu, pw) = (self.v[u as usize], self.v[w as usize]);
        let side = |p: [f64; 3]| Sign::of(orient2d_axis(pu, pw, p, k));
        let splits = |a, b, c, d| {
            Sign::of(orient2d_axis(a, b, c, k)).times(Sign::of(orient2d_axis(a, b, d, k)))
                == Sign::Negative
        };
        let other = |t: [u32; 3], a: u32, b: u32| t.into_iter().find(|&i| i != a && i != b);
        let mut crossing: VecDeque<(u32, u32)> = VecDeque::new();
        let mut fan: Vec<usize> = self.inc[u as usize]
            .iter()
            .copied()
            .filter(|&f| self.alive[f] && self.side[f] == on && self.t[f].contains(&u))
            .collect();
        sort_dedup(&mut fan);
        let ahead = |x: [f64; 3]| vec3::dot(vec3::sub(x, pu), vec3::sub(pw, pu)) > 0.0;
        let mut first = None;
        for f in fan {
            let t = self.t[f];
            let i = (0..3).find(|&i| t[i] == u)?;
            let (p, q) = (t[(i + 1) % 3], t[(i + 2) % 3]);
            let (vp, vq) = (self.v[p as usize], self.v[q as usize]);
            let (sp, sq) = (side(vp), side(vq));
            if sp == Sign::Zero && ahead(vp) || sq == Sign::Zero && ahead(vq) {
                return None;
            }
            if sp != sq
                && sp != Sign::Zero
                && sq != Sign::Zero
                && Sign::of(orient2d_axis(vp, vq, pu, k)) != Sign::of(orient2d_axis(vp, vq, pw, k))
            {
                first = Some((p, q));
                break;
            }
        }
        let (mut p, mut q) = first?;
        let limit = 3 * self.live;
        loop {
            crossing.push_back((p, q));
            if crossing.len() > limit {
                return None;
            }
            let &g = self.edge.get(&(q, p, on))?;
            let r = other(self.t[g], p, q)?;
            if r == w {
                break;
            }
            match side(self.v[r as usize]) {
                Sign::Zero => return None,
                s if s == side(self.v[p as usize]) => p = r,
                _ => q = r,
            }
        }
        let mut vol = 0.0;
        let mut budget = flip_budget(crossing.len());
        while let Some((p, q)) = crossing.pop_front() {
            budget = budget.checked_sub(1)?;
            self.attempts += 1;
            let (&f1, &f2) = (self.edge.get(&(p, q, on))?, self.edge.get(&(q, p, on))?);
            let (r, s) = (other(self.t[f1], p, q)?, other(self.t[f2], p, q)?);
            let (vp, vq, vr, vs) = [p, q, r, s].map(|x| self.v[x as usize]).into();
            if !splits(vr, vs, vp, vq)
                || has(self, r, s)
                || has(self, s, r)
                || ![vp, vq, vr, vs].into_iter().all(near)
            {
                crossing.push_back((p, q));
                continue;
            }
            let (sf1, sf2) = (self.src[f1], self.src[f2]);
            self.kill(f1);
            self.kill(f2);
            self.push([r, p, s], sf2, on);
            self.push([s, q, r], sf1, on);
            if !self.commit() {
                crossing.push_back((p, q));
                continue;
            }
            vol += tet(vp, vq, vr, vs);
            let (a, b) = (side(vr), side(vs));
            let crosses = r != u
                && r != w
                && s != u
                && s != w
                && a != Sign::Zero
                && b != Sign::Zero
                && a != b
                && splits(vr, vs, pu, pw);
            if crosses {
                crossing.push_back((r, s));
            }
        }
        Some(up(vol))
    }
}

/// The attempts edge recovery makes on `c` crossing edges: each flip of a
/// convex quad or retry of a reflex one.
fn flip_budget(c: usize) -> usize {
    c.saturating_mul(c).saturating_add(4)
}

/// The bound on conforming inputs with `v` vertices and `f` faces in all: at
/// most `v` insertions (each vertex enters the other input once), each adding
/// two faces, so at most `F = f + 2 v` live faces; at most `6 F` edge
/// recoveries, each crossing at most `3 F` edges and spending at most
/// [`flip_budget`] of them.
fn step_bound(v: usize, f: usize) -> usize {
    let faces = f.saturating_add(v.saturating_mul(2));
    let per = flip_budget(faces.saturating_mul(3));
    v.saturating_add(faces.saturating_mul(6).saturating_mul(per))
        .saturating_add(1)
}

fn dominant(c: [[f64; 3]; 3]) -> usize {
    (0..3)
        .max_by(|&a, &b| {
            orient2d_axis(c[0], c[1], c[2], a)
                .abs()
                .total_cmp(&orient2d_axis(c[0], c[1], c[2], b).abs())
        })
        .expect("three axes")
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ConformStats {
    pub inserted: usize,
    pub flips: usize,
    /// Faces of slots thinner than rounding cancelled before conforming.
    pub cancelled: usize,
    pub volume: f64,
    pub steps: usize,
    pub step_bound: usize,
}

impl ConformStats {
    fn record_insert(&mut self, vol: f64) {
        self.steps += 1;
        self.inserted += 1;
        self.volume += vol;
    }

    pub(crate) fn add(&mut self, other: Self) {
        self.inserted += other.inserted;
        self.flips += other.flips;
        self.cancelled += other.cancelled;
        self.volume = up(self.volume + other.volume);
        self.steps += other.steps;
        self.step_bound = self.step_bound.saturating_add(other.step_bound);
    }

    pub(crate) fn apply_to(&self, r: &mut RoundingReport, with_counts: bool) {
        if with_counts {
            r.inserted_points += self.inserted;
            r.flipped_edges += self.flips;
            r.cancelled_faces += self.cancelled;
            r.steps += self.steps;
        }
        r.step_bound = r.step_bound.saturating_add(self.step_bound);
        r.volume_bound = up(r.volume_bound + self.volume);
    }
}

/// Two inputs conformed where they agree to rounding, with the input face
/// each face came from, how many points were inserted and edges flipped, and
/// a bound on the volume between each input and its conformed copy.
pub(crate) struct Conformed {
    pub meshes: [Mesh; 2],
    pub src: [Vec<u32>; 2],
    pub stats: ConformStats,
}

/// Conforms `a` and `b`; `None` when nothing changes, or when a conformed
/// copy of a closed input is not a solid or one of an open input crosses
/// itself.
pub(crate) fn conform(a: &Mesh, b: &Mesh) -> Result<Option<Conformed>> {
    let mut s = [Sheet::new(a, &[]), Sheet::new(b, &[])];
    let mut stats = ConformStats {
        step_bound: step_bound(a.n_vertices() + b.n_vertices(), a.n_faces() + b.n_faces()),
        ..Default::default()
    };
    let pts: [Vec<[f64; 3]>; 2] = [a.vertices().to_vec(), b.vertices().to_vec()];
    let rounds = a.n_vertices() + b.n_vertices() + 1;
    for _ in 0..rounds {
        let mut changed = false;
        for into in 0..2 {
            let from = 1 - into;
            let faces = s[into].live_faces();
            let bvh = s[into].bvh(&faces);
            for &p in &pts[from] {
                if s[into].at.contains_key(&coord_key(p)) {
                    continue;
                }
                let (lo, hi) = hot_box(p, &[], false);
                if let Some(vol) = s[into].insert_into_cand(p, lo, hi, &bvh, &faces) {
                    stats.record_insert(vol);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for into in 0..2 {
        let from = 1 - into;
        let faces = s[from].live_faces();
        for f in faces {
            if !s[from].alive[f] {
                continue;
            }
            let c = s[from].corners(f);
            let (Some(&i0), Some(&i1), Some(&i2)) = (
                s[into].at.get(&coord_key(c[0])),
                s[into].at.get(&coord_key(c[1])),
                s[into].at.get(&coord_key(c[2])),
            ) else {
                continue;
            };
            s[into].recover_face_edges([i0, i1, i2], c, 4.0, false, &mut stats);
        }
    }
    stats.steps += s[0].attempts + s[1].attempts;
    assert!(
        stats.steps <= stats.step_bound,
        "conforming took {} steps, past its bound {}",
        stats.steps,
        stats.step_bound
    );
    if stats.inserted == 0 && stats.flips == 0 {
        return Ok(None);
    }
    let (ma, sa) = s[0].mesh(a)?;
    let (mb, sb) = s[1].mesh(b)?;
    for (m, orig) in [(&ma, a), (&mb, b)] {
        let r = m.validate(0.0)?.summary;
        let crossed = r.self_intersections + r.coplanar_overlaps + r.degenerate_faces > 0;
        if (orig.is_closed() && !r.is_solid()) || crossed {
            return Ok(None);
        }
    }
    stats.volume = up(stats.volume);
    Ok(Some(Conformed {
        meshes: [ma, mb],
        src: [sa, sb],
        stats,
    }))
}

/// Closes the slots of a closed input thinner than rounding: two walls of the
/// same input facing each other within an ulp, which earlier rounding left
/// where two bodies agreed only to rounding (section 9 of
/// `docs/design/rounding.md`). Faces facing opposite ways, one with a corner
/// whose narrow hot box meets the other away from its corners, are paired and
/// the pairs two-coloured; the faces of one colour and the rest of the input
/// are conformed as two sheets ([`conform`]), so where the walls agree to
/// rounding they hold the same faces in opposite orientation, and those cancel.
/// Returns the closed mesh, the input face of each face, the faces cancelled,
/// the conforming counts and the bound on the volume between the input and the
/// result; `None` when there is no slot, the pairs do not two-colour, or the
/// result is not a solid.
fn close_slots(m: &Mesh, strict: bool, coplanar: bool) -> Result<Option<Closed>> {
    if m.is_empty() || !m.is_closed() {
        return Ok(None);
    }
    let mut at: HashMap<[u64; 3], u32> = HashMap::new();
    let mut first: Vec<u32> = vec![];
    let canon: Vec<u32> = m
        .vertices()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            *at.entry(coord_key(*p)).or_insert_with(|| {
                first.push(i as u32);
                first.len() as u32 - 1
            })
        })
        .collect();
    let v: Vec<[f64; 3]> = first.iter().map(|&i| m.vertices()[i as usize]).collect();
    let tris: Vec<[u32; 3]> = m
        .triangles()
        .iter()
        .map(|t| t.map(|i| canon[i as usize]))
        .collect();
    let merged = Mesh::new(v, tris)?;
    let flush = |f: [[f64; 3]; 3], g: [[f64; 3]; 3]| {
        let len = vec3::norm(vec3::face_normal(f));
        g.iter().all(|&p| {
            let reach = p
                .iter()
                .chain(f.iter().flatten())
                .map(|x| 4.0 * half_ulp(*x))
                .fold(0.0, f64::max);
            orient3d(f[0], f[1], f[2], p).abs() <= reach * len
        })
    };
    let bvh = Bvh::new(&merged.face_aabbs());
    let overlap = |f: [[f64; 3]; 3], g: [[f64; 3]; 3]| {
        let k = dominant(f);
        [(f, g), (g, f)].iter().all(|&(t, u)| {
            let s = Sign::of(orient2d_axis(t[0], t[1], t[2], k));
            (0..3).all(|e| {
                u.iter().any(|&p| {
                    Sign::of(orient2d_axis(t[e], t[(e + 1) % 3], p, k)).times(s) == Sign::Positive
                })
            })
        })
    };
    let nf = merged.n_faces();
    let mut pairs: Vec<Vec<usize>> = vec![vec![]; nf];
    for f in 0..nf {
        let cf = merged.corners(f as u32);
        let n = vec3::face_normal(cf);
        let qb = cf.iter().fold(Aabb::empty(), |b, &p| {
            let (min, max) = hot_box(p, &cf, true);
            b.union(&Aabb { min, max })
        });
        let mut near = vec![];
        bvh.query(&qb, |g| near.push(g as usize));
        near.sort_unstable();
        for g in near {
            let cg = merged.corners(g as u32);
            if g <= f
                || facing(cg, n) != Sign::Negative
                || !flush(cf, cg)
                || !flush(cg, cf)
                || !overlap(cf, cg)
            {
                continue;
            }
            pairs[f].push(g);
            pairs[g].push(f);
        }
    }
    let mut colour: Vec<Option<bool>> = vec![None; nf];
    for start in 0..nf {
        if colour[start].is_some() || pairs[start].is_empty() {
            continue;
        }
        colour[start] = Some(false);
        let mut queue = VecDeque::from([start]);
        while let Some(f) = queue.pop_front() {
            let c = colour[f].expect("coloured");
            for &g in &pairs[f] {
                match colour[g] {
                    None => {
                        colour[g] = Some(!c);
                        queue.push_back(g);
                    }
                    Some(x) if x == c => return Ok(None),
                    _ => {}
                }
            }
        }
    }
    if colour.iter().all(|c| c.is_none()) {
        return Ok(None);
    }
    let side: Vec<bool> = colour.iter().map(|c| *c == Some(true)).collect();
    let mut sh = Sheet::new(&merged, &side);
    if strict {
        sh.strict = true;
        sh.coplanar = coplanar;
        sh.wall = colour.iter().map(Option::is_some).collect();
    }
    let mut stats = ConformStats {
        step_bound: step_bound(2 * merged.n_vertices(), nf),
        ..Default::default()
    };
    let mut done: HashSet<(u32, bool)> = HashSet::new();
    for _ in 0..2 * merged.n_vertices() + 1 {
        let mut changed = false;
        for into in [false, true] {
            let faces = sh.live_faces_on(into);
            let bvh = sh.bvh(&faces);
            let mut from: Vec<u32> = sh
                .live_faces_on(!into)
                .into_iter()
                .flat_map(|f| sh.t[f])
                .collect();
            sort_dedup(&mut from);
            for h in from {
                if done.contains(&(h, into)) {
                    continue;
                }
                let p = sh.v[h as usize];
                let (lo, hi) = hot_box(p, &[p], true);
                if let Some(vol) = sh.insert_into_cand(p, lo, hi, &bvh, &faces) {
                    done.insert((h, into));
                    stats.record_insert(vol);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for f in sh.live_faces() {
        if !sh.alive[f] {
            continue;
        }
        let other = !sh.side[f];
        let ids = sh.t[f];
        if !ids.iter().all(|&x| {
            sh.inc[x as usize]
                .iter()
                .any(|&g| sh.alive[g] && sh.side[g] == other && sh.t[g].contains(&x))
        }) {
            continue;
        }
        let c = sh.corners(f);
        sh.recover_face_edges(ids, c, 8.0, other, &mut stats);
    }
    stats.steps += sh.attempts;
    assert!(
        stats.steps <= stats.step_bound,
        "closing slots took {} steps, past its bound {}",
        stats.steps,
        stats.step_bound
    );
    let live = sh.live_faces();
    let mut open: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    let mut gone: HashSet<usize> = HashSet::new();
    for &f in &live {
        let t = sh.t[f];
        if let Some(list) = open.get_mut(&rot_min([t[0], t[2], t[1]]))
            && let Some(g) = list.pop()
        {
            gone.insert(f);
            gone.insert(g);
            continue;
        }
        open.entry(rot_min(t)).or_default().push(f);
    }
    if gone.is_empty() {
        return Ok(None);
    }
    let mut kept: Vec<usize> = live.into_iter().filter(|f| !gone.contains(f)).collect();
    let (voids, held) = thin_voids(&sh.v, &kept.iter().map(|&f| sh.t[f]).collect::<Vec<_>>())?;
    stats.volume += held;
    if !voids.is_empty() {
        let drop: HashSet<usize> = voids.iter().map(|&k| kept[k]).collect();
        kept.retain(|f| !drop.contains(f));
    }
    let (out, src) = sh.mesh_faces(&kept, m, |r| first[r as usize])?;
    if !out.validate(0.0)?.summary.is_solid() {
        return Ok(None);
    }
    stats.cancelled = gone.len();
    stats.volume = up(stats.volume);
    Ok(Some(Closed {
        mesh: out,
        src,
        stats,
    }))
}

/// Positions in `tris` of the faces of each shell that is inward (negative
/// volume, exactly) and holds at most the volume of a sheet `4 rho` thick over
/// its faces, `rho` the rounding radius of a face's farthest corner: a void
/// thinner than rounding, which closing a slot can seal off. Also returns the
/// exact volume those voids hold, rounded up.
fn thin_voids(v: &[[f64; 3]], tris: &[[u32; 3]]) -> Result<(Vec<usize>, f64)> {
    let (kept, local, _) = compact_verts(v.len(), tris.iter().copied());
    let pts: Vec<[f64; 3]> = kept.iter().map(|&i| v[i as usize]).collect();
    let m = Mesh::new(pts.clone(), local.clone())?;
    let shells = Shells::new(&m, &EdgeMap::new(&m, None));
    let mut groups = vec![vec![]; shells.count];
    for (k, &s) in shells.of.iter().enumerate() {
        groups[s as usize].push(k);
    }
    let (mut out, mut total) = (vec![], 0.0);
    for ks in &groups {
        let faces: Vec<[u32; 3]> = ks.iter().map(|&k| local[k]).collect();
        if ks.len() == local.len() || shell_volume_sign(&pts, &faces) != Sign::Negative {
            continue;
        }
        if let Some(held) = shell_within_tube(&pts, &faces, |i| {
            up(vec3::norm(pts[i as usize].map(half_ulp)))
        }) {
            out.extend(ks);
            total += held;
        }
    }
    Ok((out, up(total)))
}

/// [`close_slots`] repeated on its own result while it closes a slot, at
/// most once per face of `m`: each pass cancels at least two faces of what
/// the last pass left, and the counter bounds the passes whatever conforming
/// adds. The passes' counts, sources and bounds compose.
fn close_all(m: &Mesh, strict: bool) -> Result<Option<Closed>> {
    let mut acc: Option<Closed> = None;
    for _ in 0..m.n_faces() {
        let at = acc.as_ref().map_or(m, |c| &c.mesh);
        let next = match close_slots(at, strict, false)? {
            None if strict => close_slots(at, true, true)?,
            next => next,
        };
        let Some(next) = next else {
            break;
        };
        acc = Some(match acc {
            None => next,
            Some(mut c) => {
                c.stats.add(next.stats);
                Closed {
                    src: next.src.iter().map(|&f| c.src[f as usize]).collect(),
                    mesh: next.mesh,
                    stats: c.stats,
                }
            }
        });
    }
    Ok(acc)
}

/// An input with its thin slots closed: the mesh, the input face of each
/// face, the faces cancelled, the points inserted and edges flipped to make
/// the walls agree, a bound on the volume between the input and the mesh, and
/// the steps taken with their bound.
struct Closed {
    mesh: Mesh,
    src: Vec<u32>,
    stats: ConformStats,
}

impl std::ops::Deref for Closed {
    type Target = ConformStats;
    fn deref(&self) -> &ConformStats {
        &self.stats
    }
}

/// `a` and `b` with their thin slots closed ([`close_slots`]), then conformed
/// where they agree to rounding ([`conform`]); `None` when neither input has a
/// slot to close.
pub(crate) fn close_and_conform(a: &Mesh, b: &Mesh, strict: bool) -> Result<Option<Conformed>> {
    let closed = [close_all(a, strict)?, close_all(b, strict)?];
    if closed.iter().all(Option::is_none) {
        return Ok(None);
    }
    let mut stats = ConformStats::default();
    let mut meshes = [a.clone(), b.clone()];
    let mut src = [
        (0..a.n_faces() as u32).collect::<Vec<_>>(),
        (0..b.n_faces() as u32).collect::<Vec<_>>(),
    ];
    for (k, c) in closed.into_iter().enumerate() {
        if let Some(c) = c {
            let v = stats.volume + c.stats.volume;
            stats.add(c.stats);
            stats.volume = v;
            meshes[k] = c.mesh;
            src[k] = c.src;
        }
    }
    Ok(Some(match conform(&meshes[0], &meshes[1])? {
        Some(mut c) => {
            c.stats.add(stats);
            Conformed {
                src: [0, 1].map(|k| c.src[k].iter().map(|&f| src[k][f as usize]).collect()),
                ..c
            }
        }
        None => {
            stats.volume = up(stats.volume);
            Conformed { meshes, src, stats }
        }
    }))
}

/// Runs `run` on `(a, b)` and, if rounding did not certify the result, retries
/// through the conforming and slot-closing stages, calling `on_conform` when a
/// conformed stage succeeds.
pub(crate) fn retry_with_conform<T>(
    a: &Mesh,
    b: &Mesh,
    run: impl Fn(&Mesh, &Mesh, bool) -> Result<(T, bool)>,
    on_conform: impl Fn(&mut T, &Conformed),
) -> Result<T> {
    let (mut result, mut certified) = run(a, b, false)?;
    let conformed = if certified { None } else { conform(a, b)? };
    let mut closed = None;
    for (stage, descend) in [
        (0, false),
        (0, true),
        (1, false),
        (1, true),
        (2, false),
        (2, true),
    ] {
        if certified {
            break;
        }
        if stage == 0 && descend {
            let (first, ok) = run(a, b, true)?;
            if ok {
                result = first;
                break;
            }
        }
        if stage > 0 && !descend {
            closed = close_and_conform(a, b, stage == 2)?;
        }
        let Some(c) = (if stage == 0 { &conformed } else { &closed }) else {
            continue;
        };
        let (mut again, ok) = run(&c.meshes[0], &c.meshes[1], descend)?;
        if ok {
            on_conform(&mut again, c);
            result = again;
            certified = true;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational as Q;

    fn first_input(name: &str) -> Mesh {
        let path = format!(
            "{}/tests/data/attacks/{name}.txt",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = std::fs::read_to_string(path).expect("attack case");
        let mut lines = text.lines();
        let head: Vec<usize> = lines
            .next()
            .expect("header")
            .split(' ')
            .skip(1)
            .map(|x| x.parse().expect("count"))
            .collect();
        let mut row = || -> Vec<f64> {
            lines
                .next()
                .expect("row")
                .split(' ')
                .map(|x| x.parse().expect("number"))
                .collect()
        };
        let v: Vec<[f64; 3]> = (0..head[0])
            .map(|_| {
                let p = row();
                [p[0], p[1], p[2]]
            })
            .collect();
        let t: Vec<[u32; 3]> = (0..head[1])
            .map(|_| {
                let p = row();
                [p[0] as u32, p[1] as u32, p[2] as u32]
            })
            .collect();
        Mesh::new(v, t).expect("mesh")
    }

    fn volume6(m: &Mesh) -> Q {
        let q = |x: f64| Q::from_float(x).expect("finite");
        m.triangles().iter().fold(q(0.0), |acc, t| {
            let [a, b, c] = t.map(|i| m.vertices()[i as usize].map(q));
            acc + &a[0] * (&b[1] * &c[2] - &b[2] * &c[1])
                + &a[1] * (&b[2] * &c[0] - &b[0] * &c[2])
                + &a[2] * (&b[0] * &c[1] - &b[1] * &c[0])
        })
    }

    /// Stopes rotated to strike 118.4 and dip 62.5, united one at a time,
    /// hold slots between their walls thinner than an ulp. Closing them ends
    /// within its step bound, leaves a solid with fewer faces, and changes the
    /// volume by at most its bound, checked exactly.
    #[test]
    fn closing_the_slots_of_rotated_stopes_ends_within_its_bounds() {
        let m = first_input("stopes_dipping_62_minus_drive");
        let c = close_all(&m, false).unwrap().expect("slots to close");
        assert!(c.steps <= c.step_bound);
        assert!(c.cancelled > 0 && c.mesh.n_faces() < m.n_faces() + 2 * c.inserted);
        assert!(c.mesh.validate(0.0).unwrap().summary.is_solid());
        let diff = volume6(&c.mesh) - volume6(&m);
        let bound = Q::from_float(6.0 * c.volume).unwrap();
        assert!(diff.clone() <= bound && -diff <= bound);
        assert_eq!(c.src.len(), c.mesh.n_faces());
    }

    /// The strict closing of the two reduced rounding 2 inputs ends within its
    /// step bound, leaves a solid, and changes the volume by at most its
    /// bound, checked exactly.
    #[test]
    fn strict_closing_of_the_reduced_cases_ends_within_its_bounds() {
        for name in [
            "stope_chain_minus_drive_reduced",
            "stopes_dipping_62_minus_footwall_drive_reduced",
        ] {
            let m = first_input(name);
            let c = close_all(&m, true).unwrap().expect("slots to close");
            assert!(c.steps <= c.step_bound, "{name}");
            assert!(c.cancelled > 0, "{name}");
            assert!(c.mesh.validate(0.0).unwrap().summary.is_solid(), "{name}");
            let diff = volume6(&c.mesh) - volume6(&m);
            let bound = Q::from_float(6.0 * c.volume).unwrap();
            assert!(diff.clone() <= bound && -diff <= bound, "{name}");
            assert_eq!(c.src.len(), c.mesh.n_faces(), "{name}");
        }
    }

    /// Placing the far corner of the face across an edge onto that edge
    /// removes the face across and splits the other in two: every directed
    /// edge stays used once, and the volume returned is the tetrahedron's.
    #[test]
    fn a_point_on_the_far_corner_absorbs_the_face_across() {
        let v = vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let t = (0..4u32)
            .flat_map(|k| [[k, (k + 1) % 4, 4], [(k + 1) % 4, k, 5]])
            .collect();
        let m = Mesh::new(v, t).unwrap();
        assert!(m.validate(0.0).unwrap().summary.is_solid());
        let mut sh = Sheet::new(&m, &[]);
        sh.live = sh.alive.len();
        sh.strict = true;
        let [a, b, _] = sh.t[0];
        let g = sh.edge[&(b, a, false)];
        let d = *sh.t[g].iter().find(|&&k| k != a && k != b).unwrap();
        let c = sh.corners(0);
        let p = sh.v[d as usize];
        let vol = sh.place(p, 0, Some(0)).unwrap();
        assert_eq!(vol, tet(c[0], c[1], c[2], p));
        assert_eq!(sh.live, 8);
        let mut uses: HashMap<(u32, u32), i32> = HashMap::new();
        for f in sh.live_faces() {
            let t = sh.t[f];
            for k in 0..3 {
                *uses.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        assert!(
            uses.iter()
                .all(|(&(u, w), &n)| n == 1 && uses.get(&(w, u)) == Some(&1))
        );
    }

    /// A solid with no walls facing each other within rounding has no slot.
    #[test]
    fn a_box_has_no_slot_to_close() {
        let m = wireframes_core::fixtures::box_mesh(
            [700000.0, 7500000.0, -600.0],
            [700010.0, 7500020.0, -580.0],
        );
        assert!(close_all(&m, false).unwrap().is_none());
    }
}
