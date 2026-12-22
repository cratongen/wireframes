use rayon::prelude::*;
use wireframes_core::tolerance::{self, check_finite, key2};
use wireframes_core::{Error, Mesh, Polylines, Result};

use crate::geom::{Cdt, FxBuildHasher, FxHashMap, RingIndex};

#[derive(Clone, Debug, Default)]
pub struct DtmOptions<'a> {
    pub breaklines: Option<&'a Polylines>,
    /// Closed rings, even-odd; triangles outside are dropped.
    pub boundary: Option<&'a Polylines>,
    /// Plan duplicate merge distance; 0 merges exact duplicates only.
    pub min_spacing: f64,
    /// Drops boundary triangles with a plan edge longer than this, repeatedly.
    pub max_edge: Option<f64>,
}

/// An input vertex: `what`, then the part for strings, then the index.
#[derive(Clone, Copy)]
struct Src(&'static str, Option<usize>, usize);

impl std::fmt::Display for Src {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self.1 {
            None => write!(f, "{}[{}]", self.0, self.2),
            Some(part) => write!(f, "{} part {part} vertex {}", self.0, self.2),
        }
    }
}

struct DupConflict {
    kept_id: u32,
    pos: [f64; 3],
    second: Src,
}

/// Merges plan positions closer than `spacing` into the earliest. At
/// `spacing = 0` only exact 3D duplicates merge: two heights at one plan
/// position are an error, never a silent choice.
struct Merger {
    spacing: f64,
    spacing2_lo: f64,
    spacing2_hi: f64,
    origin: [f64; 2],
    kept: Vec<[f64; 3]>,
    /// Cell head index into `next` (for `spacing > 0`) or direct kept index (for `spacing == 0`).
    head: FxHashMap<[u64; 2], u32>,
    /// Intrusive singly-linked list per cell for `spacing > 0` (`u32::MAX` terminates).
    next: Vec<u32>,
}

impl Merger {
    fn new(spacing: f64, origin: [f64; 2], cap: usize) -> Merger {
        let (spacing2_lo, spacing2_hi) = if (1e-150..=1e150).contains(&spacing) {
            let s2 = spacing * spacing;
            (s2 * (1.0 - 1e-12), s2 * (1.0 + 1e-12))
        } else {
            (0.0, f64::INFINITY)
        };
        Merger {
            spacing,
            spacing2_lo,
            spacing2_hi,
            origin,
            kept: Vec::with_capacity(cap),
            head: FxHashMap::with_capacity_and_hasher(cap, FxBuildHasher::default()),
            next: if spacing > 0.0 {
                Vec::with_capacity(cap)
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    fn within_spacing(&self, dx: f64, dy: f64) -> bool {
        if dx == 0.0 && dy == 0.0 {
            return true;
        }
        if dx.abs() >= self.spacing || dy.abs() >= self.spacing {
            return false;
        }
        let d2 = dx * dx + dy * dy;
        if d2 < self.spacing2_lo {
            return true;
        }
        if d2 > self.spacing2_hi {
            return false;
        }
        dx.hypot(dy) < self.spacing
    }

    fn add(&mut self, p: [f64; 3], source: Src) -> std::result::Result<u32, DupConflict> {
        if self.spacing == 0.0 {
            let key = key2([p[0], p[1]]);
            if let Some(&i) = self.head.get(&key) {
                let q = self.kept[i as usize];
                if p[2] != q[2] {
                    return Err(DupConflict {
                        kept_id: i,
                        pos: p,
                        second: source,
                    });
                }
                return Ok(i);
            }
            let i = self.kept.len() as u32;
            self.kept.push(p);
            self.head.insert(key, i);
            return Ok(i);
        }

        // Cell coordinates stay f64 so a spacing tiny against coordinates cannot overflow.
        let cx = ((p[0] - self.origin[0]) / self.spacing).floor();
        let cy = ((p[1] - self.origin[1]) / self.spacing).floor();
        let mut cells = [[0u64; 2]; 9];
        let mut n_cells = 0usize;
        for dx in [-1.0, 0.0, 1.0] {
            for dy in [-1.0, 0.0, 1.0] {
                let key = key2([cx + dx, cy + dy]);
                if !cells[..n_cells].contains(&key) {
                    cells[n_cells] = key;
                    n_cells += 1;
                }
            }
        }
        let mut found: Option<u32> = None;
        for key in &cells[..n_cells] {
            if let Some(&h) = self.head.get(key) {
                let mut i = h;
                while i != u32::MAX {
                    let q = self.kept[i as usize];
                    let dx = p[0] - q[0];
                    let dy = p[1] - q[1];
                    if self.within_spacing(dx, dy) && found.is_none_or(|f| i < f) {
                        found = Some(i);
                    }
                    i = self.next[i as usize];
                }
            }
        }
        if let Some(i) = found {
            return Ok(i);
        }
        let i = self.kept.len() as u32;
        self.kept.push(p);
        let center_key = key2([cx, cy]);
        let prev = self.head.insert(center_key, i).unwrap_or(u32::MAX);
        self.next.push(prev);
        Ok(i)
    }
}

fn find_first_src(points: &[[f64; 3]], opts: &DtmOptions, xy_key: [u64; 2]) -> Src {
    for (i, &p) in points.iter().enumerate() {
        if key2([p[0], p[1]]) == xy_key {
            return Src("points", None, i);
        }
    }
    if let Some(b) = opts.breaklines {
        for part in 0..b.n_parts() {
            for (k, &p) in b.part(part).iter().enumerate() {
                if key2([p[0], p[1]]) == xy_key {
                    return Src("breaklines", Some(part), k);
                }
            }
        }
    }
    if let Some(b) = opts.boundary {
        for part in 0..b.n_parts() {
            for (k, &p) in b.part(part).iter().enumerate() {
                if key2([p[0], p[1]]) == xy_key {
                    return Src("boundary", Some(part), k);
                }
            }
        }
    }
    unreachable!("kept point must originate from inputs")
}

fn format_dup_conflict(
    points: &[[f64; 3]],
    opts: &DtmOptions,
    kept: &[[f64; 3]],
    c: DupConflict,
) -> Error {
    let q = kept[c.kept_id as usize];
    let first = find_first_src(points, opts, key2([c.pos[0], c.pos[1]]));
    Error::invalid(format!(
        "{} and {} share the plan position ({}, {}) with different z ({} and {}): \
         a dtm holds one height per position; remove one, or pass min_spacing > 0 \
         to keep the earlier",
        first, c.second, c.pos[0], c.pos[1], q[2], c.pos[2]
    ))
}

pub fn dtm(points: &[[f64; 3]], opts: &DtmOptions) -> Result<Mesh> {
    check_finite(points, "points")?;
    let spacing = tolerance::check("min_spacing", opts.min_spacing)?;
    if let Some(m) = opts.max_edge {
        tolerance::check("max_edge", m)?;
    }
    for (what, pl) in [("breaklines", opts.breaklines), ("boundary", opts.boundary)] {
        if let Some(pl) = pl {
            check_finite(pl.vertices(), what)?;
        }
    }
    let total_cap = points.len()
        + opts.breaklines.map_or(0, |pl| pl.vertices().len())
        + opts.boundary.map_or(0, |pl| pl.vertices().len());
    let mut merger = Merger::new(
        spacing,
        points.first().map_or([0.0; 2], |p| [p[0], p[1]]),
        total_cap,
    );
    for (i, &p) in points.iter().enumerate() {
        if let Err(c) = merger.add(p, Src("points", None, i)) {
            return Err(format_dup_conflict(points, opts, &merger.kept, c));
        }
    }
    let n_points = merger.kept.len();
    let mut strings: Vec<(Vec<u32>, bool)> = vec![];
    if let Some(b) = opts.breaklines {
        for part in 0..b.n_parts() {
            let pts = b.part(part);
            let mut ids = Vec::with_capacity(pts.len());
            for (k, &p) in pts.iter().enumerate() {
                match merger.add(p, Src("breaklines", Some(part), k)) {
                    Ok(id) => ids.push(id),
                    Err(c) => return Err(format_dup_conflict(points, opts, &merger.kept, c)),
                }
            }
            strings.push((ids, b.closed()[part]));
        }
    }
    let mut rings2: Vec<Vec<[f64; 2]>> = vec![];
    if let Some(b) = opts.boundary {
        for part in 0..b.n_parts() {
            if !b.closed()[part] {
                return Err(Error::invalid(format!(
                    "boundary must hold closed rings: part {part} is open"
                )));
            }
            let ring = b.part(part);
            rings2.push(ring.iter().map(|p| [p[0], p[1]]).collect());
            let mut ids = Vec::with_capacity(ring.len());
            for (k, &p) in ring.iter().enumerate() {
                match merger.add(p, Src("boundary", Some(part), k)) {
                    Ok(id) => ids.push(id),
                    Err(c) => return Err(format_dup_conflict(points, opts, &merger.kept, c)),
                }
            }
            strings.push((ids, true));
        }
    }
    let mut cdt = Cdt::new(merger.kept)?;
    for id in 0..n_points as u32 {
        cdt.pin(id);
    }
    for (ids, closed) in &strings {
        let n = ids.len();
        let segs = if *closed { n } else { n.saturating_sub(1) };
        for k in 0..segs {
            cdt.constrain(ids[k], ids[(k + 1) % n]);
        }
    }
    let tris = cdt.triangles();
    if tris.is_empty() {
        return Err(Error::invalid(
            "points must hold at least 3 points not all collinear in plan",
        ));
    }
    let verts = cdt.verts;
    let mut keep: Vec<bool> = if opts.boundary.is_some() {
        let ring_index = RingIndex::new(&rings2);
        let inside = |t: &[u32; 3]| {
            let c0 = verts[t[0] as usize];
            let c1 = verts[t[1] as usize];
            let c2 = verts[t[2] as usize];
            let m = [(c0[0] + c1[0] + c2[0]) / 3.0, (c0[1] + c1[1] + c2[1]) / 3.0];
            ring_index.contains(m)
        };
        if tris.len() >= 1024 {
            tris.par_iter().map(inside).collect()
        } else {
            tris.iter().map(inside).collect()
        }
    } else {
        vec![true; tris.len()]
    };
    if let Some(max_edge) = opts.max_edge {
        peel_long_edges(&verts, &tris, &mut keep, max_edge);
    }
    let tris = tris
        .into_iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(t, _)| t);
    Mesh::new(verts, tris.collect())
}

#[inline]
fn is_long_edge(
    verts: &[[f64; 3]],
    a: u32,
    b: u32,
    max_edge: f64,
    max_edge2_lo: f64,
    max_edge2_hi: f64,
) -> bool {
    let p = verts[a as usize];
    let q = verts[b as usize];
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    if dx.abs() > max_edge || dy.abs() > max_edge {
        return true;
    }
    let d2 = dx * dx + dy * dy;
    if d2 > max_edge2_hi {
        return true;
    }
    if d2 < max_edge2_lo {
        return false;
    }
    dx.hypot(dy) > max_edge
}

fn peel_long_edges(verts: &[[f64; 3]], tris: &[[u32; 3]], keep: &mut [bool], max_edge: f64) {
    let (max_edge2_lo, max_edge2_hi) = if (1e-150..=1e150).contains(&max_edge) {
        let m2 = max_edge * max_edge;
        (m2 * (1.0 - 1e-12), m2 * (1.0 + 1e-12))
    } else {
        (0.0, f64::INFINITY)
    };
    let n_faces = tris.len();
    let mut half: Vec<(u64, u32)> = Vec::with_capacity(n_faces * 3);
    for (f, t) in tris.iter().enumerate() {
        if !keep[f] {
            continue;
        }
        let f_hi = (f as u32) << 2;
        let [v0, v1, v2] = *t;
        half.push((((v0.min(v1) as u64) << 32) | (v0.max(v1) as u64), f_hi));
        half.push((((v1.min(v2) as u64) << 32) | (v1.max(v2) as u64), f_hi | 1));
        half.push((((v2.min(v0) as u64) << 32) | (v2.max(v0) as u64), f_hi | 2));
    }
    if half.len() >= 16384 {
        half.par_sort_unstable_by_key(|&(k, _)| k);
    } else {
        half.sort_unstable_by_key(|&(k, _)| k);
    }
    let mut opp = vec![u32::MAX; n_faces * 3];
    let mut stack: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < half.len() {
        let k = half[i].0;
        let mut j = i + 1;
        while j < half.len() && half[j].0 == k {
            j += 1;
        }
        if j - i == 2 {
            let fe0 = half[i].1;
            let fe1 = half[i + 1].1;
            let f0 = fe0 >> 2;
            let f1 = fe1 >> 2;
            opp[3 * f0 as usize + (fe0 & 3) as usize] = f1;
            opp[3 * f1 as usize + (fe1 & 3) as usize] = f0;
        } else if j - i == 1 {
            let fe = half[i].1;
            let f = fe >> 2;
            let e = (fe & 3) as usize;
            let t = tris[f as usize];
            if is_long_edge(
                verts,
                t[e],
                t[(e + 1) % 3],
                max_edge,
                max_edge2_lo,
                max_edge2_hi,
            ) {
                stack.push(f);
            }
        }
        i = j;
    }
    while let Some(f) = stack.pop() {
        if !keep[f as usize] {
            continue;
        }
        let t = tris[f as usize];
        let base = 3 * f as usize;
        let exposed = (0..3).any(|e| {
            let g = opp[base + e];
            (g == u32::MAX || !keep[g as usize])
                && is_long_edge(
                    verts,
                    t[e],
                    t[(e + 1) % 3],
                    max_edge,
                    max_edge2_lo,
                    max_edge2_hi,
                )
        });
        if !exposed {
            continue;
        }
        keep[f as usize] = false;
        for e in 0..3 {
            let g = opp[base + e];
            if g != u32::MAX && keep[g as usize] {
                stack.push(g);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::ekey;
    use proptest::prelude::*;
    use std::collections::{HashMap, HashSet};
    use wireframes_core::fixtures::random_points;
    use wireframes_core::predicates::{incircle, orient2d};

    fn xy(p: [f64; 3]) -> [f64; 2] {
        [p[0], p[1]]
    }

    fn edges(m: &Mesh) -> HashMap<(u32, u32), Vec<u32>> {
        let mut e: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (f, t) in m.triangles().iter().enumerate() {
            for k in 0..3 {
                e.entry(ekey(t[k], t[(k + 1) % 3]))
                    .or_default()
                    .push(f as u32);
            }
        }
        e
    }

    fn on_segment(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
        orient2d(a, b, p) == 0.0
            && p[0] >= a[0].min(b[0])
            && p[0] <= a[0].max(b[0])
            && p[1] >= a[1].min(b[1])
            && p[1] <= a[1].max(b[1])
    }

    /// Mesh edges lying on each breakline segment, and a check that they chain from end to end.
    fn constrained_edges(m: &Mesh, lines: &Polylines) -> HashSet<(u32, u32)> {
        let v = m.vertices();
        let es = edges(m);
        let mut out = HashSet::new();
        for part in 0..lines.n_parts() {
            let pts = lines.part(part);
            for k in 0..pts.len() - 1 {
                let (a, b) = (xy(pts[k]), xy(pts[k + 1]));
                let d = [b[0] - a[0], b[1] - a[1]];
                let mut on: Vec<(f64, u32)> = (0..v.len() as u32)
                    .filter(|&i| on_segment(a, b, xy(v[i as usize])))
                    .map(|i| {
                        let p = v[i as usize];
                        ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1], i)
                    })
                    .collect();
                on.sort_by(|x, y| x.0.total_cmp(&y.0));
                assert_eq!(xy(v[on[0].1 as usize]), a);
                assert_eq!(xy(v[on.last().unwrap().1 as usize]), b);
                for w in on.windows(2) {
                    let e = ekey(w[0].1, w[1].1);
                    assert!(es.contains_key(&e), "breakline piece {e:?} is not an edge");
                    out.insert(e);
                }
            }
        }
        out
    }

    fn assert_delaunay(m: &Mesh, constrained: &HashSet<(u32, u32)>) {
        let v = m.vertices();
        let t = m.triangles();
        for (e, fs) in edges(m) {
            if fs.len() != 2 || constrained.contains(&e) {
                continue;
            }
            let a = t[fs[0] as usize];
            let opp = t[fs[1] as usize]
                .into_iter()
                .find(|&x| x != e.0 && x != e.1)
                .unwrap();
            let c = a.map(|i| xy(v[i as usize]));
            assert!(
                incircle(c[0], c[1], c[2], xy(v[opp as usize])) <= 0.0,
                "edge {e:?} fails the empty circle test"
            );
        }
    }

    fn assert_up(m: &Mesh) {
        for f in 0..m.n_faces() as u32 {
            let c = m.corners(f);
            assert!(orient2d(xy(c[0]), xy(c[1]), xy(c[2])) > 0.0);
        }
    }

    fn strip_breaklines(seed: u64, k: usize) -> Polylines {
        let mut rng = wireframes_core::fixtures::Rng::new(seed);
        let parts = (0..k)
            .map(|s| {
                let n = 2 + rng.below(4);
                let mut xs: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 10.0)).collect();
                xs.sort_by(f64::total_cmp);
                xs.dedup();
                if xs.len() < 2 {
                    xs = vec![1.0, 9.0];
                }
                xs.iter()
                    .map(|&x| [x, s as f64 + rng.uniform(0.1, 0.9), rng.uniform(0.0, 5.0)])
                    .collect()
            })
            .collect::<Vec<Vec<[f64; 3]>>>();
        let closed = vec![false; parts.len()];
        Polylines::from_parts(parts, closed, None).unwrap()
    }

    proptest! {
        #[test]
        fn delaunay_and_breaklines_are_edges(seed in 0u64..10_000, n in 3usize..120, k in 0usize..5) {
            let pts = random_points(seed, n, [0.0, 0.0, 0.0], [10.0, k.max(1) as f64, 5.0]);
            let lines = strip_breaklines(seed + 1, k);
            let opts = DtmOptions { breaklines: (k > 0).then_some(&lines), ..Default::default() };
            let m = dtm(&pts, &opts).unwrap();
            let constrained = if k > 0 { constrained_edges(&m, &lines) } else { HashSet::new() };
            assert_delaunay(&m, &constrained);
            assert_up(&m);
            if k == 0 {
                prop_assert_eq!(m.vertices(), &pts[..]);
            } else {
                prop_assert_eq!(&m.vertices()[..n], &pts[..]);
            }
        }

        #[test]
        fn duplicates_merge_into_the_earlier_point(seed in 0u64..10_000, n in 3usize..60) {
            let mut pts = random_points(seed, n, [0.0; 3], [1.0; 3]);
            pts.extend(pts.clone());
            let m = dtm(&pts, &DtmOptions::default()).unwrap();
            prop_assert_eq!(m.vertices(), &pts[..n]);
            let k = (seed as usize) % n;
            pts[n + k][2] += 1.0;
            let e = dtm(&pts, &DtmOptions::default()).unwrap_err().to_string();
            let want = format!("points[{k}] and points[{}] share the plan position", n + k);
            prop_assert!(e.contains(&want), "{}", e);
            let m = dtm(&pts, &DtmOptions { min_spacing: 1e-9, ..Default::default() }).unwrap();
            prop_assert_eq!(m.vertices(), &pts[..n]);
        }
    }

    #[test]
    fn crossing_breaklines_split_with_z_of_the_first() {
        let pts = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
        ];
        let lines = Polylines::from_parts(
            vec![
                vec![[1.0, 2.0, 10.0], [3.0, 2.0, 20.0]],
                vec![[2.0, 1.0, -5.0], [2.0, 3.0, -5.0]],
            ],
            vec![false, false],
            None,
        )
        .unwrap();
        let m = dtm(
            &pts,
            &DtmOptions {
                breaklines: Some(&lines),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m.n_vertices(), 9);
        assert_eq!(m.vertices()[8], [2.0, 2.0, 15.0]);
        let es = edges(&m);
        for (a, b) in [(4, 8), (8, 5), (6, 8), (8, 7)] {
            assert!(es.contains_key(&ekey(a, b)));
        }
        assert_up(&m);
    }

    #[test]
    fn boundary_drops_outside_and_holes() {
        let pts = random_points(7, 400, [0.0; 3], [10.0, 10.0, 1.0]);
        let sq = |a: f64, b: f64| vec![[a, a, 0.0], [b, a, 0.0], [b, b, 0.0], [a, b, 0.0]];
        let boundary = Polylines::from_parts(
            vec![sq(1.0, 9.0), sq(4.0, 6.0)],
            vec![true, true],
            Some(vec![0, 0]),
        )
        .unwrap();
        let m = dtm(
            &pts,
            &DtmOptions {
                boundary: Some(&boundary),
                ..Default::default()
            },
        )
        .unwrap();
        let area: f64 = (0..m.n_faces() as u32)
            .map(|f| {
                let c = m.corners(f);
                orient2d(xy(c[0]), xy(c[1]), xy(c[2])) / 2.0
            })
            .sum();
        assert!((area - 60.0).abs() < 1e-9, "area {area}");
    }

    #[test]
    fn a_breakline_vertex_on_a_spot_height_of_another_z_is_refused() {
        let mut pts = vec![[0.0, 0.0, 300.0], [10.0, 0.0, 300.0], [0.0, 10.0, 300.0]];
        let crest = Polylines::from_parts(
            vec![vec![[2.0, 2.0, 305.0], [8.0, 1.0, 305.0]]],
            vec![false],
            None,
        )
        .unwrap();
        let opts = DtmOptions {
            breaklines: Some(&crest),
            ..Default::default()
        };
        pts.push([2.0, 2.0, 305.0]);
        assert_eq!(dtm(&pts, &opts).unwrap().n_vertices(), 5);
        pts[3][2] = 300.0;
        let e = dtm(&pts, &opts).unwrap_err().to_string();
        assert!(
            e.contains("points[3] and breaklines part 0 vertex 0 share the plan position (2, 2)"),
            "{e}"
        );
    }

    #[test]
    fn min_spacing_keeps_the_earlier_point() {
        let pts = [
            [0.0, 0.0, 1.0],
            [0.05, 0.0, 2.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let m = dtm(
            &pts,
            &DtmOptions {
                min_spacing: 0.1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m.vertices(), &[pts[0], pts[2], pts[3]]);
    }

    #[test]
    fn max_edge_peels_the_long_hull() {
        let mut pts = vec![];
        for j in 0..5 {
            for i in 0..5 {
                pts.push([i as f64, j as f64, 0.0]);
            }
        }
        pts.push([20.0, 2.0, 0.0]);
        let m = dtm(
            &pts,
            &DtmOptions {
                max_edge: Some(2.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m.n_faces(), 32);
    }

    #[test]
    fn collinear_and_non_finite_points_error() {
        let pts = [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 2.0, 0.0]];
        assert!(dtm(&pts, &DtmOptions::default()).is_err());
        assert!(dtm(&[[f64::NAN, 0.0, 0.0]], &DtmOptions::default()).is_err());
    }
}
