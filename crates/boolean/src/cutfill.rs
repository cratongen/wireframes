use std::cmp::Ordering;
use std::sync::OnceLock;

use rayon::prelude::*;
use wireframes_core::exact::{Expansion, quotient_estimate};
use wireframes_core::predicates::{Sign, orient2d};
use wireframes_core::{Aabb, Bvh, Error, Mesh, Polylines, Result, units, vec3};

use crate::hp::{self, Plane, Pt};
use crate::triangulate::{Geom, cdt, even_odd};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutFill {
    pub cut: f64,
    pub fill: f64,
    pub net: f64,
    pub cut_area: f64,
    pub fill_area: f64,
    pub area: f64,
}

type P2 = [f64; 2];

fn plan(c: [[f64; 3]; 3]) -> [P2; 3] {
    c.map(|p| [p[0], p[1]])
}

fn plan_sign(t: [P2; 3]) -> Sign {
    Sign::of(orient2d(t[0], t[1], t[2]))
}

fn ccw(t: [P2; 3]) -> [P2; 3] {
    if plan_sign(t) == Sign::Negative {
        [t[0], t[2], t[1]]
    } else {
        t
    }
}

/// Interiors of two non-degenerate plan triangles overlap (exact separating axis test).
fn interiors_overlap(a: [P2; 3], b: [P2; 3]) -> bool {
    let separated = |s: [P2; 3], o: [P2; 3]| {
        (0..3).any(|e| {
            o.iter()
                .all(|&p| Sign::of(orient2d(s[e], s[(e + 1) % 3], p)) != Sign::Positive)
        })
    };
    let (a, b) = (ccw(a), ccw(b));
    !separated(a, b) && !separated(b, a)
}

fn plan_box(t: &[P2; 3]) -> Aabb {
    Aabb::from_points(&t.map(p3))
}

fn check_height_field(m: &Mesh, name: &str) -> Result<(Vec<bool>, Vec<[P2; 3]>, Bvh)> {
    let tris: Vec<[P2; 3]> = (0..m.n_faces() as u32)
        .into_par_iter()
        .map(|f| plan(m.corners(f)))
        .collect();
    let (flat, boxes): (Vec<bool>, Vec<Aabb>) = rayon::join(
        || {
            tris.par_iter()
                .map(|t| plan_sign(*t) == Sign::Zero)
                .collect()
        },
        || tris.par_iter().map(plan_box).collect(),
    );
    let bvh = Bvh::from_owned(boxes);
    let bad = bvh.par_self_pairs(|i, j| {
        (!flat[i as usize]
            && !flat[j as usize]
            && interiors_overlap(tris[i as usize], tris[j as usize]))
        .then_some((i, j))
    });
    if let Some(&(i, j)) = bad.first() {
        return Err(Error::invalid(format!(
            "{name} is not a height field: faces {i} and {j} overlap in plan"
        )));
    }
    Ok((flat, tris, bvh))
}

struct Plan2<'a>(&'a [P2]);

impl Geom for Plan2<'_> {
    fn orient(&self, a: u32, b: u32, c: u32) -> Sign {
        Sign::of(orient2d(
            self.0[a as usize],
            self.0[b as usize],
            self.0[c as usize],
        ))
    }

    fn cmp(&self, a: u32, b: u32) -> Ordering {
        let (p, q) = (self.0[a as usize], self.0[b as usize]);
        p.partial_cmp(&q).expect("finite")
    }

    fn approx(&self, a: u32) -> [f64; 2] {
        self.0[a as usize]
    }
}

/// Plan triangles covering the even-odd region of the boundary rings.
fn boundary_triangles(b: &Polylines) -> Result<Vec<[P2; 3]>> {
    let rings: Vec<Vec<P2>> = (0..b.len())
        .flat_map(|f| b.rings(f))
        .map(|p| b.part(p).iter().map(|q| [q[0], q[1]]).collect())
        .collect();
    if rings.is_empty() {
        return Err(Error::invalid("boundary has no closed ring"));
    }
    let mut pts: Vec<P2> = rings.iter().flatten().copied().collect();
    pts.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    pts.dedup();
    let id = |p: P2| {
        pts.binary_search_by(|q| q.partial_cmp(&p).expect("finite"))
            .expect("ring vertex") as u32
    };
    let mut segs = vec![];
    for r in &rings {
        for i in 0..r.len() {
            let (a, c) = (id(r[i]), id(r[(i + 1) % r.len()]));
            if a != c {
                segs.push([a, c]);
            }
        }
    }
    let c = cdt(&Plan2(&pts), pts.len() as u32, &segs).map_err(|e| match e {
        Error::Kernel { .. } => e,
        e => Error::invalid(format!("boundary rings are not simple: {e}")),
    })?;
    Ok(even_odd(&c)
        .into_iter()
        .map(|t| t.map(|i| pts[i as usize]))
        .collect())
}

#[derive(Clone)]
struct Vert {
    p: Pt,
    /// Supporting line of the edge from this vertex to the next.
    line: (P2, P2),
}

const POLY_CAP: usize = 16;

/// Stack-allocated convex polygon buffer (a triangle clipped by two triangles
/// has at most 9 vertices, so `POLY_CAP = 16` never spills to the heap).
#[derive(Clone)]
struct Poly {
    len: usize,
    buf: [Option<Vert>; POLY_CAP],
}

impl Poly {
    #[inline]
    fn new() -> Self {
        const NONE: Option<Vert> = None;
        Poly {
            len: 0,
            buf: [NONE; POLY_CAP],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn push(&mut self, v: Vert) {
        debug_assert!(self.len < POLY_CAP);
        self.buf[self.len] = Some(v);
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) {
        if self.len > 0 {
            self.len -= 1;
            self.buf[self.len] = None;
        }
    }

    #[inline]
    fn get(&self, i: usize) -> &Vert {
        self.buf[i].as_ref().expect("in bounds")
    }

    #[inline]
    fn last_mut(&mut self) -> Option<&mut Vert> {
        if self.len == 0 {
            None
        } else {
            self.buf[self.len - 1].as_mut()
        }
    }
}

fn p3(p: P2) -> [f64; 3] {
    [p[0], p[1], 0.0]
}

/// Clips a counter-clockwise convex polygon to the closed left side of `a -> b`.
fn clip(poly: &Poly, a: P2, b: P2) -> Poly {
    let n = poly.len();
    if n == 0 {
        return Poly::new();
    }
    let (ea, eb) = (Pt::E(p3(a)), Pt::E(p3(b)));
    let mut side = [Sign::Zero; POLY_CAP];
    for i in 0..n {
        side[i] = hp::orient2d(&ea, &eb, &poly.get(i).p, 2);
    }
    let mut out = Poly::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let vi = poly.get(i);
        if side[i] != Sign::Negative {
            let line = if side[i] == Sign::Zero && side[j] == Sign::Negative {
                (a, b)
            } else {
                vi.line
            };
            out.push(Vert {
                p: vi.p.clone(),
                line,
            });
        }
        if side[i].times(side[j]) == Sign::Negative {
            let (p, q) = vi.line;
            out.push(Vert {
                p: Pt::cross2d(p3(p), p3(q), p3(a), p3(b), 2),
                line: if side[i] == Sign::Positive {
                    (a, b)
                } else {
                    vi.line
                },
            });
        }
    }
    let mut merged = Poly::new();
    for i in 0..out.len() {
        let v = out.buf[i].take().expect("present");
        match merged.last_mut() {
            Some(last) if hp::cmp_lex(&last.p, &v.p) == Ordering::Equal => last.line = v.line,
            _ => merged.push(v),
        }
    }
    while merged.len() > 1
        && hp::cmp_lex(&merged.get(0).p, &merged.get(merged.len() - 1).p) == Ordering::Equal
    {
        merged.pop();
    }
    merged
}

fn clip_by_tri(mut poly: Poly, t: [P2; 3]) -> Poly {
    let t = ccw(t);
    for e in 0..3 {
        poly = clip(&poly, t[e], t[(e + 1) % 3]);
    }
    poly
}

fn tri_poly(t: [P2; 3]) -> Poly {
    let t = ccw(t);
    let mut poly = Poly::new();
    for k in 0..3 {
        poly.push(Vert {
            p: Pt::E(p3(t[k])),
            line: (t[k], t[(k + 1) % 3]),
        });
    }
    poly
}

/// Plan area and integral of `d` over a polygon given by f64 vertices and
/// f64 values of `d`, fan-triangulated (the polygon is convex).
fn integrate(xy: &[P2], d: &[f64]) -> (f64, f64) {
    let (mut area, mut int) = (0.0, 0.0);
    for i in 1..xy.len().saturating_sub(1) {
        let (a, b, c) = (xy[0], xy[i], xy[i + 1]);
        let ar = 0.5 * orient2d(a, b, c).max(0.0);
        area += ar;
        int += ar * (d[0] + d[i] + d[i + 1]) / 3.0;
    }
    (area, int)
}

fn z_at_exact(c: [[f64; 3]; 3], p: P2, oz: f64) -> f64 {
    let [a, b, e] = c;
    let bx = Expansion::diff_f64(b[0], a[0]);
    let by = Expansion::diff_f64(b[1], a[1]);
    let ex = Expansion::diff_f64(e[0], a[0]);
    let ey = Expansion::diff_f64(e[1], a[1]);
    let px = Expansion::diff_f64(p[0], a[0]);
    let py = Expansion::diff_f64(p[1], a[1]);
    let d = bx.product(&ey).diff(&by.product(&ex));
    let u = px.product(&ey).diff(&py.product(&ex));
    let v = bx.product(&py).diff(&by.product(&px));
    let az = Expansion::diff_f64(a[2], oz);
    let dbz = Expansion::diff_f64(b[2], a[2]);
    let dez = Expansion::diff_f64(e[2], a[2]);
    let num = az.product(&d).sum(&u.product(&dbz)).sum(&v.product(&dez));
    quotient_estimate(&num, &d)
}

fn z_at(local_c: [[f64; 3]; 3], local_p: P2, orig_c: [[f64; 3]; 3], orig_p: P2, oz: f64) -> f64 {
    let [a, b, e] = local_c;
    let p1 = (b[0] - a[0]) * (e[1] - a[1]);
    let p2 = (e[0] - a[0]) * (b[1] - a[1]);
    let det = p1 - p2;
    let mag = p1.abs() + p2.abs();
    if det.is_finite() && mag.is_finite() && det.abs() > 1e-12 * mag {
        let l1 = ((local_p[0] - a[0]) * (e[1] - a[1]) - (e[0] - a[0]) * (local_p[1] - a[1])) / det;
        let l2 = ((b[0] - a[0]) * (local_p[1] - a[1]) - (local_p[0] - a[0]) * (b[1] - a[1])) / det;
        let z = a[2] + l1 * (b[2] - a[2]) + l2 * (e[2] - a[2]);
        if z.is_finite() {
            return z;
        }
    }
    z_at_exact(orig_c, orig_p, oz)
}

/// Where `d` reaches 0 between two ends whose exact signs differ. Their f64
/// values can both round to 0, so an equal pair gives the midpoint.
fn crossing(di: f64, dj: f64) -> f64 {
    let den = di - dj;
    if den == 0.0 {
        0.5
    } else {
        (di / den).clamp(0.0, 1.0)
    }
}

/// `[cut, fill, cut_area, fill_area, area]` over one plan cell.
fn cell(
    poly: &Poly,
    base: &Plane,
    design: &Plane,
    bc: [[f64; 3]; 3],
    dc: [[f64; 3]; 3],
    o: [f64; 3],
) -> [f64; 5] {
    let n = poly.len();
    if n < 3 {
        return [0.0; 5];
    }
    let local = |c: [[f64; 3]; 3]| c.map(|p| vec3::sub(p, o));
    let (bl, dl) = (local(bc), local(dc));
    let mut xy = [[0.0; 2]; POLY_CAP];
    let mut s = [Sign::Zero; POLY_CAP];
    let mut d = [0.0; POLY_CAP];
    for i in 0..n {
        let v = poly.get(i);
        let q = v.p.to_f64();
        let raw = [q[0], q[1]];
        let loc = [raw[0] - o[0], raw[1] - o[1]];
        let sg = hp::height_diff_sign(&v.p, design, base);
        let diff = z_at(dl, loc, dc, raw, o[2]) - z_at(bl, loc, bc, raw, o[2]);
        xy[i] = loc;
        s[i] = sg;
        d[i] = match sg {
            Sign::Zero => 0.0,
            Sign::Positive => diff.max(0.0),
            Sign::Negative => diff.min(0.0),
        };
    }
    let (total, _) = integrate(&xy[..n], &d[..n]);
    let mut out = [0.0, 0.0, 0.0, 0.0, total];
    for (want, slot) in [(Sign::Positive, 1usize), (Sign::Negative, 0usize)] {
        let mut pxy = [[0.0; 2]; POLY_CAP];
        let mut pd = [0.0; POLY_CAP];
        let mut pn = 0usize;
        let mut has_want = false;
        for i in 0..n {
            let j = (i + 1) % n;
            if s[i] == want {
                has_want = true;
            }
            if s[i] == want || s[i] == Sign::Zero {
                pxy[pn] = xy[i];
                pd[pn] = d[i];
                pn += 1;
            }
            if s[i].times(s[j]) == Sign::Negative {
                let t = crossing(d[i], d[j]);
                pxy[pn] = [
                    xy[i][0] + t * (xy[j][0] - xy[i][0]),
                    xy[i][1] + t * (xy[j][1] - xy[i][1]),
                ];
                pd[pn] = 0.0;
                pn += 1;
            }
        }
        if has_want {
            let (a, v) = integrate(&pxy[..pn], &pd[..pn]);
            out[slot] = v.abs();
            out[slot + 2] = a;
        }
    }
    out
}

fn neumaier<const K: usize>(items: impl Iterator<Item = [f64; K]>) -> [f64; K] {
    let mut s = [0.0; K];
    let mut c = [0.0; K];
    for x in items {
        for k in 0..K {
            let t = s[k] + x[k];
            c[k] += if s[k].abs() >= x[k].abs() {
                (s[k] - t) + x[k]
            } else {
                (x[k] - t) + s[k]
            };
            s[k] = t;
        }
    }
    std::array::from_fn(|k| s[k] + c[k])
}

/// Volumes between two height-field surfaces over their common plan area,
/// optionally restricted to the even-odd region of `boundary`. `fill` is
/// where `design` is above `base`, `cut` where it is below.
pub fn cut_fill(base: &Mesh, design: &Mesh, boundary: Option<&Polylines>) -> Result<CutFill> {
    let (crs, unit) = units::check_same(
        "design",
        (&base.crs, &base.length_unit),
        (&design.crs, &design.length_unit),
    )?;
    if let Some(b) = boundary {
        units::check_same("boundary", (&crs, &unit), (&b.crs, &b.length_unit))?;
    }
    let (base_res, design_res) = rayon::join(
        || check_height_field(base, "base"),
        || check_height_field(design, "design"),
    );
    let (base_flat, btris, _bbvh) = base_res?;
    let (design_flat, dtris, dbvh) = design_res?;
    let clip_tris = boundary.map(boundary_triangles).transpose()?;
    let o = base.bounds().map_or([0.0; 3], |b| b.min);
    let cbvh = clip_tris
        .as_ref()
        .map(|c| Bvh::from_owned(c.iter().map(plan_box).collect()));
    let dplanes: Vec<OnceLock<Box<Plane>>> =
        (0..design.n_faces()).map(|_| OnceLock::new()).collect();
    let per_face: Vec<[f64; 5]> = (0..base.n_faces())
        .into_par_iter()
        .map(|f| {
            if base_flat[f] {
                return [0.0; 5];
            }
            let bt = btris[f];
            let bbox = plan_box(&bt);
            let mut cand = vec![];
            dbvh.query(&bbox, |g| cand.push(g));
            if cand.is_empty() {
                return [0.0; 5];
            }
            let cs = if let Some(cb) = &cbvh {
                let mut cs = vec![];
                cb.query(&bbox, |k| cs.push(k));
                if cs.is_empty() {
                    return [0.0; 5];
                }
                cs.sort_unstable();
                Some(cs)
            } else {
                None
            };
            cand.sort_unstable();
            let bc = base.corners(f as u32);
            let mut bp: Option<Plane> = None;
            let mut parts = vec![];
            for g in cand {
                if design_flat[g as usize] || !interiors_overlap(bt, dtris[g as usize]) {
                    continue;
                }
                let dc = design.corners(g);
                let poly = clip_by_tri(tri_poly(bt), dtris[g as usize]);
                if poly.len() < 3 {
                    continue;
                }
                let bp_ref = bp.get_or_insert_with(|| Plane::new(bc));
                let dp = dplanes[g as usize].get_or_init(|| Box::new(Plane::new(dc)));
                match (&clip_tris, &cs) {
                    (Some(ct), Some(cs)) => {
                        for &k in cs {
                            let q = clip_by_tri(poly.clone(), ct[k as usize]);
                            parts.push(cell(&q, bp_ref, dp, bc, dc, o));
                        }
                    }
                    _ => parts.push(cell(&poly, bp_ref, dp, bc, dc, o)),
                }
            }
            neumaier(parts.into_iter())
        })
        .collect();
    let [cut, fill, cut_area, fill_area, area] = neumaier(per_face.into_iter());
    Ok(CutFill {
        cut,
        fill,
        net: fill - cut,
        cut_area,
        fill_area,
        area,
    })
}

#[cfg(test)]
mod tests {
    use super::crossing;

    #[test]
    fn crossing_is_finite_when_both_ends_round_to_zero() {
        assert_eq!(crossing(0.0, 0.0), 0.5);
        assert_eq!(crossing(-0.0, 0.0), 0.5);
        assert_eq!(crossing(1.0, -3.0), 0.25);
        assert_eq!(crossing(0.0, -1.0), 0.0);
        assert_eq!(crossing(1e-300, 1e-300), 0.5);
    }
}
