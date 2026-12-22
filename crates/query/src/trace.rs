use rayon::prelude::*;
use wireframes_core::predicates::Sign;
use wireframes_core::tolerance::check_finite;
use wireframes_core::{Error, Result};

use crate::ray::{HitKind, Line, Param, RawHit};
use crate::{Location, SolidIndex};

/// Desurveyed trace vertices and their measured depths, non-decreasing.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub xyz: Vec<[f64; 3]>,
    pub depth: Vec<f64>,
}

/// `entry_face` and `exit_face` are the faces the trace meets at `from` and
/// at `to` (the smallest face index there), `None` where it meets none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub from: f64,
    pub to: f64,
    pub inside: bool,
    pub entry_face: Option<u32>,
    pub exit_face: Option<u32>,
}

fn check(trace: &Trace) -> Result<()> {
    let n = trace.xyz.len();
    if n != trace.depth.len() {
        return Err(Error::invalid(format!(
            "trace xyz and depth must have the same length: {n} vs {}",
            trace.depth.len()
        )));
    }
    if n < 2 {
        return Err(Error::invalid(format!(
            "trace needs at least 2 vertices: it has {n}"
        )));
    }
    check_finite(&trace.xyz, "xyz")?;
    if let Some(i) = trace.depth.iter().position(|d| !d.is_finite()) {
        return Err(Error::invalid(format!(
            "depth must be finite: depth {i} is {}",
            trace.depth[i]
        )));
    }
    if let Some(i) = trace.depth.windows(2).position(|w| w[1] < w[0]) {
        return Err(Error::invalid(format!(
            "depth must be non-decreasing: depth {} is below depth {i}",
            i + 1
        )));
    }
    Ok(())
}

struct Break {
    t: Param,
    face: Option<u32>,
    /// `Some(entering)` when a single transversal `HitKind::Interior` hit
    /// occurs at `t` with no coplanar hits present on the segment.
    clean_interior: Option<bool>,
}

/// Pieces of one trace segment between consecutive distinct exact crossing
/// parameters. A piece inside a coplanar range lies in a face and is inside;
/// any other piece is open and holds no boundary point, so a clean transversal
/// interior hit at either endpoint directly determines its label, falling back
/// to `locate` / `locate_on_line` only when neither endpoint is a clean hit.
fn segment_pieces(
    index: &SolidIndex,
    ends: [[f64; 3]; 2],
    depth_span: [f64; 2],
    mut hits: Vec<RawHit>,
    cur_inside: &mut Option<bool>,
    out: &mut Vec<Interval>,
) {
    let [p, q] = ends;
    let [d0, d1] = depth_span;
    if hits.is_empty() {
        let inside = match *cur_inside {
            Some(ins) => ins,
            None => {
                let ins = index.locate(p) == Location::Inside;
                *cur_inside = Some(ins);
                ins
            }
        };
        if d1 > d0 {
            out.push(Interval {
                from: d0,
                to: d1,
                inside,
                entry_face: None,
                exit_face: None,
            });
        }
        return;
    }

    let line = Line::Segment(p, q);
    let has_coplanar = hits.iter().any(|h| h.kind == HitKind::Coplanar);
    let breaks: Vec<Break> = if !has_coplanar {
        hits.sort_by(|a, b| a.lo.cmp(&b.lo).then(a.face.cmp(&b.face)));
        let zero = Param::zero();
        let one = Param::one();
        let mut breaks = Vec::with_capacity(hits.len() + 2);
        if hits[0].lo.cmp(&zero).is_gt() {
            breaks.push(Break {
                t: zero,
                face: None,
                clean_interior: None,
            });
        }
        let mut i = 0;
        while i < hits.len() {
            let mut j = i + 1;
            while j < hits.len() && hits[i].lo.cmp(&hits[j].lo).is_eq() {
                j += 1;
            }
            let h = &hits[i];
            let clean_interior =
                (j - i == 1 && h.kind == HitKind::Interior).then_some(h.crossing == Sign::Negative);
            breaks.push(Break {
                t: h.lo.clone(),
                face: Some(h.face),
                clean_interior,
            });
            i = j;
        }
        if breaks.last().expect("non-empty").t.cmp(&one).is_lt() {
            breaks.push(Break {
                t: one,
                face: None,
                clean_interior: None,
            });
        }
        breaks
    } else {
        let mut raw_breaks: Vec<(Param, Option<u32>)> = Vec::with_capacity(2 * hits.len() + 2);
        raw_breaks.push((Param::zero(), None));
        raw_breaks.push((Param::one(), None));
        for h in &hits {
            raw_breaks.push((h.lo.clone(), Some(h.face)));
            raw_breaks.push((h.hi.clone(), Some(h.face)));
        }
        raw_breaks.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.unwrap_or(u32::MAX).cmp(&b.1.unwrap_or(u32::MAX)))
        });
        raw_breaks.dedup_by(|b, a| a.0.cmp(&b.0).is_eq());
        raw_breaks
            .into_iter()
            .map(|(t, face)| Break {
                t,
                face,
                clean_interior: None,
            })
            .collect()
    };

    let last = breaks.len() - 1;
    let mut depth = d0;
    let depths: Vec<f64> = breaks
        .iter()
        .enumerate()
        .map(|(i, b)| {
            depth = match i {
                0 => d0,
                _ if i == last => d1,
                _ => (d0 + b.t.value().clamp(0.0, 1.0) * (d1 - d0)).clamp(depth, d1),
            };
            depth
        })
        .collect();

    let mut last_inside = false;
    for i in 0..last {
        let (a, b) = (&breaks[i], &breaks[i + 1]);
        let in_face = has_coplanar
            && hits.iter().any(|h| {
                h.kind == HitKind::Coplanar && h.lo.cmp(&a.t).is_le() && b.t.cmp(&h.hi).is_le()
            });
        let inside = if in_face {
            true
        } else if let Some(entering) = a.clean_interior {
            debug_assert!(b.clean_interior.is_none_or(|eb| eb == !entering));
            entering
        } else if let Some(entering) = b.clean_interior {
            !entering
        } else if i == 0 && a.face.is_none() {
            cur_inside.unwrap_or_else(|| index.locate(p) == Location::Inside)
        } else if i + 1 == last && b.face.is_none() {
            index.locate(q) == Location::Inside
        } else {
            index.locate_on_line(&line, &a.t.mid(&b.t)) == Location::Inside
        };
        last_inside = inside;
        if depths[i + 1] > depths[i] {
            out.push(Interval {
                from: depths[i],
                to: depths[i + 1],
                inside,
                entry_face: a.face,
                exit_face: b.face,
            });
        }
    }
    *cur_inside = if breaks[last].face.is_none() {
        Some(last_inside)
    } else {
        None
    };
}

pub(crate) fn intervals(index: &SolidIndex, trace: &Trace) -> Result<Vec<Interval>> {
    check(trace)?;
    let n_segs = trace.xyz.len() - 1;
    let seg_hits: Vec<Vec<RawHit>> = if n_segs >= 4 {
        (0..n_segs)
            .into_par_iter()
            .map(|k| {
                let (p, q) = (trace.xyz[k], trace.xyz[k + 1]);
                if p == q {
                    Vec::new()
                } else {
                    index.surface.raw_hits(&Line::Segment(p, q))
                }
            })
            .collect()
    } else {
        (0..n_segs)
            .map(|k| {
                let (p, q) = (trace.xyz[k], trace.xyz[k + 1]);
                if p == q {
                    Vec::new()
                } else {
                    index.surface.raw_hits(&Line::Segment(p, q))
                }
            })
            .collect()
    };

    let mut pieces = Vec::with_capacity(n_segs);
    let mut cur_inside: Option<bool> = None;
    for (k, hits) in seg_hits.into_iter().enumerate() {
        let (p, q) = (trace.xyz[k], trace.xyz[k + 1]);
        let (d0, d1) = (trace.depth[k], trace.depth[k + 1]);
        if p == q {
            if d1 > d0 {
                let inside = match cur_inside {
                    Some(ins) => ins,
                    None => {
                        let loc = index.locate(p);
                        if loc != Location::Boundary {
                            cur_inside = Some(loc == Location::Inside);
                        }
                        loc != Location::Outside
                    }
                };
                pieces.push(Interval {
                    from: d0,
                    to: d1,
                    inside,
                    entry_face: None,
                    exit_face: None,
                });
            }
        } else {
            segment_pieces(index, [p, q], [d0, d1], hits, &mut cur_inside, &mut pieces);
        }
    }
    let mut out: Vec<Interval> = vec![];
    for piece in pieces.into_iter().filter(|x| x.to > x.from) {
        match out.last_mut() {
            Some(prev) if prev.inside == piece.inside => {
                prev.to = piece.to;
                prev.exit_face = piece.exit_face;
            }
            _ => out.push(piece),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wireframes_core::fixtures;

    fn straight(a: [f64; 3], b: [f64; 3], d: [f64; 2]) -> Trace {
        Trace {
            xyz: vec![a, b],
            depth: d.to_vec(),
        }
    }

    #[test]
    fn vertical_hole_through_a_cube() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let iv = s
            .trace_intervals(&straight([0.25, 0.75, 2.0], [0.25, 0.75, -1.0], [0.0, 3.0]))
            .unwrap();
        assert_eq!(iv.len(), 3);
        assert_eq!(
            iv.iter()
                .map(|x| (x.from, x.to, x.inside))
                .collect::<Vec<_>>(),
            [(0.0, 1.0, false), (1.0, 2.0, true), (2.0, 3.0, false)]
        );
        assert!(iv[1].entry_face.is_some() && iv[1].exit_face.is_some());
        assert_eq!(iv[0].entry_face, None);
        assert_eq!(iv[2].exit_face, None);
    }

    #[test]
    fn runs_in_a_face_count_as_inside() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let iv = s
            .trace_intervals(&straight([-1.0, 0.5, 1.0], [2.0, 0.5, 1.0], [0.0, 3.0]))
            .unwrap();
        assert_eq!(
            iv.iter()
                .map(|x| (x.from, x.to, x.inside))
                .collect::<Vec<_>>(),
            [(0.0, 1.0, false), (1.0, 2.0, true), (2.0, 3.0, false)]
        );
        let iv = s
            .trace_intervals(&straight([-1.0, 2.0, 1.0], [2.0, -1.0, 1.0], [0.0, 3.0]))
            .unwrap();
        assert_eq!(iv.len(), 3);
        assert!(iv[1].inside);
        assert!((iv[1].to - iv[1].from - 1.0).abs() < 1e-15);
        let iv = s
            .trace_intervals(&straight([0.5, 0.0, 2.0], [0.5, 2.0, 0.0], [0.0, 3.0]))
            .unwrap();
        assert_eq!(
            iv.len(),
            1,
            "touching the top edge at one point leaves no inside run"
        );
        assert!(!iv[0].inside);
    }

    #[test]
    fn collar_inside_and_bent_trace() {
        let s = SolidIndex::new(&fixtures::cube()).unwrap();
        let t = Trace {
            xyz: vec![
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [2.0, 0.5, -0.5],
            ],
            depth: vec![0.0, 0.0, 1.0, 2.5],
        };
        let iv = s.trace_intervals(&t).unwrap();
        assert_eq!(
            iv.iter()
                .map(|x| (x.from, x.to, x.inside))
                .collect::<Vec<_>>(),
            [(0.0, 0.5, true), (0.5, 2.5, false)]
        );
        let bad = Trace {
            xyz: vec![[0.0; 3], [1.0; 3]],
            depth: vec![1.0, 0.0],
        };
        assert!(s.trace_intervals(&bad).is_err());
        assert!(
            s.trace_intervals(&straight([0.0; 3], [1.0; 3], [0.0, 1.0]))
                .is_ok()
        );
        let one = Trace {
            xyz: vec![[0.0; 3]],
            depth: vec![0.0],
        };
        assert!(s.trace_intervals(&one).is_err());
    }
}
