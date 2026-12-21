use proptest::prelude::*;
use wireframes_core::Mesh;
use wireframes_core::fixtures::{self, Rng};
use wireframes_core::intersect::point_in_triangle;
use wireframes_core::predicates::{Sign, orient3d};
use wireframes_core::validate::earliest_within;
use wireframes_query::{Blocks, HitKind, Location, SolidIndex, SurfaceIndex, Trace};

fn origin_strategy() -> impl Strategy<Value = [f64; 3]> {
    prop_oneof![
        proptest::array::uniform3(-1e3f64..1e3),
        (
            500_000.0f64..800_000.0,
            7_000_000.0f64..8_000_000.0,
            0.0f64..5_000.0
        )
            .prop_map(|(x, y, z)| [x, y, z]),
    ]
}

fn rotation(yaw: f64, pitch: f64, roll: f64) -> [[f64; 3]; 3] {
    let (cy, sy, cp, sp, cr, sr) = (
        yaw.cos(),
        yaw.sin(),
        pitch.cos(),
        pitch.sin(),
        roll.cos(),
        roll.sin(),
    );
    let rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
        [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum::<f64>()))
    };
    mul(mul(rz, ry), rx)
}

fn weld_coincident(m: &Mesh) -> Mesh {
    let first = earliest_within(m.vertices(), 0.0);
    let tris = m
        .triangles()
        .iter()
        .map(|t| t.map(|i| first[i as usize]))
        .collect();
    Mesh::new(m.vertices().to_vec(), tris)
        .unwrap()
        .filter_faces(&vec![true; m.n_faces()])
        .unwrap()
}

fn touching_box_parts(
    origin: [f64; 3],
    s1: [f64; 3],
    s2: [f64; 3],
    edge_contact: bool,
    welded: bool,
) -> (Mesh, Mesh, Mesh) {
    let b1 = fixtures::box_mesh([0.0; 3], s1);
    let b2 = if edge_contact {
        fixtures::box_mesh([s1[0], s1[1], 0.0], [s1[0] + s2[0], s1[1] + s2[1], s1[2]])
    } else {
        fixtures::box_mesh(s1, [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]])
    };
    let pair = Mesh::concat(&[&b1, &b2]).unwrap();
    let pair = if welded { weld_coincident(&pair) } else { pair };
    (
        fixtures::translated(&pair, origin),
        fixtures::translated(&b1, origin),
        fixtures::translated(&b2, origin),
    )
}

fn union_location(a: Location, b: Location) -> Location {
    match (a, b) {
        (Location::Inside, _) | (_, Location::Inside) => Location::Inside,
        (Location::Boundary, _) | (_, Location::Boundary) => Location::Boundary,
        (Location::Outside, Location::Outside) => Location::Outside,
    }
}

/// Exact winding number of `m` around off-surface point `p` using exact
/// `orient3d` signs along segment `p -> far`. Returns `None` if the segment
/// touches an edge, vertex, or face plane at `far`.
fn exact_winding(m: &Mesh, p: [f64; 3], far: [f64; 3]) -> Option<i32> {
    let mut w = 0;
    for f in 0..m.n_faces() as u32 {
        let [a, b, c] = m.corners(f);
        let (sp, sf) = (
            Sign::of(orient3d(a, b, c, p)),
            Sign::of(orient3d(a, b, c, far)),
        );
        if sf == Sign::Zero {
            return None;
        }
        if sp == Sign::Zero || sp == sf {
            continue;
        }
        let s = [(a, b), (b, c), (c, a)].map(|(u, v)| Sign::of(orient3d(p, far, u, v)));
        if s.contains(&Sign::Positive) && s.contains(&Sign::Negative) {
            continue;
        }
        if s.contains(&Sign::Zero) {
            return None;
        }
        w += if sp == Sign::Positive { 1 } else { -1 };
    }
    Some(w)
}

fn nudge_ulps(mut x: f64, ulps: u32, up: bool) -> f64 {
    for _ in 0..ulps {
        x = if up { x.next_up() } else { x.next_down() };
    }
    x
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Commit `3d937aa`: blocks disjoint from all faces could return slightly
    /// non-0 or non-1 fractions from column integration rounding.
    #[test]
    fn blocks_disjoint_from_all_faces_return_exact_zero_or_one(
        which in 0usize..3,
        origin in origin_strategy(),
        h in 0.05f64..0.2,
        gap in 0.5f64..5.0,
        jitter in proptest::array::uniform3(-0.05f64..0.05),
        rotated: bool,
        yaw in -std::f64::consts::PI..std::f64::consts::PI,
        pitch in -1.5f64..1.5,
        roll in -std::f64::consts::PI..std::f64::consts::PI,
    ) {
        let (base, inside_local, cavity_local) = match which {
            0 => (fixtures::cube(), [0.5, 0.5, 0.5], None),
            1 => (fixtures::sphere(2), [0.0, 0.0, 0.0], None),
            _ => (fixtures::nested_shells(), [0.5, 0.5, 0.5], Some([1.5, 1.5, 1.5])),
        };
        let m = fixtures::translated(&base, origin);
        let solid = SolidIndex::new(&m).unwrap();
        let bounds = m.bounds().unwrap();
        let mid_x = 0.5 * (bounds.min[0] + bounds.max[0]);
        let mid_y = 0.5 * (bounds.min[1] + bounds.max[1]);
        let mid_z = 0.5 * (bounds.min[2] + bounds.max[2]);

        let mut centroids = vec![
            // Below, above, beside (all strictly outside).
            [mid_x, mid_y, bounds.min[2] - h - gap],
            [mid_x, mid_y, bounds.max[2] + h + gap],
            [bounds.max[0] + h + gap, mid_y, mid_z],
            // Strictly inside solid wall.
            [0, 1, 2].map(|k| origin[k] + inside_local[k] + jitter[k]),
        ];
        let mut expected = vec![0.0f64, 0.0, 0.0, 1.0];
        if let Some(cav) = cavity_local {
            centroids.push([0, 1, 2].map(|k| origin[k] + cav[k] + jitter[k]));
            expected.push(0.0);
        }

        let blocks = Blocks {
            centroids: centroids.clone(),
            size: [h; 3],
            rotation: rotated.then(|| rotation(yaw, pitch, roll)),
        };
        let fracs = solid.block_fraction(&blocks).unwrap();
        for (i, (&got, &want)) in fracs.iter().zip(&expected).enumerate() {
            prop_assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "block {}: got {:?} vs want {:?}",
                i,
                got,
                want
            );
            let want_loc = if want == 1.0 {
                Location::Inside
            } else {
                Location::Outside
            };
            prop_assert_eq!(solid.locate(centroids[i]), want_loc);
        }
    }

    /// Commit `5bf6099`: queries on an empty solid errored or returned invalid
    /// results instead of `Outside`, `+inf`, exact `0.0`, and a single
    /// `inside: false` trace interval.
    #[test]
    fn empty_solid_queries_return_outside_inf_zero_and_outside_trace(
        pts in proptest::collection::vec(proptest::array::uniform3(-1e5f64..1e5), 2..8),
        size in proptest::array::uniform3(0.01f64..100.0),
        collar in 0.0f64..100.0,
        steps in proptest::collection::vec(0.1f64..50.0, 1..6),
    ) {
        let s = SolidIndex::new(&Mesh::empty()).unwrap();
        prop_assert!(s.locate_all(&pts).iter().all(|&l| l == Location::Outside));
        for &p in &pts {
            prop_assert_eq!(s.locate(p), Location::Outside);
        }
        let dists = s.signed_distance(&pts);
        prop_assert!(dists.iter().all(|d| d.is_infinite() && d.is_sign_positive()));

        let blocks = Blocks {
            centroids: pts.clone(),
            size,
            rotation: None,
        };
        let fracs = s.block_fraction(&blocks).unwrap();
        prop_assert!(fracs.iter().all(|x| x.to_bits() == 0.0f64.to_bits()));

        let mut depth = Vec::with_capacity(steps.len() + 1);
        depth.push(collar);
        for st in &steps {
            depth.push(*depth.last().unwrap() + st);
        }
        let xyz: Vec<[f64; 3]> = (0..depth.len())
            .map(|i| pts[i % pts.len()])
            .collect();
        let iv = s
            .trace_intervals(&Trace {
                xyz,
                depth: depth.clone(),
            })
            .unwrap();
        prop_assert_eq!(iv.len(), 1);
        prop_assert!(!iv[0].inside);
        prop_assert_eq!(iv[0].from, collar);
        prop_assert_eq!(iv[0].to, *depth.last().unwrap());
        prop_assert_eq!(iv[0].entry_face, None);
        prop_assert_eq!(iv[0].exit_face, None);
    }

    /// Commit `f315bf0`: touching shells failed or disagreed with the union of
    /// their individual solids on `locate`, `signed_distance`,
    /// `block_fraction`, and `trace_intervals`.
    #[test]
    fn touching_shells_queries_match_union_of_individual_solids(
        origin in proptest::array::uniform3(-500.0f64..500.0),
        s1 in proptest::array::uniform3(0.5f64..10.0),
        s2 in proptest::array::uniform3(0.5f64..10.0),
        edge_contact: bool,
        welded: bool,
        bsize in proptest::array::uniform3(0.2f64..2.0),
        seed in any::<u64>(),
    ) {
        let (m, b1, b2) = touching_box_parts(origin, s1, s2, edge_contact, welded);
        let solid = SolidIndex::new(&m).unwrap();
        let solid1 = SolidIndex::new(&b1).unwrap();
        let solid2 = SolidIndex::new(&b2).unwrap();

        let bounds = m.bounds().unwrap();
        let lo_q = bounds.min.map(|x| x - 1.0);
        let hi_q = bounds.max.map(|x| x + 1.0);
        let mut pts = fixtures::random_points(seed, 12, lo_q, hi_q);
        // Add points strictly inside each box, on the shared contact, and outside both.
        pts.push([0, 1, 2].map(|k| origin[k] + 0.5 * s1[k]));
        pts.push(if edge_contact {
            [
                origin[0] + s1[0] + 0.5 * s2[0],
                origin[1] + s1[1] + 0.5 * s2[1],
                origin[2] + 0.5 * s1[2],
            ]
        } else {
            [0, 1, 2].map(|k| origin[k] + s1[k] + 0.5 * s2[k])
        });
        pts.push([
            origin[0] + s1[0],
            origin[1] + s1[1],
            origin[2] + if edge_contact { 0.5 * s1[2] } else { s1[2] },
        ]);
        pts.push([
            origin[0] + s1[0] + 0.5 * s2[0],
            origin[1] + 0.5 * s1[1],
            origin[2] + 0.5 * s1[2],
        ]);

        let loc = solid.locate_all(&pts);
        let loc1 = solid1.locate_all(&pts);
        let loc2 = solid2.locate_all(&pts);
        for i in 0..pts.len() {
            prop_assert_eq!(
                loc[i],
                union_location(loc1[i], loc2[i]),
                "point {}: {:?}",
                i,
                pts[i]
            );
        }

        let d = solid.signed_distance(&pts);
        let d1 = solid1.signed_distance(&pts);
        let d2 = solid2.signed_distance(&pts);
        for i in 0..pts.len() {
            let want = d1[i].min(d2[i]);
            prop_assert!(
                (d[i] - want).abs() <= 1e-11 * (1.0 + d[i].abs()),
                "point {i}: got {} vs want {}",
                d[i],
                want
            );
        }

        let blocks = Blocks {
            centroids: fixtures::random_points(seed.wrapping_add(1), 8, lo_q, hi_q),
            size: bsize,
            rotation: None,
        };
        let f = solid.block_fraction(&blocks).unwrap();
        let f1 = solid1.block_fraction(&blocks).unwrap();
        let f2 = solid2.block_fraction(&blocks).unwrap();
        for i in 0..f.len() {
            prop_assert!(
                (f[i] - (f1[i] + f2[i])).abs() <= 1e-9,
                "block {i}: {} vs {} + {}",
                f[i],
                f1[i],
                f2[i]
            );
        }

        let trace_pts = fixtures::random_points(seed.wrapping_add(2), 4, lo_q, hi_q);
        let mut depth = vec![0.0];
        for w in trace_pts.windows(2) {
            let len = (0..3).map(|k| (w[1][k] - w[0][k]).powi(2)).sum::<f64>().sqrt();
            depth.push(*depth.last().unwrap() + len.max(1e-3));
        }
        let trace = Trace {
            xyz: trace_pts,
            depth: depth.clone(),
        };
        let inside_len = |idx: &SolidIndex| -> f64 {
            idx.trace_intervals(&trace)
                .unwrap()
                .iter()
                .filter(|iv| iv.inside)
                .map(|iv| iv.to - iv.from)
                .sum()
        };
        let total = inside_len(&solid);
        let want_total = inside_len(&solid1) + inside_len(&solid2);
        prop_assert!(
            (total - want_total).abs() <= 1e-9 * (1.0 + *depth.last().unwrap()),
            "trace inside length: {total} vs {want_total}"
        );
    }

    /// Commit `4580b03`: `SolidIndex::locate` misclassified points sharing plan
    /// `(x, y)` coordinates with mesh vertices or edges.
    #[test]
    fn locate_exact_at_vertex_and_edge_plan_coordinates(
        which in 0usize..5,
        seed in any::<u64>(),
    ) {
        let m = match which {
            0 => fixtures::cube(),
            1 => fixtures::tetrahedron(),
            2 => fixtures::sphere(1),
            3 => fixtures::torus(8, 5),
            _ => fixtures::nested_shells(),
        };
        let s = SolidIndex::new(&m).unwrap();
        let bounds = m.bounds().unwrap();
        let mut rng = Rng::new(seed);
        let verts = m.vertices();
        let tris = m.triangles();

        let mut pts = Vec::new();
        for _ in 0..8 {
            let v = verts[rng.below(verts.len())];
            let w = verts[rng.below(verts.len())];
            let z = rng.uniform(bounds.min[2] - 0.5, bounds.max[2] + 0.5);
            let t = tris[rng.below(tris.len())];
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let mid = [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]));
            pts.extend([
                [v[0], v[1], z],
                [v[0], v[1], v[2]],
                [v[0], w[1], z],
                [mid[0], mid[1], z],
                [mid[0], mid[1], mid[2]],
            ]);
        }

        for p in pts {
            if (0..m.n_faces() as u32).any(|f| point_in_triangle(p, m.corners(f))) {
                prop_assert_eq!(s.locate(p), Location::Boundary, "p = {:?}", p);
                continue;
            }
            let w = (0..64)
                .find_map(|_| {
                    let d = [0; 3].map(|_| rng.uniform(-1.0, 1.0));
                    exact_winding(&m, p, [0, 1, 2].map(|k| p[k] + 100.0 * d[k]))
                })
                .expect("a generic ray direction exists");
            let want = if w != 0 {
                Location::Inside
            } else {
                Location::Outside
            };
            prop_assert_eq!(s.locate(p), want, "p = {:?}, winding = {}", p, w);
        }
    }

    /// Commit `4580b03`: `trace_intervals` collapsed tiny outside tails when a
    /// trace exited a face by a few ulps.
    #[test]
    fn trace_intervals_preserve_tiny_outside_tails_and_exact_bounds(
        lo in proptest::array::uniform3(8.0f64..32.0),
        size in proptest::array::uniform3(0.5f64..1.0),
        frac in proptest::array::uniform3(0.2f64..0.8),
        axis in 0usize..3,
        hi_side: bool,
        ulps in 1u32..=64,
        collar in 0.0f64..1.0,
    ) {
        let hi = [0, 1, 2].map(|k| lo[k] + size[k]);
        let m = fixtures::box_mesh(lo, hi);
        let s = SolidIndex::new(&m).unwrap();
        let a = [0, 1, 2].map(|k| lo[k] + frac[k] * size[k]);
        let mut b = a;
        b[axis] = if hi_side {
            nudge_ulps(hi[axis], ulps, true)
        } else {
            nudge_ulps(lo[axis], ulps, false)
        };
        prop_assert_eq!(s.locate(a), Location::Inside);
        prop_assert_eq!(s.locate(b), Location::Outside);

        // Straight segment exiting by 1..=64 ulps.
        let end_depth = collar + 1.0;
        let iv = s
            .trace_intervals(&Trace {
                xyz: vec![a, b],
                depth: vec![collar, end_depth],
            })
            .unwrap();
        prop_assert_eq!(iv.first().unwrap().from, collar);
        prop_assert_eq!(iv.last().unwrap().to, end_depth);
        prop_assert!(iv.first().unwrap().inside);
        prop_assert!(!iv.last().unwrap().inside, "{iv:?}");
        prop_assert_eq!(iv.len(), 2, "{:?}", iv);
        for w in iv.windows(2) {
            prop_assert_eq!(w[0].to, w[1].from);
            prop_assert_ne!(w[0].inside, w[1].inside);
        }
        prop_assert!(iv.iter().all(|x| x.to > x.from));

        // Bent 3-vertex trace entering on the opposite side and exiting by 1..=64 ulps.
        let mut p0 = a;
        p0[axis] = if hi_side {
            lo[axis] - 0.5
        } else {
            hi[axis] + 0.5
        };
        let bent_end = collar + 1.5;
        let iv_bent = s
            .trace_intervals(&Trace {
                xyz: vec![p0, a, b],
                depth: vec![collar, collar + 0.5, bent_end],
            })
            .unwrap();
        prop_assert_eq!(iv_bent.first().unwrap().from, collar);
        prop_assert_eq!(iv_bent.last().unwrap().to, bent_end);
        prop_assert!(!iv_bent.first().unwrap().inside);
        prop_assert!(!iv_bent.last().unwrap().inside, "{iv_bent:?}");
        prop_assert_eq!(iv_bent.len(), 3, "{:?}", iv_bent);
        for w in iv_bent.windows(2) {
            prop_assert_eq!(w[0].to, w[1].from);
            prop_assert_ne!(w[0].inside, w[1].inside);
        }
        prop_assert!(iv_bent.iter().all(|x| x.to > x.from));
    }

    /// Commit `4580b03`: rays through opposite corners or edge midpoints must
    /// deduplicate to 2 `Vertex`/`Edge` hits, and `SurfaceIndex::closest` must
    /// break equidistant ties on a shared edge in favor of the smaller face
    /// index.
    #[test]
    fn ray_vertex_edge_hits_and_closest_face_tie_breaking(
        lo_i in proptest::array::uniform3(-32i32..=32),
        half_sz_i in proptest::array::uniform3(1i32..=8),
        diag in 0u8..4,
        edge_axis in 0usize..3,
        step in 1i32..=4,
        x_frac in 0.1f64..0.9,
        d_exp in -20i32..=0,
    ) {
        let lo = lo_i.map(f64::from);
        let size = half_sz_i.map(|k| f64::from(2 * k));
        let hi = [0, 1, 2].map(|k| lo[k] + size[k]);
        let m = fixtures::box_mesh(lo, hi);
        let surf = SurfaceIndex::new(&m);

        // (a) Ray through diagonally opposite corners: 2 deduplicated Vertex hits.
        let c0 = [
            if diag & 1 == 0 { lo[0] } else { hi[0] },
            if diag & 2 == 0 { lo[1] } else { hi[1] },
            lo[2],
        ];
        let c1 = [
            if diag & 1 == 0 { hi[0] } else { lo[0] },
            if diag & 2 == 0 { hi[1] } else { lo[1] },
            hi[2],
        ];
        let dir_v = [0, 1, 2].map(|k| c1[k] - c0[k]);
        let orig_v = [0, 1, 2].map(|k| c0[k] - f64::from(step) * dir_v[k]);
        let hv = surf.ray_hits(&[orig_v], &[dir_v]).unwrap();
        prop_assert_eq!(hv[0].len(), 2, "{:?}", hv[0]);
        prop_assert_eq!(hv[0][0].kind, HitKind::Vertex);
        prop_assert_eq!(hv[0][1].kind, HitKind::Vertex);
        prop_assert_eq!(hv[0][0].point, c0);
        prop_assert_eq!(hv[0][1].point, c1);

        // (b) Ray through opposite edge midpoints: 2 deduplicated Edge hits.
        let a1 = (edge_axis + 1) % 3;
        let a2 = (edge_axis + 2) % 3;
        let mut m0 = [0.0; 3];
        let mut m1 = [0.0; 3];
        let mid_c = lo[edge_axis] + f64::from(half_sz_i[edge_axis]);
        m0[edge_axis] = mid_c;
        m1[edge_axis] = mid_c;
        m0[a1] = lo[a1];
        m0[a2] = lo[a2];
        m1[a1] = hi[a1];
        m1[a2] = hi[a2];
        let dir_e = [0, 1, 2].map(|k| m1[k] - m0[k]);
        let orig_e = [0, 1, 2].map(|k| m0[k] - f64::from(step) * dir_e[k]);
        let he = surf.ray_hits(&[orig_e], &[dir_e]).unwrap();
        prop_assert_eq!(he[0].len(), 2, "{:?}", he[0]);
        prop_assert_eq!(he[0][0].kind, HitKind::Edge);
        prop_assert_eq!(he[0][1].kind, HitKind::Edge);
        prop_assert_eq!(he[0][0].point, m0);
        prop_assert_eq!(he[0][1].point, m1);

        // (c) Point equidistant from faces 1 and 4 along shared edge (0, 1) picks face 1.
        let off = 2f64.powi(d_exp);
        let p_eq = [lo[0] + x_frac * size[0], lo[1] - off, lo[2] - off];
        let c = surf.closest(&[p_eq])[0];
        prop_assert_eq!(c.face, 1, "p = {:?}, closest = {:?}", p_eq, c);
    }
}
