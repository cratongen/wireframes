//! Randomized property-based regression tests covering historical bug fixes in
//! `wireframes-boolean`. Every property cites the original fix commit(s),
//! checks that certified outputs are valid solids (or empty) within their
//! proven rounding step and move bounds, and verifies exact `BigRational`
//! volume identities within the reported `volume_bound`s.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use num_rational::BigRational as Q;
use proptest::prelude::*;
use wireframes_boolean::{
    BooleanOptions, BooleanResult, ClipResult, Op, RoundingReport, boolean, clip_by_surface,
    cut_fill, split_by_plane_report,
};
use wireframes_core::{Error, Mesh, fixtures, vec3};

const BOX_FACES: [[u32; 3]; 12] = [
    [0, 2, 1],
    [1, 2, 3],
    [4, 5, 6],
    [5, 7, 6],
    [0, 1, 4],
    [1, 5, 4],
    [2, 6, 3],
    [3, 6, 7],
    [0, 4, 2],
    [2, 4, 6],
    [1, 3, 5],
    [3, 7, 5],
];

/// Corners in the order of `BOX_FACES`: bit 0 is x, bit 1 is y, bit 2 is z.
fn corners(lo: [f64; 3], hi: [f64; 3]) -> Vec<[f64; 3]> {
    (0..8)
        .map(|i| [0, 1, 2].map(|k| if i >> k & 1 == 1 { hi[k] } else { lo[k] }))
        .collect()
}

fn hexa(v: Vec<[f64; 3]>) -> Mesh {
    Mesh::new(v, BOX_FACES.to_vec()).unwrap()
}

/// `p` rotated by `angle` (radians) about the vertical through `c`, rounded to `f64`.
fn turn(p: [f64; 3], c: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, k) = angle.sin_cos();
    let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
    [c[0] + k * dx - s * dy, c[1] + s * dx + k * dy, p[2]]
}

/// `p` turned to `dip` (degrees from horizontal, about strike axis `x`) and
/// `strike` (radians about the vertical), then translated to `o`, each step
/// rounded to `f64`.
fn orient(p: [f64; 3], o: [f64; 3], strike: f64, dip: f64) -> [f64; 3] {
    let (st, ct) = (90.0 - dip).to_radians().sin_cos();
    let (y, z) = (p[1] * ct - p[2] * st, p[1] * st + p[2] * ct);
    let (ss, cs) = strike.sin_cos();
    [
        o[0] + p[0] * cs - y * ss,
        o[1] + p[0] * ss + y * cs,
        o[2] + z,
    ]
}

fn oriented_box(lo: [f64; 3], hi: [f64; 3], o: [f64; 3], strike: f64, dip: f64) -> Mesh {
    hexa(
        corners(lo, hi)
            .into_iter()
            .map(|p| orient(p, o, strike, dip))
            .collect(),
    )
}

/// `x` moved by `n` ulps.
fn nudge(mut x: f64, n: i32) -> f64 {
    for _ in 0..n.abs() {
        x = if n > 0 { x.next_up() } else { x.next_down() };
    }
    x
}

/// Outwardly oriented subdivided axis-aligned box with `nx x ny x nz` quads per face.
fn grid_box(lo: [f64; 3], hi: [f64; 3], nx: usize, ny: usize, nz: usize) -> Mesh {
    let mut ids: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut v = vec![];
    let coord = |i: usize, n: usize, k: usize| {
        if i == 0 {
            lo[k]
        } else if i == n {
            hi[k]
        } else {
            lo[k] + (hi[k] - lo[k]) * (i as f64 / n as f64)
        }
    };
    let mut intern = |ix: usize, iy: usize, iz: usize| -> u32 {
        *ids.entry((ix, iy, iz)).or_insert_with(|| {
            let id = v.len() as u32;
            v.push([coord(ix, nx, 0), coord(iy, ny, 1), coord(iz, nz, 2)]);
            id
        })
    };
    let mut t = vec![];
    for ix in 0..nx {
        for iy in 0..ny {
            let (a, b, c, d) = (
                intern(ix, iy, 0),
                intern(ix + 1, iy, 0),
                intern(ix + 1, iy + 1, 0),
                intern(ix, iy + 1, 0),
            );
            t.push([a, d, c]);
            t.push([a, c, b]);
            let (a, b, c, d) = (
                intern(ix, iy, nz),
                intern(ix + 1, iy, nz),
                intern(ix + 1, iy + 1, nz),
                intern(ix, iy + 1, nz),
            );
            t.push([a, b, c]);
            t.push([a, c, d]);
        }
    }
    for ix in 0..nx {
        for iz in 0..nz {
            let (a, b, c, d) = (
                intern(ix, 0, iz),
                intern(ix + 1, 0, iz),
                intern(ix + 1, 0, iz + 1),
                intern(ix, 0, iz + 1),
            );
            t.push([a, b, c]);
            t.push([a, c, d]);
            let (a, b, c, d) = (
                intern(ix, ny, iz),
                intern(ix + 1, ny, iz),
                intern(ix + 1, ny, iz + 1),
                intern(ix, ny, iz + 1),
            );
            t.push([a, d, c]);
            t.push([a, c, b]);
        }
    }
    for iy in 0..ny {
        for iz in 0..nz {
            let (a, b, c, d) = (
                intern(0, iy, iz),
                intern(0, iy + 1, iz),
                intern(0, iy + 1, iz + 1),
                intern(0, iy, iz + 1),
            );
            t.push([a, d, c]);
            t.push([a, c, b]);
            let (a, b, c, d) = (
                intern(nx, iy, iz),
                intern(nx, iy + 1, iz),
                intern(nx, iy + 1, iz + 1),
                intern(nx, iy, iz + 1),
            );
            t.push([a, b, c]);
            t.push([a, c, d]);
        }
    }
    Mesh::new(v, t).unwrap()
}

/// An open grid surface over `[x0, x1] x [y0, y1]` with normals pointing `+z`.
fn rect_sheet(n: u32, x0: f64, x1: f64, y0: f64, y1: f64, z: impl Fn(f64, f64) -> f64) -> Mesh {
    let sx = (x1 - x0) / f64::from(n - 1);
    let sy = (y1 - y0) / f64::from(n - 1);
    let mut v = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        for i in 0..n {
            let x = if i + 1 == n {
                x1
            } else {
                x0 + f64::from(i) * sx
            };
            let y = if j + 1 == n {
                y1
            } else {
                y0 + f64::from(j) * sy
            };
            v.push([x, y, z(x, y)]);
        }
    }
    let id = |i: u32, j: u32| j * n + i;
    let mut f = Vec::with_capacity(2 * ((n - 1) * (n - 1)) as usize);
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            f.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            f.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    Mesh::new(v, f).unwrap()
}

/// Box with every quad triangulated on the opposite diagonal to `fixtures::box_mesh`.
fn other_diagonals(min: [f64; 3], max: [f64; 3]) -> Mesh {
    let b = fixtures::box_mesh(min, max);
    let t = vec![
        [0, 2, 1],
        [2, 3, 1],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [6, 7, 3],
        [0, 4, 2],
        [4, 6, 2],
        [1, 3, 5],
        [3, 7, 5],
    ];
    Mesh::new(b.vertices().to_vec(), t).unwrap()
}

/// Closed height-field solid over `[0, 4]^2` with bottom at `z_base` and top grid `top`.
fn height_field_solid(z_base: f64, top: &[[f64; 5]; 5]) -> Mesh {
    let mut v = Vec::with_capacity(50);
    for level in [None, Some(top)] {
        for (i, x) in [0.0f64, 1.0, 2.0, 3.0, 4.0].iter().enumerate() {
            for (j, y) in [0.0f64, 1.0, 2.0, 3.0, 4.0].iter().enumerate() {
                v.push([*x, *y, level.map_or(z_base, |h| h[i][j])]);
            }
        }
    }
    let at = |l: u32, i: u32, j: u32| l * 25 + i * 5 + j;
    let mut t = vec![];
    for i in 0..4 {
        for j in 0..4 {
            let [a, b, c, d] = [
                at(1, i, j),
                at(1, i + 1, j),
                at(1, i + 1, j + 1),
                at(1, i, j + 1),
            ];
            t.push([a, b, c]);
            t.push([a, c, d]);
            let [a, b, c, d] = [
                at(0, i, j),
                at(0, i + 1, j),
                at(0, i + 1, j + 1),
                at(0, i, j + 1),
            ];
            t.push([a, c, b]);
            t.push([a, d, c]);
        }
    }
    let ring: Vec<(u32, u32)> = (0..4)
        .map(|k| (k, 0))
        .chain((0..4).map(|k| (4, k)))
        .chain((0..4).map(|k| (4 - k, 4)))
        .chain((0..4).map(|k| (0, 4 - k)))
        .collect();
    for k in 0..ring.len() {
        let (p, q_pt) = (ring[k], ring[(k + 1) % ring.len()]);
        let [a, b] = [at(0, p.0, p.1), at(0, q_pt.0, q_pt.1)];
        let [c, d] = [at(1, q_pt.0, q_pt.1), at(1, p.0, p.1)];
        t.push([a, b, c]);
        t.push([a, c, d]);
    }
    Mesh::new(v, t).unwrap()
}

/// Strictly convex frustum whose walls are subdivided into `k` collinear strips.
fn subdivided_frustum(angles: &[f64], k: usize, height: f64, top_scale: f64) -> Mesh {
    let sides = angles.len();
    let corner = |a: f64| [20.0 * a.cos(), 20.0 * a.sin()];
    let ring: Vec<[f64; 2]> = (0..sides)
        .flat_map(|i| {
            let (p, q_pt) = (corner(angles[i]), corner(angles[(i + 1) % sides]));
            (0..k).map(move |j| {
                let s = j as f64 / k as f64;
                [p[0] + s * (q_pt[0] - p[0]), p[1] + s * (q_pt[1] - p[1])]
            })
        })
        .collect();
    let mut v = Vec::with_capacity(2 * ring.len() + 2);
    for (s, z) in [(1.0, 0.0), (top_scale, height)] {
        v.extend(ring.iter().map(|p| [s * p[0], s * p[1], z]));
    }
    let c = angles.iter().map(|&a| corner(a)).fold([0.0; 2], |acc, p| {
        [acc[0] + p[0] / sides as f64, acc[1] + p[1] / sides as f64]
    });
    v.push([c[0], c[1], 0.0]);
    v.push([top_scale * c[0], top_scale * c[1], height]);
    let n = ring.len() as u32;
    let mut t = Vec::with_capacity(4 * ring.len());
    for i in 0..n {
        let j = (i + 1) % n;
        t.push([2 * n, j, i]);
        t.push([2 * n + 1, n + i, n + j]);
        t.push([i, j, n + j]);
        t.push([i, n + j, n + i]);
    }
    Mesh::new(v, t).unwrap()
}

fn q(x: f64) -> Q {
    Q::from_float(x).unwrap()
}

fn abs_q(x: Q) -> Q {
    if x < q(0.0) { -x } else { x }
}

/// Six times the signed volume of `m`, exactly in `BigRational`.
fn volume6(m: &Mesh) -> Q {
    m.triangles().iter().fold(q(0.0), |acc, t| {
        let [a, b, c] = t.map(|i| m.vertices()[i as usize].map(q));
        acc + &a[0] * (&b[1] * &c[2] - &b[2] * &c[1])
            + &a[1] * (&b[2] * &c[0] - &b[0] * &c[2])
            + &a[2] * (&b[0] * &c[1] - &b[1] * &c[0])
    })
}

fn is_solid_or_empty(m: &Mesh) -> bool {
    m.is_empty() || m.validate(0.0).unwrap().summary.is_solid()
}

/// Shared certification check: output is empty or a valid solid, rounding
/// stayed within `step_bound`, and per-axis vertex motion stayed within `move_bound`.
fn check_certified(m: &Mesh, r: &RoundingReport, label: &str) -> Result<(), TestCaseError> {
    prop_assert!(is_solid_or_empty(m), "{label}: mesh is not solid or empty");
    prop_assert!(
        r.steps <= r.step_bound,
        "{label}: steps {} > step_bound {}",
        r.steps,
        r.step_bound
    );
    for k in 0..3 {
        prop_assert!(
            r.max_move[k] <= r.move_bound[k],
            "{label}: axis {k} max_move {} > move_bound {}",
            r.max_move[k],
            r.move_bound[k]
        );
    }
    Ok(())
}

/// Verifies that the sum of exact volumes of `parts` matches `exact_vol6`
/// within the sum of their reported `volume_bound`s.
fn check_volume_sum(
    parts: &[(&Mesh, &RoundingReport)],
    exact_vol6: Q,
    label: &str,
) -> Result<(), TestCaseError> {
    let got = parts.iter().fold(q(0.0), |acc, (m, _)| acc + volume6(m));
    let bound = parts
        .iter()
        .fold(q(0.0), |acc, (_, r)| acc + q(6.0 * r.volume_bound));
    prop_assert!(
        abs_q(got - exact_vol6) <= bound,
        "{label}: exact volume identity exceeded volume_bound"
    );
    Ok(())
}

fn same_mesh(x: &Mesh, y: &Mesh) -> bool {
    let bits =
        |m: &Mesh| -> Vec<u64> { m.vertices().iter().flatten().map(|c| c.to_bits()).collect() };
    bits(x) == bits(y) && x.triangles() == y.triangles()
}

fn run_boolean(a: &Mesh, b: &Mesh, op: Op) -> Result<BooleanResult, TestCaseError> {
    boolean(a, b, op, &BooleanOptions::default())
        .map_err(|e| TestCaseError::fail(format!("{op:?} failed: {e}")))
}

fn run_on_threads(n: usize, a: &Mesh, b: &Mesh, op: Op) -> Result<BooleanResult, TestCaseError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(|| boolean(a, b, op, &BooleanOptions::default()))
        .map_err(|e| TestCaseError::fail(format!("{op:?} on {n} threads failed: {e}")))
}

fn check_split_certified(
    m: &Mesh,
    origin: [f64; 3],
    normal: [f64; 3],
    label: &str,
) -> Result<(Mesh, Mesh), TestCaseError> {
    let (lo, hi, rep) = split_by_plane_report(m, origin, normal)
        .map_err(|e| TestCaseError::fail(format!("{label}: split failed: {e}")))?;
    check_certified(&lo, &rep[0], &format!("{label} lo"))?;
    check_certified(&hi, &rep[1], &format!("{label} hi"))?;
    check_volume_sum(&[(&lo, &rep[0]), (&hi, &rep[1])], volume6(m), label)?;
    Ok((lo, hi))
}

fn check_clip_certified(
    solid: &Mesh,
    surface: &Mesh,
    label: &str,
) -> Result<ClipResult, TestCaseError> {
    let r = clip_by_surface(solid, surface, &BooleanOptions::default())
        .map_err(|e| TestCaseError::fail(format!("{label}: clip failed: {e}")))?;
    check_certified(&r.below, &r.rounding[0], &format!("{label} below"))?;
    check_certified(&r.above, &r.rounding[1], &format!("{label} above"))?;
    check_volume_sum(
        &[(&r.below, &r.rounding[0]), (&r.above, &r.rounding[1])],
        volume6(solid),
        label,
    )?;
    Ok(r)
}

/// Builds a 2x2 stacked dipping stope chain (2 along strike, 2 levels) sharing
/// footwall `y = 0`, united one stope at a time, certifying each step.
fn build_stacked_stopes(
    o: [f64; 3],
    strike: f64,
    dip: f64,
    sizes: &[(f64, f64); 4],
) -> Result<Mesh, TestCaseError> {
    let w = 12.0;
    let mut acc: Option<Mesh> = None;
    for (k, &(height, thick)) in sizes.iter().enumerate() {
        let x = w * (k % 2) as f64;
        let z0 = if k >= 2 { sizes[k - 2].0 } else { 0.0 };
        let stope = oriented_box([x, 0.0, z0], [x + w, thick, z0 + height], o, strike, dip);
        acc = Some(match acc {
            None => stope,
            Some(prev) => {
                let r = run_boolean(&prev, &stope, Op::Union)?;
                check_certified(&r.mesh, &r.rounding, &format!("stope union {k}"))?;
                let s = r.mesh.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.inward_shells, 0, "stope union {} left inward shell", k);
                r.mesh
            }
        });
    }
    Ok(acc.unwrap())
}

fn utm() -> impl Strategy<Value = [f64; 3]> {
    (0u32..4000, 0u32..4000, 0u32..400).prop_map(|(x, y, z)| {
        [
            700_000.0 + f64::from(x) * 0.37,
            7_500_000.0 + f64::from(y) * 0.29,
            f64::from(z) * 1.3 - 200.0,
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Commit `3e6a201`: retry an uncertified coordinate-plane split as a
    /// boolean with an axis-aligned half-space box.
    ///
    /// Splitting a rotated multi-stope block at UTM coordinates by a constant
    /// easting, northing, or level plane through one of its own vertices must
    /// certify both halves and preserve exact volume within rounding bounds.
    #[test]
    fn coordinate_plane_split_through_stope_block_walls_certifies(
        o in utm(),
        strike in 0.0..PI,
        dip in 55.0f64..88.0,
        sizes in proptest::array::uniform4((12.0f64..22.0, 5.0f64..9.0)),
        v_pick in 0usize..256,
        axis in 0usize..3,
        sign in prop_oneof![Just(1.0), Just(-1.0)],
    ) {
        let block = build_stacked_stopes(o, strike, dip, &sizes)?;
        let origin = block.vertices()[v_pick % block.n_vertices()];
        let mut normal = [0.0; 3];
        normal[axis] = sign;
        check_split_certified(&block, origin, normal, "coordinate_plane_split")?;
    }

    /// Commit `d938b69`: redraft an uncertified split part with per-umbrella
    /// vertex copies and per-shell cleanup groups, as booleans do.
    ///
    /// Two UTM stopes whose opposing wall differs by 1..3 ulps, bridged by a
    /// crosscut and turned to strike, must split cleanly across the thin slot.
    #[test]
    fn split_across_thin_slot_between_united_stopes_certifies(
        o in utm(),
        nudges in proptest::array::uniform4(1i32..=3),
        strike in prop_oneof![Just(0.0), 0.0..PI],
        normal_kind in 0usize..3,
    ) {
        let (l, h, t) = (14.0, 14.0, 16.0);
        let a = corners(o, [o[0] + l, o[1] + h, o[2] + t]);
        let mut b = corners([o[0] + l, o[1], o[2]], [o[0] + 2.0 * l, o[1] + h, o[2] + t]);
        for (k, i) in [0usize, 2, 4, 6].into_iter().enumerate() {
            b[i][0] = nudge(b[i][0], nudges[k]);
        }
        let bridge = corners(
            [o[0] + l - 4.0, o[1] + 3.0, o[2] + 3.0],
            [o[0] + l + 4.0, o[1] + h - 3.0, o[2] + t - 3.0],
        );
        let apply = |pts: Vec<[f64; 3]>| {
            if strike == 0.0 {
                hexa(pts)
            } else {
                hexa(pts.into_iter().map(|p| turn(p, o, strike)).collect())
            }
        };
        let (ma, mb, mc) = (apply(a), apply(b), apply(bridge));
        let ac = run_boolean(&ma, &mc, Op::Union)?;
        check_certified(&ac.mesh, &ac.rounding, "slot bridge union 1")?;
        let united = run_boolean(&ac.mesh, &mb, Op::Union)?;
        check_certified(&united.mesh, &united.rounding, "slot bridge union 2")?;

        let mid = [o[0] + l, o[1] + h * 0.5, o[2] + t * 0.5];
        let origin = if strike == 0.0 { mid } else { turn(mid, o, strike) };
        let (s, c) = strike.sin_cos();
        let normal = match normal_kind {
            0 => [c, s, 0.0],
            1 => [-s, c, 0.0],
            _ => [0.0, 0.0, 1.0],
        };
        check_split_certified(&united.mesh, origin, normal, "split_across_thin_slot")?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Commit `1f39a3d`: keep faces that rounding flattens in the split's shells.
    ///
    /// Splitting a rotated UTM stope pair through one of its vertices by a
    /// horizontal or near-horizontal plane produces exact triangles that
    /// flatten on rounding; both halves must remain closed solids.
    #[test]
    fn splits_with_rounding_flattened_faces_stay_closed(
        o in utm(),
        strike in 0.0..PI,
        dip in 55.0f64..88.0,
        h1 in 12.0f64..20.0,
        h2 in 12.0f64..20.0,
        v_pick in 0usize..64,
        tilt in prop_oneof![Just(0.0), -1e-9f64..1e-9, -0.35f64..0.35],
    ) {
        let a = oriented_box([0.0, 0.0, 0.0], [12.0, 6.0, h1], o, strike, dip);
        let b = oriented_box([12.0, 0.0, 0.0], [24.0, 7.5, h2], o, strike, dip);
        let u = run_boolean(&a, &b, Op::Union)?;
        check_certified(&u.mesh, &u.rounding, "stope pair union")?;

        let origin = u.mesh.vertices()[v_pick % u.mesh.n_vertices()];
        let normal = [tilt, 0.5 * tilt, 1.0];
        let (lo, hi) = check_split_certified(&u.mesh, origin, normal, "flattened_face_split")?;
        for part in [&lo, &hi] {
            prop_assert!(part.is_empty() || part.is_closed(), "split part left open");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]

    /// Commit `859987e`: remove sliver shells nested in a touching shell after
    /// rounding (inward shells under the volume test).
    ///
    /// Stacked dipping stopes against a common wall at UTM coordinates minus a
    /// drive along strike must certify with zero inward shells at every union
    /// and in the final difference and intersection.
    #[test]
    fn stacked_dipping_stopes_minus_drive_no_nested_sliver_shells(
        o in utm(),
        strike in 0.0..PI,
        dip in prop_oneof![Just(90.0), 45.0f64..85.0],
        sizes in proptest::array::uniform4((16.0f64..26.0, 4.5f64..8.0)),
        through_wall in any::<bool>(),
    ) {
        let block = build_stacked_stopes(o, strike, dip, &sizes)?;
        let (lo, hi) = if through_wall {
            ([-6.0, -2.0, 6.0], [30.0, 2.5, 10.0])
        } else {
            ([-6.0, 0.5, -1.5], [30.0, 4.0, 2.5])
        };
        let drive = oriented_box(lo, hi, o, strike, dip);

        let diff = run_boolean(&block, &drive, Op::Difference)?;
        let inter = run_boolean(&block, &drive, Op::Intersection)?;
        check_certified(&diff.mesh, &diff.rounding, "stacked_stopes difference")?;
        check_certified(&inter.mesh, &inter.rounding, "stacked_stopes intersection")?;
        for (label, m) in [("diff", &diff.mesh), ("inter", &inter.mesh)] {
            if !m.is_empty() {
                let s = m.validate(0.0).unwrap().summary;
                prop_assert_eq!(
                    s.inward_shells,
                    0,
                    "{}: inward sliver shell remained",
                    label
                );
            }
        }
        check_volume_sum(
            &[(&diff.mesh, &diff.rounding), (&inter.mesh, &inter.rounding)],
            volume6(&block),
            "stacked_stopes_minus_drive",
        )?;
    }

    /// Commits `cf79bfb`, `a26484a`, `2345357`: close sub-ulp slots between
    /// united stopes when subtracting a drive, retry with strict commit, absorb
    /// rim slivers, and keep coplanar opposite walls apart.
    ///
    /// Dipping stopes sharing a footwall united one at a time along strike at
    /// UTM coordinates minus a drive crossing their common wall must certify,
    /// satisfy exact volume identity, and produce byte-identical results on 1
    /// and 4 threads.
    #[test]
    fn sub_ulp_slot_in_united_stopes_minus_drive_closes_cleanly(
        o in utm(),
        strike in 0.0..PI,
        dip in 55.0f64..85.0,
        sizes in proptest::array::uniform3((16.0f64..24.0, 4.5f64..8.0)),
        z_drive in 4.0f64..10.0,
    ) {
        let w = 12.0;
        let mut block = oriented_box([0.0, 0.0, 0.0], [w, sizes[0].1, sizes[0].0], o, strike, dip);
        for (k, &(height, thick)) in sizes.iter().enumerate().skip(1) {
            let x = w * k as f64;
            let stope = oriented_box([x, 0.0, 0.0], [x + w, thick, height], o, strike, dip);
            let r = run_boolean(&block, &stope, Op::Union)?;
            check_certified(&r.mesh, &r.rounding, &format!("dipping chain union {k}"))?;
            block = r.mesh;
        }
        let drive = oriented_box(
            [-6.0, -2.0, z_drive],
            [42.0, 2.5, z_drive + 4.0],
            o,
            strike,
            dip,
        );

        let d1 = run_on_threads(1, &block, &drive, Op::Difference)?;
        let i1 = run_on_threads(1, &block, &drive, Op::Intersection)?;
        check_certified(&d1.mesh, &d1.rounding, "sub_ulp_slot diff")?;
        check_certified(&i1.mesh, &i1.rounding, "sub_ulp_slot inter")?;
        check_volume_sum(
            &[(&d1.mesh, &d1.rounding), (&i1.mesh, &i1.rounding)],
            volume6(&block),
            "sub_ulp_slot volume identity",
        )?;

        let d4 = run_on_threads(4, &block, &drive, Op::Difference)?;
        prop_assert!(
            same_mesh(&d1.mesh, &d4.mesh),
            "1-thread vs 4-thread mesh mismatch"
        );
        prop_assert_eq!(d1.face_source, d4.face_source);
        prop_assert_eq!(d1.rounding, d4.rounding);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Commit `9a81b79`: act on faces around non-manifold edges after rounding
    /// (joining coincident vertex copies and pairing faces in descent).
    ///
    /// Repeated `x = (x | b) - b` on rotated UTM boxes where `b` is turned by
    /// a small angle must stay a certified solid with zero non-manifold edges.
    #[test]
    fn repeated_union_then_difference_with_small_turn_stays_solid(
        o in utm(),
        strike in 0.0..PI,
        dip in 55.0f64..85.0,
        turn_strike in -0.02f64..0.02,
        turn_dip in -1.0f64..1.0,
    ) {
        let a = oriented_box([0.0, 0.0, 0.0], [20.0, 12.0, 16.0], o, strike, dip);
        let b = oriented_box(
            [5.0, -3.0, 3.0],
            [15.0, 9.0, 13.0],
            o,
            strike + turn_strike,
            dip + turn_dip,
        );
        let first = run_boolean(&a, &b, Op::Difference)?;
        check_certified(&first.mesh, &first.rounding, "repeat initial diff")?;
        let mut x = first.mesh;

        for iter in 0..2 {
            let u = run_boolean(&x, &b, Op::Union)?;
            check_certified(&u.mesh, &u.rounding, &format!("repeat union {iter}"))?;
            let d = run_boolean(&u.mesh, &b, Op::Difference)?;
            check_certified(&d.mesh, &d.rounding, &format!("repeat diff {iter}"))?;
            for m in [&u.mesh, &d.mesh] {
                if !m.is_empty() {
                    let s = m.validate(0.0).unwrap().summary;
                    prop_assert_eq!(s.non_manifold_edges, 0);
                }
            }
            if iter == 1 {
                let inter = run_boolean(&u.mesh, &b, Op::Intersection)?;
                check_certified(&inter.mesh, &inter.rounding, "repeat final inter")?;
                check_volume_sum(
                    &[(&d.mesh, &d.rounding), (&inter.mesh, &inter.rounding)],
                    volume6(&u.mesh),
                    "repeat final volume identity",
                )?;
            }
            x = d.mesh;
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Commit `c71b490`: remove sliver parts whose wedges meet on a
    /// non-manifold edge when splitting along a mesh's own face plane.
    ///
    /// A rotated subdivided grid stope at UTM coordinates split along the f64
    /// plane of one of its own faces must certify both halves with zero
    /// non-manifold edges and conserve exact volume.
    #[test]
    fn split_along_rotated_mesh_own_face_plane_is_two_solids(
        o in utm(),
        elev in -400.0f64..4800.0,
        strike in 0.0..PI,
        dip in 45.0f64..90.0,
        w in 10.0f64..20.0,
        t in 6.0f64..12.0,
        h in 12.0f64..24.0,
        face_pick in 0usize..128,
    ) {
        let origin_utm = [o[0], o[1], elev];
        let base = grid_box([0.0; 3], [w, t, h], 2, 2, 2);
        let verts: Vec<[f64; 3]> = base
            .vertices()
            .iter()
            .map(|&p| orient(p, origin_utm, strike, dip))
            .collect();
        let stope = base.with_vertices(verts).unwrap();
        prop_assert!(is_solid_or_empty(&stope));

        let f = (face_pick % stope.n_faces()) as u32;
        let [p0, p1, p2] = stope.corners(f);
        let normal = vec3::cross(vec3::sub(p1, p0), vec3::sub(p2, p0));
        let (lo, hi) = check_split_certified(&stope, p0, normal, "split_along_own_face")?;
        for part in [&lo, &hi] {
            if !part.is_empty() {
                let s = part.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.non_manifold_edges, 0);
                prop_assert_eq!(s.non_manifold_vertices, 0);
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Commits `55dddbc`, `5c93f2c`: prevent flat-run and fold-split cycling
    /// and certify adversarial tilted-lid chains and clipped-pit unions within
    /// the proven `step_bound`.
    #[test]
    fn tilted_lids_and_clipped_pits_terminate_within_step_bound(
        o in utm(),
        base_angle in 1e-13f64..1e-11,
        sx in -0.2f64..0.2,
        sy in -0.2f64..0.2,
        amp in 0.0f64..0.8,
        shift_x in 3.0f64..6.0,
        shift_y in 2.0f64..5.0,
    ) {
        // Part A: box united with a chain of tiny-angle tilted lids.
        let mut body = hexa(corners(o, [o[0] + 10.0, o[1] + 10.0, o[2] + 10.0]));
        let pivot_y = o[1] + 5.0;
        let pivot_z = o[2] + 10.0;
        for k in 0..3 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let ang = sign * base_angle * f64::from(k + 1);
            let (sa, ca) = ang.sin_cos();
            let lid_pts: Vec<[f64; 3]> = corners(
                [o[0] - 1.0, o[1] - 1.0, pivot_z],
                [o[0] + 11.0, o[1] + 11.0, pivot_z + 2.0],
            )
            .into_iter()
            .map(|p| {
                let dy = p[1] - pivot_y;
                let dz = p[2] - pivot_z;
                [p[0], pivot_y + ca * dy - sa * dz, pivot_z + sa * dy + ca * dz]
            })
            .collect();
            let lid = hexa(lid_pts);
            let u = run_boolean(&body, &lid, Op::Union)?;
            check_certified(&u.mesh, &u.rounding, &format!("tilted_lid {k}"))?;
            body = u.mesh;
        }

        // Part B: two overlapping boxes clipped by the same tilted topography, then united.
        let p1 = hexa(corners(o, [o[0] + 10.0, o[1] + 10.0, o[2] + 12.0]));
        let p2 = hexa(corners(
            [o[0] + shift_x, o[1] + shift_y, o[2] - 1.0],
            [o[0] + shift_x + 10.0, o[1] + shift_y + 10.0, o[2] + 12.0],
        ));
        let topo = rect_sheet(4, o[0] - 5.0, o[0] + 22.0, o[1] - 5.0, o[1] + 22.0, |x, y| {
            o[2] + 6.0 + sx * (x - o[0]) + sy * (y - o[1]) + amp * ((x - o[0]) * 0.25).sin()
        });
        let c1 = check_clip_certified(&p1, &topo, "clipped_pit 1")?;
        let c2 = check_clip_certified(&p2, &topo, "clipped_pit 2")?;
        let u = run_boolean(&c1.below, &c2.below, Op::Union)?;
        let inter = run_boolean(&c1.below, &c2.below, Op::Intersection)?;
        check_certified(&u.mesh, &u.rounding, "clipped_pits union")?;
        check_certified(&inter.mesh, &inter.rounding, "clipped_pits inter")?;
        check_volume_sum(
            &[(&u.mesh, &u.rounding), (&inter.mesh, &inter.rounding)],
            volume6(&c1.below) + volume6(&c2.below),
            "clipped_pits union volume identity",
        )?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]

    /// Commit `e1cb352`: remove straight flat runs along columns of rounded
    /// crossings differing by a few ulps at UTM coordinates.
    ///
    /// A drive rotated to strike at UTM coordinates united sequentially with
    /// crosscuts must stay a certified solid with zero degenerate faces and
    /// satisfy the exact volume identity.
    #[test]
    fn rotated_drive_with_crosscuts_at_utm_clears_flat_runs(
        o in utm(),
        strike in 0.0..PI,
        offsets in proptest::array::uniform4((0.0f64..1.0, -1.5f64..1.5)),
    ) {
        let drive = corners(o, [o[0] + 100.0, o[1] + 5.0, o[2] + 4.0]);
        let mut chain = hexa(drive.into_iter().map(|p| turn(p, o, strike)).collect());

        for (k, &(along, dz)) in offsets.iter().enumerate() {
            let x = o[0] + 8.0 + 19.0 * k as f64 + 6.0 * along;
            let lo = [x, o[1] + 2.0, o[2] + 0.5 + dz];
            let cut = corners(lo, [x + 4.0, o[1] + 30.0, lo[2] + 3.0]);
            let cut = hexa(cut.into_iter().map(|p| turn(p, o, strike)).collect());

            let u = run_boolean(&chain, &cut, Op::Union)?;
            check_certified(&u.mesh, &u.rounding, &format!("crosscut union {k}"))?;
            let s = u.mesh.validate(0.0).unwrap().summary;
            prop_assert_eq!(
                s.degenerate_faces,
                0,
                "flat face survived crosscut {}",
                k
            );

            if k + 1 == offsets.len() {
                let inter = run_boolean(&chain, &cut, Op::Intersection)?;
                check_certified(&inter.mesh, &inter.rounding, "crosscut final inter")?;
                check_volume_sum(
                    &[(&u.mesh, &u.rounding), (&inter.mesh, &inter.rounding)],
                    volume6(&chain) + volume6(&cut),
                    "crosscut final volume identity",
                )?;
            }
            chain = u.mesh;
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Commits `333380c`, `1c350ac`: booleans, clips, and splits must never
    /// return an invalid, self-intersecting, open, or flat-faced mesh as `Ok`;
    /// invalid inputs must be refused with `Error::InvalidMesh`.
    #[test]
    fn boolean_clip_and_split_never_return_invalid_or_flat_mesh(
        o in utm(),
        strike in 0.0..PI,
        nudges in proptest::array::uniform4(-2i32..=2),
        sx in -0.3f64..0.3,
        sy in -0.3f64..0.3,
        split_frac in 0.2f64..0.8,
    ) {
        let a_pts = corners(o, [o[0] + 12.0, o[1] + 10.0, o[2] + 10.0]);
        let mut b_pts = corners(
            [o[0] + 6.0, o[1], o[2] + 1.0],
            [o[0] + 18.0, o[1] + 10.0, o[2] + 11.0],
        );
        for (k, i) in [0usize, 1, 4, 5].into_iter().enumerate() {
            b_pts[i][1] = nudge(b_pts[i][1], nudges[k]);
        }
        let a = hexa(a_pts.into_iter().map(|p| turn(p, o, strike)).collect());
        let b = hexa(b_pts.into_iter().map(|p| turn(p, o, strike)).collect());

        let assert_clean = |m: &Mesh, label: &str| -> Result<(), TestCaseError> {
            if !m.is_empty() {
                let s = m.validate(0.0).unwrap().summary;
                prop_assert!(s.is_solid(), "{label}: not solid ({s:?})");
                prop_assert_eq!(s.degenerate_faces, 0, "{}: flat/degenerate face", label);
                prop_assert_eq!(s.boundary_edges, 0, "{}: open boundary edge", label);
                prop_assert_eq!(s.self_intersections, 0, "{}: self-intersection", label);
                prop_assert_eq!(s.coplanar_overlaps, 0, "{}: coplanar overlap", label);
            }
            Ok(())
        };

        for op in [
            Op::Union,
            Op::Intersection,
            Op::Difference,
            Op::SymmetricDifference,
        ] {
            let r = run_boolean(&a, &b, op)?;
            check_certified(&r.mesh, &r.rounding, &format!("clean {op:?}"))?;
            assert_clean(&r.mesh, &format!("clean {op:?}"))?;
        }

        let bounds = a.bounds().unwrap();
        let center = [0, 1, 2].map(|k| 0.5 * (bounds.min[k] + bounds.max[k]));
        let fault = rect_sheet(
            4,
            bounds.min[0] - 10.0,
            bounds.max[0] + 10.0,
            bounds.min[1] - 10.0,
            bounds.max[1] + 10.0,
            |x, y| center[2] + sx * (x - center[0]) + sy * (y - center[1]),
        );
        let clipped = check_clip_certified(&a, &fault, "clean clip")?;
        assert_clean(&clipped.below, "clean clip below")?;
        assert_clean(&clipped.above, "clean clip above")?;

        let split_z = bounds.min[2] + split_frac * (bounds.max[2] - bounds.min[2]);
        let (lo, hi) = check_split_certified(
            &a,
            [center[0], center[1], split_z],
            [sx, sy, 1.0],
            "clean split",
        )?;
        assert_clean(&lo, "clean split lo")?;
        assert_clean(&hi, "clean split hi")?;

        let open = fixtures::open_cube();
        prop_assert!(
            matches!(
                boolean(&open, &fixtures::cube(), Op::Union, &BooleanOptions::default()),
                Err(Error::InvalidMesh { .. })
            ),
            "open cube boolean must return InvalidMesh"
        );
        prop_assert!(
            matches!(
                clip_by_surface(&open, &fault, &BooleanOptions::default()),
                Err(Error::InvalidMesh { .. })
            ),
            "open cube clip must return InvalidMesh"
        );
    }

    /// Commit `9eb86f0`: include touching on-plane vertices and edges in the
    /// split cap outside even-odd parity.
    ///
    /// Splitting a closed height-field solid at the exact elevation of one or
    /// more local minima (isolated pits, valley edges, or multiple touches)
    /// must cap cleanly without self-intersections for both `+z` and `-z`.
    #[test]
    fn split_at_local_extrema_caps_touching_vertices_and_edges(
        z0 in -50.0f64..50.0,
        mask in 1u16..511,
        heights in proptest::array::uniform9(1.4f64..3.2),
    ) {
        let z_cut = z0 + 1.0;
        let mut top = [[z0 + 2.0; 5]; 5];
        for idx in 0..9usize {
            let i = 1 + idx / 3;
            let j = 1 + idx % 3;
            top[i][j] = if (mask >> idx) & 1 == 1 {
                z_cut
            } else {
                z0 + heights[idx]
            };
        }
        let m = height_field_solid(z0, &top);
        prop_assert!(is_solid_or_empty(&m));

        let (lower, upper, rep_pos) = split_by_plane_report(&m, [0.0, 0.0, z_cut], [0.0, 0.0, 1.0])
            .map_err(|e| TestCaseError::fail(format!("local_extrema +z split failed: {e}")))?;
        check_certified(&lower, &rep_pos[0], "local_extrema +z lo")?;
        check_certified(&upper, &rep_pos[1], "local_extrema +z hi")?;
        check_volume_sum(
            &[(&lower, &rep_pos[0]), (&upper, &rep_pos[1])],
            volume6(&m),
            "local_extrema +z sum",
        )?;

        let (upper_flip, lower_flip, rep_neg) =
            split_by_plane_report(&m, [0.0, 0.0, z_cut], [0.0, 0.0, -1.0])
                .map_err(|e| TestCaseError::fail(format!("local_extrema -z split failed: {e}")))?;
        check_certified(&upper_flip, &rep_neg[0], "local_extrema -z lo")?;
        check_certified(&lower_flip, &rep_neg[1], "local_extrema -z hi")?;
        check_volume_sum(
            &[(&upper_flip, &rep_neg[0]), (&lower_flip, &rep_neg[1])],
            volume6(&m),
            "local_extrema -z sum",
        )?;

        for part in [&lower, &upper, &lower_flip, &upper_flip] {
            if !part.is_empty() {
                let s = part.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.self_intersections, 0, "touching extremum self-intersected");
            }
        }
        // Lower slab is [0, 4] x [0, 4] x [z0, z_cut], exact volume 16 * (z_cut - z0).
        let exact_slab6 = q(6.0 * 16.0) * (q(z_cut) - q(z0));
        check_volume_sum(&[(&lower, &rep_pos[0])], exact_slab6.clone(), "local_extrema +z slab")?;
        check_volume_sum(&[(&lower_flip, &rep_neg[1])], exact_slab6, "local_extrema -z slab")?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Commits `9154396`, `c6b8946`, `723e640`: merge vertices rounding to the
    /// same `f64`, split folded coplanar slivers, and remove slivers turned or
    /// tilted by rounding during booleans and tilted planar grid clips.
    #[test]
    fn ulps_nudged_caps_and_tilted_plane_clips_stay_solid(
        o in utm(),
        slope in (-0.3f64..0.3, -0.3f64..0.3),
        bumps in proptest::array::uniform4(-2i32..=2),
        shift in (-3.0f64..3.0, -3.0f64..3.0),
        strike in 0.0..PI,
        dip in 55.0f64..88.0,
        dz in -2.0f64..2.0,
    ) {
        // Part A: prisms whose sloping top caps agree to +-2 ulps.
        let top = |x: f64, y: f64| o[2] + 40.0 + slope.0 * (x - o[0]) + slope.1 * (y - o[1]);
        let prism = |c: [f64; 2], half: f64, bottom: f64| -> Vec<[f64; 3]> {
            (0..8)
                .map(|i| {
                    let x = c[0] + if i & 1 == 1 { half } else { -half };
                    let y = c[1] + if i & 2 == 2 { half } else { -half };
                    [x, y, if i & 4 == 4 { top(x, y) } else { bottom }]
                })
                .collect()
        };
        let pa = hexa(prism([o[0], o[1]], 10.0, o[2] - 10.0));
        let mut pb_v = prism([o[0] + shift.0, o[1] + shift.1], 6.0, o[2] - 5.0);
        for (k, i) in [4usize, 5, 6, 7].into_iter().enumerate() {
            pb_v[i][2] = nudge(pb_v[i][2], bumps[k]);
        }
        let pb = hexa(pb_v);

        let u = run_boolean(&pa, &pb, Op::Union)?;
        let inter = run_boolean(&pa, &pb, Op::Intersection)?;
        let diff = run_boolean(&pa, &pb, Op::Difference)?;
        for (label, res) in [("u", &u), ("i", &inter), ("d", &diff)] {
            check_certified(&res.mesh, &res.rounding, label)?;
            if !res.mesh.is_empty() {
                let s = res.mesh.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.duplicate_vertices, 0, "{}: duplicate_vertices", label);
                prop_assert_eq!(s.degenerate_faces, 0, "{}: degenerate_faces", label);
                prop_assert_eq!(s.self_intersections, 0, "{}: self_intersections", label);
            }
        }
        check_volume_sum(
            &[(&u.mesh, &u.rounding), (&inter.mesh, &inter.rounding)],
            volume6(&pa) + volume6(&pb),
            "ulp_caps union+inter",
        )?;
        check_volume_sum(
            &[(&diff.mesh, &diff.rounding), (&inter.mesh, &inter.rounding)],
            volume6(&pa),
            "ulp_caps diff+inter",
        )?;

        // Part B: rotated UTM stope clipped by a tilted planar grid fault.
        let stope = oriented_box([-8.0, -5.0, -10.0], [8.0, 5.0, 10.0], o, strike, dip);
        let fault = rect_sheet(4, o[0] - 30.0, o[0] + 30.0, o[1] - 30.0, o[1] + 30.0, |x, y| {
            o[2] + dz + slope.0 * (x - o[0]) + slope.1 * (y - o[1])
        });
        let clipped = check_clip_certified(&stope, &fault, "tilted_fault_clip")?;
        for part in [&clipped.below, &clipped.above] {
            if !part.is_empty() {
                let s = part.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.degenerate_faces, 0);
                prop_assert_eq!(s.self_intersections, 0);
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Commits `9c5e8b5`, `2a390e3`: triangulate split caps directly from the
    /// rounded `f64` section points and cap inclined splits through vertices
    /// whose crossings round within ulps of each other.
    #[test]
    fn inclined_split_through_vertices_and_long_walls_has_valid_cap(
        sides in 4usize..=6,
        jitters in proptest::array::uniform6(-0.18f64..0.18),
        k in 4usize..=7,
        top_scale in 0.7f64..1.6,
        z_cut in 2.0f64..8.0,
        nx in -0.02f64..0.02,
        ny in -0.02f64..0.02,
        v_pick in 0usize..64,
        s_nx in 0.3f64..2.5,
        s_ny in 0.3f64..2.5,
        s_nz in 0.3f64..2.5,
        signs in proptest::array::uniform3(prop_oneof![Just(1.0), Just(-1.0)]),
    ) {
        // Part A: subdivided frustum with long nearly-collinear wall runs.
        let angles: Vec<f64> = (0..sides)
            .map(|i| TAU * (i as f64) / (sides as f64) + jitters[i])
            .collect();
        let frustum = subdivided_frustum(&angles, k, 10.0, top_scale);
        prop_assert!(is_solid_or_empty(&frustum));
        let (flo, fhi) = check_split_certified(
            &frustum,
            [0.0, 0.0, z_cut],
            [nx, ny, 1.0],
            "long_wall_frustum",
        )?;
        for part in [&flo, &fhi] {
            if !part.is_empty() {
                let s = part.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.degenerate_faces, 0);
                prop_assert_eq!(s.self_intersections, 0);
            }
        }

        // Part B: sphere split by an inclined plane passing directly through one of its vertices.
        let sphere = fixtures::sphere(1);
        let origin = sphere.vertices()[v_pick % sphere.n_vertices()];
        let normal = [signs[0] * s_nx, signs[1] * s_ny, signs[2] * s_nz];
        let (slo, shi) = check_split_certified(&sphere, origin, normal, "sphere_vertex_inclined")?;
        for part in [&slo, &shi] {
            if !part.is_empty() {
                let s = part.validate(0.0).unwrap().summary;
                prop_assert_eq!(s.self_intersections, 0);
            }
        }
    }

    /// Commit `5bf6099`: accept the empty result of a boolean as the empty
    /// solid in booleans, clips, splits, and volume queries.
    #[test]
    fn empty_solid_is_algebraic_identity_in_booleans_clips_and_splits(
        lo in proptest::array::uniform3(-5.0f64..5.0),
        size in proptest::array::uniform3(1.0f64..4.0),
        strike in 0.0..PI,
        nz in 0.5f64..2.0,
    ) {
        let raw = corners(lo, [lo[0] + size[0], lo[1] + size[1], lo[2] + size[2]]);
        let a = hexa(raw.into_iter().map(|p| turn(p, lo, strike)).collect());
        let far = fixtures::translated(&a, [25.0, 0.0, 0.0]);
        let empty = run_boolean(&a, &far, Op::Intersection)?;
        prop_assert!(empty.mesh.is_empty());

        let va = volume6(&a);
        for (x, y, op, label) in [
            (&a, &empty.mesh, Op::Union, "a | empty"),
            (&empty.mesh, &a, Op::Union, "empty | a"),
            (&a, &empty.mesh, Op::Difference, "a - empty"),
            (&a, &empty.mesh, Op::SymmetricDifference, "a ^ empty"),
            (&empty.mesh, &a, Op::SymmetricDifference, "empty ^ a"),
        ] {
            let r = run_boolean(x, y, op)?;
            check_certified(&r.mesh, &r.rounding, label)?;
            check_volume_sum(&[(&r.mesh, &r.rounding)], va.clone(), label)?;
        }
        for (x, y, op, label) in [
            (&a, &empty.mesh, Op::Intersection, "a & empty"),
            (&empty.mesh, &a, Op::Intersection, "empty & a"),
            (&empty.mesh, &a, Op::Difference, "empty - a"),
            (&empty.mesh, &empty.mesh, Op::Union, "empty | empty"),
            (&empty.mesh, &empty.mesh, Op::Intersection, "empty & empty"),
            (&empty.mesh, &empty.mesh, Op::Difference, "empty - empty"),
            (&empty.mesh, &empty.mesh, Op::SymmetricDifference, "empty ^ empty"),
        ] {
            let r = run_boolean(x, y, op)?;
            prop_assert!(r.mesh.is_empty(), "{label} should be empty");
        }

        let surface = rect_sheet(3, -10.0, 10.0, -10.0, 10.0, |_, _| 0.0);
        let clipped = check_clip_certified(&empty.mesh, &surface, "clip empty")?;
        prop_assert!(clipped.below.is_empty() && clipped.above.is_empty());

        let (lo_s, hi_s) = check_split_certified(&empty.mesh, lo, [0.0, 0.0, nz], "split empty")?;
        prop_assert!(lo_s.is_empty() && hi_s.is_empty());

        let vol = wireframes_ops::volume(&empty.mesh)
            .map_err(|e| TestCaseError::fail(format!("volume(empty) failed: {e}")))?;
        prop_assert_eq!(vol, 0.0);
    }

    /// Commit `2043a0d`: refuse to clip a solid that extends beyond the open
    /// surface's extent (no x/y/z ray hits the surface), as well as a surface
    /// whose boundary ends inside the solid.
    #[test]
    fn clip_refuses_solid_extending_beyond_surface_extent(
        x0 in -20.0f64..20.0,
        y0 in -20.0f64..20.0,
        w in 5.0f64..12.0,
        h in 5.0f64..12.0,
        z0 in -10.0f64..10.0,
        sx in -0.15f64..0.15,
        sy in -0.15f64..0.15,
        above_far in any::<bool>(),
        dz_in in -1.2f64..1.2,
    ) {
        let surf = rect_sheet(4, x0, x0 + w, y0, y0 + h, |x, y| {
            z0 + sx * (x - x0) + sy * (y - y0)
        });
        let sb = surf.bounds().unwrap();

        // Solid strictly outside the surface's x, y, and z projections.
        let z_far = if above_far {
            sb.max[2] + 15.0
        } else {
            sb.min[2] - 16.0
        };
        let far_box = fixtures::box_mesh(
            [sb.max[0] + 10.0, sb.max[1] + 10.0, z_far],
            [sb.max[0] + 11.0, sb.max[1] + 11.0, z_far + 1.0],
        );
        match clip_by_surface(&far_box, &surf, &BooleanOptions::default()) {
            Err(Error::InvalidInput(msg)) => {
                prop_assert!(msg.contains("does not reach"), "unexpected error: {msg}");
            }
            Err(e) => {
                return Err(TestCaseError::fail(format!(
                    "expected InvalidInput(does not reach), got Err({e})"
                )));
            }
            Ok(_) => {
                return Err(TestCaseError::fail(
                    "expected InvalidInput(does not reach), got Ok",
                ));
            }
        }

        // Solid enclosing the entire surface so the surface boundary ends inside it.
        let big_box = fixtures::box_mesh(
            [sb.min[0] - 2.0, sb.min[1] - 2.0, sb.min[2] - 4.0],
            [sb.max[0] + 2.0, sb.max[1] + 2.0, sb.max[2] + 4.0],
        );
        match clip_by_surface(&big_box, &surf, &BooleanOptions::default()) {
            Err(Error::InvalidInput(msg)) => {
                prop_assert!(
                    msg.contains("does not cut through"),
                    "unexpected error: {msg}"
                );
            }
            Err(e) => {
                return Err(TestCaseError::fail(format!(
                    "expected InvalidInput(does not cut through), got Err({e})"
                )));
            }
            Ok(_) => {
                return Err(TestCaseError::fail(
                    "expected InvalidInput(does not cut through), got Ok",
                ));
            }
        }

        // Control: solid strictly inside the surface's xy footprint certifies.
        let cx = x0 + 0.5 * w;
        let cy = y0 + 0.5 * h;
        let cz = z0 + sx * (cx - x0) + sy * (cy - y0) + dz_in;
        let inside_box = fixtures::box_mesh([cx - 0.5, cy - 0.5, cz - 1.0], [cx + 0.5, cy + 0.5, cz + 1.0]);
        check_clip_certified(&inside_box, &surf, "clip inside extent")?;
    }

    /// Commits `dba23f2`, `f315bf0`: split a closed mesh meeting the plane at a
    /// single vertex without panicking, and split touching multi-shell solids
    /// (edge-touching welded/unwelded and vertex-touching) cleanly.
    #[test]
    fn split_vertex_touching_plane_and_touching_shells(
        lx in 1.0f64..5.0,
        ly in 1.0f64..5.0,
        lz in 1.0f64..5.0,
        strike in 0.0..PI,
        dip in 45.0f64..90.0,
        n_mag in proptest::array::uniform3(0.4f64..2.0),
        n_sign in proptest::array::uniform3(prop_oneof![Just(1.0), Just(-1.0)]),
        side in 1.0f64..3.5,
        z_frac in 0.15f64..0.85,
        tilt_x in -0.2f64..0.2,
        tilt_y in -0.2f64..0.2,
    ) {
        // Part A: plane touching a rotated box at its unique extreme vertex.
        let origin_box = [10.0, -5.0, 2.0];
        let m = oriented_box([0.0; 3], [lx, ly, lz], origin_box, strike, dip);
        let n_local = [
            n_sign[0] * n_mag[0],
            n_sign[1] * n_mag[1],
            n_sign[2] * n_mag[2],
        ];
        let normal = orient(n_local, [0.0; 3], strike, dip);
        let v_min = *m
            .vertices()
            .iter()
            .min_by(|a, b| vec3::dot(**a, normal).total_cmp(&vec3::dot(**b, normal)))
            .unwrap();
        let (lo1, hi1) = check_split_certified(&m, v_min, normal, "vertex_touch +n")?;
        prop_assert!(lo1.is_empty());
        prop_assert_eq!(volume6(&hi1), volume6(&m));
        let (lo2, hi2) =
            check_split_certified(&m, v_min, normal.map(|x| -x), "vertex_touch -n")?;
        prop_assert!(hi2.is_empty());
        prop_assert_eq!(volume6(&lo2), volume6(&m));

        // Part B: touching shells (edge-touching union, welded edge-touching, vertex-touching).
        let c1 = fixtures::box_mesh([0.0; 3], [side; 3]);
        let c2_edge = fixtures::box_mesh([side, side, 0.0], [2.0 * side, 2.0 * side, side]);
        let edge_union = run_boolean(&c1, &c2_edge, Op::Union)?;
        check_certified(&edge_union.mesh, &edge_union.rounding, "edge_touch union")?;
        check_split_certified(
            &edge_union.mesh,
            [side, side, z_frac * side],
            [tilt_x, tilt_y, 1.0],
            "split_edge_touch_union",
        )?;

        let welded = fixtures::edge_touching_cubes(true);
        check_split_certified(
            &welded,
            [1.0, 1.0, z_frac],
            [tilt_x, tilt_y, 1.0],
            "split_edge_touch_welded",
        )?;

        let c2_vert = fixtures::box_mesh([side; 3], [2.0 * side; 3]);
        let vert_union = run_boolean(&c1, &c2_vert, Op::Union)?;
        check_certified(&vert_union.mesh, &vert_union.rounding, "vert_touch union")?;
        check_split_certified(
            &vert_union.mesh,
            [side, side, side],
            [tilt_x, tilt_y, 1.0],
            "split_vert_touch_union",
        )?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Commit `d2a1abb`: keep `cut_fill` finite when a sign change between
    /// crossing surfaces rounds to zero at both endpoints.
    #[test]
    fn cut_fill_stays_finite_on_near_zero_tilted_crossing_surfaces(
        use_utm in any::<bool>(),
        w in 2.0f64..20.0,
        z0 in prop_oneof![Just(0.0), -10.0f64..10.0, 100.0f64..1000.0],
        scale in prop_oneof![
            Just(0.0),
            Just(1e-300),
            Just(1e-200),
            1e-305f64..1e-290,
            1e-160f64..1e-140,
            1e-16f64..1e-12,
            1e-3f64..1.0,
        ],
        ax in -1.0f64..1.0,
        ay in -1.0f64..1.0,
        cx_frac in 0.2f64..0.8,
        cy_frac in 0.2f64..0.8,
    ) {
        let (x0, y0) = if use_utm {
            (700_000.0, 7_500_000.0)
        } else {
            (0.0, 0.0)
        };
        let cx = x0 + cx_frac * w;
        let cy = y0 + cy_frac * w;
        let base = rect_sheet(4, x0, x0 + w, y0, y0 + w, |_, _| z0);
        let design = rect_sheet(4, x0, x0 + w, y0, y0 + w, |x, y| {
            z0 + scale * (ax * (x - cx) + ay * (y - cy))
        });

        let r = cut_fill(&base, &design, None)
            .map_err(|e| TestCaseError::fail(format!("cut_fill failed: {e}")))?;
        for (name, val) in [
            ("cut", r.cut),
            ("fill", r.fill),
            ("net", r.net),
            ("cut_area", r.cut_area),
            ("fill_area", r.fill_area),
            ("area", r.area),
        ] {
            prop_assert!(val.is_finite(), "{name} was non-finite: {r:?}");
        }
        prop_assert!(r.cut >= 0.0 && r.fill >= 0.0);
        prop_assert!(r.cut_area >= 0.0 && r.fill_area >= 0.0 && r.area >= 0.0);
        prop_assert!(
            (r.net - (r.fill - r.cut)).abs() <= 1e-12 * (r.fill + r.cut + 1.0),
            "net mismatch: {r:?}"
        );
        let actual_area = ((x0 + w) - x0) * ((y0 + w) - y0);
        prop_assert!(
            (r.area - actual_area).abs() <= 1e-8 * actual_area,
            "area {} != {}",
            r.area,
            actual_area
        );

        let swapped = cut_fill(&design, &base, None)
            .map_err(|e| TestCaseError::fail(format!("swapped cut_fill failed: {e}")))?;
        prop_assert!(swapped.cut.is_finite() && swapped.fill.is_finite() && swapped.net.is_finite());
        prop_assert!((swapped.cut - r.fill).abs() <= 1e-11 * (r.fill + 1.0));
        prop_assert!((swapped.fill - r.cut).abs() <= 1e-11 * (r.cut + 1.0));

        let same = cut_fill(&base, &base, None)
            .map_err(|e| TestCaseError::fail(format!("self cut_fill failed: {e}")))?;
        prop_assert_eq!((same.cut, same.fill, same.net), (0.0, 0.0, 0.0));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Commit `af192f9`: handle boolean degeneracies including coplanar faces
    /// with opposite diagonals, nested cavities filled or pierced by boxes,
    /// and ultra-thin needle sliver tetrahedra crossing a solid.
    #[test]
    fn boolean_degeneracies_coplanar_diagonals_cavities_and_slivers(
        lo in proptest::array::uniform3(-2i32..=2),
        size in proptest::array::uniform3(1i32..=4),
        cav_lo in proptest::array::uniform3(1i32..=3),
        cav_hi in proptest::array::uniform3(4i32..=6),
        y0 in 0.1f64..0.45,
        z0 in 0.1f64..0.85,
        sliver_h in prop_oneof![1e-12f64..1e-10, 1e-9f64..1e-6],
    ) {
        // Sub-check A: coplanar boxes triangulated on opposite diagonals.
        let a = fixtures::box_mesh([0.0; 3], [2.0; 3]);
        let b_lo = lo.map(|c| f64::from(c) * 0.5);
        let b_hi = [0, 1, 2].map(|k| b_lo[k] + f64::from(size[k]) * 0.5);
        let b = other_diagonals(b_lo, b_hi);
        let u = run_boolean(&a, &b, Op::Union)?;
        let inter = run_boolean(&a, &b, Op::Intersection)?;
        let diff = run_boolean(&a, &b, Op::Difference)?;
        let xor = run_boolean(&a, &b, Op::SymmetricDifference)?;
        for (label, r) in [("u", &u), ("i", &inter), ("d", &diff), ("x", &xor)] {
            check_certified(&r.mesh, &r.rounding, &format!("coplanar_diag {label}"))?;
        }
        let (va, vb) = (volume6(&a), volume6(&b));
        check_volume_sum(
            &[(&u.mesh, &u.rounding), (&inter.mesh, &inter.rounding)],
            &va + &vb,
            "coplanar_diag u+i",
        )?;
        check_volume_sum(
            &[(&diff.mesh, &diff.rounding), (&inter.mesh, &inter.rounding)],
            va.clone(),
            "coplanar_diag d+i",
        )?;
        check_volume_sum(
            &[
                (&xor.mesh, &xor.rounding),
                (&inter.mesh, &inter.rounding),
                (&inter.mesh, &inter.rounding),
            ],
            va + vb,
            "coplanar_diag x+2i",
        )?;

        // Sub-check B: nested cavity filled or pierced by a grid box.
        let cavity = fixtures::nested_shells();
        let probe = fixtures::box_mesh(
            cav_lo.map(|c| f64::from(c) * 0.5),
            cav_hi.map(|c| f64::from(c) * 0.5),
        );
        let cu = run_boolean(&cavity, &probe, Op::Union)?;
        let ci = run_boolean(&cavity, &probe, Op::Intersection)?;
        let cd = run_boolean(&cavity, &probe, Op::Difference)?;
        for (label, r) in [("u", &cu), ("i", &ci), ("d", &cd)] {
            check_certified(&r.mesh, &r.rounding, &format!("cavity {label}"))?;
        }
        check_volume_sum(
            &[(&cu.mesh, &cu.rounding), (&ci.mesh, &ci.rounding)],
            volume6(&cavity) + volume6(&probe),
            "cavity u+i",
        )?;
        check_volume_sum(
            &[(&cd.mesh, &cd.rounding), (&ci.mesh, &ci.rounding)],
            volume6(&cavity),
            "cavity d+i",
        )?;

        // Sub-check C: ultra-thin needle sliver tetrahedron slicing across the unit cube.
        let cube = fixtures::cube();
        let tet = Mesh::new(
            vec![
                [-0.5, y0, z0],
                [1.5, y0 + 0.02, z0],
                [0.5, y0 + 0.4, z0],
                [0.5, y0 + 0.2, z0 + sliver_h],
            ],
            vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        )
        .unwrap();
        prop_assert!(is_solid_or_empty(&tet));
        let tu = run_boolean(&cube, &tet, Op::Union)?;
        let ti = run_boolean(&cube, &tet, Op::Intersection)?;
        let td = run_boolean(&cube, &tet, Op::Difference)?;
        for (label, r) in [("u", &tu), ("i", &ti), ("d", &td)] {
            check_certified(&r.mesh, &r.rounding, &format!("sliver {label}"))?;
        }
        check_volume_sum(
            &[(&tu.mesh, &tu.rounding), (&ti.mesh, &ti.rounding)],
            volume6(&cube) + volume6(&tet),
            "sliver u+i",
        )?;
        check_volume_sum(
            &[(&td.mesh, &td.rounding), (&ti.mesh, &ti.rounding)],
            volume6(&cube),
            "sliver d+i",
        )?;
    }
}
