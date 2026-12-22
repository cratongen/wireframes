use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use wireframes_core::{Column, Table};
use wireframes_query::{Blocks, Hit, HitKind, Interval, Trace};

use crate::containers::{
    PointsRef, PyMesh, PyTable, array1, build_table, build_table_core, floats, matrix, points_arg,
    rows3, u32s, vec3,
};
use crate::errors::{invalid, to_py};
use crate::validate::nullable_col;

pub(crate) fn finite_points<'a, 'py>(
    obj: &'a Bound<'py, PyAny>,
    what: &str,
    allow2: bool,
) -> PyResult<PointsRef<'a>> {
    let p = points_arg(obj, what, allow2)?;
    if matches!(p, PointsRef::Owned(_))
        && let Some(i) = p.iter().position(|q| q.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid(format!(
            "{what} must be finite: row {i} is {:?}",
            p[i]
        )));
    }
    Ok(p)
}

fn kind_name(k: HitKind) -> &'static str {
    match k {
        HitKind::Interior => "interior",
        HitKind::Edge => "edge",
        HitKind::Vertex => "vertex",
        HitKind::Coplanar => "coplanar",
    }
}

fn hits_table(first: &'static str, hits: Vec<Vec<Hit>>) -> PyResult<PyTable> {
    let flat: Vec<(usize, Hit)> = hits
        .into_iter()
        .enumerate()
        .flat_map(|(i, hs)| hs.into_iter().map(move |h| (i, h)))
        .collect();
    let f = |g: fn(&Hit) -> f64| Column::f64(flat.iter().map(|(_, h)| g(h)).collect());
    Ok(build_table(
        flat.len(),
        [
            (
                first,
                Column::i64(flat.iter().map(|(i, _)| *i as i64).collect()),
            ),
            ("t", f(|h| h.t)),
            (
                "face",
                Column::i64(flat.iter().map(|(_, h)| i64::from(h.face)).collect()),
            ),
            ("x", f(|h| h.point[0])),
            ("y", f(|h| h.point[1])),
            ("z", f(|h| h.point[2])),
            (
                "kind",
                Column::utf8(
                    flat.iter()
                        .map(|(_, h)| kind_name(h.kind).to_string())
                        .collect(),
                ),
            ),
            (
                "entering",
                nullable_col(flat.iter().map(|(_, h)| h.entering).collect(), Column::bool),
            ),
        ],
    )?
    .into())
}

#[pymethods]
impl PyMesh {
    /// Where each point lies relative to the solid, decided exactly.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 3)`` points.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray of int8
    ///     -1 inside, 0 on the boundary, 1 outside; the sign agrees with
    ///     ``signed_distance``.
    ///
    /// Raises
    /// ------
    /// InvalidMesh
    ///     When the mesh is not a solid.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.locate([[1, 1, 1], [2, 1, 1], [5, 5, 5]]).tolist()
    /// [-1, 0, 1]
    fn locate<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i8>>> {
        let (p, index) = (
            finite_points(points, "points", false)?,
            self.solid_index(py)?,
        );
        let loc = py.detach(|| index.locate_all(&p));
        Ok(array1(py, loc.into_iter().map(|l| l as i8).collect()))
    }

    /// Whether each point lies in the solid.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 3)`` points.
    /// boundary : bool
    ///     Whether a point on the surface counts as inside (closed set).
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.contains([[1, 1, 1], [2, 1, 1], [5, 5, 5]]).tolist()
    /// [True, True, False]
    /// >>> m.contains([[1, 1, 1], [2, 1, 1], [5, 5, 5]], boundary=False).tolist()
    /// [True, False, False]
    #[pyo3(signature = (points, *, boundary=true))]
    fn contains<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
        boundary: bool,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let (p, index) = (
            finite_points(points, "points", false)?,
            self.solid_index(py)?,
        );
        Ok(array1(py, py.detach(|| index.contains_all(&p, boundary))))
    }

    /// Distance from each point to the surface, negative inside the solid.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 3)`` points.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.signed_distance([[1, 1, 1], [3, 1, 1]]).tolist()
    /// [-1.0, 1.0]
    fn signed_distance<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (p, index) = (
            finite_points(points, "points", false)?,
            self.solid_index(py)?,
        );
        Ok(array1(py, py.detach(|| index.signed_distance(&p))))
    }

    /// Unsigned distance from each point to the closest point of any face.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 3)`` points.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.distance([[1, 1, 1], [3, 1, 1]]).tolist()
    /// [1.0, 1.0]
    fn distance<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (p, index) = (
            finite_points(points, "points", false)?,
            self.surface_index(py),
        );
        Ok(array1(py, py.detach(|| index.distance(&p))))
    }

    /// The closest point of the mesh to each point.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 3)`` points.
    ///
    /// Returns
    /// -------
    /// tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
    ///     ``(n, 3)`` closest points, the face holding each (smaller index on
    ///     ties) and the distances.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> points, faces, distances = m.closest_point([[3, 1, 1]])
    /// >>> points.tolist(), distances.tolist()
    /// ([[2.0, 1.0, 1.0]], [1.0])
    fn closest_point<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let (p, index) = (
            finite_points(points, "points", false)?,
            self.surface_index(py),
        );
        let c = py.detach(|| index.closest(&p));
        let n = c.len();
        // SAFETY: all three arrays are allocated with length `n` (or `(n, 3)`)
        // and every element is written in the single pass below.
        let (pts, faces, dists) = unsafe {
            let pts = PyArray2::<f64>::new(py, [n, 3], false);
            let faces = PyArray1::<i64>::new(py, [n], false);
            let dists = PyArray1::<f64>::new(py, [n], false);
            let mut p_dst = pts.data();
            let mut f_dst = faces.data();
            let mut d_dst = dists.data();
            for item in &c {
                p_dst.write(item.point[0]);
                p_dst.add(1).write(item.point[1]);
                p_dst.add(2).write(item.point[2]);
                p_dst = p_dst.add(3);
                f_dst.write(i64::from(item.face));
                f_dst = f_dst.add(1);
                d_dst.write(item.distance);
                d_dst = d_dst.add(1);
            }
            (pts, faces, dists)
        };
        Ok((pts, faces, dists))
    }

    /// Every face each ray meets, with exact crossing decisions.
    ///
    /// Parameters
    /// ----------
    /// origins, directions : array_like
    ///     ``(n, 3)`` ray starts and nonzero directions.
    ///
    /// Returns
    /// -------
    /// Table
    ///     One row per hit with ``t >= 0``, sorted by ray then ``t``:
    ///     ``ray``, ``t`` (in units of the direction), ``face``, ``x``, ``y``,
    ///     ``z``, ``kind`` (interior, edge, vertex, coplanar) and ``entering``
    ///     (null for open meshes and coplanar hits).
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> hits = m.ray_hits([[1, 1, -1]], [[0, 0, 1]])
    /// >>> hits["t"].tolist(), hits["entering"].tolist()
    /// ([1.0, 3.0], [True, False])
    fn ray_hits(
        &self,
        py: Python,
        origins: &Bound<PyAny>,
        directions: &Bound<PyAny>,
    ) -> PyResult<PyTable> {
        let (o, d) = (
            rows3(origins, "origins", false)?,
            rows3(directions, "directions", false)?,
        );
        let index = self.surface_index(py);
        hits_table("ray", py.detach(|| index.ray_hits(&o, &d)).map_err(to_py)?)
    }

    /// Every face each segment meets: ``ray_hits`` with ``0 <= t <= 1``.
    ///
    /// Parameters
    /// ----------
    /// starts, ends : array_like
    ///     ``(n, 3)`` segment end points.
    ///
    /// Returns
    /// -------
    /// Table
    ///     As ``ray_hits``, with the column ``segment`` in place of ``ray``.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.segment_hits([[1, 1, -1]], [[1, 1, 1]])["t"].tolist()
    /// [0.5]
    fn segment_hits(
        &self,
        py: Python,
        starts: &Bound<PyAny>,
        ends: &Bound<PyAny>,
    ) -> PyResult<PyTable> {
        let (a, b) = (rows3(starts, "starts", false)?, rows3(ends, "ends", false)?);
        let index = self.surface_index(py);
        hits_table(
            "segment",
            py.detach(|| index.segment_hits(&a, &b)).map_err(to_py)?,
        )
    }

    /// Inside and outside runs of a drillhole trace through the solid.
    ///
    /// Crossings come from exact segment-face tests; their depths are
    /// interpolated linearly along each trace segment. A run lying in a face
    /// counts as inside, and zero-length runs are dropped.
    ///
    /// Parameters
    /// ----------
    /// trace : array_like
    ///     ``(n, 3)`` desurveyed trace vertices.
    /// depths : array_like
    ///     Measured depth of each vertex, non-decreasing.
    ///
    /// Returns
    /// -------
    /// Table
    ///     ``from``, ``to``, ``inside`` (alternating), ``entry_face`` and
    ///     ``exit_face`` (int64, null where a run starts or ends at an end
    ///     of the trace instead of at a face; null reads as 0, so check
    ///     ``Table.mask``), covering ``depths[0]`` to ``depths[-1]``.
    ///
    /// Raises
    /// ------
    /// InvalidMesh
    ///     When the mesh is not a solid; ``report`` holds the validation.
    /// InvalidInput
    ///     When the depths decrease or their count differs from the number
    ///     of trace vertices.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> runs = m.trace_intervals([[1, 1, -1], [1, 1, 3]], [0.0, 4.0])
    /// >>> runs["from"].tolist(), runs["to"].tolist(), runs["inside"].tolist()
    /// ([0.0, 1.0, 3.0], [1.0, 3.0, 4.0], [False, True, False])
    fn trace_intervals(
        &self,
        py: Python,
        trace: &Bound<PyAny>,
        depths: &Bound<PyAny>,
    ) -> PyResult<PyTable> {
        let t = Trace {
            xyz: rows3(trace, "trace", false)?,
            depth: floats(depths, "depths")?,
        };
        let index = self.solid_index(py)?;
        let iv = py.detach(|| index.trace_intervals(&t)).map_err(to_py)?;
        let face_col = |get: fn(&wireframes_query::Interval) -> Option<u32>| {
            nullable_col(
                iv.iter().map(|i| get(i).map(i64::from)).collect(),
                Column::i64,
            )
        };
        Ok(build_table(
            iv.len(),
            [
                ("from", Column::f64(iv.iter().map(|i| i.from).collect())),
                ("to", Column::f64(iv.iter().map(|i| i.to).collect())),
                (
                    "inside",
                    Column::bool(iv.iter().map(|i| i.inside).collect()),
                ),
                ("entry_face", face_col(|i| i.entry_face)),
                ("exit_face", face_col(|i| i.exit_face)),
            ],
        )?
        .into())
    }

    /// Batch ``trace_intervals`` for a ``drillholes`` protocol object: runs all
    /// holes inside one GIL-free call and builds one ``Table`` directly.
    fn _trace_intervals_batch(
        &self,
        py: Python,
        coords: &Bound<PyAny>,
        depths: &Bound<PyAny>,
        offsets: &Bound<PyAny>,
    ) -> PyResult<PyTable> {
        let coords = rows3(coords, "path_coords", false)?;
        let depths = floats(depths, "path_depths")?;
        let offsets = u32s(offsets, "path_offsets")?;
        if offsets.is_empty()
            || offsets[0] != 0
            || *offsets.last().expect("non-empty") as usize != coords.len()
            || coords.len() != depths.len()
        {
            return Err(invalid(
                "path_offsets do not match path_coords and path_depths",
            ));
        }
        let n_holes = offsets.len() - 1;
        if n_holes == 0 {
            return Ok(build_table(
                0,
                [
                    ("from", Column::f64(vec![])),
                    ("to", Column::f64(vec![])),
                    ("inside", Column::bool(vec![])),
                    ("entry_face", Column::i64(vec![])),
                    ("exit_face", Column::i64(vec![])),
                    ("hole_index", Column::i64(vec![])),
                ],
            )?
            .into());
        }
        let index = self.solid_index(py)?;
        let table: Table = py
            .detach(|| -> wireframes_core::Result<Table> {
                let n_threads = if n_holes >= 8 {
                    std::thread::available_parallelism()
                        .map_or(1, |n| n.get())
                        .min(n_holes / 4)
                        .max(1)
                } else {
                    1
                };
                let per_hole: Vec<Vec<Interval>> = if n_threads > 1 {
                    let next = AtomicUsize::new(0);
                    let chunks: Vec<Vec<(usize, wireframes_core::Result<Vec<Interval>>)>> =
                        std::thread::scope(|s| {
                            let handles: Vec<_> = (0..n_threads)
                                .map(|_| {
                                    s.spawn(|| {
                                        let mut local = Vec::new();
                                        loop {
                                            let h = next.fetch_add(1, Ordering::Relaxed);
                                            if h >= n_holes {
                                                break;
                                            }
                                            let a = offsets[h] as usize;
                                            let b = offsets[h + 1] as usize;
                                            let t = Trace {
                                                xyz: coords[a..b].to_vec(),
                                                depth: depths[a..b].to_vec(),
                                            };
                                            local.push((h, index.trace_intervals(&t)));
                                        }
                                        local
                                    })
                                })
                                .collect();
                            handles
                                .into_iter()
                                .map(|h| h.join().expect("worker panicked"))
                                .collect()
                        });
                    let mut ordered: Vec<Option<wireframes_core::Result<Vec<Interval>>>> =
                        (0..n_holes).map(|_| None).collect();
                    for chunk in chunks {
                        for (h, res) in chunk {
                            ordered[h] = Some(res);
                        }
                    }
                    let mut out = Vec::with_capacity(n_holes);
                    for slot in ordered {
                        out.push(slot.expect("every hole processed")?);
                    }
                    out
                } else {
                    let mut out = Vec::with_capacity(n_holes);
                    for h in 0..n_holes {
                        let a = offsets[h] as usize;
                        let b = offsets[h + 1] as usize;
                        let t = Trace {
                            xyz: coords[a..b].to_vec(),
                            depth: depths[a..b].to_vec(),
                        };
                        out.push(index.trace_intervals(&t)?);
                    }
                    out
                };

                let total: usize = per_hole.iter().map(Vec::len).sum();
                let mut from_v = Vec::with_capacity(total);
                let mut to_v = Vec::with_capacity(total);
                let mut inside_v = Vec::with_capacity(total);
                let mut entry_v = Vec::with_capacity(total);
                let mut entry_valid = Vec::with_capacity(total);
                let mut exit_v = Vec::with_capacity(total);
                let mut exit_valid = Vec::with_capacity(total);
                let mut hole_v = Vec::with_capacity(total);
                let mut entry_has_null = false;
                let mut exit_has_null = false;

                for (h, ivs) in per_hole.into_iter().enumerate() {
                    let hi = h as i64;
                    for iv in ivs {
                        from_v.push(iv.from);
                        to_v.push(iv.to);
                        inside_v.push(iv.inside);
                        match iv.entry_face {
                            Some(f) => {
                                entry_v.push(i64::from(f));
                                entry_valid.push(true);
                            }
                            None => {
                                entry_v.push(0);
                                entry_valid.push(false);
                                entry_has_null = true;
                            }
                        }
                        match iv.exit_face {
                            Some(f) => {
                                exit_v.push(i64::from(f));
                                exit_valid.push(true);
                            }
                            None => {
                                exit_v.push(0);
                                exit_valid.push(false);
                                exit_has_null = true;
                            }
                        }
                        hole_v.push(hi);
                    }
                }

                let entry_col = if entry_has_null {
                    Column::i64(entry_v).with_valid(entry_valid)?
                } else {
                    Column::i64(entry_v)
                };
                let exit_col = if exit_has_null {
                    Column::i64(exit_v).with_valid(exit_valid)?
                } else {
                    Column::i64(exit_v)
                };
                build_table_core(
                    total,
                    [
                        ("from", Column::f64(from_v)),
                        ("to", Column::f64(to_v)),
                        ("inside", Column::bool(inside_v)),
                        ("entry_face", entry_col),
                        ("exit_face", exit_col),
                        ("hole_index", Column::i64(hole_v)),
                    ],
                )
            })
            .map_err(to_py)?;
        Ok(table.into())
    }

    /// Fraction of each block's volume inside the solid, by exact
    /// clamped-column integration (no sampling).
    ///
    /// Parameters
    /// ----------
    /// centroids : array_like, PointSet or Mesh
    ///     ``(n, 3)`` block centres.
    /// size : array_like
    ///     Block size along its three axes, positive.
    /// rotation : array_like, optional
    ///     ``(3, 3)`` matrix whose columns are the block axes in world
    ///     coordinates (orthonormal, determinant +1); None is axis-aligned.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Values in ``[0, 1]``. Over blocks that cover the solid, fraction
    ///     times block volume sums to the solid volume.
    ///
    /// Raises
    /// ------
    /// InvalidMesh
    ///     When the mesh is not a solid; ``report`` holds the validation.
    /// InvalidInput
    ///     When ``size`` is not three positive finite values or ``rotation``
    ///     is not a rotation matrix.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.block_fraction([[2, 1, 1], [1, 1, 1]], [1, 1, 1]).tolist()
    /// [0.5, 1.0]
    #[pyo3(signature = (centroids, size, *, rotation=None))]
    fn block_fraction<'py>(
        &self,
        py: Python<'py>,
        centroids: &Bound<PyAny>,
        size: &Bound<PyAny>,
        rotation: Option<&Bound<PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let blocks = Blocks {
            centroids: points_arg(centroids, "centroids", false)?.into_owned(),
            size: vec3(size, "size")?,
            rotation: rotation.map(|r| matrix::<3>(r, "rotation")).transpose()?,
        };
        let index = self.solid_index(py)?;
        Ok(array1(
            py,
            py.detach(|| index.block_fraction(&blocks)).map_err(to_py)?,
        ))
    }
}
