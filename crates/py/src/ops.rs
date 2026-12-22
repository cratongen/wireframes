use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use wireframes_core::Column;
use wireframes_ops::{HoleFill, RepairAction, RepairOptions, RepairReport, ThicknessMode};

use crate::containers::{
    PyMesh, PyTable, array_n, array_n_from_iter, array1, build_table, detach_into, floats,
    impl_from, plan_arg, py_getters, vec3,
};
use crate::errors::{invalid, to_py};
use crate::query::finite_points;
use crate::validate::{nullable_col, summary_dict};

/// What ``Mesh.repair`` changed, step by step, and how input vertices and
/// faces map to the output.
#[pyclass(name = "RepairReport", module = "wireframes", frozen)]
pub(crate) struct PyRepairReport {
    pub(crate) inner: RepairReport,
}

impl_from!(RepairReport => PyRepairReport);

const ACTIONS: [&str; 6] = [
    "vertex_merged",
    "vertex_split",
    "vertex_removed",
    "face_removed",
    "face_flipped",
    "face_added",
];

fn action_index(a: &RepairAction) -> usize {
    match a {
        RepairAction::VertexMerged { .. } => 0,
        RepairAction::VertexSplit { .. } => 1,
        RepairAction::VertexRemoved { .. } => 2,
        RepairAction::FaceRemoved { .. } => 3,
        RepairAction::FaceFlipped { .. } => 4,
        RepairAction::FaceAdded { .. } => 5,
    }
}

fn index_map<'py>(py: Python<'py>, map: &[Option<u32>]) -> Bound<'py, PyArray1<i64>> {
    array1(py, map.iter().map(|m| m.map_or(-1, i64::from)).collect())
}

impl PyRepairReport {
    fn action_counts(&self) -> [(&'static str, usize); 6] {
        let mut counts = [0usize; 6];
        for a in &self.inner.actions {
            counts[action_index(a)] += 1;
        }
        std::array::from_fn(|i| (ACTIONS[i], counts[i]))
    }
}

py_getters!(PyRepairReport;
    /// Boundary loops left open.
    holes_left -> usize : |self| self.inner.holes_left;
);
py_getters!(PyRepairReport; <'py>;
    /// Output vertex of each input vertex, -1 when removed.
    vertex_map -> Bound<'py, PyArray1<i64>> : |self, py| index_map(py, &self.inner.vertex_map);
    /// Output face of each input face, -1 when removed.
    face_map -> Bound<'py, PyArray1<i64>> : |self, py| index_map(py, &self.inner.face_map);
    /// Validation summary of the input.
    before -> PyResult<Bound<'py, PyDict>> : |self, py| summary_dict(py, &self.inner.before);
    /// Validation summary of the output.
    after -> PyResult<Bound<'py, PyDict>> : |self, py| summary_dict(py, &self.inner.after);
    /// Number of actions of each kind.
    summary -> PyResult<Bound<'py, PyDict>> : |self, py| {
        let d = PyDict::new(py);
        for (name, n) in self.action_counts() {
            d.set_item(name, n)?;
        }
        Ok(d)
    };
);

#[pymethods]
impl PyRepairReport {
    /// One row per change in step order (weld, degenerate, duplicate, unused,
    /// orient, fill): ``action``, ``vertex``, ``face``, ``other`` (the vertex
    /// merged into, the output copy of a split vertex, or the hole of an
    /// added face) and ``reason`` (the problem
    /// kind of a removed face).
    #[getter]
    fn actions(&self) -> PyResult<PyTable> {
        let a = &self.inner.actions;
        let (mut vertex, mut face, mut other, mut reason) = (vec![], vec![], vec![], vec![]);
        for act in a {
            let (v, f, o, r) = match act {
                RepairAction::VertexMerged { vertex, into } => {
                    (Some(*vertex), None, Some(*into), None)
                }
                RepairAction::VertexSplit { vertex, copy } => {
                    (Some(*vertex), None, Some(*copy), None)
                }
                RepairAction::VertexRemoved { vertex } => (Some(*vertex), None, None, None),
                RepairAction::FaceRemoved { face, reason } => {
                    (None, Some(*face), None, Some(reason.name().to_string()))
                }
                RepairAction::FaceFlipped { face } => (None, Some(*face), None, None),
                RepairAction::FaceAdded { face, hole } => (None, Some(*face), Some(*hole), None),
            };
            vertex.push(v.map(i64::from));
            face.push(f.map(i64::from));
            other.push(o.map(i64::from));
            reason.push(r);
        }
        Ok(build_table(
            a.len(),
            [
                (
                    "action",
                    Column::utf8(
                        a.iter()
                            .map(|x| ACTIONS[action_index(x)].to_string())
                            .collect(),
                    ),
                ),
                ("vertex", nullable_col(vertex, Column::i64)),
                ("face", nullable_col(face, Column::i64)),
                ("other", nullable_col(other, Column::i64)),
                ("reason", nullable_col(reason, Column::utf8)),
            ],
        )?
        .into())
    }

    fn __len__(&self) -> usize {
        self.inner.actions.len()
    }

    fn __repr__(&self) -> String {
        let counts: Vec<String> = self
            .action_counts()
            .into_iter()
            .map(|(name, n)| format!("{name}={n}"))
            .collect();
        format!(
            "RepairReport({}, holes_left={})",
            counts.join(", "),
            self.inner.holes_left
        )
    }
}

fn hole_fill(name: Option<&str>) -> PyResult<Option<HoleFill>> {
    match name {
        None => Ok(None),
        Some("fan") => Ok(Some(HoleFill::Fan)),
        Some("min_area") => Ok(Some(HoleFill::MinArea)),
        Some(other) => Err(invalid(format!(
            "fill_holes must be \"fan\", \"min_area\" or None, not {other:?}"
        ))),
    }
}

py_getters!(PyMesh; <'py>;
    /// Total triangle area.
    area -> f64 : |self, py| py.detach(|| wireframes_ops::area(&self.inner));
    /// Signed enclosed volume, positive for an outward solid.
    ///
    /// Self-intersections are not checked: shells that overlap count the
    /// overlap twice, so check ``is_solid`` before reporting a volume.
    ///
    /// Raises
    /// ------
    /// InvalidMesh
    ///     When the mesh is not closed and consistently wound.
    volume -> PyResult<f64> : |self, py| py.detach(|| wireframes_ops::volume(&self.inner)).map_err(to_py);
    /// Volume centroid, under the same rule as ``volume``.
    centroid -> PyResult<Bound<'py, PyArray1<f64>>> : |self, py| {
        let c = py.detach(|| wireframes_ops::centroid(&self.inner)).map_err(to_py)?;
        Ok(array1(py, c.to_vec()))
    };
    /// Area of each triangle.
    face_areas -> Bound<'py, PyArray1<f64>> : |self, py| {
        array1(py, py.detach(|| wireframes_ops::face_areas(&self.inner)))
    };
    /// ``(m, 3)`` unit normal of each triangle, zero for degenerate ones.
    face_normals -> Bound<'py, PyArray2<f64>> : |self, py| {
        array_n(py, &py.detach(|| wireframes_ops::face_normals(&self.inner)))
    };
    /// ``(m, 3)`` centroid of each triangle.
    face_centroids -> Bound<'py, PyArray2<f64>> : |self, py| {
        array_n(py, &py.detach(|| wireframes_ops::face_centroids(&self.inner)))
    };
    /// ``(n, 3)`` angle-weighted unit normal of each vertex, zero for isolated ones.
    vertex_normals -> Bound<'py, PyArray2<f64>> : |self, py| {
        array_n(py, &py.detach(|| wireframes_ops::vertex_normals(&self.inner)))
    };
    /// ``(m, 2)`` dip (0 to 90 degrees) and dip direction (0 to 360 degrees
    /// clockwise from +y) of each triangle; NaN dip direction when horizontal.
    dip -> Bound<'py, PyArray2<f64>> : |self, py| {
        let d = py.detach(|| wireframes_ops::dip(&self.inner));
        array_n_from_iter(py, d.len(), d.into_iter().map(|(a, b)| [a, b]))
    };
);

#[pymethods]
impl PyMesh {
    /// A copy with the affine transform `matrix` applied; faces flip when its
    /// determinant is negative, so a solid stays outward.
    ///
    /// Parameters
    /// ----------
    /// matrix : array_like
    ///     ``(4, 4)`` row-major matrix applied to column vectors.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.transform(np.diag([2.0, 2.0, 2.0, 1.0])).volume
    /// 64.0
    fn transform(&self, py: Python, matrix: &Bound<PyAny>) -> PyResult<PyMesh> {
        let m = crate::containers::matrix::<4>(matrix, "matrix")?;
        detach_into!(py, wireframes_ops::transform(&self.inner, m))
    }

    /// A copy moved by `offset`.
    ///
    /// Parameters
    /// ----------
    /// offset : array_like
    ///     ``(3,)`` displacement.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.translate([100, 0, 0]).bounds
    /// ([100.0, 0.0, 0.0], [102.0, 2.0, 2.0])
    fn translate(&self, py: Python, offset: &Bound<PyAny>) -> PyResult<PyMesh> {
        let d = vec3(offset, "offset")?;
        detach_into!(py, wireframes_ops::translate(&self.inner, d))
    }

    /// A copy with every triangle wound the other way.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.flip().validate().summary["inward_shells"]
    /// 1
    fn flip(&self, py: Python) -> PyMesh {
        py.detach(|| wireframes_ops::flip(&self.inner)).into()
    }

    /// A copy with coordinates rescaled to `unit`.
    ///
    /// Parameters
    /// ----------
    /// unit : str
    ///     Target unit, such as ``"m"``, ``"ft"`` or ``"km"``.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     When the mesh declares no length unit, or `unit` is unknown.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [1, 1, 1], length_unit="m")
    /// >>> cm = m.to_length_unit("cm")
    /// >>> cm.length_unit, cm.bounds[1]
    /// ('cm', [100.0, 100.0, 100.0])
    fn to_length_unit(&self, py: Python, unit: &str) -> PyResult<PyMesh> {
        detach_into!(py, wireframes_ops::to_length_unit(&self.inner, unit))
    }

    /// A repaired copy and the report of every change made.
    ///
    /// Steps run in order: weld, remove degenerate faces, remove duplicate
    /// faces, remove unused vertices, orient, fill holes. The input is not
    /// modified. Self-intersections and coplanar overlaps are never repaired,
    /// and no vertex moves except by welding. Repairing the output again
    /// changes nothing.
    ///
    /// Parameters
    /// ----------
    /// weld : float or None
    ///     Merge vertices within this distance (transitively), keeping the
    ///     earliest vertex of each group and its attributes; 0 merges equal
    ///     coordinates, None skips welding. Closed shells that touch along an
    ///     edge or at a vertex keep their own vertices there: a vertex they
    ///     share is split (``vertex_split`` actions).
    /// weld_touching_shells : bool
    ///     Also merge the vertices where closed shells touch, so the shells
    ///     share them by index.
    /// remove_degenerate, remove_duplicate_faces, remove_unused_vertices : bool
    ///     Which removals run.
    /// orient : bool
    ///     Make winding consistent and outward by nesting parity.
    /// fill_holes : {"fan", "min_area"} or None
    ///     Close boundary loops: ``"fan"`` from the first vertex of each loop,
    ///     ``"min_area"`` by the triangulation of least area. Added faces go
    ///     last, with null face columns. None leaves holes open and counts
    ///     them in ``holes_left``.
    ///
    /// Returns
    /// -------
    /// tuple of (Mesh, RepairReport)
    ///     The repaired copy, and every change with ``vertex_map`` and
    ///     ``face_map`` from input to output.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     When `weld` is negative or not finite, or `fill_holes` is unknown.
    ///
    /// Examples
    /// --------
    /// >>> topography = wf.datasets.topography(n=20)
    /// >>> closed, report = topography.repair(fill_holes="fan")
    /// >>> topography.validate().summary["boundary_edges"] > 0, closed.validate().summary["boundary_edges"]
    /// (True, 0)
    #[pyo3(signature = (*, weld=Some(0.0), remove_degenerate=true, remove_duplicate_faces=true, remove_unused_vertices=true, orient=true, fill_holes=None, weld_touching_shells=false))]
    #[allow(clippy::too_many_arguments)]
    fn repair(
        &self,
        py: Python,
        weld: Option<f64>,
        remove_degenerate: bool,
        remove_duplicate_faces: bool,
        remove_unused_vertices: bool,
        orient: bool,
        fill_holes: Option<&str>,
        weld_touching_shells: bool,
    ) -> PyResult<(PyMesh, PyRepairReport)> {
        let opts = RepairOptions {
            weld,
            remove_degenerate,
            remove_duplicate_faces,
            remove_unused_vertices,
            orient,
            fill_holes: hole_fill(fill_holes)?,
            weld_touching_shells,
        };
        let (mesh, report) = py
            .detach(|| wireframes_ops::repair(&self.inner, &opts))
            .map_err(to_py)?;
        Ok((mesh.into(), report.into()))
    }

    /// One mesh per edge-connected component, in order of first face; shells
    /// that touch along an edge or at a vertex are separate components.
    ///
    /// Examples
    /// --------
    /// >>> a, b = wf.datasets.box([0, 0, 0], [2, 2, 2]), wf.datasets.box([5, 0, 0], [6, 1, 1])
    /// >>> [c.volume for c in wf.concat([a, b]).components()]
    /// [8.0, 1.0]
    fn components(&self, py: Python) -> PyResult<Vec<PyMesh>> {
        let parts = py
            .detach(|| wireframes_ops::components(&self.inner))
            .map_err(to_py)?;
        Ok(parts.into_iter().map(PyMesh::from).collect())
    }

    /// Edge-connected component of each triangle, numbered by first face.
    ///
    /// Examples
    /// --------
    /// >>> a, b = wf.datasets.box([0, 0, 0], [2, 2, 2]), wf.datasets.box([5, 0, 0], [6, 1, 1])
    /// >>> np.bincount(wf.concat([a, b]).component_labels()).tolist()
    /// [12, 12]
    fn component_labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let labels = py.detach(|| {
            wireframes_ops::component_labels(&self.inner)
                .into_iter()
                .map(i64::from)
                .collect()
        });
        array1(py, labels)
    }

    /// Solid volume between consecutive elevations, by exact clamped-column
    /// integration.
    ///
    /// Parameters
    /// ----------
    /// edges : array_like
    ///     Strictly increasing elevations, at least 2.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``len(edges) - 1`` volumes; value ``i`` covers ``edges[i] <= z < edges[i + 1]``.
    ///     When the edges span the solid, the values add up to ``volume``. A
    ///     slab the solid does not reach can come out as a rounding residue
    ///     of either sign instead of 0.
    ///
    /// Raises
    /// ------
    /// InvalidMesh
    ///     When the mesh is not closed and consistently wound.
    ///
    /// Examples
    /// --------
    /// >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    /// >>> m.volume_by_elevation([0.0, 0.5, 2.0]).tolist()
    /// [2.0, 6.0]
    fn volume_by_elevation<'py>(
        &self,
        py: Python<'py>,
        edges: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let e = floats(edges, "edges")?;
        Ok(array1(
            py,
            py.detach(|| wireframes_ops::volume_by_elevation(&self.inner, &e))
                .map_err(to_py)?,
        ))
    }

    /// Highest surface elevation above each point, NaN where no face covers it.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 2)`` or ``(n, 3)``; z is ignored.
    ///
    /// Examples
    /// --------
    /// >>> s = wf.dtm([[0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]])
    /// >>> s.surface_z([[5, 5], [20, 20]]).tolist()
    /// [10.0, nan]
    fn surface_z<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xy = plan_arg(points, "points")?;
        Ok(array1(
            py,
            py.detach(|| wireframes_ops::surface_z(&self.inner, &xy)),
        ))
    }

    /// Point elevation minus ``surface_z``: positive above the surface.
    ///
    /// Parameters
    /// ----------
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 3)`` points.
    ///
    /// Examples
    /// --------
    /// >>> s = wf.dtm([[0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]])
    /// >>> s.vertical_distance([[5, 5, 12], [5, 5, 7]]).tolist()
    /// [2.0, -3.0]
    fn vertical_distance<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = finite_points(points, "points", false)?;
        Ok(array1(
            py,
            py.detach(|| wireframes_ops::vertical_distance(&self.inner, &p)),
        ))
    }

    /// Thickness between this surface (top) and `bottom` at each point.
    ///
    /// Parameters
    /// ----------
    /// bottom : Mesh
    ///     Lower surface.
    /// points : array_like, PointSet or Mesh
    ///     ``(n, 2)`` or ``(n, 3)``; z is ignored.
    /// mode : {"vertical", "normal"}
    ///     ``vertical`` is the elevation difference; ``normal`` the distance
    ///     from the top point to the closest point of `bottom`, signed like
    ///     ``vertical``.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Negative where the surfaces cross, NaN where either is missing.
    ///
    /// Examples
    /// --------
    /// >>> s = wf.dtm([[0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]])
    /// >>> bottom = s.translate([0, 0, -6])
    /// >>> s.thickness(bottom, [[5, 5]]).tolist()
    /// [6.0]
    #[pyo3(signature = (bottom, points, *, mode="vertical"))]
    fn thickness<'py>(
        &self,
        py: Python<'py>,
        bottom: PyRef<PyMesh>,
        points: &Bound<PyAny>,
        mode: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mode = match mode {
            "vertical" => ThicknessMode::Vertical,
            "normal" => ThicknessMode::Normal,
            _ => {
                return Err(invalid(format!(
                    "mode must be \"vertical\" or \"normal\", not {mode:?}"
                )));
            }
        };
        let (xy, bottom) = (plan_arg(points, "points")?, &bottom.inner);
        Ok(array1(
            py,
            py.detach(|| wireframes_ops::thickness(&self.inner, bottom, &xy, mode))
                .map_err(to_py)?,
        ))
    }
}

pub(crate) fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyRepairReport>()?;
    Ok(())
}
