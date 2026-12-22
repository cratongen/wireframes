"""Randomized property-based regression tests for historical bug fixes.

Each test exercises a fixed bug across seeded randomized inputs using a
deterministic ``numpy.random.Generator`` runner with zero extra dependencies.
"""

from __future__ import annotations

import re
import struct
import warnings

import numpy as np
import pytest
import wireframes as wf
from conftest import close

LOCATED = re.compile(r":\d+: |byte \d+")
INFO_SUMMARY_KEYS = frozenset(
    {
        "shells",
        "unused_vertices",
        "touching_shell_edges",
        "touching_shell_vertices",
        "is_closed",
        "is_solid",
    }
)


def run_property(check, *, trials: int = 40, seed: int = 20260417):
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        try:
            check(rng)
        except Exception as exc:
            raise AssertionError(f"property failed on trial {trial} (seed={seed})") from exc


def _random_box(rng: np.random.Generator, *, scale: float = 10.0, offset: np.ndarray | None = None):
    lo = rng.uniform(-scale, scale, 3)
    if offset is not None:
        lo = lo + offset
    size = rng.uniform(0.5, 4.0, 3)
    return wf.datasets.box(lo, lo + size), lo, lo + size


def _rotation_matrix_4x4(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    rot = np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return rot


def _dxf_group(code: int, value: object) -> str:
    return f"{code:>3}\r\n{value}\r\n"


def _dxf_wrap(entities: str) -> str:
    return (
        _dxf_group(0, "SECTION")
        + _dxf_group(2, "ENTITIES")
        + entities
        + _dxf_group(0, "ENDSEC")
        + _dxf_group(0, "EOF")
    )


def _dxf_3dface(pts: np.ndarray, tri: tuple[int, int, int], *, layer: str, extra: str = "") -> str:
    corners = [pts[tri[0]], pts[tri[1]], pts[tri[2]], pts[tri[2]]]
    coords = "".join(
        _dxf_group(10 + j + 10 * ax, repr(float(corners[j][ax]))) for j in range(4) for ax in range(3)
    )
    return _dxf_group(0, "3DFACE") + _dxf_group(8, layer) + extra + coords


def _dxf_subd_mesh(pts: np.ndarray, tris: np.ndarray, *, level: int) -> str:
    out = (
        _dxf_group(0, "MESH")
        + _dxf_group(8, "FAULT")
        + _dxf_group(71, 2)
        + _dxf_group(72, 0)
        + _dxf_group(91, level)
        + _dxf_group(92, len(pts))
    )
    out += "".join(
        _dxf_group(10, repr(float(p[0])))
        + _dxf_group(20, repr(float(p[1])))
        + _dxf_group(30, repr(float(p[2])))
        for p in pts
    )
    out += _dxf_group(93, 4 * len(tris))
    out += "".join(_dxf_group(90, 3) + "".join(_dxf_group(90, int(i)) for i in tri) for tri in tris)
    return out + _dxf_group(94, 0) + _dxf_group(95, 0) + _dxf_group(90, 0)


# Commit 30422e9: fix(py): refuse fractional and boolean triangle indices
# Mesh previously cast any triangle array to int64, silently truncating fractional floats
# and turning booleans into 0/1 indices; only integer dtypes and whole-number floats are valid.
def test_prop_mesh_refuses_fractional_and_boolean_triangles():
    """Verify Mesh accepts integer and whole-float triangles and refuses fractional, non-finite, bool, and string ones (30422e9)."""
    int_dtypes = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)
    float_dtypes = (np.float32, np.float64)

    def check(rng: np.random.Generator):
        n_v = int(rng.integers(4, 15))
        n_f = int(rng.integers(1, 10))
        verts = rng.uniform(-100.0, 100.0, (n_v, 3))
        tris = rng.integers(0, n_v, (n_f, 3), dtype=np.int64)

        int_dt = int_dtypes[int(rng.integers(0, len(int_dtypes)))]
        tri_int = tris.astype(int_dt)
        if bool(rng.integers(0, 2)):
            tri_int = np.asfortranarray(tri_int)
        mesh_int = wf.Mesh(verts, tri_int)
        assert mesh_int.triangles.dtype == np.int64
        assert np.array_equal(mesh_int.triangles, tris)

        flt_dt = float_dtypes[int(rng.integers(0, len(float_dtypes)))]
        mesh_whole = wf.Mesh(verts, tris.astype(flt_dt))
        assert mesh_whole.triangles.dtype == np.int64
        assert np.array_equal(mesh_whole.triangles, tris)

        frac = tris.astype(flt_dt)
        r, c = int(rng.integers(0, n_f)), int(rng.integers(0, 3))
        frac[r, c] = flt_dt(float(frac[r, c]) + float(rng.uniform(0.1, 0.9)))
        with pytest.raises(wf.InvalidInput, match="triangles must"):
            wf.Mesh(verts, frac)

        nonfinite = tris.astype(np.float64)
        bad_val = (np.nan, np.inf, -np.inf)[int(rng.integers(0, 3))]
        nonfinite[int(rng.integers(0, n_f)), int(rng.integers(0, 3))] = bad_val
        with pytest.raises(wf.InvalidInput, match="triangles must"):
            wf.Mesh(verts, nonfinite)

        bool_tris = rng.integers(0, 2, (n_f, 3)).astype(np.bool_)
        with pytest.raises(wf.InvalidInput, match="triangles must"):
            wf.Mesh(verts, bool_tris)

        str_tris = tris.astype(str)
        with pytest.raises(wf.InvalidInput, match="triangles must"):
            wf.Mesh(verts, str_tris)

    run_property(check, trials=64, seed=20260417)


# Commit 50c8d55: fix(py): make arrays copied from immutable containers read-only
# Arrays returned from Mesh, PointSet, Polylines, and Table are fresh copies of immutable state;
# previously writes like `m.z[:] += 10` were silently lost instead of raising ValueError.
def test_prop_immutable_container_arrays_are_readonly():
    """Verify arrays returned by Mesh, PointSet, Polylines, and Table are read-only and refuse mutation (50c8d55)."""

    def check(rng: np.random.Generator):
        box, _, _ = _random_box(rng)
        vf = rng.uniform(-10.0, 10.0, box.n_vertices)
        vi = rng.integers(-50, 50, box.n_vertices, dtype=np.int64)
        ff = rng.uniform(0.0, 5.0, box.n_faces)
        fs = [f"r{int(rng.integers(0, 4))}" if rng.random() > 0.2 else None for _ in range(box.n_faces)]
        mesh = (
            box.with_vertex_column("vf", vf)
            .with_vertex_column("vi", vi)
            .with_face_column("ff", ff)
            .with_face_column("fs", fs)
        )

        n_pts = int(rng.integers(3, 12))
        pts_xyz = rng.uniform(-50.0, 50.0, (n_pts, 3))
        pts_f = rng.uniform(0.0, 1.0, n_pts)
        pts_i = rng.integers(0, 100, n_pts, dtype=np.int64)
        pts = wf.PointSet(pts_xyz, {"pf": pts_f, "pi": pts_i})

        n_parts = int(rng.integers(2, 5))
        parts = [rng.uniform(-20.0, 20.0, (int(rng.integers(3, 6)), 3)) for _ in range(n_parts)]
        closed_flags = [bool(rng.integers(0, 2)) for _ in range(n_parts)]
        total_v = sum(len(p) for p in parts)
        pl = wf.Polylines(
            parts,
            closed=closed_flags,
            attributes={"fc": [f"f{i}" for i in range(n_parts)]},
            vertex_attributes={"vc": rng.uniform(0.0, 10.0, total_v)},
        )

        n_rows = int(rng.integers(3, 10))
        tbl = wf.Table(
            {
                "f": [float(rng.normal()) if rng.random() > 0.2 else np.nan for _ in range(n_rows)],
                "i": [int(rng.integers(-10, 10)) if rng.random() > 0.2 else None for _ in range(n_rows)],
                "b": [bool(rng.integers(0, 2)) if rng.random() > 0.2 else None for _ in range(n_rows)],
                "s": [f"s{k}" if rng.random() > 0.2 else None for k in range(n_rows)],
            }
        )

        arrays = [
            mesh.coords,
            mesh.x,
            mesh.y,
            mesh.z,
            mesh.triangles,
            mesh["vf"],
            mesh["vi"],
            mesh["ff"],
            mesh["fs"],
            mesh.vertex_attributes["vf"],
            mesh.face_attributes["ff"],
            pts.coords,
            pts.x,
            pts.y,
            pts.z,
            pts["pf"],
            pts["pi"],
            pts.attributes["pf"],
            pl.coords,
            pl.x,
            pl.y,
            pl.z,
            pl.closed,
            pl.feature,
            *pl.parts,
            pl["fc"],
            pl["vc"],
            *(tbl[name] for name in tbl.column_names),
            *(tbl.column(name) for name in tbl.column_names),
        ]

        for arr in arrays:
            assert arr.flags.writeable is False
            idx = int(rng.integers(0, arr.size))
            with pytest.raises(ValueError, match="read-only"):
                arr.flat[idx] = arr.flat[idx]

        # Copying restores writeability and moving vertices leaves the original untouched.
        orig_coords = mesh.coords.copy()
        shifted = mesh.coords.copy()
        assert shifted.flags.writeable is True
        delta = rng.uniform(1.0, 5.0, 3)
        shifted += delta
        moved = mesh.with_vertices(shifted)
        assert np.array_equal(mesh.coords, orig_coords)
        assert np.allclose(moved.coords, orig_coords + delta)

    run_property(check, trials=40, seed=20260418)


# Commit 59e66bc: fix(py): warn when binary stl rounds coordinates to float32
# Binary STL stores float32 vertices; writing UTM or non-f32-exact coordinates previously moved
# vertices silently. wf.write now warns iff float32 conversion changes at least one vertex.
def test_prop_binary_stl_warns_iff_float32_moves_vertex(tmp_path):
    """Verify binary STL warns iff float32 quantization moves at least one vertex, and ASCII STL never warns (59e66bc)."""
    counter = [0]

    def check(rng: np.random.Generator):
        idx = counter[0]
        counter[0] += 1

        # Exact float32 coordinates: integers plus binary fractions (k / 8).
        lo = (rng.integers(-200, 200, 3) + rng.integers(0, 8, 3) / 8.0).astype(np.float64)
        size = (rng.integers(1, 20, 3) + rng.integers(1, 8, 3) / 8.0).astype(np.float64)
        exact = wf.datasets.box(lo, lo + size)
        assert np.array_equal(exact.coords.astype(np.float32).astype(np.float64), exact.coords)

        exact_path = tmp_path / f"exact_{idx}.stl"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wf.write(exact_path, exact, ascii=False)

        # Construct a mesh where a random non-empty subset (or all via UTM shift) moves under float32.
        if bool(rng.integers(0, 2)):
            utm_shift = rng.uniform(5e5, 8e6, 3) + rng.uniform(0.05, 0.95, 3)
            moved_mesh = exact.translate(utm_shift)
        else:
            coords = exact.coords.copy()
            n_pick = int(rng.integers(1, exact.n_vertices + 1))
            chosen = rng.choice(exact.n_vertices, size=n_pick, replace=False)
            for v in chosen:
                ax = int(rng.integers(0, 3))
                coords[v, ax] += float(rng.uniform(0.01, 0.4)) / 3.0
            moved_mesh = exact.with_vertices(coords)

        moved_count = int(
            np.any(moved_mesh.coords.astype(np.float32).astype(np.float64) != moved_mesh.coords, axis=1).sum()
        )
        assert moved_count > 0

        bin_path = tmp_path / f"moved_bin_{idx}.stl"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wf.write(bin_path, moved_mesh, ascii=False)
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        msg = str(user_warnings[0].message)
        assert f"{moved_count} of {moved_mesh.n_vertices} vertices moved" in msg
        assert "ascii=True" in msg

        ascii_path = tmp_path / f"moved_ascii_{idx}.stl"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wf.write(ascii_path, moved_mesh, ascii=True)

    run_property(check, trials=32, seed=20260419)


# Commit 32b4ef5: fix(py): print crs and length_unit plainly in Mesh repr
# Mesh.__repr__ previously formatted Option<String> with Debug ({:?}), printing `crs Some("...")`
# instead of printing the CRS and length_unit strings plainly (or `None`).
def test_prop_mesh_repr_prints_crs_and_length_unit_plainly():
    """Verify Mesh.__repr__ prints crs and length_unit plainly without Rust Some(...) wrappers (32b4ef5)."""
    unit_choices = (None, "m", "ft", "mm", "cm", "km")

    def check(rng: np.random.Generator):
        n_v = int(rng.integers(3, 10))
        n_f = int(rng.integers(0, 8))
        verts = rng.uniform(-10.0, 10.0, (n_v, 3))
        tris = rng.integers(0, n_v, (n_f, 3), dtype=np.int64)

        crs_kind = int(rng.integers(0, 4))
        if crs_kind == 0:
            crs = None
        elif crs_kind == 1:
            crs = f"EPSG:{int(rng.integers(2000, 33000))}"
        elif crs_kind == 2:
            crs = f"LOCAL_{int(rng.integers(1, 999))}"
        else:
            crs = f"SIRGAS 2000 / UTM {int(rng.integers(18, 26))}S"

        unit = unit_choices[int(rng.integers(0, len(unit_choices)))]
        v_attrs = {}
        f_attrs = {}
        for k in range(int(rng.integers(0, 3))):
            v_attrs[f"vcol{k}"] = rng.uniform(0.0, 1.0, n_v)
        for k in range(int(rng.integers(0, 3))):
            f_attrs[f"fcol{k}"] = rng.integers(0, 5, n_f, dtype=np.int64)

        mesh = wf.Mesh(
            verts,
            tris,
            vertex_attributes=v_attrs or None,
            face_attributes=f_attrs or None,
            crs=crs,
            length_unit=unit,
        )
        text = repr(mesh)
        expected_crs = mesh.crs if mesh.crs is not None else "None"
        expected_unit = mesh.length_unit if mesh.length_unit is not None else "None"

        assert "Some(" not in text
        assert text.startswith(f"Mesh({n_v} vertices, {n_f} triangles, ")
        assert text.endswith(f"crs {expected_crs}, length_unit {expected_unit})")
        if crs is not None:
            assert f'crs "{expected_crs}"' not in text
        if unit is not None:
            assert f'length_unit "{expected_unit}"' not in text

    run_property(check, trials=48, seed=20260420)


# Commits 0658386, 700299b:
# - 0658386: fix(plot): colour by text columns as categories and name every column
# - 700299b: fix(python): draw problem edges above the mesh and limit plan ticks
def test_prop_plot_text_categories_missing_col_problem_edges_and_ticks():
    """Verify text category shading, full missing-column lists, problem-edge zorder, and plan tick limits (0658386, 700299b)."""
    plt = pytest.importorskip("matplotlib.pyplot")
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from wireframes import plot

    vocab = ("ORE", "WASTE", "OXIDE", "SULFIDE", "FAULT", "OVERBURDEN")

    def check(rng: np.random.Generator):
        try:
            utm = np.array([700000.0, 7500000.0, 200.0]) if bool(rng.integers(0, 2)) else None
            box, _, _ = _random_box(rng, scale=50.0, offset=utm)

            # Random text face column with at least 2 distinct non-null categories and optional nulls.
            k_cats = int(rng.integers(2, 5))
            chosen_cats = [vocab[i] for i in rng.choice(len(vocab), size=k_cats, replace=False)]
            face_vals: list[str | None] = [chosen_cats[0], chosen_cats[1]]
            for _ in range(box.n_faces - 2):
                if rng.random() < 0.15:
                    face_vals.append(None)
                else:
                    face_vals.append(chosen_cats[int(rng.integers(0, k_cats))])
            rng.shuffle(face_vals)
            expected_face_cats = list(dict.fromkeys(v for v in face_vals if v is not None))

            v_num_name = f"au_{int(rng.integers(1, 50))}"
            v_txt_name = f"vrock_{int(rng.integers(1, 50))}"
            f_txt_name = f"layer_{int(rng.integers(1, 50))}"
            mesh = (
                box.with_vertex_column(v_num_name, rng.uniform(0.0, 5.0, box.n_vertices))
                .with_vertex_column(v_txt_name, [chosen_cats[i % k_cats] for i in range(box.n_vertices)])
                .with_face_column(f_txt_name, face_vals)
            )

            # 0658386: text face column shades by category with colorbar labels in first-appearance order.
            fig, ax = plot.plan(mesh, f_txt_name)
            bar = fig.axes[-1]
            assert [t.get_text() for t in bar.get_yticklabels()] == expected_face_cats

            # 700299b: plan limits ticks (nbins=5) and disables scientific offset.
            assert ax.xaxis.get_major_locator()._nbins == 5
            assert ax.yaxis.get_major_locator()._nbins == 5
            assert ax.xaxis.get_major_formatter().get_useOffset() is False
            assert ax.yaxis.get_major_formatter().get_useOffset() is False

            _, ax3 = plot.surface3d(mesh, f_txt_name)
            assert len(ax3.collections) == 1
            assert isinstance(ax3.collections[0], Poly3DCollection)

            # 0658386: text point column shades by category codes in first-appearance order.
            n_pts = int(rng.integers(4, 12))
            pt_vals: list[str | None] = [chosen_cats[0], chosen_cats[1]]
            for _ in range(n_pts - 2):
                pt_vals.append(None if rng.random() < 0.15 else chosen_cats[int(rng.integers(0, k_cats))])
            rng.shuffle(pt_vals)
            expected_pt_cats = list(dict.fromkeys(v for v in pt_vals if v is not None))
            pt_index = {c: float(i) for i, c in enumerate(expected_pt_cats)}
            expected_codes = np.array([np.nan if v is None else pt_index[v] for v in pt_vals])
            pts = wf.PointSet(rng.uniform(0.0, 20.0, (n_pts, 3)), {"cat": pt_vals})
            figp, axp = plot.plan(pts, "cat")
            assert [t.get_text() for t in figp.axes[-1].get_yticklabels()] == expected_pt_cats
            got_codes = np.asarray(axp.collections[0].get_array(), dtype=float)
            assert np.array_equal(got_codes, expected_codes, equal_nan=True)

            # 0658386: text vertex column cannot shade triangles -> InvalidInput naming the column.
            for view in (plot.plan, plot.surface3d):
                with pytest.raises(wf.InvalidInput, match=f"'{v_txt_name}' cannot shade triangles"):
                    view(mesh, v_txt_name)

            # 0658386: missing column raises MissingColumn listing BOTH vertex and face columns.
            missing = f"absent_{int(rng.integers(100, 999))}"
            for view in (plot.plan, plot.surface3d):
                with pytest.raises(wf.MissingColumn) as exc_info:
                    view(mesh, missing)
                msg = str(exc_info.value)
                assert missing in msg
                for col in mesh.column_names:
                    assert col in msg

            # 700299b: problem edges are drawn above the mesh with computed_zorder disabled.
            drop = rng.choice(mesh.n_faces, size=int(rng.integers(1, 4)), replace=False)
            keep = np.ones(mesh.n_faces, dtype=bool)
            keep[drop] = False
            holed = mesh.filter_faces(keep)
            _, ax_prob = plot.surface3d(holed, problems=holed.validate())
            assert ax_prob.computed_zorder is False
            polys = [c for c in ax_prob.collections if isinstance(c, Poly3DCollection)]
            lines = [c for c in ax_prob.collections if isinstance(c, Line3DCollection)]
            assert len(polys) == 1 and len(lines) == 1
            assert lines[0].get_zorder() > polys[0].get_zorder()
        finally:
            plt.close("all")

    run_property(check, trials=12, seed=20260421)


# Commit 956b3b7: fix(core): say what is wrong with an invalid mesh and how to fix it
# InvalidMesh previously said only "invalid mesh: a"; it now lists every nonzero defect count,
# attaches the full MeshReport, and points to mesh.validate() and mesh.repair()/repair=True.
def test_prop_invalid_mesh_error_defects_report_and_remediation():
    """Verify InvalidMesh messages list all nonzero defect counts, attach MeshReport, and explain remediation (956b3b7)."""

    def check(rng: np.random.Generator):
        a, lo, hi = _random_box(rng)
        other = wf.datasets.box(lo + 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
        mode = int(rng.integers(0, 7))
        repairable = False

        if mode == 0:
            # Open hole -> boundary_edges.
            drop = rng.choice(a.n_faces, size=int(rng.integers(1, 4)), replace=False)
            keep = np.ones(a.n_faces, dtype=bool)
            keep[drop] = False
            bad = a.filter_faces(keep)
        elif mode == 1:
            # Inward shell -> inward_shells.
            bad = a.flip()
            repairable = True
        elif mode == 2:
            # Partially flipped faces -> inconsistent_winding.
            tris = a.triangles.copy()
            pick = rng.choice(a.n_faces, size=int(rng.integers(1, 5)), replace=False)
            tris[pick] = tris[pick][:, ::-1]
            bad = wf.Mesh(a.coords, tris)
            repairable = True
        elif mode == 3:
            # Duplicate faces -> duplicate_faces.
            extra = rng.choice(a.n_faces, size=int(rng.integers(1, 4)), replace=False)
            tris = np.vstack([a.triangles, a.triangles[extra]])
            bad = wf.Mesh(a.coords, tris)
            repairable = True
        elif mode == 4:
            # Degenerate zero-area triangle -> degenerate_faces.
            v0, v1 = int(rng.integers(0, a.n_vertices)), int(rng.integers(0, a.n_vertices))
            tris = np.vstack([a.triangles, np.array([[v0, v0, v1]], dtype=np.int64)])
            bad = wf.Mesh(a.coords, tris)
            repairable = True
        elif mode == 5:
            # Unwelded vertices splitting the box in two -> boundary_edges.
            split = int(rng.integers(2, a.n_faces - 2))
            bad = wf.Mesh(
                np.vstack([a.coords, a.coords]),
                np.vstack([a.triangles[:split], a.triangles[split:] + a.n_vertices]),
            )
            repairable = True
        else:
            # Overlapping concatenated shells -> self_intersections.
            bad = wf.concat([a, other])

        expected_report = bad.validate()
        assert expected_report.is_solid is False

        on_left = bool(rng.integers(0, 2))
        with pytest.raises(wf.InvalidMesh) as exc_info:
            if on_left:
                _ = bad | other
            else:
                _ = other | bad

        err = exc_info.value
        assert isinstance(err, wf.InvalidInput)
        assert isinstance(err, wf.WireframesError)
        assert isinstance(err, ValueError)
        assert isinstance(err.report, wf.MeshReport)
        assert err.report.is_solid is False
        assert err.report.summary == expected_report.summary

        msg = str(err)
        expected_side = "a" if on_left else "b"
        prefix = f"invalid mesh: {expected_side}: "
        assert msg.startswith(prefix)
        nonzero_defects = {
            k: v for k, v in expected_report.summary.items() if k not in INFO_SUMMARY_KEYS and v != 0
        }
        assert nonzero_defects
        defect_section = msg[len(prefix) :].split(";", 1)[0]
        parsed_defects = {
            name: int(count) for item in defect_section.split(", ") for name, count in (item.split("=", 1),)
        }
        assert parsed_defects == nonzero_defects
        assert "mesh.validate()" in msg
        assert "mesh.repair()" in msg
        assert "repair=True" in msg

        if repairable:
            fixed, _ = wf.union(bad, other, repair=True)
            assert fixed.is_solid

    run_property(check, trials=32, seed=20260422)


# Commits 333380c, 1c350ac:
# - 333380c: fix(boolean)!: raise KernelError instead of returning results rounding broke
# - 1c350ac: fix(boolean): refuse a boolean or clip result that keeps a flat face instead of returning it open
def test_prop_kernel_error_hierarchy_and_solid_guarantee():
    """Verify KernelError hierarchy and that booleans/clips/splits only return certified solids or raise KernelError (333380c, 1c350ac)."""
    assert issubclass(wf.KernelError, wf.WireframesError)
    assert issubclass(wf.KernelError, RuntimeError)
    assert not issubclass(wf.KernelError, wf.InvalidInput)
    assert not issubclass(wf.KernelError, ValueError)
    assert issubclass(wf.InvalidMesh, wf.InvalidInput)
    assert issubclass(wf.InvalidInput, ValueError)
    assert issubclass(wf.FileError, wf.WireframesError)
    assert issubclass(wf.FileError, OSError)
    assert issubclass(wf.MissingColumn, wf.WireframesError)
    assert issubclass(wf.MissingColumn, KeyError)

    def assert_certified_solid(mesh: wf.Mesh, report: wf.RoundingReport | None = None):
        if mesh.n_faces > 0:
            val = mesh.validate()
            assert val.is_solid is True
            assert val.summary["boundary_edges"] == 0
            assert val.summary["degenerate_faces"] == 0
            assert val.summary["self_intersections"] == 0
            assert mesh.volume > 0.0
        if report is not None:
            assert isinstance(report, wf.RoundingReport)
            assert report.steps <= report.step_bound
            assert all(x <= b for x, b in zip(report.max_move, report.move_bound, strict=True))

    def assert_valid_kernel_error(err: wf.KernelError):
        assert not isinstance(err, wf.InvalidInput)
        assert hasattr(err, "report") and hasattr(err, "mesh")
        if err.report is not None:
            assert isinstance(err.report, wf.MeshReport)
            assert err.report.is_solid is False
        if err.mesh is not None:
            assert isinstance(err.mesh, wf.Mesh)

    def check(rng: np.random.Generator):
        utm = np.array([700000.0, 7500000.0, 200.0]) if bool(rng.integers(0, 2)) else np.zeros(3)
        a, lo, hi = _random_box(rng, scale=5.0, offset=utm)
        center = 0.5 * (lo + hi)

        # Stress rounding with tiny near-coplanar shifts or rotated boxes.
        if bool(rng.integers(0, 2)):
            eps = 10.0 ** float(rng.uniform(-12.0, -4.0))
            shift = rng.choice([-1.0, 0.0, 1.0], size=3) * eps
            shift[int(rng.integers(0, 3))] += float(rng.uniform(0.2, 1.2))
            b = a.translate(shift)
        else:
            axis = rng.normal(size=3)
            if np.linalg.norm(axis) < 1e-6:
                axis = np.array([0.0, 0.0, 1.0])
            angle = float(rng.uniform(-np.pi, np.pi))
            rot = _rotation_matrix_4x4(axis, angle)
            b = a.translate(-center).transform(rot).translate(center + rng.uniform(-0.5, 0.5, 3))

        for op_name in ("union", "intersection", "difference", "symmetric_difference"):
            try:
                res, rrep = getattr(a, op_name)(b, rounding_report=True)
            except wf.KernelError as err:
                assert_valid_kernel_error(err)
            else:
                assert_certified_solid(res, rrep)

        # Split by a random plane passing near the solid center.
        normal = rng.normal(size=3)
        if np.linalg.norm(normal) < 1e-6:
            normal = np.array([0.0, 0.0, 1.0])
        plane_pt = center + rng.uniform(-0.3, 0.3, 3)
        try:
            neg, pos, (rneg, rpos) = a.split_by_plane(plane_pt, normal, rounding_report=True)
        except wf.KernelError as err:
            assert_valid_kernel_error(err)
        else:
            assert_certified_solid(neg, rneg)
            assert_certified_solid(pos, rpos)
            assert close(neg.volume + pos.volume, a.volume, rel=1e-7)

        # Clip by a wide tilted triangulated surface that spans well past the solid.
        span = float(np.max(hi - lo)) * 4.0 + 10.0
        gx, gy = np.meshgrid(
            np.linspace(center[0] - span, center[0] + span, 4),
            np.linspace(center[1] - span, center[1] + span, 4),
        )
        sx, sy = float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2))
        gz = center[2] + sx * (gx - center[0]) + sy * (gy - center[1]) + float(rng.uniform(-0.3, 0.3))
        surface = wf.dtm(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
        try:
            below, above, (rbelow, rabove) = a.clip_by_surface(surface, rounding_report=True)
        except wf.KernelError as err:
            assert_valid_kernel_error(err)
        else:
            assert_certified_solid(below, rbelow)
            assert_certified_solid(above, rabove)
            assert close(below.volume + above.volume, a.volume, rel=1e-7)

    run_property(check, trials=24, seed=20260423)


# Commits 5bf6099, f315bf0, 085e204, 9eb86f0, dba23f2, 2043a0d:
# - 5bf6099: accept the empty result of a boolean as the empty solid in booleans, clips, volumes, queries
# - f315bf0: keep splitting, measures, and components working on touching shells
# - 085e204: accept cavities that touch along an edge
# - 9eb86f0: cap a split through vertices and edges the mesh touches from above
# - dba23f2: split a closed mesh that meets the plane only at a vertex
# - 2043a0d: refuse to clip a part of a solid that lies beyond the surface extent
def test_prop_empty_solid_touching_shells_and_clip_split_boundaries():
    """Verify empty-solid chaining, touching shells/cavities, vertex/local-min splits, and beyond-extent clips (5bf6099, f315bf0, 085e204, 9eb86f0, dba23f2, 2043a0d)."""

    def check(rng: np.random.Generator):
        a, lo, hi = _random_box(rng, scale=5.0)
        size = hi - lo

        # 5bf6099: Empty result of a disjoint boolean acts as the empty solid everywhere.
        disjoint = a.translate([size[0] + float(rng.uniform(2.0, 6.0)), 0.0, 0.0])
        empty = a & disjoint
        assert empty.n_faces == 0
        assert empty.volume == 0.0
        assert empty.area == 0.0
        with pytest.raises(wf.InvalidInput):
            _ = empty.centroid
        z_edges = np.linspace(lo[2] - 1.0, hi[2] + 1.0, 5)
        assert np.array_equal(empty.volume_by_elevation(z_edges), np.zeros(4))
        qpts = rng.uniform(lo - 1.0, hi + 1.0, (8, 3))
        assert np.all(empty.locate(qpts) == 1)
        assert np.all(~empty.contains(qpts))
        assert np.array_equal(empty.block_fraction(qpts, [0.5, 0.5, 0.5]), np.zeros(len(qpts)))

        assert close((a | empty).volume, a.volume)
        assert close((empty | a).volume, a.volume)
        assert close((a - empty).volume, a.volume)
        assert close((a ^ empty).volume, a.volume)
        assert (a & empty).n_faces == 0
        assert (empty - a).n_faces == 0
        assert (empty | empty).n_faces == 0

        gx, gy = np.meshgrid(
            np.linspace(lo[0] - 5.0, hi[0] + 5.0, 3),
            np.linspace(lo[1] - 5.0, hi[1] + 5.0, 3),
        )
        mid_z = 0.5 * (lo[2] + hi[2])
        flat_surf = wf.dtm(np.column_stack([gx.ravel(), gy.ravel(), np.full(9, mid_z)]))
        eb, ea = empty.clip_by_surface(flat_surf)
        assert eb.n_faces == 0 and ea.n_faces == 0

        # f315bf0: Edge-touching shells (both unwelded and welded) support measures, components, and splits.
        b_size = rng.uniform(0.5, 3.0, 3)
        b_edge = wf.datasets.box([hi[0], hi[1], lo[2]], [hi[0] + b_size[0], hi[1] + b_size[1], hi[2]])
        touching = a | b_edge
        welded, _ = touching.repair(weld_touching_shells=True)
        expected_vol = a.volume + b_edge.volume
        for m in (touching, welded):
            assert m.is_solid and m.is_closed
            assert close(m.volume, expected_vol)
            parts = m.components()
            assert len(parts) == 2
            assert close(sum(p.volume for p in parts), expected_vol)
            assert close(m.volume_by_elevation(z_edges).sum(), expected_vol)
            split_z = lo[2] + float(rng.uniform(0.2, 0.8)) * size[2]
            s_lo, s_hi = m.split_by_plane([hi[0], hi[1], split_z], [0.0, 0.0, 1.0])
            assert s_lo.is_solid and s_hi.is_solid
            assert close(s_lo.volume + s_hi.volume, expected_vol)

        # 085e204: Two cavities touching along an edge inside an outer solid form a valid solid.
        pad = rng.uniform(0.6, 2.0, 3)
        c1_sz = rng.uniform(0.4, 1.2, 3)
        c2_sz = rng.uniform(0.4, 1.2, 2)
        c1 = wf.datasets.box(lo, lo + c1_sz)
        c2 = wf.datasets.box(
            [lo[0] + c1_sz[0], lo[1] + c1_sz[1], lo[2]],
            [lo[0] + c1_sz[0] + c2_sz[0], lo[1] + c1_sz[1] + c2_sz[1], lo[2] + c1_sz[2]],
        )
        outer_hi = [
            lo[0] + c1_sz[0] + c2_sz[0] + pad[0],
            lo[1] + c1_sz[1] + c2_sz[1] + pad[1],
            lo[2] + c1_sz[2] + pad[2],
        ]
        outer = wf.datasets.box(lo - pad, outer_hi)
        cavities = wf.concat([outer, c1.flip(), c2.flip()])
        cav_summary = cavities.validate().summary
        assert cavities.is_solid
        assert cav_summary["touching_shell_edges"] == 1
        assert cav_summary["self_intersections"] == 0
        assert close(cavities.volume, outer.volume - c1.volume - c2.volume)

        # 9eb86f0: Split a closed DTM at the exact elevation of an interior local minimum.
        dx, dy = float(rng.uniform(1.0, 4.0)), float(rng.uniform(1.0, 4.0))
        z_min = float(rng.uniform(5.0, 15.0))
        grid_pts = []
        for ix in range(3):
            for iy in range(3):
                z_val = z_min if (ix == 1 and iy == 1) else z_min + float(rng.uniform(0.4, 3.0))
                grid_pts.append([lo[0] + ix * dx, lo[1] + iy * dy, z_val])
        dtm_surf = wf.dtm(np.array(grid_pts))
        closed_dtm = dtm_surf.close_to_elevation(z_min - float(rng.uniform(1.5, 4.0)))
        d_lo, d_hi = closed_dtm.split_by_plane([lo[0] + dx, lo[1] + dy, z_min], [0.0, 0.0, 1.0])
        assert d_lo.is_solid and d_hi.is_solid
        assert close(d_lo.volume + d_hi.volume, closed_dtm.volume)

        # dba23f2: Split a closed box meeting the plane at a single corner vertex.
        signs = rng.choice([-1.0, 1.0], size=3)
        corner = np.where(signs > 0, hi, lo)
        outward_normal = signs * rng.uniform(0.4, 3.0, 3)
        neg, pos = a.split_by_plane(corner, outward_normal)
        assert neg.is_solid and close(neg.volume, a.volume)
        assert pos.n_faces == 0
        neg2, pos2 = a.split_by_plane(corner, -outward_normal)
        assert neg2.n_faces == 0
        assert pos2.is_solid and close(pos2.volume, a.volume)

        # 2043a0d: Clipping refuses a solid (or part) beyond the surface extent along x, y, and z.
        far = hi + rng.uniform(3.0, 10.0, 3)
        patch = wf.Mesh(
            [far, far + [1.0, 0.0, 0.0], far + [0.0, 1.0, 0.0]],
            [[0, 1, 2]],
        )
        with pytest.raises(wf.InvalidInput, match="does not reach"):
            a.clip_by_surface(patch)

    run_property(check, trials=24, seed=20260424)


# Commits 3433c07, 6746f4c, 02f6eba, 03e4c75, b1ddeaf, a8cc4e8, 4284d69:
# - 3433c07: list the supported formats when an extension is unknown
# - 6746f4c: keep datamine csv columns as they were written (trailing delimiter, quoted text codes, >2^53 ints, non-finite)
# - 02f6eba: keep TRISOL beside TRIANGLE and name the datamine file that holds an error
# - 03e4c75: read dxf model space (skip paper space), handle BOM, warn on smoothed MESH, locate entity errors
# - b1ddeaf: require endsolid in ascii stl and read solid-headed padded binary stl with warning
# - a8cc4e8: locate non-finite vtk and vtu point coordinates
# - 4284d69: name the line or byte where a truncated off or vtu ends
def test_prop_io_diagnostics_and_datamine_roundtrip(tmp_path):
    """Verify IO diagnostics (extensions, DXF, STL, VTK, VTU, OFF) and Datamine CSV round-trip fidelity (3433c07, 6746f4c, 02f6eba, 03e4c75, b1ddeaf, a8cc4e8, 4284d69)."""
    counter = [0]

    def check(rng: np.random.Generator):
        trial = counter[0]
        counter[0] += 1
        d = tmp_path

        # Randomized tetrahedron with clean exact coordinates.
        base = rng.uniform(-50.0, 50.0, 3)
        edges = rng.uniform(1.0, 8.0, 3)
        tet_v = np.array(
            [
                base,
                base + [edges[0], 0.0, 0.0],
                base + [0.0, edges[1], 0.0],
                base + [0.0, 0.0, edges[2]],
            ],
            dtype=float,
        )
        tet_f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        tet = wf.Mesh(tet_v, tet_f)
        bad_token = ("nan", "inf", "-inf")[int(rng.integers(0, 3))]

        # 6746f4c & 02f6eba: Datamine text codes, TRISOL beside TRIANGLE, >2^53 int refusal,
        # trailing delimiter cleanup, and _pt.csv file/line error attribution.
        codes = [f"00{int(rng.integers(0, 99))}" if i % 3 else None for i in range(4)]
        trisol_vals = rng.integers(1, 50, 4, dtype=np.int64)
        dm_mesh = tet.with_face_column("CODE", codes).with_face_column("TRISOL", trisol_vals)
        dm_tr = d / "dm_tr.csv"
        wf.write(dm_tr, dm_mesh)
        dm_back = wf.read_mesh(dm_tr)
        assert dm_back["CODE"].tolist() == codes
        assert dm_back["TRISOL"].tolist() == trisol_vals.astype(float).tolist()

        if trial % 2 == 0:
            # >2^53 integer column refused unless skip_unsupported_columns=True.
            big_ids = np.array([2**53 + 1 + 2 * int(rng.integers(1, 500)) for _ in range(4)], dtype=np.int64)
            dm_big = tet.with_face_column("BIGID", big_ids)
            with pytest.raises(wf.InvalidInput):
                wf.write(d / "big_tr.csv", dm_big)
            wf.write(d / "big_tr.csv", dm_big, skip_unsupported_columns=True)
            assert "BIGID" not in wf.read_mesh(d / "big_tr.csv").column_names
        else:
            # Trailing comma adds no empty columns, TRISOL before TRIANGLE is preserved,
            # and non-finite coordinate in _pt.csv reports _pt.csv + line number.
            pt_rows = ["XP,YP,ZP,PID,"] + [
                f"{p[0]!r},{p[1]!r},{p[2]!r},{i + 1}," for i, p in enumerate(tet_v.tolist())
            ]
            tr_rows = ["TRISOL,PID1,PID2,PID3,TRIANGLE,"] + [
                f"{int(trisol_vals[k])},{a + 1},{b + 1},{c + 1},{k + 1},"
                for k, (a, b, c) in enumerate(tet_f.tolist())
            ]
            (d / "trail_pt.csv").write_text("\n".join(pt_rows) + "\n", encoding="utf-8")
            (d / "trail_tr.csv").write_text("\n".join(tr_rows) + "\n", encoding="utf-8")
            trail_back = wf.read_mesh(d / "trail_tr.csv")
            assert trail_back.column_names == ["TRISOL"]
            assert trail_back["TRISOL"].tolist() == trisol_vals.astype(float).tolist()

            bad_row = int(rng.integers(0, 4))
            bad_pt_rows = ["XP,YP,ZP,PID"] + [
                f"{bad_token if i == bad_row else repr(p[0])},{p[1]!r},{p[2]!r},{i + 1}"
                for i, p in enumerate(tet_v.tolist())
            ]
            (d / "trail_pt.csv").write_text("\n".join(bad_pt_rows) + "\n", encoding="utf-8")
            with pytest.raises(wf.FileError) as exc_dm:
                wf.read_mesh(d / "trail_tr.csv")
            dm_err_msg = str(exc_dm.value)
            assert "trail_pt.csv" in dm_err_msg
            assert f":{bad_row + 2}: " in dm_err_msg

        bucket = trial % 3
        if bucket == 0:
            # 3433c07: Unknown or missing extension lists all supported formats and Datamine rule.
            bad_ext = "" if trial % 6 == 0 else f".u{int(rng.integers(10, 99))}"
            unk_path = d / f"sample{bad_ext}"
            unk_path.write_text("dummy\n", encoding="utf-8")
            with pytest.raises(wf.InvalidInput) as exc_unk:
                wf.read(unk_path)
            unk_msg = str(exc_unk.value)
            for token in (
                ".obj",
                ".ply",
                ".off",
                ".stl",
                ".dxf",
                ".vtk",
                ".vtu",
                ".vtp",
                "_tr.csv",
                "_pt.csv",
            ):
                assert token in unk_msg

            # 03e4c75: DXF with UTF-8 BOM + paper space entities skipped with warning,
            # smoothed MESH warns, and non-finite 3DFACE coordinate names file and line.
            n_paper = int(rng.integers(1, 4))
            model_ents = "".join(_dxf_3dface(tet_v, tuple(t), layer="MODEL") for t in tet_f.tolist())
            paper_ents = "".join(
                _dxf_3dface(tet_v + 100.0, tuple(tet_f[i % 4]), layer="PAPER", extra=_dxf_group(67, 1))
                for i in range(n_paper)
            )
            dxf_bom = d / "bom_paper.dxf"
            dxf_bom.write_bytes(("\ufeff" + _dxf_wrap(model_ents + paper_ents)).encode("utf-8"))
            dxf_data = wf.read(dxf_bom)
            assert dxf_data.mesh.n_faces == 4
            assert dxf_data.mesh["layer"].tolist() == ["MODEL"] * 4
            assert any("paper" in w.lower() for w in dxf_data.warnings)

            smooth_level = int(rng.integers(1, 5))
            dxf_smooth = d / "smooth.dxf"
            dxf_smooth.write_bytes(
                _dxf_wrap(_dxf_subd_mesh(tet_v, tet_f, level=smooth_level)).encode("utf-8")
            )
            smooth_data = wf.read(dxf_smooth)
            assert any("MESH" in w or "smooth" in w.lower() for w in smooth_data.warnings)

            bad_dxf = d / "nan_face.dxf"
            bad_dxf_text = _dxf_wrap(model_ents).replace(repr(float(tet_v[0, 0])), bad_token, 1)
            bad_dxf.write_bytes(bad_dxf_text.encode("utf-8"))
            with pytest.raises(wf.FileError, match=r"nan_face\.dxf:\d+: "):
                wf.read(bad_dxf)

        elif bucket == 1:
            # b1ddeaf: ASCII STL cut before endsolid raises FileError; solid-headed padded binary STL
            # reads the full mesh with a trailing-bytes warning.
            stl_ascii = d / "cut.stl"
            wf.write(stl_ascii, tet, ascii=True)
            ascii_text = stl_ascii.read_text(encoding="utf-8")
            cut_pos = ascii_text.rindex("endfacet") + len("endfacet\n")
            stl_ascii.write_text(ascii_text[:cut_pos], encoding="utf-8")
            with pytest.raises(wf.FileError, match=r"cut\.stl"):
                wf.read_mesh(stl_ascii)

            f32_v = tet_v.astype(np.float32)
            pad_len = int(rng.integers(1, 25))
            body = b"".join(
                struct.pack("<12fH", 0.0, 0.0, 0.0, *f32_v[a], *f32_v[b], *f32_v[c], 0)
                for a, b, c in tet_f.tolist()
            )
            header = f"solid pkg_{trial}".encode().ljust(80, b" ")
            stl_padded = d / "solid_pad.stl"
            stl_padded.write_bytes(header + struct.pack("<I", 4) + body + bytes(pad_len))
            pad_data = wf.read(stl_padded)
            assert pad_data.mesh.n_faces == 4
            assert any(f"{pad_len} trailing" in w for w in pad_data.warnings)

            # 4284d69 (OFF): Truncated OFF names the line where it ends.
            off_path = d / "trunc.off"
            wf.write(off_path, tet)
            off_lines = off_path.read_text(encoding="utf-8").splitlines()
            keep_lines = int(rng.integers(3, len(off_lines)))
            off_path.write_text("\n".join(off_lines[:keep_lines]) + "\n", encoding="utf-8")
            with pytest.raises(wf.FileError, match=r"trunc\.off:\d+: "):
                wf.read(off_path)

        else:
            # a8cc4e8 & 4284d69 (VTK/VTU): Non-finite point coordinate in ASCII VTK, binary VTK, and
            # VTU locates file + line/byte; truncated or unclosed VTU errors with location.
            marker = 0.5 + int(rng.integers(1, 50))
            marked_v = tet_v.copy()
            marked_v[0, 0] = marker
            marked_mesh = wf.Mesh(marked_v, tet_f)
            nonfinite_val = float(bad_token)

            vtk_ascii = d / "nan_a.vtk"
            wf.write(vtk_ascii, marked_mesh, ascii=True)
            vtk_ascii.write_bytes(
                vtk_ascii.read_bytes().replace(repr(marker).encode(), bad_token.encode(), 1)
            )
            with pytest.raises(wf.FileError, match=r"nan_a\.vtk:\d+: "):
                wf.read(vtk_ascii)

            vtu_bytes = b""
            for fname, kw in (("nan_b.vtk", {"ascii": False}), ("nan_b.vtu", {})):
                p = d / fname
                wf.write(p, marked_mesh, **kw)
                raw = p.read_bytes()
                if fname == "nan_b.vtu":
                    vtu_bytes = raw
                replaced = False
                for fmt in ("<d", ">d"):
                    pos = raw.find(struct.pack(fmt, marker))
                    if pos >= 0:
                        raw = raw[:pos] + struct.pack(fmt, nonfinite_val) + raw[pos + 8 :]
                        replaced = True
                        break
                assert replaced
                p.write_bytes(raw)
                with pytest.raises(wf.FileError) as exc_nf:
                    wf.read(p)
                nf_msg = str(exc_nf.value)
                assert fname in nf_msg and LOCATED.search(nf_msg), nf_msg

            # 4284d69 (VTU): missing </VTKFile> and truncated appended array data.
            vtu_path = d / "trunc.vtu"
            vtu_path.write_bytes(vtu_bytes[: vtu_bytes.rindex(b"</VTKFile>")])
            with pytest.raises(wf.FileError, match=r"trunc\.vtu"):
                wf.read(vtu_path)

            app_start = vtu_bytes.index(b"_", vtu_bytes.index(b"<AppendedData")) + 1
            app_end = vtu_bytes.index(b"</AppendedData>", app_start)
            cut_at = int(rng.integers(app_start + 16, app_end - 8))
            vtu_path.write_bytes(vtu_bytes[:cut_at] + b"\n</AppendedData></VTKFile>")
            with pytest.raises(wf.FileError, match=r"trunc\.vtu.*byte \d+"):
                wf.read(vtu_path)

    run_property(check, trials=24, seed=20260425)
