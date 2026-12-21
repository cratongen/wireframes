"""Cross-layer invariant and property-based tests for wireframes.

Exercises PyO3/Python boundary regressions, read-only NumPy immutability,
``__minetypes__`` protocol round-trips, and geometric/algebraic invariants
using a deterministic seeded ``numpy.random.Generator`` runner.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import wireframes as wf
from conftest import close

_NON_FINITE = (np.nan, np.inf, -np.inf)
_DXF_UNITS = ("in", "ft", "mm", "cm", "m", "km", "yd", "us_ft")


def run_property(
    check: Callable[[np.random.Generator], None],
    *,
    trials: int = 24,
    seed: int = 20261221,
) -> None:
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        try:
            check(rng)
        except Exception as exc:
            raise AssertionError(f"property failed on trial {trial} (seed={seed})") from exc


def _vol(mesh: wf.Mesh) -> float:
    return 0.0 if mesh.n_faces == 0 else mesh.volume


def _random_box(
    rng: np.random.Generator,
    *,
    scale: float = 10.0,
    min_size: float = 0.5,
    max_size: float = 4.0,
    crs: str | None = None,
    length_unit: str | None = None,
) -> wf.Mesh:
    lo = rng.uniform(-scale, scale, 3)
    size = rng.uniform(min_size, max_size, 3)
    b = wf.datasets.box(lo, lo + size)
    return wf.Mesh(b.coords, b.triangles, crs=crs, length_unit=length_unit)


def _random_rotation_3x3(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _random_rigid_4x4(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rot = _random_rotation_3x3(rng)
    shift = rng.uniform(-50.0, 50.0, 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = shift
    return mat, rot, shift


def _random_reflection_4x4(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = rng.normal(size=3)
    u = u / np.linalg.norm(u)
    refl = np.eye(3) - 2.0 * np.outer(u, u)
    shift = rng.uniform(-50.0, 50.0, 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = refl
    mat[:3, 3] = shift
    return mat, refl, shift


def _random_dtm(
    rng: np.random.Generator,
    *,
    x_range: tuple[float, float] = (0.0, 10.0),
    y_range: tuple[float, float] = (0.0, 10.0),
    n: int = 6,
    base_z: float = 0.0,
    amplitude: float = 1.5,
) -> wf.Mesh:
    gx, gy = np.meshgrid(np.linspace(*x_range, n), np.linspace(*y_range, n))
    x, y = gx.ravel(), gy.ravel()
    ax, ay = rng.uniform(0.1, 0.5, 2)
    px, py = rng.uniform(0.0, 2.0 * np.pi, 2)
    z = base_z + amplitude * (np.sin(ax * x + px) + 0.5 * np.cos(ay * y + py))
    return wf.dtm(np.column_stack([x, y, z]))


def _random_table(
    rng: np.random.Generator,
    n_rows: int,
    *,
    protocol_safe: bool = False,
    prefix: str = "",
) -> wf.Table:
    """Build a Table exercising float/int/bool/utf8 dtypes, validity masks and units."""
    floats = [float(rng.uniform(-100.0, 100.0)) if rng.random() > 0.25 else np.nan for _ in range(n_rows)]
    if protocol_safe:
        ints: Any = rng.integers(-10_000, 10_000, n_rows, dtype=np.int64)
    else:
        ints = [int(rng.integers(-10_000, 10_000)) if rng.random() > 0.25 else None for _ in range(n_rows)]
    bools = [bool(rng.integers(0, 2)) if rng.random() > 0.25 else None for _ in range(n_rows)]
    vocab = ("ox", "fr", "tr", "ore")
    strs = [vocab[int(rng.integers(0, len(vocab)))] if rng.random() > 0.25 else None for _ in range(n_rows)]
    if protocol_safe and n_rows > 0:
        if all(x is None for x in bools):
            bools[0] = True
        if all(x is None for x in strs):
            strs[0] = "ox"

    t = wf.Table._with_rows(n_rows)
    t = t.with_column(f"{prefix}f", floats, unit="g/t")
    t = t.with_column(f"{prefix}i", ints, unit="code")
    t = t.with_column(f"{prefix}b", bools)
    t = t.with_column(f"{prefix}s", strs, unit="class")
    return t


def _assert_tables_equal(actual: wf.Table, expected: wf.Table) -> None:
    assert actual.num_rows == expected.num_rows
    assert actual.column_names == expected.column_names
    assert actual.units == expected.units
    for name in expected.column_names:
        got_mask = actual.mask(name)
        exp_mask = expected.mask(name)
        assert got_mask.tolist() == exp_mask.tolist(), f"mask mismatch on {name!r}"
        got_col = actual[name]
        exp_col = expected[name]
        assert got_col.dtype == exp_col.dtype, f"dtype mismatch on {name!r}"
        if exp_col.dtype.kind == "f":
            assert np.array_equal(got_col, exp_col, equal_nan=True), f"float mismatch on {name!r}"
        else:
            valid = exp_mask
            assert got_col[valid].tolist() == exp_col[valid].tolist(), f"value mismatch on {name!r}"


def _assert_readonly(arr: np.ndarray, label: str) -> None:
    assert isinstance(arr, np.ndarray), f"{label} is not an ndarray"
    assert not arr.flags.writeable, f"{label} is unexpectedly writeable"
    if arr.size > 0:
        with pytest.raises(ValueError, match="read-only"):
            arr.flat[0] = arr.flat[0]


def _walk_arrays(obj: Any, prefix: str = "root") -> list[tuple[str, np.ndarray]]:
    found: list[tuple[str, np.ndarray]] = []
    if isinstance(obj, np.ndarray):
        found.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_walk_arrays(v, f"{prefix}[{k!r}]"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.extend(_walk_arrays(v, f"{prefix}[{i}]"))
    return found


def _random_polylines(rng: np.random.Generator, *, protocol_safe: bool = False) -> wf.Polylines:
    n_features = int(rng.integers(1, 5))
    parts: list[np.ndarray] = []
    closed: list[bool] = []
    features: list[int] = []
    for f in range(n_features):
        n_parts = int(rng.integers(1, 3))
        for _ in range(n_parts):
            is_ring = bool(rng.integers(0, 2))
            if is_ring:
                cx, cy = rng.uniform(-10.0, 10.0, 2)
                r = float(rng.uniform(1.0, 4.0))
                k = int(rng.integers(3, 8))
                angles = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
                z = np.full(k, float(rng.uniform(-5.0, 5.0)))
                pts = np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles), z])
            else:
                k = int(rng.integers(2, 6))
                pts = rng.uniform(-10.0, 10.0, (k, 3))
            parts.append(pts)
            closed.append(is_ring)
            features.append(f)
    total_v = sum(len(p) for p in parts)
    f_attrs = _random_table(rng, n_features, protocol_safe=protocol_safe, prefix="f_")
    v_attrs = _random_table(rng, total_v, protocol_safe=protocol_safe, prefix="v_")
    return wf.Polylines(
        parts,
        closed=closed,
        features=features,
        attributes=f_attrs,
        vertex_attributes=v_attrs,
        crs="EPSG:31983",
        length_unit="m",
    )


# ---------------------------------------------------------------------------
# 1. Regression properties for the 5 Mission 3 Python/PyO3 audit bugs
# ---------------------------------------------------------------------------


def test_prop_polylines_distance_rejects_out_of_range_feature():
    """Polylines.distance raises InvalidInput (not Rust panic) when feature is out of range."""

    def check(rng: np.random.Generator) -> None:
        pl = _random_polylines(rng)
        n_feat = len(pl)
        pts = rng.uniform(-15.0, 15.0, (int(rng.integers(1, 8)), 2))

        valid_f = int(rng.integers(0, n_feat))
        d_unsigned = pl.distance(pts, feature=valid_f, signed=False)
        d_signed = pl.distance(pts, feature=valid_f, signed=True)
        has_ring = any(pl.closed[p] for p in range(len(pl.parts)) if int(pl.feature[p]) == valid_f)
        if has_ring:
            assert np.isfinite(d_unsigned).all() and (d_unsigned >= 0).all()
            assert np.allclose(np.abs(d_signed), d_unsigned)
            inside = pl.contains(pts, feature=valid_f)
            assert ((d_signed <= 0) == inside).all()
        else:
            assert np.isnan(d_unsigned).all() and np.isnan(d_signed).all()

        for bad_f in (n_feat, n_feat + int(rng.integers(1, 100))):
            for query in (pts, np.empty((0, 2))):
                with pytest.raises(wf.InvalidInput, match="does not exist"):
                    pl.distance(query, feature=bad_f)
                with pytest.raises(wf.InvalidInput, match="does not exist"):
                    pl.distance(query, feature=bad_f, signed=True)
                with pytest.raises(wf.InvalidInput, match="does not exist"):
                    pl.contains(query, feature=bad_f)

    run_property(check, trials=25, seed=20261221)


def test_prop_table_with_columns_accepts_table_and_mapping():
    """Table.with_columns accepts both Table (keeping masks/units) and mappings."""

    def check(rng: np.random.Generator) -> None:
        n_rows = int(rng.integers(1, 15))
        left = _random_table(rng, n_rows, prefix="a_")
        right = _random_table(rng, n_rows, prefix="b_")
        # Include one overlapping column name to test in-place replacement with unit update.
        override = right.with_column(
            "a_i", [int(k) if k % 2 == 0 else None for k in range(n_rows)], unit="new"
        )

        merged = left.with_columns(override)
        assert merged.num_rows == n_rows
        assert merged.column_names == left.column_names + right.column_names
        for name in left.column_names:
            src = override if name == "a_i" else left
            assert merged.mask(name).tolist() == src.mask(name).tolist()
            assert merged.units.get(name) == src.units.get(name)
        for name in right.column_names:
            assert merged.mask(name).tolist() == right.mask(name).tolist()
            assert merged.units.get(name) == right.units.get(name)

        from_empty = wf.Table().with_columns(right)
        _assert_tables_equal(from_empty, right)

        same = left.with_columns(wf.Table())
        _assert_tables_equal(same, left)

        mapping = {
            "m_f": rng.uniform(0, 1, n_rows),
            "m_i": [1 if k % 2 == 0 else None for k in range(n_rows)],
        }
        via_map = left.with_columns(mapping)
        via_tbl = left.with_columns(wf.Table(mapping))
        _assert_tables_equal(via_map, via_tbl)

        wrong_rows = _random_table(rng, n_rows + 1, prefix="bad_")
        with pytest.raises(wf.InvalidInput):
            left.with_columns(wrong_rows)

    run_property(check, trials=25, seed=20261222)


def test_prop_non_finite_queries_rejected():
    """Polylines.{contains,locate,distance} and Mesh.{surface_z,vertical_distance,thickness} reject NaN/Inf."""

    def check(rng: np.random.Generator) -> None:
        pl = _random_polylines(rng)
        top = _random_dtm(rng, base_z=10.0, n=5)
        bottom = _random_dtm(rng, base_z=2.0, n=5)
        n_q = int(rng.integers(1, 8))
        bad = _NON_FINITE[int(rng.integers(0, len(_NON_FINITE)))]

        pts2 = rng.uniform(0.0, 10.0, (n_q, 2))
        pts2[int(rng.integers(0, n_q)), int(rng.integers(0, 2))] = bad

        pts3 = rng.uniform(0.0, 10.0, (n_q, 3))
        pts3[int(rng.integers(0, n_q)), int(rng.integers(0, 3))] = bad

        for q in (pts2, pts3):
            with pytest.raises(wf.InvalidInput, match="finite"):
                pl.contains(q)
            with pytest.raises(wf.InvalidInput, match="finite"):
                pl.locate(q)
            with pytest.raises(wf.InvalidInput, match="finite"):
                pl.distance(q)
            with pytest.raises(wf.InvalidInput, match="finite"):
                pl.distance(q, signed=True)
            with pytest.raises(wf.InvalidInput, match="finite"):
                top.surface_z(q)
            with pytest.raises(wf.InvalidInput, match="finite"):
                top.thickness(bottom, q, mode="vertical")
            with pytest.raises(wf.InvalidInput, match="finite"):
                top.thickness(bottom, q, mode="normal")

        with pytest.raises(wf.InvalidInput, match="finite"):
            top.vertical_distance(pts3)

    run_property(check, trials=25, seed=20261223)


def test_prop_polylines_to_points_and_from_table_preserve_masks_and_units():
    """Polylines.from_table and Polylines.to_points preserve all validity masks, dtypes, and units."""

    def check(rng: np.random.Generator) -> None:
        n_feat = int(rng.integers(1, 5))
        ids: list[str] = []
        parts_col: list[int] = []
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for f in range(n_feat):
            n_parts = int(rng.integers(1, 3))
            for p in range(n_parts):
                k = int(rng.integers(2, 6))
                pts = rng.uniform(-20.0, 20.0, (k, 3))
                ids.extend([f"F{f}"] * k)
                parts_col.extend([p] * k)
                xs.extend(pts[:, 0].tolist())
                ys.extend(pts[:, 1].tolist())
                zs.extend(pts[:, 2].tolist())

        n_rows = len(xs)
        base = wf.Table({"X": xs, "Y": ys, "Z": zs, "P": parts_col}).with_column("ID", ids, unit="hole_id")
        extra = _random_table(rng, n_rows, prefix="v_")
        src_table = base.with_columns(extra)

        pl = wf.Polylines.from_table(
            src_table, feature="ID", x="X", y="Y", z="Z", part="P", crs="EPSG:31983", length_unit="m"
        )
        assert pl.crs == "EPSG:31983" and pl.length_unit == "m"
        assert pl.attributes.units == {"ID": "hole_id"}
        assert pl.attributes["ID"].tolist() == [f"F{f}" for f in range(n_feat)]
        _assert_tables_equal(pl.vertex_attributes, extra)

        # Also attach a masked feature column with unit before to_points().
        f_extra = _random_table(rng, n_feat, prefix="f_")
        for col in f_extra.column_names:
            col_vals = [
                v if ok else None
                for v, ok in zip(f_extra[col].tolist(), f_extra.mask(col).tolist(), strict=True)
            ]
            # Guarantee non-empty typed columns if all-null so with_column keeps expected dtype.
            if all(v is None for v in col_vals):
                continue
            pl = pl.with_column(col, col_vals, unit=f_extra.units.get(col))

        pts = pl.to_points()
        assert pts.crs == pl.crs and pts.length_unit == pl.length_unit
        assert np.array_equal(pts.coords, pl.coords)
        expected_table = pl.to_table()
        for col in pts.column_names:
            assert pts.attributes.mask(col).tolist() == expected_table.mask(col).tolist()
            assert pts.attributes.units.get(col) == expected_table.units.get(col)
            assert pts[col].dtype == expected_table[col].dtype
            if expected_table[col].dtype.kind == "f":
                assert np.array_equal(pts[col], expected_table[col], equal_nan=True)
            else:
                valid = expected_table.mask(col)
                assert pts[col][valid].tolist() == expected_table[col][valid].tolist()

        # Also test direct Polylines construction with masked feature & vertex tables -> to_points().
        direct = _random_polylines(rng, protocol_safe=False)
        direct_pts = direct.to_points()
        direct_tbl = direct.to_table()
        for col in direct_pts.column_names:
            assert direct_pts.attributes.mask(col).tolist() == direct_tbl.mask(col).tolist()
            assert direct_pts.attributes.units.get(col) == direct_tbl.units.get(col)
            assert direct_pts[col].dtype == direct_tbl[col].dtype

    run_property(check, trials=25, seed=20261224)


def test_prop_uint64_overflow_rejected():
    """uint64 values >= 2^63 raise InvalidInput instead of wrapping to negative int64."""

    def check(rng: np.random.Generator) -> None:
        n = int(rng.integers(1, 12))
        bad_arr = rng.integers(0, 1 << 63, size=n, dtype=np.uint64)
        idx = int(rng.integers(0, n))
        overflow_val = np.uint64((1 << 63) + int(rng.integers(0, 1 << 62)))
        bad_arr[idx] = overflow_val

        with pytest.raises(wf.InvalidInput, match="int64 range"):
            wf.Table({"u": bad_arr})
        with pytest.raises(wf.InvalidInput, match="int64 range"):
            wf.Table({"a": np.arange(n)}).with_column("u", bad_arr)

        # Boundary value exactly 2^63 and nullable list with overflow.
        with pytest.raises(wf.InvalidInput, match="int64 range"):
            wf.Table({"u": np.array([1 << 63], dtype=np.uint64)})
        with pytest.raises(wf.InvalidInput, match="int64 range"):
            wf.Table({"u": [int(overflow_val), None]})
        with pytest.raises(wf.InvalidInput, match="int64 range"):
            wf.Table({"u": [-(1 << 63) - 1, None]})

        # Valid uint64 values strictly below 2^63 succeed without loss.
        good_arr = rng.integers(0, 1 << 63, size=n, dtype=np.uint64)
        good_arr[0] = np.uint64((1 << 63) - 1)
        tbl = wf.Table({"u": good_arr})
        assert tbl["u"].dtype == np.int64
        assert tbl["u"].tolist() == [int(x) for x in good_arr]
        assert wf.Table({"empty": np.array([], dtype=np.uint64)})["empty"].dtype == np.int64

    run_property(check, trials=30, seed=20261225)


# ---------------------------------------------------------------------------
# 2. Read-only NumPy immutability across containers and __minetypes__()
# ---------------------------------------------------------------------------


def test_prop_all_container_and_protocol_arrays_are_readonly():
    """Every array exposed on containers or inside __minetypes__() is read-only."""

    def check(rng: np.random.Generator) -> None:
        n_rows = int(rng.integers(2, 10))
        tbl = _random_table(rng, n_rows, protocol_safe=True)
        for col in tbl.column_names:
            _assert_readonly(tbl[col], f"Table[{col!r}]")
            _assert_readonly(tbl.column(col), f"Table.column({col!r})")
        for label, arr in _walk_arrays(tbl.__minetypes__(), "Table.__minetypes__"):
            _assert_readonly(arr, label)

        pts = wf.PointSet(
            rng.uniform(-50.0, 50.0, (n_rows, 3)),
            tbl,
            crs="EPSG:31983",
            length_unit="m",
        )
        for attr in ("coords", "x", "y", "z"):
            _assert_readonly(getattr(pts, attr), f"PointSet.{attr}")
        for col in pts.column_names:
            _assert_readonly(pts[col], f"PointSet[{col!r}]")
            _assert_readonly(pts.attributes[col], f"PointSet.attributes[{col!r}]")
        for label, arr in _walk_arrays(pts.__minetypes__(), "PointSet.__minetypes__"):
            _assert_readonly(arr, label)

        box = _random_box(rng, crs="EPSG:31983", length_unit="m")
        mesh = box.with_attributes(
            vertex=_random_table(rng, box.n_vertices, protocol_safe=True, prefix="v_"),
            face=_random_table(rng, box.n_faces, protocol_safe=True, prefix="f_"),
        )
        for attr in ("coords", "x", "y", "z", "triangles"):
            _assert_readonly(getattr(mesh, attr), f"Mesh.{attr}")
        for col in mesh.column_names:
            _assert_readonly(mesh[col], f"Mesh[{col!r}]")
        for col in mesh.vertex_attributes.column_names:
            _assert_readonly(mesh.vertex_attributes[col], f"Mesh.vertex_attributes[{col!r}]")
        for col in mesh.face_attributes.column_names:
            _assert_readonly(mesh.face_attributes[col], f"Mesh.face_attributes[{col!r}]")
        for label, arr in _walk_arrays(mesh.__minetypes__(), "Mesh.__minetypes__"):
            _assert_readonly(arr, label)

        pl = _random_polylines(rng, protocol_safe=True)
        for attr in ("coords", "x", "y", "z", "closed", "feature"):
            _assert_readonly(getattr(pl, attr), f"Polylines.{attr}")
        for i, part in enumerate(pl.parts):
            _assert_readonly(part, f"Polylines.parts[{i}]")
        for col in pl.column_names:
            _assert_readonly(pl[col], f"Polylines[{col!r}]")
        for label, arr in _walk_arrays(pl.__minetypes__(), "Polylines.__minetypes__"):
            _assert_readonly(arr, label)

    run_property(check, trials=20, seed=20261226)


# ---------------------------------------------------------------------------
# 3. __minetypes__ protocol round-trip invariants
# ---------------------------------------------------------------------------


def test_prop_minetypes_roundtrip():
    """from_minetypes(x.__minetypes__()) round-trips Table, PointSet, Mesh, and Polylines."""

    def check(rng: np.random.Generator) -> None:
        crs = "EPSG:31983" if bool(rng.integers(0, 2)) else None
        unit = ("m", "ft", None)[int(rng.integers(0, 3))]

        # Table (stores no crs/length_unit)
        n_rows = int(rng.integers(1, 12))
        tbl = _random_table(rng, n_rows, protocol_safe=True)
        tbl_back = wf.Table.from_minetypes(tbl.__minetypes__())
        _assert_tables_equal(tbl_back, tbl)

        # PointSet
        ps = wf.PointSet(rng.uniform(-100.0, 100.0, (n_rows, 3)), tbl, crs=crs, length_unit=unit)
        ps_back = wf.PointSet.from_minetypes(ps.__minetypes__())
        assert np.array_equal(ps_back.coords, ps.coords)
        assert ps_back.crs == ps.crs and ps_back.length_unit == ps.length_unit
        _assert_tables_equal(ps_back.attributes, ps.attributes)

        # Mesh
        b = _random_box(rng, crs=crs, length_unit=unit)
        m = b.with_attributes(
            vertex=_random_table(rng, b.n_vertices, protocol_safe=True, prefix="v_"),
            face=_random_table(rng, b.n_faces, protocol_safe=True, prefix="f_"),
        )
        m_back = wf.Mesh.from_minetypes(m.__minetypes__())
        assert np.array_equal(m_back.coords, m.coords)
        assert np.array_equal(m_back.triangles, m.triangles)
        assert m_back.crs == m.crs and m_back.length_unit == m.length_unit
        _assert_tables_equal(m_back.vertex_attributes, m.vertex_attributes)
        _assert_tables_equal(m_back.face_attributes, m.face_attributes)

        # Polylines
        pl = _random_polylines(rng, protocol_safe=True)
        pl_back = wf.Polylines.from_minetypes(pl.__minetypes__())
        assert np.array_equal(pl_back.coords, pl.coords)
        assert np.array_equal(pl_back.closed, pl.closed)
        assert np.array_equal(pl_back.feature, pl.feature)
        assert len(pl_back.parts) == len(pl.parts)
        for p_got, p_exp in zip(pl_back.parts, pl.parts, strict=True):
            assert np.array_equal(p_got, p_exp)
        assert pl_back.crs == pl.crs and pl_back.length_unit == pl.length_unit
        _assert_tables_equal(pl_back.attributes, pl.attributes)
        _assert_tables_equal(pl_back.vertex_attributes, pl.vertex_attributes)

    run_property(check, trials=20, seed=20261227)


# ---------------------------------------------------------------------------
# 4. Cross-layer geometric and algebraic invariants
# ---------------------------------------------------------------------------


def test_prop_rigid_motion_and_reflection_invariance():
    """Rigid motions preserve volume, area, centroid; reflections flip faces to keep positive volume and is_solid."""

    def check(rng: np.random.Generator) -> None:
        m = _random_box(rng)
        mat, rot, shift = _random_rigid_4x4(rng)
        moved = m.transform(mat)
        assert moved.is_solid
        assert close(moved.volume, m.volume, rel=1e-9)
        assert close(moved.area, m.area, rel=1e-9)
        assert np.allclose(moved.centroid, rot @ m.centroid + shift, rtol=1e-9, atol=1e-9)

        rmat, refl, rshift = _random_reflection_4x4(rng)
        mirrored = m.transform(rmat)
        assert mirrored.is_solid and mirrored.volume > 0.0
        assert close(mirrored.volume, m.volume, rel=1e-9)
        assert close(mirrored.area, m.area, rel=1e-9)
        assert np.allclose(mirrored.centroid, refl @ m.centroid + rshift, rtol=1e-9, atol=1e-9)

    run_property(check, trials=24, seed=20261228)


def test_prop_boolean_algebra_identities():
    """Boolean union/intersection/difference/xor satisfy commutativity, inclusion-exclusion, empty identity, absorption."""

    def check(rng: np.random.Generator) -> None:
        lo1 = rng.uniform(-3.0, 3.0, 3)
        a = wf.datasets.box(lo1, lo1 + rng.uniform(1.0, 3.0, 3))
        lo2 = lo1 + rng.uniform(-1.5, 1.5, 3)
        b = wf.datasets.box(lo2, lo2 + rng.uniform(1.0, 3.0, 3))
        empty = wf.Mesh([], [], crs=a.crs, length_unit=a.length_unit)

        u, inter, diff_ab, diff_ba, sym = a | b, a & b, a - b, b - a, a ^ b
        for res in (u, inter, diff_ab, diff_ba, sym):
            assert res.n_faces == 0 or res.is_solid

        # Commutativity
        assert close(_vol(u), _vol(b | a))
        assert close(_vol(inter), _vol(b & a))
        assert close(_vol(sym), _vol(b ^ a))

        # Inclusion-exclusion & difference decomposition
        assert close(_vol(u) + _vol(inter), a.volume + b.volume)
        assert close(_vol(diff_ab), a.volume - _vol(inter))
        assert close(_vol(sym), _vol(diff_ab) + _vol(diff_ba))

        # Empty identity
        assert close(_vol(a | empty), a.volume)
        assert (a & empty).n_faces == 0
        assert close(_vol(a - empty), a.volume)
        assert (empty - a).n_faces == 0
        assert close(_vol(a ^ empty), a.volume)

        # Absorption: A | (A & B) == A and A & (A | B) == A
        assert close(_vol(a | inter), a.volume)
        assert close(_vol(a & u), a.volume)

    run_property(check, trials=16, seed=20261229)


def test_prop_split_and_clip_volume_conservation():
    """split_by_plane and clip_by_surface conserve solid volume and produce valid solids."""

    def check(rng: np.random.Generator) -> None:
        lo = rng.uniform(2.0, 4.0, 3)
        size = rng.uniform(2.0, 4.0, 3)
        m = wf.datasets.box(lo, lo + size)

        # Random oblique plane passing near the box interior
        plane_pt = lo + size * rng.uniform(0.15, 0.85, 3)
        normal = rng.normal(size=3)
        neg, pos = m.split_by_plane(plane_pt, normal)
        for half in (neg, pos):
            assert half.n_faces == 0 or half.is_solid
        assert close(_vol(neg) + _vol(pos), m.volume, rel=1e-9)

        # Smooth DTM surface spanning well past the box footprint and cutting its z range
        z_mid = float(lo[2] + size[2] * rng.uniform(0.25, 0.75))
        surf = _random_dtm(
            rng,
            x_range=(float(lo[0] - 2.0), float(lo[0] + size[0] + 2.0)),
            y_range=(float(lo[1] - 2.0), float(lo[1] + size[1] + 2.0)),
            n=6,
            base_z=z_mid,
            amplitude=float(size[2] * 0.2),
        )
        below, above = m.clip_by_surface(surf)
        for half in (below, above):
            assert half.n_faces == 0 or half.is_solid
        assert close(_vol(below) + _vol(above), m.volume, rel=1e-8)

    run_property(check, trials=16, seed=20261230)


def test_prop_block_fraction_partition_of_unity_and_volume_sum():
    """Block fractions lie in [0, 1], sum to solid volume (axis-aligned & rotated), and add across splits."""

    def check(rng: np.random.Generator) -> None:
        lo = rng.uniform(-2.0, 2.0, 3)
        size_box = rng.uniform(1.5, 3.5, 3)
        m = wf.datasets.box(lo, lo + size_box)

        blk = rng.uniform(0.5, 1.0, 3)
        axes = [np.arange(lo[k] - blk[k], lo[k] + size_box[k] + blk[k], blk[k]) for k in range(3)]
        centres = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        frac = m.block_fraction(centres, blk)
        assert ((frac >= -1e-12) & (frac <= 1.0 + 1e-12)).all()
        assert close(float(frac.sum()) * float(blk.prod()), m.volume, rel=1e-8)

        # Partition of unity across an oblique plane split
        plane_pt = lo + size_box * rng.uniform(0.2, 0.8, 3)
        normal = rng.normal(size=3)
        neg, pos = m.split_by_plane(plane_pt, normal)
        f_neg = np.zeros(len(centres)) if neg.n_faces == 0 else neg.block_fraction(centres, blk)
        f_pos = np.zeros(len(centres)) if pos.n_faces == 0 else pos.block_fraction(centres, blk)
        assert np.allclose(f_neg + f_pos, frac, rtol=0.0, atol=1e-9)

        # Rotated block grid covering the solid
        rot = _random_rotation_3x3(rng)
        radius = float(np.linalg.norm(size_box))
        step = float(rng.uniform(0.8, 1.2))
        g = np.arange(-radius - step, radius + step + 1e-9, step)
        local = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        world = m.centroid + local @ rot.T
        f_rot = m.block_fraction(world, [step, step, step], rotation=rot)
        assert ((f_rot >= -1e-12) & (f_rot <= 1.0 + 1e-12)).all()
        assert close(float(f_rot.sum()) * step**3, m.volume, rel=1e-8)

    run_property(check, trials=12, seed=20261231)


def test_prop_cut_fill_antisymmetry_and_transitivity():
    """cut_fill satisfies self-zero, antisymmetry (cut <-> fill, net -> -net), and net transitivity."""

    def check(rng: np.random.Generator) -> None:
        s1 = _random_dtm(rng, n=5, base_z=float(rng.uniform(0.0, 5.0)), amplitude=1.5)
        s2 = _random_dtm(rng, n=5, base_z=float(rng.uniform(0.0, 5.0)), amplitude=1.5)
        s3 = _random_dtm(rng, n=5, base_z=float(rng.uniform(0.0, 5.0)), amplitude=1.5)

        cf11 = wf.cut_fill(s1, s1)
        assert cf11["cut"] == 0.0 and cf11["fill"] == 0.0 and cf11["net"] == 0.0

        cf12 = wf.cut_fill(s1, s2)
        cf21 = wf.cut_fill(s2, s1)
        cf23 = wf.cut_fill(s2, s3)
        cf13 = wf.cut_fill(s1, s3)

        assert close(cf12["net"], cf12["fill"] - cf12["cut"], rel=1e-9)
        assert close(cf12["cut"], cf21["fill"], rel=1e-9)
        assert close(cf12["fill"], cf21["cut"], rel=1e-9)
        assert close(cf12["net"], -cf21["net"], rel=1e-9)
        assert close(cf12["net"] + cf23["net"], cf13["net"], rel=1e-8)

    run_property(check, trials=16, seed=20261232)


def test_prop_smooth_preserve_volume():
    """smooth(preserve_volume=True) keeps a closed solid valid and conserves its volume."""
    base = wf.datasets.orebody(points=10, sections=5)

    def check(rng: np.random.Generator) -> None:
        scales = rng.uniform(0.5, 2.0, 3)
        rot = _random_rotation_3x3(rng)
        mat = np.eye(4)
        mat[:3, :3] = rot @ np.diag(scales)
        mat[:3, 3] = rng.uniform(-20.0, 20.0, 3)
        m = base.transform(mat)
        iters = int(rng.integers(1, 5))
        lam = float(rng.uniform(0.15, 0.5))
        smoothed = m.smooth(iterations=iters, lambda_=lam, preserve_volume=True)
        assert smoothed.is_closed
        assert np.array_equal(smoothed.triangles, m.triangles)
        assert close(smoothed.volume, m.volume, rel=1e-9)

    run_property(check, trials=12, seed=20261233)


def test_prop_extrude_analytic_volume():
    """Extruding a horizontal closed polygon (with or without a hole) gives volume == area * |dz|."""

    def check(rng: np.random.Generator) -> None:
        n_outer = int(rng.integers(4, 9))
        base = np.linspace(0.0, 2.0 * np.pi, n_outer, endpoint=False)
        angles = base + rng.uniform(-0.3 * np.pi / n_outer, 0.3 * np.pi / n_outer, n_outer)
        radii = rng.uniform(3.0, 6.0, n_outer)
        z0 = float(rng.uniform(-10.0, 10.0))
        outer = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), np.full(n_outer, z0)])

        with_hole = bool(rng.integers(0, 2))
        if with_hole:
            n_inner = int(rng.integers(3, 7))
            i_base = np.linspace(0.0, 2.0 * np.pi, n_inner, endpoint=False)
            i_angles = i_base + rng.uniform(-0.3 * np.pi / n_inner, 0.3 * np.pi / n_inner, n_inner)
            i_radii = rng.uniform(0.4, 1.5, n_inner)
            hole = np.column_stack(
                [i_radii * np.cos(i_angles), i_radii * np.sin(i_angles), np.full(n_inner, z0)]
            )
            ring = wf.Polylines([outer, hole], closed=[True, True], features=[0, 0])
        else:
            ring = wf.Polylines([outer], closed=[True])

        dz = float(rng.uniform(0.5, 8.0)) * (1.0 if bool(rng.integers(0, 2)) else -1.0)
        vec = [float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0)), dz]
        solid = wf.extrude(ring, vec)
        assert solid.is_solid
        assert close(solid.volume, float(ring.area().sum()) * abs(dz), rel=1e-9)

    run_property(check, trials=20, seed=20261234)


def test_prop_format_roundtrip_and_dxf_units(tmp_path):
    """Mesh geometry round-trips across all formats, and DXF preserves all length units including yd and us_ft."""
    formats = [
        ("m.obj", {}),
        ("m.off", {}),
        ("m_bin.ply", {"ascii": False}),
        ("m_asc.ply", {"ascii": True}),
        ("m.stl", {"ascii": True}),
        ("m_bin.vtk", {"ascii": False}),
        ("m_asc.vtk", {"ascii": True}),
        ("m.vtu", {}),
        ("m.vtp", {}),
        ("m.dxf", {"dxf_entity": "3dface"}),
        ("m_pf.dxf", {"dxf_entity": "polyface"}),
        ("m_bin.msh", {"ascii": False}),
        ("m_asc.msh", {"ascii": True}),
        ("m.mesh", {}),
        ("m_tr.csv", {}),
    ]

    def check(rng: np.random.Generator) -> None:
        m = _random_box(rng, scale=50.0)
        for fname, kw in formats:
            path = tmp_path / fname
            wf.write(path, m, **kw)
            back = wf.read_mesh(path)
            assert back.is_solid, fname
            assert close(back.volume, m.volume, rel=1e-8), fname
            assert close(back.area, m.area, rel=1e-8), fname

    run_property(check, trials=4, seed=20261235)

    # Every DXF unit (including yd and us_ft) must round-trip losslessly.
    rng = np.random.default_rng(20261236)
    for unit in _DXF_UNITS:
        m = _random_box(rng, scale=20.0, length_unit=unit)
        path = tmp_path / f"unit_{unit}.dxf"
        wf.write(path, m)
        data = wf.read(path)
        assert data.length_unit == unit, unit
        assert data.mesh is not None and data.mesh.length_unit == unit, unit
        assert data.mesh.is_solid and close(data.mesh.volume, m.volume, rel=1e-8), unit
