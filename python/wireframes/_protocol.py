"""Read and write the ``__minetypes__`` protocol, version 1.

The producer side lives in the extension. This module checks dicts by hand and
turns them into wireframes objects, block fractions and drillhole runs.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._wireframes import Mesh, PointSet, Polylines, Table
from .errors import InvalidInput

_OWN = (Mesh, PointSet, Polylines, Table)
_COLUMN_DTYPES = tuple(np.dtype(t) for t in (np.float64, np.float32, np.int64, np.int32, np.bool_))
_WIDEN_DTYPES = {np.dtype(np.float32): np.float64, np.dtype(np.int32): np.int64}
_KINDS = {
    "table",
    "categories",
    "grid",
    "block_model",
    "point_set",
    "mesh",
    "polylines",
    "drillholes",
    "intervals",
    "composites",
    "seismic_volume",
    "prestack_volume",
}
_LAYOUT_NONE = {
    "regular": (("index", "parent", "offset", "scale", "subgrid"), "a regular block model"),
    "masked": (("parent", "offset", "scale", "subgrid"), "a masked block model"),
    "subblocked": (("index",), "a sub-blocked model"),
}
_RUN_DTYPES = {
    "from": np.float64,
    "to": np.float64,
    "inside": bool,
    "entry_face": np.int64,
    "exit_face": np.int64,
    "hole_index": np.int64,
}

_array_block_fraction = None
_array_trace_intervals = None
_bad = InvalidInput


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _require(d: Mapping[str, Any], key: str) -> Any:
    if key not in d:
        raise _bad(f"key {key!r} is missing")
    return d[key]


def _protocol_dict(obj: Any) -> dict[str, Any] | None:
    method = getattr(obj, "__minetypes__", None)
    if callable(method) and not isinstance(obj, dict):
        spec = method()
        if not isinstance(spec, dict):
            raise _bad("__minetypes__ must return a dict")
        return spec
    return obj if isinstance(obj, dict) else None


def _as_dict(obj: Any) -> dict[str, Any]:
    spec = _protocol_dict(obj)
    if spec is None:
        raise _bad("expected a protocol dict or an object with __minetypes__")
    return spec


def _foreign(obj: Any) -> dict[str, Any] | None:
    """Protocol dict of something that is not already a wireframes container."""
    if isinstance(obj, _OWN):
        return None
    if isinstance(obj, dict):
        return obj if "protocol" in obj and "kind" in obj else None
    return _protocol_dict(obj)


def _header(d: Mapping[str, Any], kind: str) -> tuple[str | None, str | None]:
    proto = _require(d, "protocol")
    if not _is_int(proto) or int(proto) != 1:
        raise _bad(f"key 'protocol' must be 1, not {proto!r}")
    got = _require(d, "kind")
    if got != kind:
        msg = (
            f"key 'kind' is {got!r}, which is not a protocol kind"
            if got not in _KINDS
            else f"key 'kind' must be {kind!r}, not {got!r}"
        )
        raise _bad(msg)
    labels: list[str | None] = []
    for key in ("crs", "length_unit"):
        val = _require(d, key)
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise _bad(f"key {key!r} is blank; use None when it is undeclared")
        labels.append(val)
    return labels[0], labels[1]


def _check_array(
    array: Any,
    key: str,
    dtype: Any = None,
    *,
    ndim: int = 1,
    cols: int | None = None,
    length: int | None = None,
    finite: bool = False,
) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise _bad(f"key {key!r} must be a numpy array")
    if dtype is not None and array.dtype != np.dtype(dtype):
        raise _bad(f"key {key!r} must be dtype {np.dtype(dtype).name}, not {array.dtype}")
    if array.ndim != ndim:
        raise _bad(f"key {key!r} must have {ndim} dimensions, not shape {array.shape}")
    if cols is not None and array.shape[-1] != cols:
        raise _bad(f"key {key!r} must have shape (..., {cols}), not {array.shape}")
    if length is not None and array.shape[0] != length:
        raise _bad(f"key {key!r} must have length {length}, not {array.shape[0]}")
    if not array.flags.c_contiguous:
        raise _bad(f"key {key!r} must be C-contiguous")
    if array.dtype.byteorder not in "=|" and array.dtype.byteorder != ("<" if np.little_endian else ">"):
        raise _bad(f"key {key!r} must be native-endian")
    if finite and not np.isfinite(array).all():
        raise _bad(f"key {key!r} must be finite")
    return array


def _get_array(d: Mapping[str, Any], key: str, *args: Any, **kwargs: Any) -> np.ndarray:
    return _check_array(_require(d, key), key, *args, **kwargs)


def _all_nonempty_str(items: Sequence[Any]) -> bool:
    return all(isinstance(s, str) and s != "" for s in items)


def _coords(
    d: Mapping[str, Any],
    key: str = "coords",
    *,
    length: int | None = None,
    max_rows: tuple[int, str] | None = None,
) -> np.ndarray:
    coords = _get_array(d, key, np.float64, ndim=2, cols=3, length=length, finite=True)
    if max_rows is not None and coords.shape[0] > max_rows[0]:
        raise _bad(f"key {key!r} has {coords.shape[0]} rows; {max_rows[1]} at most {max_rows[0]}")
    return coords


def _dict(d: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = _require(d, key)
    if not isinstance(value, dict):
        raise _bad(f"key {key!r} must be a dict")
    return value


def _check_columns(
    d: Mapping[str, Any], length: int, *, check_dtype: bool = False, check_inf: bool = False
) -> None:
    for name, array in _dict(d, "columns").items():
        _check_array(array, name, length=length)
        if check_inf and array.dtype.kind == "f" and np.isinf(array).any():
            raise _bad(f"key {name!r} must not contain infinity")
        if check_dtype and array.dtype.kind not in "UT" and array.dtype not in _COLUMN_DTYPES:
            raise _bad(f"key {name!r} has dtype {array.dtype}, which a column does not use")
    _dict(d, "units")
    _dict(d, "categories")


def _check_sorted_ids(arr: np.ndarray, upper: int, msg: str, *, strict: bool = False) -> None:
    if not arr.size:
        return
    bad_order = np.any(arr[1:] <= arr[:-1]) if strict else np.any(arr[1:] < arr[:-1])
    bad_range = (
        np.any(arr >= np.uint64(upper)) if arr.dtype.kind == "u" else np.any((arr < 0) | (arr >= upper))
    )
    if bad_order or bad_range:
        raise _bad(msg)


def _category(name: str, entry: Any) -> list[str]:
    if not isinstance(entry, dict):
        raise _bad(f"category {name!r} must be a dict")
    for key in ("names", "colors", "mapping", "other"):
        if key not in entry:
            raise _bad(f"category {name!r} is missing key {key!r}")
    names = list(entry["names"])
    if not names or len(set(names)) != len(names) or not _all_nonempty_str(names):
        raise _bad(f"category {name!r} names must be distinct and non-empty")
    colors = entry["colors"]
    if colors is not None:
        colors = list(colors)
        if len(colors) != len(names) or not _all_nonempty_str(colors):
            raise _bad(f"category {name!r} colors must be non-empty strings, one per name")
    mapping = entry["mapping"]
    if not isinstance(mapping, dict):
        raise _bad(f"category {name!r} mapping must be a dict")
    if any(
        not isinstance(k, str) or not isinstance(v, str) or k in names or v not in names
        for k, v in mapping.items()
    ):
        raise _bad(f"category {name!r} mapping must send an alias to a name")
    if entry["other"] is not None and entry["other"] != names[-1]:
        raise _bad(f"category {name!r} other must equal the last name")
    return names


def _column_values(name: str, array: np.ndarray, entry: Any) -> Any:
    """Values ``Table`` can store. Category columns become text, or bool for false/true."""
    if entry is not None:
        names = _category(name, entry)
        _check_array(array, name, np.int32)
        if np.any((array < -1) | (array >= len(names))):
            raise _bad(f"key {name!r} has a code outside -1 .. {len(names) - 1}")
        is_bool = (
            names == ["false", "true"]
            and entry["colors"] is None
            and entry["mapping"] == {}
            and entry["other"] is None
        )
        vals: Sequence[Any] = (False, True) if is_bool else names
        return [None if int(code) < 0 else vals[int(code)] for code in array]
    _check_array(array, name)
    if array.dtype.kind in "UT":
        return [str(item) for item in array.tolist()]
    if array.dtype not in _COLUMN_DTYPES:
        raise _bad(f"key {name!r} has dtype {array.dtype}, which a column does not use")
    if array.dtype.kind == "f" and np.isinf(array).any():
        raise _bad(f"key {name!r} must not contain infinity")
    widen = _WIDEN_DTYPES.get(array.dtype)
    return np.array(array, dtype=widen) if widen is not None else array


def _columns_table(d: Mapping[str, Any], rows: int, prefix: str = "") -> Table:
    columns, units, categories = (_dict(d, f"{prefix}{k}") for k in ("columns", "units", "categories"))
    for name in categories:
        if name not in columns:
            raise _bad(f"key 'categories' names {name!r}, which is not a column")
    built: dict[str, Any] = {}
    for name, array in columns.items():
        if not isinstance(name, str) or not name:
            raise _bad("a column name is empty")
        if not isinstance(array, np.ndarray) or array.shape != (rows,):
            raise _bad(f"key {name!r} must have shape ({rows},), not {getattr(array, 'shape', None)}")
        built[name] = _column_values(name, array, categories.get(name))
    for name, unit in units.items():
        if name not in built:
            raise _bad(f"key 'units' names {name!r}, which is not a column")
        if not isinstance(unit, str) or not unit:
            raise _bad(f"column {name!r} has a blank unit")
    table = Table(built) if built else Table._with_rows(rows)
    if table.num_rows != rows:
        raise _bad(f"key 'rows' is {rows}, but the columns have length {table.num_rows}")
    for name, unit in units.items():
        table = table.with_column(name, built[name], unit=unit)
    return table


def _table_from(d: Mapping[str, Any], crs: str | None, length_unit: str | None) -> Table:
    if crs is not None or length_unit is not None:
        raise _bad("a wireframes Table stores no crs or length_unit; both must be None")
    rows = _require(d, "rows")
    if not _is_int(rows) or int(rows) < 0:
        raise _bad(f"key 'rows' must be an integer >= 0, not {rows!r}")
    return _columns_table(d, int(rows))


def _mesh_from(d: Mapping[str, Any], crs: str | None, length_unit: str | None) -> Mesh:
    for key in ("columns", "units", "categories"):
        if _dict(d, key):
            raise _bad(f"key {key!r} on a mesh must be empty")
    coords = _coords(d, max_rows=(2**32 - 1, "a mesh allows"))
    triangles = _get_array(d, "triangles", np.uint32, ndim=2, cols=3)
    if triangles.size and int(triangles.max()) >= coords.shape[0]:
        raise _bad("key 'triangles' indexes a vertex that coords does not have")
    return Mesh(
        coords,
        triangles,
        vertex_attributes=_columns_table(d, coords.shape[0], "vertex_"),
        face_attributes=_columns_table(d, triangles.shape[0], "face_"),
        crs=crs,
        length_unit=length_unit,
    )


def _offsets(d: Mapping[str, Any], key: str, total: int) -> np.ndarray:
    offsets = _get_array(d, key, np.uint32)
    if offsets.size == 0 or int(offsets[0]) != 0 or int(offsets[-1]) != total:
        raise _bad(f"key {key!r} must start at 0 and end at {total}")
    if np.any(np.diff(offsets.astype(np.int64)) < 0):
        raise _bad(f"key {key!r} must be non-decreasing")
    return offsets


def _polylines_from(d: Mapping[str, Any], crs: str | None, length_unit: str | None) -> Polylines:
    coords = _coords(d, max_rows=(2**31 - 1, "polylines allow"))
    parts = _offsets(d, "part_offsets", coords.shape[0])
    n_parts = len(parts) - 1
    features = _offsets(d, "feature_offsets", n_parts)
    closed = _get_array(d, "closed", np.bool_, length=n_parts)
    for p, (count, ring) in enumerate(zip(np.diff(parts.astype(np.int64)), closed, strict=True)):
        need = 3 if ring else 2
        if int(count) < need:
            noun = "vertex" if int(count) == 1 else "vertices"
            raise _bad(
                f"part {p} has {int(count)} {noun}; {'closed' if ring else 'open'} parts need at least {need}. "
                "A single point belongs in a PointSet"
            )
    feature_of_part = [
        f for f, (a, b) in enumerate(itertools.pairwise(features)) for _ in range(int(b) - int(a))
    ]
    pieces = [coords[int(a) : int(b)] for a, b in itertools.pairwise(parts)]
    return Polylines(
        pieces,
        closed=closed.tolist(),
        features=feature_of_part,
        attributes=_columns_table(d, len(features) - 1),
        vertex_attributes=_columns_table(d, coords.shape[0], "vertex_"),
        crs=crs,
        length_unit=length_unit,
    )


def _points_from(d: Mapping[str, Any], crs: str | None, length_unit: str | None) -> PointSet:
    coords = _coords(d)
    return PointSet(coords, _columns_table(d, coords.shape[0]), crs=crs, length_unit=length_unit)


def _triple(d: Mapping[str, Any], key: str, *, positive: bool = False) -> np.ndarray:
    array = np.asarray(_require(d, key), dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise _bad(f"key {key!r} must be 3 finite floats")
    if positive and np.any(array <= 0):
        raise _bad(f"key {key!r} must be greater than 0")
    return array


def _int_triple(value: Any, key: str, upper: int | None, msg: str) -> tuple[int, int, int]:
    items = value.tolist() if isinstance(value, np.ndarray) else list(value)
    if len(items) != 3 or any(
        not _is_int(item) or int(item) < 1 or (upper is not None and int(item) > upper) for item in items
    ):
        raise _bad(f"key {key!r} {msg}")
    return int(items[0]), int(items[1]), int(items[2])


def _frame(rotation: np.ndarray) -> np.ndarray:
    rad = np.radians(rotation)
    (sa, sd, sr), (ca, cd, cr) = np.sin(rad), np.cos(rad)
    aniso = (
        np.array([[1.0, 0.0, 0.0], [0.0, cr, sr], [0.0, -sr, cr]])
        @ np.array([[cd, 0.0, -sd], [0.0, 1.0, 0.0], [sd, 0.0, cd]])
        @ np.array([[sa, ca, 0.0], [-ca, sa, 0.0], [0.0, 0.0, 1.0]])
    )
    return np.stack((-aniso[1], aniso[0], aniso[2]))


def _check_subgrid(subgrid: Any, offset: np.ndarray, scale: np.ndarray) -> None:
    if subgrid is None:
        return
    m = np.array(
        _int_triple(subgrid, "subgrid", 2**32 - 1, "must be 3 integers in 1 .. 2**32 - 1, or None"),
        dtype=np.float32,
    )
    half = np.float32(0.5) * scale
    for edge in ((offset - half) * m, (offset + half) * m):
        nearest = np.rint(edge)
        if np.any(np.abs(edge - nearest) > np.float32(1e-5)) or np.any((nearest < 0) | (nearest > m)):
            raise _bad("key 'subgrid' does not match offset and scale")


def _blocks(d: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    kind = d["kind"]
    _header(d, kind)
    origin, size, rotation = _triple(d, "origin"), _triple(d, "size", positive=True), _triple(d, "rotation")
    raw_count = _require(d, "count")
    nx, ny, nz = _int_triple(raw_count, "count", None, f"must be 3 integers >= 1, not {raw_count!r}")
    n_parent = nx * ny * nz
    if n_parent > 2**63 - 1:
        raise _bad("key 'count' has more cells than a signed 64-bit integer holds")
    layout = "regular" if kind == "grid" else _require(d, "layout")
    if layout not in _LAYOUT_NONE:
        raise _bad(f"key 'layout' must be 'regular', 'masked' or 'subblocked', not {layout!r}")
    if kind != "grid":
        none_keys, label = _LAYOUT_NONE[layout]
        for key in none_keys:
            if _require(d, key) is not None:
                raise _bad(f"key {key!r} must be None on {label}")
    if layout == "subblocked":
        index = _get_array(d, "parent", np.uint64)
        _check_sorted_ids(index, n_parent, "key 'parent' must be non-decreasing and address a parent cell")
        offset = _get_array(d, "offset", np.float32, ndim=2, cols=3, length=len(index))
        raw_scale = _get_array(d, "scale", np.float32, ndim=2, cols=3, length=len(index))
        if not np.isfinite(offset).all() or np.any((offset <= 0) | (offset >= 1)):
            raise _bad("key 'offset' must be finite and inside (0, 1)")
        if not np.isfinite(raw_scale).all() or np.any((raw_scale <= 0) | (raw_scale > 1)):
            raise _bad("key 'scale' must be finite and inside (0, 1]")
        half = np.float32(0.5) * raw_scale
        if np.any(offset - half < np.float32(-1e-6)) or np.any(offset + half > np.float32(1 + 1e-6)):
            raise _bad("key 'offset' and 'scale' put a sub-block outside its parent cell")
        _check_subgrid(_require(d, "subgrid"), offset, raw_scale)
        centre, scale = offset.astype(np.float64), raw_scale.astype(np.float64)
    else:
        if layout == "masked":
            index = _get_array(d, "index", np.uint64)
            _check_sorted_ids(
                index,
                n_parent,
                "key 'index' must be strictly increasing and address a parent cell",
                strict=True,
            )
        else:
            index = np.arange(n_parent, dtype=np.uint64)
        centre = np.full((len(index), 3), 0.5, dtype=np.float64)
        scale = np.ones((len(index), 3), dtype=np.float64)
    _check_columns(d, len(index), check_dtype=True, check_inf=True)
    frame = _frame(rotation)
    ijk = np.column_stack(
        (index % np.uint64(nx), (index // np.uint64(nx)) % np.uint64(ny), index // np.uint64(nx * ny))
    )
    centroids = origin + ((ijk.astype(np.float64) + centre) * size) @ frame
    axes = np.ascontiguousarray(frame.T)
    return centroids, scale * size, None if np.array_equal(axes, np.eye(3)) else axes


def _fractions(mesh: Mesh, spec: Mapping[str, Any]) -> np.ndarray:
    centroids, world, axes = _blocks(spec)
    n = len(centroids)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    keys = np.ascontiguousarray(world).view(np.uint8).reshape(n, -1)
    order = np.lexsort(keys.T) if n > 1 else np.arange(n)
    sorted_w = world[order]
    splits = np.flatnonzero(np.any(sorted_w[1:] != sorted_w[:-1], axis=1)) + 1
    out = np.empty(n, dtype=np.float64)
    for chosen in np.split(order, splits):
        out[chosen] = _array_block_fraction(mesh, centroids[chosen], world[chosen[0]], rotation=axes)
    return out


def block_fraction(self: Mesh, centroids: Any, size: Any = None, *, rotation: Any = None) -> np.ndarray:
    """Fraction of each block inside the solid.

    Parameters
    ----------
    centroids : array_like, PointSet, Mesh, or protocol object
        ``(n, 3)`` block centres, or one object of kind ``grid`` or
        ``block_model``. A protocol object is the only argument: its
        ``origin``, ``size``, ``count`` and ``rotation`` place the blocks,
        and a sub-blocked model uses ``parent``, ``offset`` and ``scale``.
    size : array_like, optional
        Block size along its three axes, positive. Omit it for a protocol
        object. One size applies to every centre in an array call.
    rotation : array_like, optional
        ``(3, 3)`` matrix whose columns are the block axes in world
        coordinates (orthonormal, determinant +1). Omit it for a protocol
        object. None is axis-aligned.

    Returns
    -------
    numpy.ndarray
        Values in ``[0, 1]``, one per centre or per protocol row. Over blocks
        that cover the solid, fraction times block volume sums to the solid
        volume. A sub-block volume is ``dx * dy * dz * su * sv * sw`` with
        the float32 scale widened before the product.

    Raises
    ------
    InvalidMesh
        When the mesh is not a solid; ``report`` holds the validation.
    InvalidInput
        When ``size`` is not three positive finite values, ``rotation`` is
        not a rotation matrix, or the protocol dict breaks a key, dtype,
        shape, contiguity or endian rule. The message names the key or the
        kind.

    Examples
    --------
    >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    >>> m.block_fraction([[2, 1, 1], [1, 1, 1]], [1, 1, 1]).tolist()
    [0.5, 1.0]
    """
    spec = _foreign(centroids)
    if spec is not None:
        if size is not None or rotation is not None:
            raise _bad(
                "block_fraction reads size and rotation from a grid or block_model; pass that object alone"
            )
        kind = spec.get("kind", None)
        if kind not in ("grid", "block_model"):
            shown = kind if "kind" in spec else None
            raise _bad(f"block_fraction accepts kind 'grid' or 'block_model', not {shown!r}")
        return _fractions(self, spec)
    if size is None:
        raise _bad("block_fraction needs a size, or one grid or block_model protocol object")
    return _array_block_fraction(self, centroids, size, rotation=rotation)


def _sequence_str(value: Any, key: str, *, distinct: bool) -> list[str]:
    if isinstance(value, np.ndarray):
        items = value.tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = list(value)
    else:
        raise _bad(f"key {key!r} must be a sequence of strings")
    if not _all_nonempty_str(items):
        raise _bad(f"key {key!r} must be non-empty strings")
    if distinct and len(set(items)) != len(items):
        raise _bad(f"key {key!r} has a repeated id")
    return items


def _hole_table(spec: Any, key: str, cols: tuple[str, ...]) -> tuple[np.ndarray, list[np.ndarray]] | None:
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise _bad(f"key {key!r} must be a dict or None")
    hole = _get_array(spec, "hole_index", np.int32)
    return hole, [_get_array(spec, c, np.float64, length=len(hole), finite=True) for c in cols]


def _check_survey(survey: Any, holes: int) -> None:
    parsed = _hole_table(survey, "survey", ("depth", "azimuth", "dip"))
    if parsed is None:
        return
    hole, (depth, azimuth, dip) = parsed
    _check_sorted_ids(hole, holes, "key 'hole_index' must be sorted and address a hole")
    if np.any(depth < 0) or np.any((azimuth < 0) | (azimuth >= 360)) or np.any((dip < -90) | (dip > 90)):
        raise _bad("key 'survey' has a depth, azimuth or dip outside its range")
    if np.any((hole[1:] == hole[:-1]) & (depth[1:] <= depth[:-1])):
        raise _bad("key 'depth' must be strictly increasing inside a hole")


def _check_intervals(spec: Any, holes: int, key: str) -> None:
    parsed = _hole_table(spec, key, ("from_depth", "to_depth"))
    if parsed is None:
        return
    hole, (start, end) = parsed
    _check_columns(spec, len(hole), check_inf=True)
    if not hole.size:
        return
    _check_sorted_ids(hole, holes, f"key {key!r} hole_index must be sorted and address a hole")
    if np.any(start < 0) or np.any(end <= start):
        raise _bad(f"key {key!r} needs 0 <= from_depth < to_depth")
    if np.any((hole[1:] == hole[:-1]) & (start[1:] < end[:-1] - 1e-9)):
        raise _bad(f"key {key!r} has overlapping intervals")


def _drillholes(d: Mapping[str, Any]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    _header(d, "drillholes")
    holes = _sequence_str(_require(d, "holes"), "holes", distinct=True)
    n_holes = len(holes)
    _coords(d, length=n_holes)
    _check_columns(d, n_holes)
    _check_survey(_require(d, "survey"), n_holes)
    _check_intervals(_require(d, "intervals"), n_holes, "intervals")
    for name, table in _dict(d, "tables").items():
        _check_intervals(table, n_holes, name)
    method = _require(d, "method")
    if method not in ("minimum_curvature", "tangential", "balanced_tangential"):
        raise _bad(f"key 'method' must name a desurvey method, not {method!r}")
    path = _coords(d, "path_coords")
    depth = _get_array(d, "path_depths", np.float64, length=len(path), finite=True)
    offsets = _offsets(d, "path_offsets", len(path))
    if len(offsets) != n_holes + 1:
        raise _bad("key 'path_offsets' must have one entry more than holes")
    runs = []
    for h, (a, b) in enumerate(itertools.pairwise(offsets)):
        a, b = int(a), int(b)
        if b - a < 2:
            raise _bad(f"hole {h} has {b - a} path vertices; a hole needs at least 2")
        taken = depth[a:b]
        if np.any(np.diff(taken) <= 0):
            raise _bad("key 'path_depths' must be strictly increasing inside a hole")
        runs.append((h, path[a:b], taken))
    return runs


def _runs_table(parts: list[tuple[int, Table]]) -> Table:
    if not parts:
        return Table({name: np.zeros(0, dtype=dtype) for name, dtype in _RUN_DTYPES.items()})
    rows: dict[str, list[Any]] = {name: [] for name in _RUN_DTYPES}
    for hole, iv in parts:
        for name in ("from", "to"):
            rows[name].extend(iv[name].tolist())
        rows["inside"].extend(bool(v) for v in iv["inside"].tolist())
        for name in ("entry_face", "exit_face"):
            rows[name].extend(int(v) if ok else None for v, ok in zip(iv[name], iv.mask(name), strict=True))
        rows["hole_index"].extend([hole] * len(iv))
    return Table(rows)


def trace_intervals(self: Mesh, trace: Any, depths: Any = None) -> Table:
    """Inside and outside runs of a trace through the solid.

    Parameters
    ----------
    trace : array_like or protocol object
        ``(n, 3)`` desurveyed vertices, or one object of kind ``drillholes``.
        A drillholes object is the only argument. Each hole is the slice of
        ``path_coords`` and ``path_depths`` between ``path_offsets``.
    depths : array_like, optional
        Measured depth of each vertex, non-decreasing. Omit it for a
        drillholes object.

    Returns
    -------
    Table
        ``from``, ``to``, ``inside`` (alternating), ``entry_face`` and
        ``exit_face`` (int64, null where a run starts or ends at an end of
        the trace instead of at a face; null reads as 0, so check
        ``Table.mask``). A drillholes object also returns ``hole_index``,
        the position in ``holes``, stored as int64. The rows of one hole
        stay together, and holes stay in order. The runs of one trace cover
        ``depths[0]`` to ``depths[-1]``.

    Raises
    ------
    InvalidMesh
        When the mesh is not a solid; ``report`` holds the validation.
    InvalidInput
        When the depths decrease, their count differs from the vertex count,
        or the protocol dict breaks a key, dtype, shape, contiguity or endian
        rule. The message names the key or the kind.

    Examples
    --------
    >>> m = wf.datasets.box([0, 0, 0], [2, 2, 2])
    >>> runs = m.trace_intervals([[1, 1, -1], [1, 1, 3]], [0.0, 4.0])
    >>> runs["from"].tolist(), runs["to"].tolist(), runs["inside"].tolist()
    ([0.0, 1.0, 3.0], [1.0, 3.0, 4.0], [False, True, False])
    """
    spec = _foreign(trace)
    if spec is not None:
        if depths is not None:
            raise _bad("trace_intervals reads depths from a drillholes object; pass that object alone")
        kind = spec.get("kind", None)
        if kind != "drillholes":
            raise _bad(f"trace_intervals accepts kind 'drillholes', not {kind!r}")
        runs = _drillholes(spec)
        parts = [(hole, _array_trace_intervals(self, xyz, depth)) for hole, xyz, depth in runs]
        return _runs_table(parts)
    if depths is None:
        raise _bad("trace_intervals needs depths, or one drillholes protocol object")
    return _array_trace_intervals(self, trace, depths)


_FROM_DOC = """\
Build this object from a protocol dict or from an object with ``__minetypes__``.

Parameters
----------
obj : dict or object
    A dict of protocol version 1, or an object whose ``__minetypes__``
    returns one, of this kind.

Returns
-------
{kind}
    Geometry and columns copied into a wireframes object. The input arrays
    are read and not written. A float32 column widens to float64. An int32
    column that is not a category widens to int64. A category column becomes
    the category name as text, with a null where the code is -1. The pair
    ``["false", "true"]`` with no colors and no mapping becomes a bool
    column. Colors and the mapping are not stored.

Raises
------
InvalidInput
    When the kind, a key, a dtype, a shape, contiguity or endianness does
    not match the protocol. The message names the key or the kind. An open
    part with one vertex names ``PointSet``.

Examples
--------
>>> box = wf.datasets.box([0, 0, 0], [1, 1, 1])
>>> wf.Mesh.from_minetypes(box.__minetypes__()).volume
1.0
"""


def _make_from_minetypes(cls: type, kind: str, build: Any) -> staticmethod:
    def from_minetypes(obj: Any) -> Any:
        d = _as_dict(obj)
        return build(d, *_header(d, kind))

    from_minetypes.__qualname__ = f"{cls.__name__}.from_minetypes"
    from_minetypes.__doc__ = _FROM_DOC.format(kind=cls.__name__)
    return staticmethod(from_minetypes)


def install() -> None:
    global _array_block_fraction, _array_trace_intervals
    if _array_block_fraction is not None:
        return
    _array_block_fraction = Mesh.block_fraction
    _array_trace_intervals = Mesh.trace_intervals
    Mesh.block_fraction = block_fraction
    Mesh.trace_intervals = trace_intervals
    for cls, kind, build in (
        (Table, "table", _table_from),
        (Mesh, "mesh", _mesh_from),
        (Polylines, "polylines", _polylines_from),
        (PointSet, "point_set", _points_from),
    ):
        cls.from_minetypes = _make_from_minetypes(cls, kind, build)

    def __arrow_c_stream__(self: Table, requested_schema: Any = None) -> Any:
        """Arrow C stream of this table; nulls stay null. Needs pyarrow.

        Examples
        --------
        >>> t = wf.Table({"au": [1.0, None]})
        >>> import pyarrow as pa
        >>> pa.RecordBatchReader.from_stream(t).read_all().column("au").null_count
        1
        """
        return self.to_pyarrow().__arrow_c_stream__(requested_schema)

    Table.__arrow_c_stream__ = __arrow_c_stream__
