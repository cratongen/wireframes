"""Pure-Python accessors and conversions shared by the compiled containers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from os import PathLike
from typing import Any, NamedTuple

import numpy as np

from . import _wireframes
from ._wireframes import Mesh, PointSet, Polylines, Table
from .errors import InvalidInput


class Dataset(NamedTuple):
    """Everything one file holds.

    Attributes
    ----------
    mesh : Mesh or None
        Triangles of the file, polygons fanned from their first corner.
    polylines : Polylines or None
        Lines and rings of the file.
    points : PointSet or None
        Isolated points of the file.
    grid : UnstructuredGrid or None
        Volume cells of a ``.vtu`` or ``.vtk`` file.
    length_unit : str or None
        Unit the file declares (DXF ``$INSUNITS``), never applied as a rescale.
    warnings : list of str
        What the reader skipped, such as ``"skipped 3 INSERT entities"``.
    """

    mesh: Mesh | None
    polylines: Polylines | None
    points: PointSet | None
    grid: _wireframes.UnstructuredGrid | None
    length_unit: str | None
    warnings: list[str]


def read(path: str | PathLike[str], *, crs: str | None = None, length_unit: str | None = None) -> Dataset:
    """Everything in the file at `path`.

    Parameters
    ----------
    path : str or PathLike
        File to read; the extension picks the format (``.obj``, ``.ply``, ``.off``, ``.stl``, ``.dxf``,
        ``.vtk``, ``.vtu``, ``.vtp``, Gmsh ``.msh``, Medit ``.mesh``, or a Datamine ``_tr.csv``/``_pt.csv``
        pair named by either file).
    crs : str, optional
        Coordinate reference system label set on every returned object.
    length_unit : str, optional
        Length unit set on every returned object; None takes the unit the file declares.

    Returns
    -------
    Dataset
        Mesh, polylines, points, grid, the file's length unit and reader warnings.

    Raises
    ------
    FileError
        When the file cannot be read or its content is malformed.
    InvalidInput
        When `length_unit` disagrees with the unit the file declares.

    Notes
    -----
    Readers never repair or rescale what they read. A DXF is read from model space only: paper space entities
    and ``INSERT`` block references are skipped and counted in `warnings`. A ``3DFACE`` whose fourth corner
    repeats the third is a triangle, a quad is split into two with a face column ``polygon``, and corners stored
    per face are merged only where their coordinates are equal, so touching solids share their contact vertices.
    The entity ``layer`` and ``color`` become columns. A Datamine pair may use ``,`` or ``;`` between fields
    (with ``,`` as the decimal mark under ``;``), a row of field types under the header, gaps in ``PID`` and
    ``-1.0E30`` for an absent value, which reads as null. Columns after ``PID1 PID2 PID3`` become face columns,
    text when any value is quoted or not numeric.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> wf.write(folder / "box.obj", wf.datasets.box([0, 0, 0], [2, 2, 2]))
    >>> data = wf.read(folder / "box.obj")
    >>> data.mesh.volume, data.polylines, data.warnings
    (8.0, None, [])
    """
    return Dataset(*_wireframes._read(path, crs=crs, length_unit=length_unit))


def _is_null(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _column(values: Any) -> tuple[str, Any, Any]:
    """``(kind, data, valid)`` of a column given as an array or sequence; ``valid`` is None when no row is null."""
    a = np.asarray(values)
    if a.ndim != 1:
        raise InvalidInput(f"column values must be one-dimensional, got shape {a.shape}")
    kind = a.dtype.kind
    if kind in "biu":
        if a.dtype == np.uint64 and a.size and int(a.max()) >= (1 << 63):
            raise InvalidInput("uint64 values exceed int64 range")
        tag, dt = ("bool", bool) if kind == "b" else ("int64", np.int64)
        return tag, np.ascontiguousarray(a, dtype=dt), None
    if kind == "f":
        data = np.ascontiguousarray(a, dtype=np.float64)
        valid = ~np.isnan(data)
        return "float64", data, None if valid.all() else valid
    if kind in "US":
        return "utf8", [str(x) for x in a.tolist()], None
    items = a.tolist()
    valid = np.array([not _is_null(x) for x in items], dtype=bool)
    pairs = list(zip(items, valid, strict=True))
    present = [x for x, ok in pairs if ok]
    mask = None if valid.all() else valid
    if present:
        if all(isinstance(x, str) for x in present):
            return "utf8", [x if ok else "" for x, ok in pairs], mask
        if all(isinstance(x, (bool, np.bool_)) for x in present):
            return "bool", np.array([bool(x) if ok else False for x, ok in pairs]), mask
        if all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in present):
            if any(int(x) < -(1 << 63) or int(x) >= (1 << 63) for x in present):
                raise InvalidInput("integer values exceed int64 range")
            return "int64", np.array([int(x) if ok else 0 for x, ok in pairs], dtype=np.int64), mask
    try:
        return "float64", np.array([float(x) if ok else np.nan for x, ok in pairs], dtype=np.float64), mask
    except (TypeError, ValueError):
        raise InvalidInput("column values must be all numbers, all booleans or all strings") from None


def _require(module: str, method: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{method} needs {module}: pip install {module}") from e


def _cols(table: Table):
    for name in table.column_names:
        yield name, table.column(name), table.mask(name)


def _to_pyarrow(self: Table) -> Any:
    """The table as a pyarrow Table, nulls kept; needs pyarrow.

    Examples
    --------
    >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    >>> t.to_pyarrow()["au"].null_count
    1
    """
    pa = _require("pyarrow", "to_pyarrow")
    arrays = {
        name: pa.array([x if ok else None for x, ok in zip(v, m, strict=True)], pa.string())
        if v.dtype == object
        else pa.array(v, mask=None if m.all() else ~m)
        for name, v, m in _cols(self)
    }
    return pa.table(arrays) if arrays else pa.table({}).slice(0, 0)


def _to_polars(self: Table) -> Any:
    """The table as a polars DataFrame, nulls kept; needs polars.

    Examples
    --------
    >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    >>> t.to_polars()["au"].null_count()
    1
    """
    pl = _require("polars", "to_polars")
    dtypes = {"f": pl.Float64, "i": pl.Int64, "b": pl.Boolean, "O": pl.String}
    return pl.DataFrame(
        [
            pl.Series(name, v)
            if m.all() and v.dtype != object
            else pl.Series(
                name,
                [x if ok else None for x, ok in zip(v.tolist(), m, strict=True)],
                dtype=dtypes[v.dtype.kind],
            )
            for name, v, m in _cols(self)
        ]
    )


def _to_pandas(self: Table) -> Any:
    """The table as a pandas DataFrame; int and bool nulls become nullable dtypes.

    Examples
    --------
    >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    >>> t.to_pandas()["hole"].tolist()
    ['A', 'B', 'C']
    """
    pd = _require("pandas", "to_pandas")
    nullable = {"i": pd.arrays.IntegerArray, "b": pd.arrays.BooleanArray}
    columns = {
        name: v if m.all() or v.dtype.kind in "fO" else nullable[v.dtype.kind](v, ~m)
        for name, v, m in _cols(self)
    }
    return pd.DataFrame(columns, index=pd.RangeIndex(self.num_rows))


def _drop_null(self: Table, *columns: str) -> Table:
    """A copy without the rows where any of `columns` is null; no names means every column.

    Parameters
    ----------
    *columns : str
        Columns to check.

    Returns
    -------
    Table
        The rows where every checked column is valid.

    Examples
    --------
    >>> t = wf.Table({"hole": ["A", "B", "C"], "au": [1.0, None, 2.5]})
    >>> t.drop_null("au")["hole"].tolist()
    ['A', 'C']
    """
    keep = np.ones(self.num_rows, dtype=bool)
    for name in columns or self.column_names:
        keep &= self.mask(name)
    return self.filter(keep)


def _from_table(
    table: Table | Mapping[str, Any],
    *,
    feature: str = "ID",
    x: str = "X",
    y: str = "Y",
    z: str | None = None,
    part: str | None = None,
    closed: bool = False,
    crs: str | None = None,
    length_unit: str | None = None,
) -> Polylines:
    """Polylines from a long table of vertices, one row per vertex.

    Consecutive rows with the same `feature` value form one feature, and within it consecutive rows with
    the same `part` value form one part. The other columns become vertex columns, and the `feature`
    column a feature column.

    Parameters
    ----------
    table : Table or mapping of str to array_like
        Vertex rows in drawing order.
    feature, x, y : str
        Columns holding the feature id and the plan coordinates.
    z : str, optional
        Column holding elevation; None sets z to 0.
    part : str, optional
        Column holding the part id within a feature; None makes each feature one part.
    closed : bool
        Whether every part is a ring; a ring does not repeat its first vertex.
    crs, length_unit : str, optional
        Labels of the result.

    Returns
    -------
    Polylines
        One feature per run of equal `feature` values.

    Examples
    --------
    >>> rows = {"ID": [1, 1, 2, 2], "X": [0, 3, 0, 0], "Y": [0, 4, 0, 2]}
    >>> wf.Polylines.from_table(rows).length().tolist()
    [5.0, 2.0]
    """
    if not isinstance(table, Table):
        table = Table(dict(table))
    n = table.num_rows
    coords = np.empty((n, 3), dtype=np.float64)
    coords[:, 0] = table[x]
    coords[:, 1] = table[y]
    coords[:, 2] = table[z] if z is not None else 0.0
    if n == 0:
        part_offsets = np.zeros(1, dtype=np.uint32)
        feature_offsets = np.zeros(1, dtype=np.uint32)
        closed_arr = np.zeros(0, dtype=bool)
        first_mask = np.zeros(0, dtype=bool)
    else:
        ids = table[feature]
        new_f_tail = ids[1:] != ids[:-1]
        first_mask = np.empty(n, dtype=bool)
        first_mask[0] = True
        first_mask[1:] = new_f_tail
        if part is not None:
            parts_of = table[part]
            new_p_tail = new_f_tail | (parts_of[1:] != parts_of[:-1])
            p_breaks = np.flatnonzero(new_p_tail) + 1
            n_parts = len(p_breaks) + 1
            part_offsets = np.empty(n_parts + 1, dtype=np.uint32)
            part_offsets[0] = 0
            part_offsets[1:-1] = p_breaks
            part_offsets[-1] = n
            f_breaks = np.flatnonzero(new_f_tail[p_breaks - 1]) + 1
            n_features = len(f_breaks) + 1
            feature_offsets = np.empty(n_features + 1, dtype=np.uint32)
            feature_offsets[0] = 0
            feature_offsets[1:-1] = f_breaks
            feature_offsets[-1] = n_parts
        else:
            p_breaks = np.flatnonzero(new_f_tail) + 1
            n_parts = len(p_breaks) + 1
            part_offsets = np.empty(n_parts + 1, dtype=np.uint32)
            part_offsets[0] = 0
            part_offsets[1:-1] = p_breaks
            part_offsets[-1] = n
            feature_offsets = np.arange(n_parts + 1, dtype=np.uint32)
        closed_arr = np.full(n_parts, bool(closed), dtype=bool)
    skip = {feature, x, y, z, part}
    return Polylines._from_buffers(
        coords,
        part_offsets,
        feature_offsets,
        closed_arr,
        attributes=table.filter(first_mask)._select([feature]),
        vertex_attributes=table._select([col for col in table.column_names if col not in skip]),
        crs=crs,
        length_unit=length_unit,
    )


def _to_points(self: Polylines) -> PointSet:
    """Every vertex as a point, with ``feature`` and ``part`` columns, the vertex columns and the feature columns.

    Returns
    -------
    PointSet
        One point per vertex, in vertex order.

    Examples
    --------
    >>> ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])
    >>> len(ring.to_points()), ring.to_points().column_names
    (4, ['feature', 'part'])
    """
    table = self.to_table()
    keep = [n for n in table.column_names if n not in ("x", "y", "z", "vertex", "closed")]
    return PointSet(self.coords, table._select(keep), crs=self.crs, length_unit=self.length_unit)


def _axis(a: int) -> property:
    names = "xyz"
    return property(lambda self: self.coords[:, a], doc=f"``(n,)`` {names[a]} coordinates.")


for _cls in (Mesh, Polylines, PointSet):
    _cls.x, _cls.y, _cls.z = (_axis(a) for a in range(3))

_FRAMES = {
    "to_polars": "a polars DataFrame",
    "to_pandas": "a pandas DataFrame",
    "to_pyarrow": "a pyarrow Table",
}
_FRAME_EXAMPLES = {
    Mesh: (
        "m = wf.datasets.box([0, 0, 0], [2, 2, 2])",
        {
            "to_polars": ('m.to_polars(on="faces").shape', "(12, 3)"),
            "to_pandas": ("m.to_pandas().shape", "(8, 3)"),
            "to_pyarrow": ("m.to_pyarrow().num_rows", "8"),
        },
    ),
    PointSet: (
        'p = wf.PointSet([[0, 0, 0], [1, 1, 1]], {"au": [1.5, 2.0]})',
        {
            "to_polars": ("p.to_polars().columns", "['x', 'y', 'z', 'au']"),
            "to_pandas": ('p.to_pandas()["au"].tolist()', "[1.5, 2.0]"),
            "to_pyarrow": ("p.to_pyarrow().column_names", "['x', 'y', 'z', 'au']"),
        },
    ),
    Polylines: (
        "ring = wf.Polylines([[[0, 0, 0], [4, 0, 0], [4, 3, 0], [0, 3, 0]]], closed=[True])",
        {
            "to_polars": ("ring.to_polars().shape", "(4, 7)"),
            "to_pandas": ('ring.to_pandas()["x"].tolist()', "[0.0, 4.0, 4.0, 0.0]"),
            "to_pyarrow": ("ring.to_pyarrow().num_rows", "4"),
        },
    ),
}


def _frame(cls: type, method: str) -> Any:
    if cls is Mesh:

        def frame(self: Mesh, *, on: str = "vertices") -> Any:
            return getattr(self.to_table(on=on), method)()

        params = 'Parameters\n----------\non : {"vertices", "faces"}\n    Which rows, as in ``to_table``.\n\n'
    else:

        def frame(self: Any) -> Any:
            return getattr(self.to_table(), method)()

        params = ""
    setup, cases = _FRAME_EXAMPLES[cls]
    call, result = cases[method]
    frame.__name__ = method
    frame.__qualname__ = f"{cls.__name__}.{method}"
    frame.__doc__ = (
        f"``to_table()`` as {_FRAMES[method]}; needs {method[3:]}.\n\n{params}"
        f"Examples\n--------\n>>> {setup}\n>>> {call}\n{result}\n"
    )
    return frame


for _cls in (Mesh, Polylines, PointSet):
    for _method in _FRAMES:
        setattr(_cls, _method, _frame(_cls, _method))

Table.to_pyarrow = _to_pyarrow
Table.to_polars = _to_polars
Table.to_pandas = _to_pandas
Table.drop_null = _drop_null
Polylines.from_table = staticmethod(_from_table)
Polylines.to_points = _to_points

from . import _protocol

_protocol.install()
