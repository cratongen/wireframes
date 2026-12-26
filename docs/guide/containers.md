# Containers, tables and protocol

`wireframes` provides three geometry containers and one columnar table type.

| Type | Holds | Row tables |
|---|---|---|
| `wf.Mesh` | Triangles forming an open surface (topography, fault, pit shell) or a closed solid (orebody, stope) | `vertex_attributes`, `face_attributes` |
| `wf.Polylines` | 3D strings (open lines and closed rings) grouped into features | `attributes` (per feature), `vertex_attributes` |
| `wf.PointSet` | 3D points | `attributes` |
| `wf.Table` | Typed columns with validity masks and units | |

`wf.UnstructuredGrid` preserves volume cells from `.vtu` and `.vtk` files across round trips. Call `grid.surface()`
to extract its surface triangles as a `Mesh`. Its properties expose `points`, `cell_types` (VTK type ids),
`connectivity`, `offsets` (`n_cells + 1` entries), `n_cells`, `point_data` and `cell_data`.

## Shared accessors and immutability

Every geometry container exposes `.coords` as an `(n, 3)` float64 array, `.x`, `.y`, `.z`, `.bounds` as
`(min, max)` or `None`, `.column_names`, `.crs`, `.length_unit` and `to_table()`. DataFrame converters
`to_pandas()`, `to_polars()` and `to_pyarrow()` import their target library only when you call them.

Containers never mutate in place. Methods such as `with_vertex_column`, `with_face_column`, `with_vertices`,
`filter_faces` and `translate` return new objects, and returned coordinate arrays are copies.

```python
import numpy as np
import wireframes as wf

vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
mesh = wf.Mesh(
    vertices,
    triangles,
    face_attributes={"rock": ["ox"] * len(triangles)},
    crs="EPSG:31983",
    length_unit="m",
)
mesh = mesh.with_vertex_column("grade", np.random.default_rng(0).random(mesh.n_vertices), unit="g/t")
mesh["rock"]
mesh.to_table(on="faces")
```

A solid `Mesh` winds its triangles counter-clockwise seen from outside, so its signed volume is positive.
`mesh["name"]` reads a vertex column first and falls back to a face column. Call
`mesh.with_attributes(vertex=..., face=...)` to replace whole attribute tables (`None` keeps the existing table).
Call `wf.concat([a, b])` to append meshes without welding; a column missing from one mesh becomes null there.

## Polylines

A part is one open line or one closed ring. Do not repeat the first vertex at the end of a ring. A feature groups
one or more parts, so a polygon with a hole is one feature holding two rings. Inside tests use the even-odd rule
across a feature's rings, and a point on an edge counts as inside.

```python
outer = [[0, 0, 100], [40, 0, 100], [40, 30, 100], [0, 30, 100]]
hole = [[10, 10, 100], [20, 10, 100], [20, 20, 100], [10, 20, 100]]
points = [[5, 5, 100], [15, 15, 100]]
rows = wf.Table({"ID": [1, 1, 1], "X": [0.0, 10, 10], "Y": [0.0, 0, 10], "Z": [100.0, 100, 100]})

pad = wf.Polylines([outer, hole], closed=True, features=[0, 0], attributes={"name": ["pad 3"]})
pad.area(), pad.length()
pad.contains(points)
pad.distance(points, signed=True)
wf.Polylines.from_table(rows, feature="ID", x="X", y="Y", z="Z")
pad.to_points()
```

## Tables

`Table` maps floats to float64, integers to int64, booleans to bool and strings to utf8. `None` marks a null
(and `NaN` marks a float null). Call `mask(name)` to read row validity.

```python
t = wf.Table({"hole": ["DH1", None], "depth": [120.0, np.nan], "n": [3, None]})
t["depth"]
t["n"], t.mask("n")
t.with_column("au", [1.2, 0.4], unit="g/t").units
t.with_columns({"lab": ["A", "B"], "batch": [1, 2]})
t.drop_null()
```

## The mining protocol

`Mesh`, `Polylines`, `PointSet` and `Table` implement `__minetypes__` (protocol version 1) for exchanging data
with sibling libraries such as `boitata` without hard imports. The returned dictionary holds plain Python values
and NumPy arrays.

Stored coordinate, triangle, float64, int64 and bool buffers without nulls come back as read-only views. Columns
with a validity mask are copied: float nulls become `NaN`, integer nulls widen to float64 with `NaN`, and bool or
text nulls become int32 category codes with `-1` for missing rows. No separate mask array crosses the protocol.

Call `from_minetypes(obj)` on `Mesh`, `Polylines`, `PointSet` or `Table` to copy a protocol dict (or any object
implementing `__minetypes__`) into a `wireframes` container. Open polyline parts require at least two vertices;
put single vertices in a `PointSet`.

```python
box = wf.datasets.box([0, 0, 0], [1, 1, 1])
spec = box.__minetypes__()
assert spec["kind"] == "mesh" and spec["triangles"].dtype.name == "uint32"
assert wf.Mesh.from_minetypes(spec).volume == 1.0
column = wf.Table({"au": [1.0, None]}).__minetypes__()["columns"]["au"]
assert column[0] == 1.0 and np.isnan(column[1])
```

## Coordinate labels

`crs` and `length_unit` are metadata labels. Operations that combine two geometries check that declared labels
match and raise `wf.InvalidInput` when they conflict. An undeclared (`None`) label matches any declared label.
Call `mesh.to_length_unit("ft")` to rescale coordinates; coordinate reference system projections stay outside
`wireframes`.

## Errors

Every exception inherits from `wf.WireframesError` and from a standard Python builtin.

| Class | Builtin base | Raised when |
|---|---|---|
| `wf.WireframesError` | `Exception` | Base class of every wireframes error |
| `wf.InvalidInput` | `ValueError` | Invalid shapes or values, unsupported columns, or CRS and unit mismatches |
| `wf.InvalidMesh` | `InvalidInput` | Mesh fails validation; `.report` holds the `MeshReport` |
| `wf.KernelError` | `RuntimeError` | Kernel limit on valid input, such as uncertified rounding; `.report` and `.mesh` hold the result or `None` |
| `wf.FileError` | `OSError` | Unreadable file or malformed format content |
| `wf.MissingColumn` | `KeyError` | Unknown column name; the error message lists available columns |

## Worked example

![Topography, orebody outline and drillholes](../examples/00-basics/basics.png)

Read the full runnable script with printed output in
[Meshes, strings, points and tables](../examples/00-basics/README.md).
