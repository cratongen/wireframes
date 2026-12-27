# wireframes API catalog

Complete public surface of `wireframes` (`import wireframes as wf`). Use this catalog alongside `SKILL.md` when looking up exact method names, report fields, error classes, and file format behavior.

## Module exports (`wf.__all__`)

- **Containers:** `wf.Mesh`, `wf.Polylines`, `wf.PointSet`, `wf.Table`, `wf.Dataset`, `wf.UnstructuredGrid`
- **Reports:** `wf.MeshReport`, `wf.RepairReport`, `wf.RoundingReport`
- **I/O:** `wf.read`, `wf.read_mesh`, `wf.read_polylines`, `wf.read_points`, `wf.write`
- **Construction:** `wf.dtm`, `wf.triangulate`, `wf.loft`, `wf.extrude`, `wf.concat`
- **Booleans and earthworks:** `wf.union`, `wf.intersection`, `wf.difference`, `wf.symmetric_difference`, `wf.cut_fill`
- **Submodules:** `wf.datasets`, `wf.plot`, `wf.errors`
- **Errors:** `wf.WireframesError`, `wf.InvalidInput`, `wf.InvalidMesh`, `wf.KernelError`, `wf.FileError`, `wf.MissingColumn`
- **Metadata:** `wf.__version__`

## Containers

### `wf.Mesh`

Constructor: `wf.Mesh(vertices, triangles, *, vertex_attributes=None, face_attributes=None, crs=None, length_unit=None)`

- **Geometry properties:** `coords`, `x`, `y`, `z`, `triangles`, `n_vertices`, `n_faces`, `bounds`, `crs`, `length_unit`
- **Attribute properties and methods:** `column_names`, `vertex_attributes`, `face_attributes`, `__getitem__`, `with_vertex_column(name, values, *, unit=None)`, `with_face_column(name, values, *, unit=None)`, `with_attributes(*, vertex=None, face=None)`, `with_vertices(vertices)`, `filter_faces(mask)`
- **Measures:** `is_closed`, `is_solid`, `area`, `volume`, `centroid`, `face_areas`, `face_normals`, `face_centroids`, `vertex_normals`, `dip`, `volume_by_elevation(edges)`, `surface_z(points)`, `vertical_distance(points)`, `thickness(bottom, points, *, mode="vertical")`
- **Validation, repair, and topology:** `validate(*, tolerance=0.0)`, `repair(*, weld=0.0, remove_degenerate=True, remove_duplicate_faces=True, remove_unused_vertices=True, orient=True, fill_holes=None, weld_touching_shells=False)`, `components()`, `component_labels()`
- **Transforms and editing:** `transform(matrix)`, `translate(offset)`, `flip()`, `to_length_unit(unit)`, `close_to_elevation(z)`, `decimate(*, target_faces=None, max_error=None, preserve_boundary=True)`, `smooth(*, iterations=10, lambda_=0.5, mu=-0.53, preserve_volume=False)`, `offset(distance)`, `remesh(edge_length, *, iterations=5)`, `contours(levels)`
- **Booleans and cutting:** `union(other, *, repair=False, rounding_report=False)`, `intersection(...)`, `difference(...)`, `symmetric_difference(...)`, operators `|`, `&`, `-`, `^`, `clip_by_surface(surface, *, repair=False, rounding_report=False)`, `split_by_plane(origin, normal, *, rounding_report=False)`, `slice_by_plane(origin, normal, *, offsets=None)`
- **Spatial queries:** `locate(points)`, `contains(points, *, boundary=True)`, `signed_distance(points)`, `distance(points)`, `closest_point(points)`, `ray_hits(origins, directions)`, `segment_hits(starts, ends)`, `trace_intervals(trace, depths=None)`, `block_fraction(centroids, size=None, *, rotation=None)`
- **Exports and protocol:** `to_table(*, on="vertices")`, `to_polars(*, on="vertices")`, `to_pandas(*, on="vertices")`, `to_pyarrow(*, on="vertices")`, `__minetypes__()`, `Mesh.from_minetypes(obj)`

### `wf.Polylines`

Constructor: `wf.Polylines(parts, *, closed=False, features=None, attributes=None, vertex_attributes=None, crs=None, length_unit=None)`

- **Properties:** `coords`, `x`, `y`, `z`, `parts`, `closed`, `feature`, `attributes`, `vertex_attributes`, `bounds`, `column_names`, `crs`, `length_unit`
- **Methods:** `filter(mask)`, `with_column(name, values, *, unit=None)`, `with_vertex_column(name, values, *, unit=None)`, `length()`, `area()`, `contains(points, *, feature=None)`, `locate(points)`, `distance(points, *, feature=None, signed=False)`, `to_points()`, `to_table()`, `to_polars()`, `to_pandas()`, `to_pyarrow()`, `Polylines.from_table(table, *, feature="ID", x="X", y="Y", z=None, part=None, closed=False, crs=None, length_unit=None)`, `__minetypes__()`, `Polylines.from_minetypes(obj)`

### `wf.PointSet`

Constructor: `wf.PointSet(coords, attributes=None, *, crs=None, length_unit=None)`

- **Properties:** `coords`, `x`, `y`, `z`, `attributes`, `bounds`, `column_names`, `crs`, `length_unit`
- **Methods:** `filter(mask)`, `with_column(name, values, *, unit=None)`, `to_table()`, `to_polars()`, `to_pandas()`, `to_pyarrow()`, `__minetypes__()`, `PointSet.from_minetypes(obj)`

### `wf.Table`

Constructor: `wf.Table(data=None)`

- **Properties:** `num_rows`, `column_names`, `units`
- **Methods:** `column(name)`, `__getitem__`, `__contains__`, `mask(name)`, `filter(mask)`, `drop_null(*columns)`, `with_column(name, values, *, unit=None)`, `with_columns(data)`, `to_dict()`, `to_pyarrow()`, `to_polars()`, `to_pandas()`, `__arrow_c_stream__(requested_schema=None)`, `__minetypes__()`, `Table.from_minetypes(obj)`

### `wf.Dataset` and `wf.UnstructuredGrid`

- `wf.Dataset`: NamedTuple returned by `wf.read(path, *, crs=None, length_unit=None)` with fields `mesh`, `polylines`, `points`, `grid`, `length_unit`, `warnings`.
- `wf.UnstructuredGrid`: Read-only container returned on `Dataset.grid` for `.vtu` and `.vtk` volume files. Properties: `points`, `cell_types`, `offsets`, `connectivity`, `point_data`, `cell_data`, `n_cells`. Method: `surface()` returns the boundary triangle `Mesh`.

## Reports

| Class | Fields and properties |
| --- | --- |
| `wf.MeshReport` | `summary` (counts by defect kind, `shells`, `touching_shell_edges`, `touching_shell_vertices`, `is_closed`, `is_solid`), `problems` (`Table` with `kind`, `face`, `vertex`, `edge`, `other`), `is_solid`, `len(report)` |
| `wf.RepairReport` | `actions` (`Table` with `action`, `vertex`, `face`, `other`, `reason`), `vertex_map`, `face_map`, `before`, `after`, `holes_left`, `summary`, `len(report)` |
| `wf.RoundingReport` | `rounded_vertices`, `moved_vertices`, `moved_input_vertices`, `max_move`, `move_bound`, `merged_vertices`, `collapsed_edges`, `inserted_points`, `flipped_edges`, `removed_shells`, `cancelled_faces`, `volume_bound`, `steps`, `step_bound` |

## Errors (`wf.errors`)

| Error class | Builtin parent | Trigger |
| --- | --- | --- |
| `wf.WireframesError` | `Exception` | Base class for all library errors |
| `wf.InvalidInput` | `ValueError` | Bad array shape, non-finite coordinate, unsupported column, CRS or `length_unit` conflict |
| `wf.InvalidMesh` | `wf.InvalidInput` | Mesh validation failed; inspect `.report` (`MeshReport`) |
| `wf.KernelError` | `RuntimeError` | Rounding could not certify valid input; inspect `.report` and `.mesh` (do not report `.mesh`) |
| `wf.FileError` | `OSError` | Unreadable file, truncated DXF, missing Datamine `PID`, or non-finite file coordinate |
| `wf.MissingColumn` | `KeyError` | Requested column name is absent; message lists available columns |

## `wf.datasets` and `wf.plot`

- `wf.datasets.ORIGIN`: `np.array([700_000.0, 7_500_000.0, 0.0])`
- `wf.datasets.box(lo, hi, *, name=None, length_unit="m") -> Mesh`
- `wf.datasets.orebody(seed=0, *, sections=9, points=24, length=400.0) -> Mesh`
- `wf.datasets.topography(seed=0, *, n=400, size=800.0) -> Mesh`
- `wf.datasets.pit(ground=None, *, floor=180.0, radius=60.0, slope=45.0, size=800.0, n=41) -> Mesh`
- `wf.datasets.drillholes(seed=0, *, n=12, depth=350.0) -> Polylines`
- `wf.plot.plan(data, values=None, *, ax=None, cmap="viridis", edges=False, label=False) -> (Figure, Axes)`
- `wf.plot.section(data, origin, normal, *, thickness=None, values=None, ax=None) -> (Figure, Axes)`
- `wf.plot.surface3d(data, values=None, *, ax=None, cmap="viridis", problems=None, azim=-60.0, elev=30.0) -> (Figure, Axes3D)`

## Format-specific reader details

- **DXF (`.dxf`):** Reads model space only. Paper-space entities, `INSERT` blocks, and MESH smoothing are skipped and listed in `Dataset.warnings`. Quads split into two triangles with a `polygon` face column. Corners weld only when bit-for-bit equal. Pass `length_unit` when the DXF lacks a `HEADER` section.
- **Datamine CSV pairs (`_tr.csv`, `_pt.csv`):** Accepts `,` or `;` delimiters (with `,` decimal mark under `;`), optional type row, gaps in `PID`, and `-1.0E30` nulls. Columns after `PID1`, `PID2`, `PID3` become face columns. Writer always uses `,` and `.` and numbers `PID` from 1.
- **Gmsh (`.msh`):** Reads 4.1 and 2.x (ASCII or binary) triangles and quads; writes 4.1. Physical groups populate face column `physical`. `$NodeData` and `$ElementData` load as float64 columns.
- **Medit (`.mesh`):** ASCII versions 1 to 4 in 2D (`z = 0`) or 3D. Non-zero references become int64 `ref`. Binary `.meshb` is unsupported.
- **Writer options (`wf.write`):** `ascii=False`, `dxf_entity="3dface"` or `"polyface"`, `zlib=False`, `skip_unsupported_columns=False`.
