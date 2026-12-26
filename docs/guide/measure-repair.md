# Measure, validate and repair

## Measures

| Property or method | Returns |
|---|---|
| `area`, `face_areas` | Total area and per-triangle area |
| `volume`, `centroid` | Signed enclosed volume and volume centroid; raises `wf.InvalidMesh` unless closed and consistently wound |
| `face_normals`, `face_centroids`, `vertex_normals` | `(m, 3)` or `(n, 3)` unit normals and triangle centroids |
| `dip` | `(m, 2)` dip and dip direction in degrees, clockwise from north |
| `volume_by_elevation(edges)` | Solid volume between consecutive elevation levels |
| `surface_z(points)`, `vertical_distance(points)` | Highest surface elevation above plan points, and point height above it |
| `thickness(bottom, points, mode=...)` | Vertical or normal thickness between two surfaces |

Volume and area sums subtract the bounding-box minimum corner first, so UTM coordinates keep full floating-point
precision. `volume_by_elevation` integrates clamped columns directly and its slabs sum back to `volume`. An
unreached slab can return a rounding residue near zero, such as `-4.5e-13`.

`volume` refuses open or inconsistently wound meshes, but it does not run self-intersection checks. Two
overlapping shells return a volume that counts the overlap twice. Check `validate().is_solid` before reporting
tonnages.

## Validation

Call `mesh.validate(tolerance=0.0)` to obtain a `MeshReport`. `report.summary` reports problem counts
(degenerate faces, duplicate faces, duplicate vertices, unused vertices, boundary edges, non-manifold edges,
non-manifold vertices, inconsistent edges, inward shells, self-intersections and coplanar overlaps), plus `shells`,
`touching_shell_edges`, `touching_shell_vertices`, `is_closed` and `is_solid`.

`report.problems` is a `Table` with one row per defect (`kind`, `face`, `vertex`, `edge` as local edge 0, 1 or 2,
and `other` for the paired face or earlier duplicate).

All topology and intersection tests use exact predicates. `tolerance` affects only the duplicate-vertex check:
`validate(tolerance=0.002)` flags distinct vertices within 2 mm so you can spot seams left by external exports.

### Rules for a valid solid

`report.is_solid` is true when all six conditions hold:

1. **Closed.** Every edge joins two triangles, or an even number of triangles that pair into solid wedges around
   the edge.
2. **Manifold.** Around each vertex, the triangles of a shell form one fan, unless every fan at that vertex
   belongs to a closed shell.
3. **Consistent winding.** Adjacent triangles across any shared edge traverse that edge in opposite directions.
4. **Outward orientation.** Outer closed shells have positive signed volume, and cavities inside them have
   negative signed volume, decided by exact nesting tests.
5. **No self-intersections or coplanar overlaps.** No two triangles cross, touch away from shared vertices, or
   overlap in a common plane.
6. **Clean faces and vertices.** No degenerate faces, no duplicate faces and no duplicate vertices except exact
   copies where closed shells touch.

Closed shells may touch along edges or at vertices, as primary stopes do in a checkerboard, and a single closed
shell may touch itself along an edge or vertex, as a ring of stopes around a pillar does. Cavities follow the same
rule. `report.summary` records these exact contacts in `touching_shell_edges` and `touching_shell_vertices` as
information while keeping `is_solid` true. Shells that share part or all of a face, or part of an edge, fail
validation with coplanar overlaps or self-intersections; combine them with `wf.union` instead.

## Repair

```python
import wireframes as wf

box = wf.datasets.box([0, 0, 0], [10, 10, 10])
mesh = box.filter_faces([True] * 11 + [False])

fixed, report = mesh.repair(weld=0.0, fill_holes="min_area")
report.actions
report.vertex_map
report.face_map
report.before, report.after
report.holes_left
report.summary
```

`repair` leaves the input untouched and returns `(fixed, report)`. Steps execute in a fixed order:

1. **Weld vertices** within `weld` distance (`0.0` merges equal coordinates; `None` skips welding), keeping the
   earliest vertex and its attributes (`vertex_merged`). Touching closed shells keep separate vertex copies by
   default, logging `vertex_split` when the input shared a contact vertex. Pass `weld_touching_shells=True` to
   keep contact vertices shared.
2. **Remove degenerate and duplicate faces** (`face_removed` with the cause in `reason`), keeping the earliest
   duplicate.
3. **Remove unused vertices** (`vertex_removed`).
4. **Orient shells** by flipping the fewest faces to match each shell's first face, then flipping whole shells
   outward according to exact nesting parity (`face_flipped`).
5. **Fill holes** when `fill_holes` is `"fan"` or `"min_area"` (`face_added`). Added triangles go at the end
   with null face attributes so repair never fabricates data. `report.holes_left` counts remaining open loops.

`repair` never alters self-intersections or coplanar overlaps, never moves vertices except through welding, and is
idempotent when run a second time. Vertex and face counts balance exactly:

- `input_vertices - vertex_merged - vertex_removed + vertex_split == output_vertices`
- `input_faces - face_removed + face_added == output_faces`

Check `report.after["is_solid"]` and `report.holes_left == 0` before using the repaired mesh in downstream
calculations.

## Components and transforms

Call `components()` to split a mesh into edge-connected meshes and `component_labels()` to get each triangle's
component index. Touching closed shells come out as separate components.

Call `transform(matrix)` to apply a `(4, 4)` affine matrix; a negative determinant flips triangle winding
automatically so solids stay outward. Use `translate(offset)`, `flip()` and `to_length_unit(unit)` for common
operations.

## Examples and case study

![A hole drawn from the validation report, and volume by slab](../examples/02-measure-repair/measure_repair.png)

See [Measuring, validating and repairing](../examples/02-measure-repair/README.md) for a focused walkthrough, and
[Messy exports to valid solids](../examples/08-files-repair/README.md) for end-to-end validation and repair on
Datamine and DXF exports.
