# Queries

| Method | Returns |
|---|---|
| `locate(points)` | `int8` array: `-1` inside, `0` on the surface, `1` outside |
| `contains(points, boundary=True)` | `bool` array; `boundary=False` treats the solid as open |
| `signed_distance(points)` | Distance to the surface, negative inside |
| `distance(points)`, `closest_point(points)` | Unsigned distance; closest surface points, face indices and distances |
| `ray_hits(origins, directions)`, `segment_hits(starts, ends)` | `Table` of hits: `t`, `face`, `x`, `y`, `z`, `kind`, `entering` |
| `trace_intervals(trace, depths=None)` | `Table` of runs: `from`, `to`, `inside`, `entry_face`, `exit_face` |
| `block_fraction(centroids, size=None, rotation=None)` | Exact fraction of each block inside the solid |

`locate`, `contains`, `signed_distance`, `trace_intervals` and `block_fraction` require a valid solid and raise
`wf.InvalidMesh` on open or invalid meshes. `distance`, `closest_point`, `ray_hits` and `segment_hits` accept any
mesh. The mesh builds its spatial index on the first query, caches it for later calls on the same object, and
releases the Python GIL during queries.

## Point location and distances

`locate` casts a vertical ray and counts crossings with exact predicates. Rays hitting an edge or vertex count
once through symbolic perturbation. Every vertex of a solid evaluates to `0` (on the surface).

All spatial query methods raise `wf.InvalidInput` when any input coordinate is `NaN` or infinite. Filter missing
rows before calling them.

## Drillhole trace intervals

`trace_intervals(trace, depths)` takes an `(n, 3)` array of desurveyed vertices and a non-decreasing array of
measured depths. It returns a `Table` whose rows cover `depths[0]` to `depths[-1]` in order and alternate between
outside and inside. Crossing depths come from exact segment-face tests interpolated linearly along each segment.
Runs lying on a face count as inside, and zero-length runs drop.

`entry_face` and `exit_face` are null at the start or end of a trace when a run does not cross a face. Null
integers read as `0` in the int64 array, so check `iv.mask("entry_face")` and `iv.mask("exit_face")`. Decreasing
depths or mismatched array lengths raise `wf.InvalidInput`.

You can also pass a `__minetypes__` `drillholes` object as the single argument to `trace_intervals`. Each hole
uses its slice of `path_coords` and `path_depths` from `path_offsets`, and the returned table adds an int64
`hole_index` column.

## Exact block fractions

`block_fraction(centroids, size, rotation=None)` integrates the solid over each block using the divergence
theorem with no sampling error. Over blocks that cover a solid, `sum(fraction * block_volume)` equals the solid
volume. When one solid splits into disjoint parts (such as fault blocks or mined and unmined ore), the parts'
fractions sum to the whole solid's fraction in every individual block.

`size` gives positive `(dx, dy, dz)` dimensions for every centroid in an array call. `rotation` accepts a
`(3, 3)` orthonormal matrix (determinant `+1`) whose columns are the block axes in world coordinates.

Pass a `__minetypes__` `grid` or `block_model` object as the single argument to `block_fraction`. Its `origin` is
the minimum corner of cell `(0, 0, 0)`, and `rotation` holds `(azimuth, dip, rake)` in degrees. Sub-blocked models
use `parent`, `offset` and `scale` automatically inside one call.

```python
import numpy as np
import wireframes as wf

solid = wf.datasets.orebody()
lo, hi = solid.bounds
axes = [np.arange(a + s / 2, b + s, s) for a, b, s in zip(lo, hi, [10, 10, 5])]
centroids = np.column_stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")])
trace_xyz = np.array([solid.centroid + [0, 0, 150], solid.centroid - [0, 0, 150]])
depths = np.array([0.0, 300.0])

fractions = solid.block_fraction(centroids, [10, 10, 5])
intervals = solid.trace_intervals(trace_xyz, depths)
inside = intervals.filter(intervals["inside"])

model = {
    "protocol": 1,
    "kind": "grid",
    "columns": {},
    "units": {},
    "categories": {},
    "crs": None,
    "length_unit": None,
    "origin": [0.0, 0.0, 0.0],
    "size": [2.0, 2.0, 2.0],
    "count": [1, 1, 1],
    "rotation": [0.0, 0.0, 0.0],
}
cube = wf.datasets.box([0, 0, 0], [2, 2, 2])
assert cube.block_fraction(model).tolist() == [1.0]
```

## Example and case study

![Signed distance and block fractions](../examples/04-queries/queries.png)

See [Points, rays, drillholes and blocks](../examples/04-queries/README.md) for the standalone example, and
[Underground orebody to tonnage report](../examples/07-underground/README.md) for desurveyed drillhole
intercepts and block-by-block tonnage reconciliation.
