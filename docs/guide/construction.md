# Construction and plotting

## Building surfaces and solids

| Call | Builds |
|---|---|
| `wf.dtm(points, breaklines=None, boundary=None, min_spacing=0.0, max_edge=None)` | Height-field surface by constrained Delaunay triangulation in plan |
| `wf.triangulate(polygons)` | Flat mesh per feature in its best-fit plane, holes by even-odd rule |
| `wf.extrude(polygons, vector)` | Solid swept by closed rings along `vector` |
| `wf.loft(sections, cap_ends=True)` | Solid linking one ring per section feature to the next |
| `surface.close_to_elevation(z)` | Solid between a height-field surface and a flat plane at `z` |
| `mesh.contours(levels)` | Contour lines with an `elevation` column |
| `mesh.decimate(target_faces=None, max_error=None)` | Coarser mesh by quadric edge collapse |
| `mesh.smooth(iterations=10, lambda_=0.5, mu=-0.53, preserve_volume=False)` | Taubin smoothing with boundary fixed; `preserve_volume=True` preserves solid volume |
| `mesh.remesh(edge_length, iterations=5)` | Isotropically remeshed copy |
| `mesh.offset(distance)` | Vertices moved along angle-weighted normals, outward when positive |

```python
import wireframes as wf

base = [[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0]]
top = [[5, 2.5, 10], [15, 2.5, 10], [15, 7.5, 10], [5, 7.5, 10]]
prism = wf.extrude(wf.Polylines([base], closed=True), [0, 0, 5])
assert prism.volume == 1000.0

frustum = wf.loft(wf.Polylines([base, top], closed=True, features=[0, 1]))
ground = wf.datasets.topography()
fill = ground.close_to_elevation(200)
lines = ground.contours([280, 300, 320])
```

### DTM and breaklines

`wf.dtm` preserves breaklines and boundary rings as triangle edges, drops points closer than `min_spacing` in
plan to an earlier point, and winds triangles upward. Where two breaklines cross in plan, the new vertex takes its
elevation from the breakline inserted first in feature order, so place exact contour strings ahead of interpolated
strings. With the default `min_spacing=0.0`, two points at the same plan coordinates with different elevations
raise `wf.InvalidInput` naming both points. Passing a `PointSet` or `Mesh` preserves its `crs` and `length_unit`.

### Lofting, extruding and mesh editing

`wf.loft` orients rings, aligns starting vertices, and selects each band's triangulation by dynamic programming to
minimise triangle area along the band axis. Every input string vertex remains a vertex of the output solid, so the
solid honours section interpretations exactly. Each section holds one closed ring, except that the first or last
section may be an open line or a single point where a vein pinches out. Multi-ring branching sections raise
`wf.InvalidInput`; loft each branch separately and combine them with `wf.union`.

`wf.extrude` sweeps closed rings along a straight vector. Volume equals the ring's area in its own plane times the
vector component along the ring normal. Note that `Polylines.area()` returns plan area, which is zero for a
vertical drive profile. Build curved drives by lofting profile rings along a centreline.

`offset(distance)` moves vertices along their angle-weighted normals and refuses self-intersecting outputs. At a
box corner, each face shifts by `distance / sqrt(3)`, so `offset` does not create a constant-thickness shell.

Every solid builder validates its output and keeps these geometric invariants:

- Extrusion volume equals ring plane area times sweep height.
- Lofting two squares matches the exact frustum volume `h / 3 * (A1 + A2 + sqrt(A1 * A2))`.
- `close_to_elevation(z)` volume matches `wf.cut_fill` against a flat plane at `z`.
- A pit shell closed above topography and clipped by topography matches the shell's `cut_fill` cut volume.
- Contours of a tilted plane are straight lines on that plane.

## Plotting with Matplotlib

`wf.plot` draws static Matplotlib figures and requires the `wireframes[plot]` extra. Importing `wireframes` alone
never imports Matplotlib. Every plotting function takes one container or a list of containers, accepts an optional
`ax`, and returns `(fig, ax)`.

| Function | Draws |
|---|---|
| `wf.plot.plan(data, values=None, edges=False, label=False)` | Meshes coloured by column or elevation, polylines as lines and points as markers |
| `wf.plot.section(data, origin, normal, thickness=None, values=None)` | Mesh section lines, plus polylines and points within `thickness / 2` of the plane |
| `wf.plot.surface3d(data, values=None, problems=None, azim=-60, elev=30)` | Shaded 3D triangles, lines and points |

`values` accepts a face or vertex column name or an array matching the face or vertex count. Text values colour by
category on faces or points. In `section`, `values` names a mesh face column copied onto the sliced lines. A
vertical section plots distance along the section against elevation; inclined planes use an in-plane basis.

Pass `problems=mesh.validate()` to `wf.plot.surface3d` to draw boundary and non-manifold edges in red and other
problem faces in orange.

```python
topography = wf.datasets.topography()
orebody = wf.datasets.orebody()
holes = wf.datasets.drillholes()
origin = orebody.centroid
outline = orebody.slice_by_plane(origin, [0, 0, 1])
holed = orebody.filter_faces(orebody.face_centroids[:, 2] < origin[2] + 40)

fig, ax = wf.plot.plan([topography, outline, holes], edges=True)
fig, ax = wf.plot.section([orebody, holes], origin, [1, 0, 0], thickness=40)
fig, ax = wf.plot.surface3d(holed, problems=holed.validate())
```

## Examples and case studies

![A DTM with a breakline, and edited meshes in section](../examples/05-construct/construct.png)

See [Building surfaces and solids](../examples/05-construct/README.md) for the standalone example,
[Open pit topography to reconciliation](../examples/06-open-pit/README.md) for contour DTMs and pit shells, and
[Underground orebody to tonnage report](../examples/07-underground/README.md) for lofted section strings and
extruded mine development.
