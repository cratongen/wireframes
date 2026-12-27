---
name: wireframes
description: Build, read, write, validate, repair, combine, slice, and query 3D solids, surfaces, DTMs, strings, and polylines with wireframes (import wireframes as wf). Use for DXF, STL, OBJ, PLY, VTK, VTU, Datamine CSV pairs, Gmsh, Medit, exact mesh booleans, cut-and-fill, lofting, extruding, triangulation, drillhole intercepts, and exact block fractions, even if wireframes is not named. Do not use for geostatistics (boitata), synthetic deposits (orebodies), geophysical models (geophysics), pit or stope optimization (mineplanning), scheduling (minescheduling), SEG-Y files (segyrs), or Markov chains (transiograms).
---

# wireframes

Import wireframes as `wf`. Install from PyPI with `pip install wireframes` (or `pip install "wireframes[plot]"` for Matplotlib views). Python >= 3.11 is required; `numpy` is the only required dependency.

Read [references/api-catalog.md](references/api-catalog.md) when you need the full method table for every container, every field on `MeshReport`, `RepairReport`, and `RoundingReport`, or detailed format edge cases for DXF, Datamine CSV, Gmsh, and Medit.

## Scope and sibling boundaries

wireframes is one of eight standalone libraries at https://github.com/cratongen. Pick the library that owns the task.

| Library | Import | Owns |
| --- | --- | --- |
| wireframes | `import wireframes as wf` | 3D solids, surfaces, DTMs, strings, polylines, point sets, mesh I/O, validation, repair, exact booleans, cut-and-fill, drillhole intercepts, exact block fractions |
| boitata | `import boitata as bt` | Geostatistics: drillholes, compositing, block models, declustering, variograms, kriging, simulation, recoverable resources |
| orebodies | `import orebodies as ob` | Synthetic 3D mineral deposits, drill campaigns, SMU ground truth, grade-tonnage reconciliation |
| geophysics | `import geophysics as gp` | Forward geophysical simulation (gravity, magnetics, seismic, DC, IP, EM, MT, GPR) and rock physics |
| mineplanning | `import mineplanning as mp` | Economic block valuation, slope precedence, ultimate pits, pushbacks, stope optimization, ramp and development layout, slope stability |
| minescheduling | `import minescheduling as ms` | Open-pit and underground production scheduling, blending, stockpiles, stochastic schedules |
| transiograms | `import transiograms as tg` | Markov chains, hidden Markov models, transiograms, categorical geostatistical simulation |
| segyrs | `import segyrs` | Read, write, and slice SEG-Y seismic files, including out-of-core volumes |

## Task-to-API routing

### Build and edit surfaces and solids

| Goal | Call | Minimal shape |
| --- | --- | --- |
| Build a height-field surface (DTM) | `wf.dtm` | `wf.dtm(points, breaklines=None, boundary=None, min_spacing=0.0, max_edge=None)` |
| Triangulate flat polygons with holes | `wf.triangulate` | `wf.triangulate(polygons)` |
| Sweep closed rings along a vector | `wf.extrude` | `wf.extrude(polygons, [dx, dy, dz])` |
| Loft consecutive section rings | `wf.loft` | `wf.loft(sections, cap_ends=True)` |
| Close a height-field surface to plane `z` | `Mesh.close_to_elevation` | `surface.close_to_elevation(z)` |
| Extract elevation contours | `Mesh.contours` | `surface.contours([280.0, 300.0])` |
| Simplify, smooth, remesh, or offset | `Mesh.decimate`, `smooth`, `remesh`, `offset` | `mesh.smooth(preserve_volume=True)`, `mesh.decimate(target_faces=500)`, `mesh.remesh(5.0)`, `mesh.offset(1.0)` |

### Booleans, cuts, and surface volumes

| Goal | Call | Minimal shape |
| --- | --- | --- |
| Union, intersection, difference, XOR | `wf.union`, `wf.intersection`, `wf.difference`, `wf.symmetric_difference` | `a \| b`, `a & b`, `a - b`, `a ^ b` (add `repair=True` or `rounding_report=True` on function or method calls) |
| Combine disjoint meshes without welding | `wf.concat` | `wf.concat([m1, m2, ...])` |
| Split a solid by an open surface | `Mesh.clip_by_surface` | `below, above = solid.clip_by_surface(surface, repair=False, rounding_report=False)` |
| Split a solid by a plane | `Mesh.split_by_plane` | `neg, pos = solid.split_by_plane(origin, normal, rounding_report=False)` |
| Cut section polylines from a mesh | `Mesh.slice_by_plane` | `lines = mesh.slice_by_plane(origin, normal, offsets=[0.0, 10.0])` |
| Compute cut-and-fill between two DTMs | `wf.cut_fill` | `wf.cut_fill(base, design, boundary=None)` |

### Spatial queries, validation, and measures

| Goal | Call | Minimal shape |
| --- | --- | --- |
| Classify points against a solid | `Mesh.locate`, `Mesh.contains` | `solid.locate(pts)` (`-1` inside, `0` on surface, `1` outside); `solid.contains(pts, boundary=True)` |
| Signed or unsigned surface distance | `Mesh.signed_distance`, `Mesh.distance`, `Mesh.closest_point` | `solid.signed_distance(pts)`, `mesh.distance(pts)`, `xyz, faces, dist = mesh.closest_point(pts)` |
| Ray or segment intersections | `Mesh.ray_hits`, `Mesh.segment_hits` | `mesh.ray_hits(origins, dirs)`, `mesh.segment_hits(starts, ends)` |
| Drillhole inside and outside runs | `Mesh.trace_intervals` | `solid.trace_intervals(trace_xyz, depths)` or `solid.trace_intervals(drillholes_obj)` |
| Exact block volume fractions | `Mesh.block_fraction` | `solid.block_fraction(centroids, [dx, dy, dz], rotation=None)` or `solid.block_fraction(model_obj)` |
| Validate and repair mesh topology | `Mesh.validate`, `Mesh.repair` | `rep = mesh.validate(tolerance=0.0)`; `fixed, rrep = mesh.repair(fill_holes="min_area")` |
| Measure slabs, heights, thickness, shells | `Mesh.volume_by_elevation`, `surface_z`, `vertical_distance`, `thickness`, `components`, `component_labels` | `solid.volume_by_elevation(edges)`, `top.thickness(bot, pts, mode="vertical")` |

### Containers, datasets, and plotting

| Kind | Public symbols | Notes |
| --- | --- | --- |
| Containers | `wf.Mesh`, `wf.Polylines`, `wf.PointSet`, `wf.Table`, `wf.Dataset`, `wf.UnstructuredGrid` | `UnstructuredGrid` comes from `wf.read` on `.vtu` or `.vtk`; call `grid.surface()` for its `Mesh`. |
| Reports | `wf.MeshReport`, `wf.RepairReport`, `wf.RoundingReport` | Returned by `validate()`, `repair()`, and boolean calls with `rounding_report=True`. |
| Offline datasets | `wf.datasets.ORIGIN`, `box`, `orebody`, `topography`, `pit`, `drillholes` | Seeded, UTM-scale coordinates around `wf.datasets.ORIGIN` (`[700000, 7500000, 0]`). |
| Static Matplotlib views | `wf.plot.plan`, `wf.plot.section`, `wf.plot.surface3d` | Return `(fig, ax)`; pass `problems=mesh.validate()` to `surface3d` to highlight defects. |
| Errors | `wf.WireframesError`, `wf.InvalidInput`, `wf.InvalidMesh`, `wf.KernelError`, `wf.FileError`, `wf.MissingColumn`, `wf.errors` | Every error also subclasses a standard builtin (`ValueError`, `RuntimeError`, `OSError`, `KeyError`). |

### File I/O and format tradeoffs

Call `wf.read(path)` for a `wf.Dataset` (`mesh`, `polylines`, `points`, `grid`, `length_unit`, `warnings`), or `wf.read_mesh`, `wf.read_polylines`, and `wf.read_points` for one geometry type. Call `wf.write(path, data)` where the extension selects the format.

| Format | Extensions | Stored columns | Precision and caveats |
| --- | --- | --- | --- |
| PLY | `.ply` | Numeric vertex and face columns | Fast binary or `ascii=True`; drops text columns unless `skip_unsupported_columns=True`. |
| VTK XML and legacy | `.vtu`, `.vtp`, `.vtk` | Numeric point and cell data | Best for round-tripping meshes and `UnstructuredGrid`; pass `zlib=True` for compression. |
| Datamine wireframe | `<name>_tr.csv`, `<name>_pt.csv` | Numeric and text vertex and face columns | Pass either file to read the pair; `-1.0E30` maps to null. |
| AutoCAD DXF | `.dxf` | `layer` (text), `color` (numeric) | Model space only; skips `INSERT` blocks into `Dataset.warnings`; choose `dxf_entity="3dface"` or `"polyface"`. |
| OBJ and OFF | `.obj`, `.off` | OBJ keeps face `object`, `group`; OFF keeps none | Exact text floats; OBJ stores faces, lines, and points. |
| Gmsh and Medit | `.msh`, `.mesh` | Gmsh: `physical` + numeric; Medit: int64 `ref` | Gmsh reads 4.1 and 2.x, writes 4.1; Medit is ASCII only. |
| STL | `.stl` | Face `solid`, `stl_attribute` | **32-bit float warning**: at northing `7.5e6` m, float32 spacing is `0.5` m. Keep STL for local coordinates only. |

## Conventions and silent-failure traps

- **Options are keyword-only.** `wf.Polylines(parts, True)` raises `TypeError`. Write `closed=True`. Pass `vertex_attributes`, `face_attributes`, `crs`, and `length_unit` by keyword.
- **Containers are immutable.** `with_vertex_column`, `with_face_column`, `with_column`, `filter`, `filter_faces`, `translate`, `transform`, `flip`, and `repair` return new objects. Assign the result.
- **`Mesh` splits vertex and face columns.** `Mesh` has no `with_column` or `filter`. Use `with_vertex_column`, `with_face_column`, and `filter_faces`. `mesh["name"]` checks vertex columns before face columns.
- **Axes and orientation.** Coordinates are `(easting, northing, elevation)` with `+z` up. A valid solid winds triangles counter-clockwise seen from outside so `volume > 0`. `mesh.dip` returns `(m, 2)` `(dip, dip_direction)` in degrees clockwise from north. `Polylines.area()` returns plan area (zero for vertical rings). `mesh.offset(distance)` shifts vertices along angle-weighted normals, so box faces shift by `distance / sqrt(3)` at corners.
- **`volume` skips self-intersection checks.** Two overlapping shells double-count the overlap. Always check `report.is_solid` from `mesh.validate()` before reporting a volume or tonnage.
- **Touching shells vs overlaps.** Closed shells may touch along edges or at vertices (`touching_shell_edges`, `touching_shell_vertices` in `report.summary`). Shared faces or partial edge overlaps fail validation with `wf.InvalidMesh`; join them with `wf.union`.
- **Uncertified rounding raises `wf.KernelError`.** Inspect `err.report`, and never include `err.mesh` in reported volumes or exports.
- **Nulls and finite checks.** Float nulls are `NaN`, string and integer nulls are `None`, and Datamine `-1.0E30` reads as null. In `Table`, integer nulls read as `0` in the array, so always check `table.mask("entry_face")` and `table.mask("exit_face")` on `trace_intervals` output. Spatial queries raise `wf.InvalidInput` on `NaN` or `inf` coordinates; call `drop_null()` first.
- **`crs` and `length_unit` are labels.** Combining objects with conflicting declared labels raises `wf.InvalidInput`; undeclared (`None`) matches either. Call `to_length_unit` to rescale. wireframes does not reproject a CRS.
- **Deterministic across threads.** Results do not depend on thread count.

## Verified end-to-end recipes

### 1. Construct surfaces, solids, and cut-and-fill volumes

```python
import numpy as np
import wireframes as wf

base_ring = [[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0]]
top_ring = [[5, 2.5, 10], [15, 2.5, 10], [15, 7.5, 10], [5, 7.5, 10]]
ring = wf.Polylines([base_ring], closed=True, length_unit="m")
flat, prism = wf.triangulate(ring), wf.extrude(ring, [0, 0, 5])
frustum = wf.loft(wf.Polylines([base_ring, top_ring], closed=True, features=[0, 1], length_unit="m"))

ground = wf.datasets.topography(seed=0, n=80)
pit_surf = wf.datasets.pit(ground, n=21)
cut = wf.cut_fill(ground, pit_surf)
slab = ground.close_to_elevation(200.0)
dtm_surf = wf.dtm(wf.PointSet([[0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]], length_unit="m"))

assert np.isclose(flat.area, 200.0) and np.isclose(prism.volume, 1000.0)
assert frustum.is_solid and np.isclose(frustum.volume, 10.0 / 3.0 * (200.0 + 50.0 + np.sqrt(10000.0)))
assert cut["cut"] > 0.0 and slab.is_solid and dtm_surf.n_faces == 2
```

### 2. Validate, repair, clip, and run exact booleans

```python
import numpy as np
import wireframes as wf

raw = wf.datasets.box([0, 0, 0], [10, 10, 10]).filter_faces([True] * 11 + [False])
fixed, rrep = raw.repair(fill_holes="min_area")
assert rrep.after["is_solid"] and rrep.holes_left == 0

drive = wf.datasets.box([0, 0, 0], [60, 4, 4])
crosscuts = wf.concat([wf.datasets.box([x, 2, 0.5], [x + 4, 20, 3.5]) for x in (10, 30, 50)])
dev, round_rep = wf.union(drive, crosscuts, rounding_report=True)
assert dev.is_solid and round_rep.volume_bound >= 0.0

neg, pos = dev.split_by_plane([30, 0, 0], [1, 0, 0])
slices = dev.slice_by_plane([30, 0, 0], [1, 0, 0], offsets=[-5.0, 5.0])
cut_plane = wf.dtm([[-10, -10, 2], [70, -10, 2], [70, 30, 2], [-10, 30, 2]])
below, above = dev.clip_by_surface(cut_plane)

assert np.isclose(neg.volume + pos.volume, dev.volume) and np.isclose(below.volume + above.volume, dev.volume)
assert len(slices) >= 2
```

### 3. Spatial queries, drillhole intercepts, and exact block fractions

```python
import numpy as np
import wireframes as wf

solid = wf.datasets.box([0, 0, 0], [4, 4, 4])
pts = wf.PointSet([[2, 2, 2], [4, 2, 2], [8, 2, 2]])
loc = solid.locate(pts)
inside_mask = solid.contains(pts, boundary=False)
sd, ud = solid.signed_distance(pts), solid.distance(pts)
cp, faces, dists = solid.closest_point(pts)
rays = solid.ray_hits([[-2, 2, 2]], [[1, 0, 0]])
segs = solid.segment_hits([[-2, 2, 2]], [[6, 2, 2]])

iv = solid.trace_intervals([[2, 2, -2], [2, 2, 6]], [0.0, 8.0])
valid_entries = iv["entry_face"][iv.mask("entry_face")]
centroids = [[x, y, z] for z in (1, 3) for y in (1, 3) for x in (1, 3)]
fracs = solid.block_fraction(centroids, [2, 2, 2])
clean_tbl = wf.Table({"depth": [12.0, np.nan], "au": [1.5, 0.4]}).drop_null("depth")

assert loc.tolist() == [-1, 0, 1] and inside_mask.tolist() == [True, False, False]
assert sd[0] < 0.0 and sd[1] == 0.0 and sd[2] > 0.0 and np.allclose(ud, dists)
assert len(rays) == 2 and len(segs) == 2 and len(valid_entries) == 2 and clean_tbl.num_rows == 1
assert np.isclose(fracs.sum() * 8.0, solid.volume)
```

### 4. Round-trip files cleanly and render static plots

```python
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import wireframes as wf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

solid = wf.datasets.box([0, 0, 0], [2, 2, 2], name="stope")
holes = wf.datasets.drillholes(seed=0, n=3)
pts = wf.PointSet([[0, 0, 0], [2, 2, 2]], {"au": [1.2, 2.4]}, length_unit="m")

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    wf.write(root / "stope.ply", solid, skip_unsupported_columns=True)
    wf.write(root / "stope_tr.csv", solid)
    wf.write(root / "holes.dxf", holes, skip_unsupported_columns=True)
    wf.write(root / "pts.vtp", pts)
    ds = wf.read(root / "stope_tr.csv")
    mesh_back, lines_back, pts_back = wf.read_mesh(root / "stope.ply"), wf.read_polylines(root / "holes.dxf"), wf.read_points(root / "pts.vtp")
    assert ds.mesh is not None and np.isclose(mesh_back.volume, solid.volume)
    assert len(lines_back) == len(holes) and len(pts_back) == len(pts)

for fig, _ in (wf.plot.plan(solid, edges=True), wf.plot.section(solid, solid.centroid, [1, 0, 0]), wf.plot.surface3d(solid, problems=solid.validate())):
    plt.close(fig)
```

## Before you report a result

Run quantitative conservation checks before reporting volumes, tonnages, or block fractions. Report volumes only when `validate().is_solid` is true, and state the length unit.

```python
import numpy as np
import wireframes as wf

a, b = wf.datasets.box([0, 0, 0], [2, 2, 2]), wf.datasets.box([1, 1, 1], [3, 3, 3])
rep_a = a.validate()
assert rep_a.is_solid and a.is_solid

inside, diff, sym, merged = a & b, wf.difference(a, b), wf.symmetric_difference(a, b), a | b
assert np.isclose(inside.volume + diff.volume, a.volume)
assert np.isclose(merged.volume + inside.volume, a.volume + b.volume)
assert np.isclose(sym.volume, merged.volume - inside.volume)

grid_centres = [[x, y, z] for z in (0.5, 1.5) for y in (0.5, 1.5) for x in (0.5, 1.5)]
assert np.isclose(np.sum(a.block_fraction(grid_centres, [1, 1, 1]) * 1.0), a.volume)
```

## Performance and memory guardrails

- **Validate once, then reuse the `Mesh`.** The first solid query (`locate`, `contains`, `signed_distance`, `trace_intervals`, `block_fraction`) validates the mesh and caches its spatial index on that instance. Every later query on the same object reuses that index. Do not read `mesh.is_solid` inside loops (it re-runs validation each time) and do not call `with_face_column`, `translate`, or `repair` between queries (each returns a new mesh without the cached index).
- **Vectorize every query.** Pass the full `(n, 3)` array or one `__minetypes__` `block_model`, `grid`, or `drillholes` object in a single call. The Rust kernel walks blocks and traces in parallel and releases the Python GIL.
- **Batch disjoint solids with `wf.concat`.** Concatenate non-overlapping crosscuts or stopes into one mesh before running a single boolean, instead of running one union per piece.
- **Read once, write on exit.** Round-tripping through disk builds a new mesh without the cached index and loses columns or precision in STL and DXF.
- **Measure before quoting speed.** State a runtime or speedup only after benchmarking on the user's machine.

## Cross-library `__minetypes__` handoffs

All cratongen siblings speak `__minetypes__` v1 directly (and `Table.__arrow_c_stream__` for Arrow, Polars, and pandas). Pass protocol objects straight into `block_fraction`, `trace_intervals`, and `from_minetypes` without manual array unpacking.

```python
# sibling: boitata
import boitata as bt
import wireframes as wf

solid = wf.datasets.box([0, 0, 0], [10, 20, 5], name="stope")
bm = bt.BlockModel(origin=(0.0, 0.0, 0.0), size=(5.0, 10.0, 5.0), count=(2, 2, 1), length_unit="m")
fractions = solid.block_fraction(bm)
bm = bm.with_column("inside", fractions)

bt_mesh = bt.Mesh.from_minetypes(solid)
wf_mesh = wf.Mesh.from_minetypes(bt_mesh)
```

```python
# sibling: orebodies
import orebodies as ob
import wireframes as wf

deposit = ob.OrogenicGold(7)
grid = deposit.blocks((0.0, 0.0, 0.0), (100.0, 100.0, 50.0), (4, 4, 4))
campaign = deposit.campaign(count_x=2, count_y=2, regular=True)
box = wf.datasets.box([0, 0, 0], [400, 400, 200])

fracs = box.block_fraction(grid)
runs = box.trace_intervals(campaign)
```

```python
# sibling: geophysics
import geophysics as gp
import wireframes as wf

solid = wf.datasets.box([0, 0, -50], [20, 20, -10])
poly = gp.Polyhedron(solid)
mesh_back = wf.Mesh.from_minetypes(poly)
```

```python
# sibling: mineplanning
import mineplanning as mp
import wireframes as wf

solid = wf.datasets.box([0, 0, 0], [10, 10, 10])
mp_mesh = mp.Mesh(solid.coords, solid.triangles, length_unit=solid.length_unit)
wf_mesh = wf.Mesh.from_minetypes(mp_mesh)
mp_lines = mp.Polylines([[0, 0, 0], [10, 0, 0], [10, 10, 0]], [0, 3], closed=[True])
wf_lines = wf.Polylines.from_minetypes(mp_lines)
```

```python
# sibling: transiograms
import transiograms as tg
import wireframes as wf

solid = wf.datasets.box([0, 0, 0], [10, 20, 5])
grid = tg.Grid((0.0, 0.0, 0.0), (5.0, 10.0, 5.0), (2, 2, 1))
fractions = solid.block_fraction(grid)
```

```python
# sibling: minescheduling
import minescheduling as ms
import wireframes as wf

tbl = ms.Table({"period": [1, 2], "tonnes": [1000.0, 1200.0]})
wf_tbl = wf.Table.from_minetypes(tbl)
```

`segyrs` handles SEG-Y seismic I/O and has no mesh or string type; extract horizon picks as `(n, 3)` coordinates and pass them to `wf.dtm` when building a surface.

## Anti-patterns and live introspection

| Never do | Do instead |
| --- | --- |
| Report `mesh.volume` without checking `mesh.validate().is_solid` | Call `rep = mesh.validate()` once and verify `rep.is_solid` |
| Loop `solid.block_fraction([c], size)` in Python | Pass all centroids in one `(n, 3)` array or pass the `__minetypes__` `BlockModel` directly |
| Write UTM-scale meshes (`7.5e6` m) to `.stl` | Write `.ply`, `.vtu`, or Datamine `_tr.csv` to keep float64 precision |
| Pass positional flags like `wf.Polylines(parts, True)` | Pass keyword arguments: `wf.Polylines(parts, closed=True)` |
| Read `iv["entry_face"]` without checking `iv.mask("entry_face")` | Mask with `iv.mask("entry_face")` so null int64 entries (`0`) are excluded |
| Chain `m = m \| piece` over disjoint solids | Group disjoint solids with `wf.concat(pieces)` and run one boolean |
| Report `err.mesh` after catching `wf.KernelError` | Treat the result as uncertified; inspect `err.report` |
| Leave `tempfile.mkdtemp()` folders on disk | Use `with tempfile.TemporaryDirectory() as tmp:` |

Inspect the installed package stub and docstrings before using an unfamiliar signature:

```sh
python -c "import inspect, pathlib, wireframes as wf; print(wf.__version__, pathlib.Path(wf.__file__).with_name('_wireframes.pyi')); print(wf.__all__); help(wf.Mesh.block_fraction)"
```
