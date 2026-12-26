---
title: wireframes
hide: [navigation, toc]
---

# wireframes

<div class="wf-hero" markdown>

![wireframes](brand/wordmark-black.svg#only-light){ width="372" }
![wireframes](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="wf-pitch">Read, write, validate, repair, plot, measure, query and combine 3D solids, surfaces and strings for mining, geology and petroleum.</p>

[Install](install.md){ .md-button .md-button--primary }
[Guide](guide/containers.md){ .md-button }
[Case studies](examples/06-open-pit/README.md){ .md-button }
[API](api/containers.md){ .md-button }

</div>

A Rust core evaluates every topological predicate exactly. Call it from Python as `import wireframes as wf`.

```sh
pip install wireframes
pip install "wireframes[plot]"
```

See [Install](install.md) for wheel platforms, source builds with `mise`, and the coding agent plugin.

## First look

```python
import wireframes as wf

orebody = wf.datasets.orebody()
block = wf.datasets.box(wf.datasets.ORIGIN + [-50, -80, 150], wf.datasets.ORIGIN + [50, 80, 250])

print(orebody.volume, orebody.is_solid)
inside = orebody & block
assert abs(inside.volume + (orebody - block).volume - orebody.volume) < 1e-6

wf.write("lens.dxf", orebody, skip_unsupported_columns=True)
fig, ax = wf.plot.section([orebody, inside], wf.datasets.ORIGIN, [0, 1, 0])
```

## Guide

| Page | Covers |
|---|---|
| [Containers, tables and protocol](guide/containers.md) | `Mesh`, `Polylines`, `PointSet`, `Table`, `UnstructuredGrid`, `__minetypes__`, labels and errors |
| [Files](guide/files.md) | OBJ, PLY, OFF, STL, DXF, VTK, VTU/VTP, Datamine CSV pairs, Gmsh MSH and Medit |
| [Measure, validate and repair](guide/measure-repair.md) | Volume, area, slabs, thickness, `validate`, `repair` and transforms |
| [Booleans and cutting](guide/booleans.md) | `a \| b`, `a & b`, `a - b`, `a ^ b`, touching shells, rounding, surface cuts and `cut_fill` |
| [Queries](guide/queries.md) | Point location, distances, rays, drillhole intervals and exact block fractions |
| [Construction and plotting](guide/construction.md) | DTM, polygons, extrusion, lofting, closing, mesh editing and `wf.plot` views |
| [Benchmarks](guide/benchmarks.md) | Criterion medians, machine configuration and measurement commands |

## Case studies

| Study | Workflow |
|---|---|
| [Open pit topography to reconciliation](examples/06-open-pit/README.md) | Topography from contours and breaklines, pit stages, bench tonnes and survey against design |
| [Underground orebody to tonnage report](examples/07-underground/README.md) | Lofted orebody, fault blocks, stopes and development, drillhole intercepts and block tonnages |
| [Messy exports to valid solids](examples/08-files-repair/README.md) | Datamine pair and DXF exports, validation and repair reports, format conversion and solid rules |

Every example and case study asserts the invariants it demonstrates. Run `mise run examples` in a checkout to
execute all scripts and regenerate their pages and figures.

## Rules the library keeps

- Topological decisions use exact predicates. No epsilon decides inside, outside or crossing.
- Booleans, cuts and volume functions refuse invalid meshes and raise `wf.InvalidMesh` with the full report.
  Repair runs only when you call `mesh.repair()` or pass `repair=True`, and it records every change.
- Results do not depend on the thread count.
- Every container is immutable. Methods return new objects.
