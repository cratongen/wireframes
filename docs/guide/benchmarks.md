# Benchmarks

Every timing on this page comes from Criterion benchmarks executed sequentially on one machine: on 2026-11-19 at
commit `5d5ab30`, and on 2026-11-20 for the rounding comparison. Items marked "not measured" have no benchmark.

## Machine and versions

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i9-13980HX, 32 logical CPUs |
| Memory | 31 GiB; each run capped at 4 GiB with `systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0` |
| OS | Linux 7.2.15 (Omarchy), glibc 2.44, desktop session active |
| Rust | `rustc 1.97.1`, release profile, `criterion 0.8.2`, `rayon 1.12.0` |
| wireframes | `0.1.0`, commit `5d5ab30` (rounding table: `ba8a660` and `cf79bfb`) |
| Threads | `RAYON_NUM_THREADS` unset (32 threads) |

Geometric outputs do not depend on the thread count, while wall-clock times do.

## Benchmark inputs and command

All benchmark inputs are seeded and synthetic:

- **Torus:** `fixtures::torus(major, minor)` with radii `2` and `0.5` (`2 * major * minor` triangles):
  1k = `torus(25, 20)`, 10k = `torus(100, 50)`, 100k = `torus(500, 100)`.
- **Boolean pairs:** a torus and a copy translated by `(0.37, 0.29, 0.11)`.
- **Points:** `1e5` uniform points in `[-2.6, 2.6] x [-2.6, 2.6] x [-0.6, 0.6]` (SplitMix64 seed 1).
- **Block model:** `100 x 100 x 50` blocks of `0.05 x 0.05 x 0.02` covering the torus bounds.
- **Slices:** 50 horizontal planes at `z = -0.49, -0.47, ..., 0.49`.
- **DTM:** `1e5` uniform points over a `1000 x 1000` square (`z` = plane plus noise of amplitude `1`).

Run the Rust Criterion suite with:

```sh
export CARGO_BUILD_JOBS=8 RUST_TEST_THREADS=4
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 mise run -j 1 bench
```

## Rust kernel timings

Median time per call with Criterion's 95% confidence interval across 10 samples. The 1-minute load average was
4.2 before the run and 13.5 after it, driven by the 32 Rayon threads.

| Kernel | Input | 1k | 10k | 100k |
|---|---|---|---|---|
| Arrangement (`arrangement_size`) | Two tori | 13.7 ms (13.6 to 13.8) | 55.5 ms (54.7 to 55.9) | 218 ms (216 to 220) |
| `union` | Two tori | 27.7 ms (27.5 to 28.1) | 139 ms (138 to 141) | 958 ms (950 to 968) |
| `difference` | Two tori | 27.9 ms (27.6 to 28.1) | 135 ms (134 to 135) | 1.06 s (1.04 to 1.08) |
| `validate` | One torus | 2.53 ms (2.52 to 2.54) | 14.5 ms (14.4 to 14.7) | 126 ms (125 to 128) |

| Kernel | Input | Median (95% CI) |
|---|---|---|
| `slice_by_plane`, 50 planes | 100k torus | 86.3 ms (85.9 to 86.8) |
| `SolidIndex::new` (validate plus BVH build) | 100k torus | 156 ms (155 to 157) |
| `locate_all` | `1e5` points, 100k torus | 4.68 ms (4.66 to 4.72) |
| `signed_distance` | `1e5` points, 100k torus | 56.9 ms (56.4 to 57.2) |
| `block_fraction` | `100 x 100 x 50` blocks, 100k torus | 127 ms (126 to 127) |
| `trace_intervals` | 200-vertex trace, 100k torus | 66.5 ms (66.5 to 66.6) |
| `dtm` | `1e5` points | 61.6 ms (61.5 to 61.8) |

In-memory reader and writer medians on the 100k torus using default options (binary PLY, STL, VTK and VTU; text
for the remaining formats):

| Format | Write | Read |
|---|---|---|
| OBJ | 15.0 ms | 13.9 ms |
| PLY | 0.720 ms | 2.86 ms |
| OFF | 14.1 ms | 12.3 ms |
| STL | 3.29 ms | 6.94 ms |
| DXF (`3DFACE`) | 144 ms | 134 ms |
| VTK legacy | 4.12 ms | 1.91 ms |
| VTU | 4.40 ms | 2.06 ms |
| Datamine `_tr.csv`/`_pt.csv` | 24.6 ms | 56.5 ms |

## Rounding to float64 cost

Exact rounding (`docs/design/rounding.md`: conforming inputs, flat-run removal, descents and slot closing) landed
between commits `257bbba` and `cf79bfb`. Both `ba8a660` (before) and `cf79bfb` (after) validate every boolean
result. Each table entry is the median of 3 alternating Criterion runs (10 samples each, same 4 GiB memory cap):

| Kernel | Input | `ba8a660` | `cf79bfb` |
|---|---|---|---|
| `union` | Two 1k tori | 31.4 ms | 41.1 ms |
| `union` | Two 10k tori | 155 ms | 200 ms |
| `union` | Two 100k tori | 1.09 s | 1.47 s |
| `difference` | Two 1k tori | 31.3 ms | 40.9 ms |
| `difference` | Two 10k tori | 149 ms | 194 ms |
| `difference` | Two 100k tori | 1.17 s | 1.51 s |
| `validate` | 1k torus | 2.47 ms | 2.46 ms |
| `validate` | 10k torus | 14.4 ms | 14.5 ms |
| `validate` | 100k torus | 126 ms | 125 ms |
| `slice_by_plane`, 50 planes | 100k torus | 86.5 ms | 86.3 ms |

On these torus pairs, `union` and `difference` take 29% to 35% longer at `cf79bfb`. Per-stage breakdown and retry
costs on inputs requiring descents or slot closing are not measured. Predicates evaluate with exact expansions
without a floating-point filter yet, and every boolean validates both inputs and its output.

## Writing fast Python calls

Four patterns avoid redundant validation and index rebuilds in Python code:

1. **Reuse one mesh across queries.** `locate`, `contains`, `signed_distance`, `trace_intervals` and
   `block_fraction` validate and build the spatial index once on the first call, then cache it on that object.
2. **Call `validate()` once instead of polling `is_solid`.** `is_solid` runs full validation on every access;
   save `report = mesh.validate()` and read `report.is_solid` and `report.summary`.
3. **Pass whole arrays.** Send all points or block centroids in one NumPy array instead of looping in Python.
4. **Concatenate disjoint pieces before a boolean.** Stack non-overlapping meshes with `wf.concat` so one boolean
   validates and arranges them together.

```python
import numpy as np
import wireframes as wf

orebody = wf.datasets.orebody()
report = orebody.validate()
assert report.is_solid

lo, hi = orebody.bounds
points = np.random.default_rng(0).uniform(lo, hi, (1000, 3))
inside = orebody.contains(points)
distances = orebody.signed_distance(points)
assert len(inside) == len(distances) == 1000
```

## Not measured

- Comparisons against other geometry libraries: not measured.
- Standalone share of `validate` inside booleans, `clip_by_surface` and `split_by_plane`: not measured.
- `clip_by_surface` and `split_by_plane`: not measured.
- File I/O on files larger than the OS page cache: not measured.
