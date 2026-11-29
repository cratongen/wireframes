"""
# Reading and writing files

`wf.read` returns everything a file holds as a `Dataset`: a mesh, polylines, points, a volume grid, the unit the
file declares and the reader's warnings. `wf.write` picks the format from the extension. Text formats print
floats in their shortest round-trip form, so coordinates survive a write and a read bit for bit.
"""

# %% [hidden]
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))

# %%
import numpy as np
import wireframes as wf
from common import save

# %% [markdown]
# ## One mesh, every format
#
# The orebody goes out to each format and comes back. STL and DXF 3DFACE store loose triangles, so their readers
# weld equal corners and number vertices in first-use order. Every format but STL returns the triangles bit for
# bit; STL stores 32-bit floats, whose spacing at a northing of 7.5 million is half a metre, so a vertex moves by
# up to 0.25 m. Keep STL for local coordinates. Formats that cannot store a column skip it when asked to.

# %%
orebody = wf.datasets.orebody()
original = orebody.coords[orebody.triangles]
folder = Path(tempfile.mkdtemp())
for name in [
    "lens.obj",
    "lens.ply",
    "lens.off",
    "lens.stl",
    "lens.dxf",
    "lens.vtk",
    "lens.vtu",
    "lens.msh",
    "lens.mesh",
    "lens_tr.csv",
]:
    path = folder / name
    wf.write(path, orebody, skip_unsupported_columns=True)
    back = wf.read_mesh(path)
    shift = np.abs(back.coords[back.triangles] - original).max()
    print(
        f"{name:12} {path.stat().st_size:8,} bytes  largest shift {shift:.1e} m  columns {back.column_names}"
    )
    assert shift == 0.0 or (name.endswith(".stl") and shift <= 0.25)

# %% [markdown]
# ## Strings, points and labels
#
# Drillhole traces go to DXF as 3D polylines on a layer. `crs` and `length_unit` are labels set at read time; a
# DXF that declares `$INSUNITS` sets the unit itself, and a disagreeing argument raises `InvalidInput`.

# %%
holes = wf.datasets.drillholes()
wf.write(
    folder / "holes.dxf", holes.with_column("layer", holes.attributes["hole"]), skip_unsupported_columns=True
)
data = wf.read(folder / "holes.dxf", crs="EPSG:31983", length_unit="m")
print(data.polylines, data.polylines.crs, data.polylines.length_unit, data.warnings)
print(data.polylines.attributes["layer"][:3])

# %% [markdown]
# ## A Datamine pair
#
# A Datamine wireframe is two CSV files, `<name>_tr.csv` and `<name>_pt.csv`; either name reads the pair.

# %%
pair = wf.read_mesh(folder / "lens_pt.csv")
print((folder / "lens_tr.csv").read_text().splitlines()[:2])
print(pair)

# %% [markdown]
# The figure shows the mesh read back from the Datamine pair, coloured by the `section` column the loft wrote.

# %%
fig, ax = wf.plot.surface3d(pair, "section", azim=-50, elev=25)
ax.set_title("Orebody read back from lens_tr.csv")
save(fig, "files")

# %% [markdown]
# ## Gmsh and Medit meshes
#
# Finite element meshers trade surfaces as Gmsh `.msh` and Medit `.mesh` files. wireframes reads Gmsh 4.1 and 2.2,
# text or binary, and writes 4.1, binary unless `ascii=True`. The face column `physical` holds Gmsh physical
# groups, and numeric columns travel as node and element data. Medit stores one integer reference per vertex and
# per face, the columns `ref`. Both readers keep triangles and quadrilaterals and count edges and volume elements
# in `warnings`.

# %%
rng = np.random.default_rng(11)
centroid_z = orebody.coords[orebody.triangles].mean(axis=1)[:, 2]
zone = np.where(centroid_z > np.median(centroid_z), "upper", "lower")
gmsh = orebody.with_face_column("physical", zone).with_vertex_column(
    "au", rng.lognormal(0.0, 0.5, orebody.n_vertices)
)
wf.write(folder / "zones.msh", gmsh)
back = wf.read_mesh(folder / "zones.msh")
print(back.column_names, {z: int((back["physical"] == z).sum()) for z in ("upper", "lower")})
assert np.array_equal(back["au"], gmsh["au"]) and back.volume == orebody.volume

wf.write(
    folder / "zones.mesh",
    orebody.with_face_column("ref", np.where(zone == "upper", 1, 2)),
    skip_unsupported_columns=True,
)
medit = wf.read_mesh(folder / "zones.mesh")
print(
    [line for line in (folder / "zones.mesh").read_text().splitlines() if line][:4],
    np.bincount(medit["ref"]).tolist(),
)
assert np.array_equal(medit.triangles, orebody.triangles) and np.array_equal(
    medit["ref"] == 1, zone == "upper"
)

# %% [markdown]
# ## One kind of geometry at a time
#
# `wf.read_polylines` and `wf.read_points` return just the strings or just the points of a file, for scripts that
# expect one kind.

# %%
collars = wf.PointSet(np.array([p[0] for p in holes.parts]), {"hole": holes.attributes["hole"]})
wf.write(folder / "collars.dxf", collars, skip_unsupported_columns=True)
traces = wf.read_polylines(folder / "holes.dxf")
points = wf.read_points(folder / "collars.dxf")
print(traces, points, sep="\n")
assert len(traces) == len(holes) and np.array_equal(points.coords, collars.coords)

# %% [markdown]
# ## Volume cells
#
# A `.vtu` or `.vtk` file with tetrahedra or hexahedra comes back as an `UnstructuredGrid`: points, VTK cell types,
# connectivity with offsets, and point and cell data. wireframes keeps these cells as data so a reservoir or
# finite-element mesh round-trips; `surface()` gives the triangles among them as a `Mesh`.

# %%
(folder / "cells.vtk").write_text(
    "# vtk DataFile Version 3.0\ntetra and cap\nASCII\nDATASET UNSTRUCTURED_GRID\n"
    "POINTS 5 double\n0 0 0\n10 0 0\n0 10 0\n0 0 10\n10 10 0\n"
    "CELLS 2 9\n4 0 1 2 3\n3 1 4 2\nCELL_TYPES 2\n10\n5\n"
    "CELL_DATA 2\nSCALARS rock double 1\nLOOKUP_TABLE default\n1\n2\n"
)
grid = wf.read(folder / "cells.vtk").grid
print(grid.n_cells, grid.cell_types, grid.connectivity, grid.cell_data["rock"], grid.point_data.column_names)
cap = grid.surface()
print(cap)
wf.write(folder / "cells.vtu", grid)
again = wf.read(folder / "cells.vtu").grid
assert np.array_equal(again.connectivity, grid.connectivity) and cap.n_faces == 1
