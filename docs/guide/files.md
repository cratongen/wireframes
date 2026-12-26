# Files

Call `wf.read(path)` to load everything a file contains as a `Dataset` with fields `mesh`, `polylines`, `points`,
`grid`, `length_unit` and `warnings`. Call `wf.read_mesh`, `wf.read_polylines` or `wf.read_points` when you want
one geometry kind and want `wf.InvalidInput` if the file has none. Call `wf.write(path, data)` with a container,
an `UnstructuredGrid` or a `Dataset`; the file extension selects the format.

| Format | Extensions | Geometry | Stored columns |
|---|---|---|---|
| Wavefront OBJ | `.obj` | Faces, lines, points | Face `object`, `group` |
| Polygon File Format | `.ply` | Faces (ASCII or binary) | Numeric vertex and face columns |
| Object File Format | `.off` | Faces | None |
| Stereolithography | `.stl` | Triangles (ASCII or binary, 32-bit floats) | Face `solid`, `stl_attribute` |
| AutoCAD DXF | `.dxf` | `3DFACE`, `POLYFACE`, `MESH`, polylines, points | `layer`, `color` |
| VTK legacy | `.vtk` | Polydata and unstructured grids | Numeric point and cell data |
| VTK XML | `.vtu`, `.vtp` | Polydata and unstructured grids (optional zlib) | Numeric point and cell data |
| Datamine wireframe | `<name>_tr.csv`, `<name>_pt.csv` | Triangles | Extra point and triangle columns |
| Gmsh | `.msh` | Triangles and quads (reads 4.1 and 2.x, writes 4.1) | Face `physical`, numeric vertex and face columns |
| Medit | `.mesh` | Triangles and quads (ASCII) | Vertex and face `ref` |

Text writers format floats in their shortest exact round-trip representation, so coordinates survive write and
read bit for bit. STL stores 32-bit floats: at a northing of 7.5 million metres, consecutive floats sit 0.5 m
apart, so keep STL for local coordinates. Readers fan polygons from their first corner and add a `polygon` face
column. Writers that support polygons (OBJ, PLY, OFF, VTK, VTU) rebuild them, and Gmsh and Medit write
four-corner polygons as quadrangles.

```python
import wireframes as wf

mesh = wf.datasets.orebody()
wf.write("lens.vtu", mesh, zlib=True)
wf.write("lens.dxf", mesh, dxf_entity="polyface", skip_unsupported_columns=True)
wf.write("lens_tr.csv", mesh)
data = wf.read("lens.dxf", crs="EPSG:31983")
mesh = wf.read_mesh("lens_pt.csv")
```

Common `wf.write` options:

- `ascii=True` writes text PLY, STL, VTK and Gmsh MSH files.
- `dxf_entity` chooses `"3dface"` or `"polyface"`.
- `zlib=True` compresses VTU and VTP data arrays.
- `skip_unsupported_columns=True` drops columns the target format cannot store instead of raising `wf.InvalidInput`.

## External package exports

Readers never repair or rescale coordinates on load. Inspect `data.warnings` and run `mesh.validate()` before
computing volumes. See [Measure, validate and repair](measure-repair.md) for report fields and repair options.

**DXF.** The reader parses model space only. Paper-space entities (title blocks, viewports), `INSERT` block
references and MESH subdivision smoothing are skipped and counted in `warnings`. A `3DFACE` whose fourth corner
repeats the third reads as one triangle; a distinct fourth corner splits into two triangles with a `polygon` face
column. Loose-triangle formats (`3DFACE`, STL) weld corners only when coordinates are bit-for-bit equal, so
touching solids share contact vertices while corners shifted by millimetres remain open boundary edges. Pass
`length_unit` when a DXF lacks a `HEADER` section.

**Datamine CSV pairs.** Pass either `<name>_tr.csv` or `<name>_pt.csv` to read the pair. The reader accepts `,`
or `;` delimiters (with `,` as decimal mark under `;`), Windows line endings, trailing delimiters, a type row
under the header, gaps in `PID` and `-1.0E30` for null values. Columns after `PID1`, `PID2`, `PID3` become face
columns. A column reads as text if any value is quoted or non-numeric. The writer always uses `,` and `.`, quotes
text values so codes like `"007"` stay text, and numbers `PID` from 1 in vertex order.

**Gmsh `.msh`.** The reader loads triangles and quadrangles from versions 4.1 and 2.x (ASCII or binary) and keeps
corner nodes for higher-order elements. Point, line and volume elements appear in `warnings`, while all nodes stay
in the vertex array. Physical groups populate the `physical` face column using the group name or tag. `$NodeData`
and `$ElementData` become float64 columns (`name_0`, `name_1` for multi-component fields), with nulls where values
are omitted. The writer emits version 4.1 with one surface entity per physical group; integer columns read back as
float64.

**Medit `.mesh`.** The reader parses ASCII versions 1 to 4 in 2D or 3D (setting `z = 0` in 2D). Non-zero vertex
and element references become int64 `ref` columns. Edges and volume cells appear in `warnings`. The writer outputs
triangles before quadrilaterals. Binary `.meshb` is not supported.

**Errors and strict checks.** Truncated DXF files (missing `0`/`EOF`), triangle files naming a missing `PID`, and
non-finite coordinates raise `wf.FileError` with the file name and line number. Passing a `length_unit` that
disagrees with the unit declared in a file raises `wf.InvalidInput`; call `to_length_unit` after reading instead.
Proprietary binary formats (DWG, Datamine `.dm`) are out of scope; export DXF or Datamine CSV pairs from the
source application.

## Keeping attributes across formats

| Target format | Text columns | Numeric columns | Nulls |
|---|---|---|---|
| Datamine CSV pair | Kept | Kept (read back as float64) | Kept (`-1.0E30`) |
| DXF | `layer` only | `color` only | None |
| VTK, VTU, VTP, PLY | None | Kept | Kept (`NaN` or `_valid` array) |
| Gmsh MSH | `physical` only | Kept (read back as float64) | Kept (omitted entries) |
| OBJ | `object`, `group` | None | None |
| Medit | None | `ref` (int64) | None |
| STL | None | None | None |

`wf.write` raises `wf.InvalidInput` naming any column the target format cannot store. Copy fields you want to
preserve into a supported column (such as `mesh.with_face_column("layer", mesh["ZONE"])` for DXF) and pass
`skip_unsupported_columns=True` to drop the rest explicitly.

## Examples and case study

![Orebody read back from a Datamine pair](../examples/01-files/files.png)

See [Reading and writing files](../examples/01-files/README.md) for a round-trip test across all ten formats, and
[Messy exports to valid solids](../examples/08-files-repair/README.md) for repairing real-world Datamine and DXF
exports while keeping attributes intact.
