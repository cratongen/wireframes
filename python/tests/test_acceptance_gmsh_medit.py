"""Acceptance for Gmsh .msh and Medit .mesh (spec decision 17).

Two oracles, neither of them the wireframes writer: a box whose files the test encodes by hand from the format
specifications, checked against its closed-form volume, area and face planes, and files that meshio, an
independent implementation, writes and reads.
"""

import struct

import numpy as np
import pytest
import wireframes as wf

# Vertex i of the box is corner (i & 1, i >> 1 & 1, i >> 2 & 1); each quad winds outward.
QUADS = {
    "x0": (0, 4, 6, 2),
    "x1": (1, 3, 7, 5),
    "y0": (0, 1, 5, 4),
    "y1": (2, 6, 7, 3),
    "z0": (0, 2, 3, 1),
    "z1": (4, 5, 7, 6),
}


@pytest.fixture(scope="module")
def box():
    rng = np.random.default_rng(20261128)
    origin = np.array([500_000.0, 7_500_000.0, 900.0]) + rng.uniform(0, 100, 3)
    size = rng.uniform(5, 50, 3)
    corners = np.array([[i & 1, i >> 1 & 1, i >> 2 & 1] for i in range(8)], dtype=float)
    return origin, size, origin + corners * size


def gmsh22(points):
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", "6"]
    out += [f'2 {k + 1} "{name}"' for k, name in enumerate(QUADS)]
    out += ["$EndPhysicalNames", "$Nodes", "8"]
    out += [f"{i + 1} {float(p[0])!r} {float(p[1])!r} {float(p[2])!r}" for i, p in enumerate(points)]
    out += ["$EndNodes", "$Elements", "6"]
    out += [
        f"{k + 1} 3 2 {k + 1} {k + 1} " + " ".join(str(v + 1) for v in q)
        for k, q in enumerate(QUADS.values())
    ]
    out += ["$EndElements", "$NodeData", "1", '"depth"', "1", "0.0", "3", "0", "1", "8"]
    out += [f"{i + 1} {float(d)!r}" for i, d in enumerate(points[:, 2].max() - points[:, 2])]
    out += ["$EndNodeData"]
    return ("\n".join(out) + "\n").encode()


def size(*v):
    return struct.pack(f"<{len(v)}Q", *v)


def i32(*v):
    return struct.pack(f"<{len(v)}i", *v)


def f64(*v):
    return struct.pack(f"<{len(v)}d", *v)


def gmsh41_binary(points):
    """Little-endian binary 4.1: sizes are 8-byte, ints 4-byte, one surface entity per face."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    b = b"$MeshFormat\n4.1 1 8\n" + i32(1) + b"\n$EndMeshFormat\n$PhysicalNames\n6\n"
    b += "".join(f'2 {k + 10} "{name}"\n' for k, name in enumerate(QUADS)).encode()
    b += b"$EndPhysicalNames\n$Entities\n" + size(0, 0, 6, 0)
    for k in range(6):
        b += i32(k + 1) + f64(*lo, *hi) + size(1) + i32(k + 10) + size(0)
    b += b"\n$EndEntities\n$Nodes\n" + size(1, 8, 1, 8) + i32(2, 1, 0) + size(8) + size(*range(1, 9))
    b += f64(*points.ravel()) + b"\n$EndNodes\n$Elements\n" + size(6, 6, 1, 6)
    for k, q in enumerate(QUADS.values()):
        b += i32(2, k + 1, 3) + size(1) + size(k + 1, *(v + 1 for v in q))
    b += b'\n$EndElements\n$NodeData\n1\n"depth"\n1\n0.0\n3\n0\n1\n8\n'
    for i, d in enumerate(points[:, 2].max() - points[:, 2]):
        b += i32(i + 1) + f64(d)
    return b + b"\n$EndNodeData\n"


def medit(points):
    out = ["MeshVersionFormatted 2", "Dimension 3", "Vertices", "8"]
    out += [f"{float(p[0])!r} {float(p[1])!r} {float(p[2])!r} 0" for p in points]
    out += ["Quadrilaterals", "6"] + [
        " ".join(str(v + 1) for v in q) + f" {k + 1}" for k, q in enumerate(QUADS.values())
    ]
    return ("\n".join(out + ["End"]) + "\n").encode()


@pytest.mark.parametrize("name", ["box22.msh", "box41.msh", "box.mesh"])
def test_hand_encoded_box_matches_its_closed_form(tmp_path, box, name):
    origin, size, points = box
    encode = {"box22.msh": gmsh22, "box41.msh": gmsh41_binary, "box.mesh": medit}[name]
    (tmp_path / name).write_bytes(encode(points))
    data = wf.read(tmp_path / name)
    m = data.mesh
    assert data.warnings == []
    assert np.array_equal(m.coords, points)
    assert m.n_faces == 12 and m.is_solid
    a, b, c = size
    assert m.volume == pytest.approx(a * b * c, rel=1e-9)
    assert m.area == pytest.approx(2 * (a * b + b * c + c * a), rel=1e-9)
    groups = m["physical"] if name.endswith(".msh") else np.array(list(QUADS))[m["ref"] - 1]
    for name_, axis in zip(QUADS, [0, 0, 1, 1, 2, 2], strict=True):
        faces = m.triangles[groups == name_]
        assert len(faces) == 2
        plane = origin[axis] + (size[axis] if name_.endswith("1") else 0.0)
        assert np.all(m.coords[faces][..., axis] == plane)
    if name.endswith(".msh"):
        assert np.array_equal(m["depth"], points[:, 2].max() - m.z)


@pytest.fixture(scope="module")
def lens():
    ore = wf.datasets.orebody()
    rng = np.random.default_rng(7)
    return ore, rng.random(ore.n_vertices), rng.integers(1, 5, ore.n_faces), rng.integers(1, 4, ore.n_faces)


MESHIO_FILES = [
    ("a22.msh", "gmsh22", {"binary": False}, False),
    ("b22.msh", "gmsh22", {"binary": True}, True),
    ("a41.msh", "gmsh", {"binary": False}, False),
    ("b41.msh", "gmsh", {"binary": True}, True),
    ("m.mesh", "medit", {}, False),
]


@pytest.mark.parametrize(("name", "fmt", "kw", "data"), MESHIO_FILES, ids=[f[0] for f in MESHIO_FILES])
def test_reads_files_meshio_writes(tmp_path, lens, name, fmt, kw, data):
    meshio = pytest.importorskip("meshio")
    ore, au, domain, group = lens
    cell_data = {"gmsh:physical": [group], "gmsh:geometrical": [group]} if fmt == "gmsh22" else {}
    point_data = {}
    if data:
        cell_data["domain"] = [domain.astype(float)]
        point_data["au"] = au
    if fmt == "medit":
        cell_data = {"medit:ref": [group]}
    mio = meshio.Mesh(ore.coords, [("triangle", ore.triangles)], point_data=point_data, cell_data=cell_data)
    meshio.write(tmp_path / name, mio, file_format=fmt, **kw)
    m = wf.read_mesh(tmp_path / name)
    assert np.array_equal(m.coords, ore.coords) and np.array_equal(m.triangles, ore.triangles)
    assert m.is_solid and m.volume == ore.volume
    if data:
        assert np.array_equal(m["au"], au) and np.array_equal(m["domain"], domain)
    if fmt == "gmsh22":
        assert m["physical"].tolist() == [str(g) for g in group]
    if fmt == "medit":
        assert np.array_equal(m.face_attributes["ref"], group)


@pytest.mark.parametrize(("name", "kw"), [("w_ascii.msh", {"ascii": True}), ("w.msh", {}), ("w.mesh", {})])
def test_meshio_reads_files_wireframes_writes(tmp_path, lens, name, kw):
    meshio = pytest.importorskip("meshio")
    ore, au, domain, group = lens
    names = np.array(["hangingwall", "footwall", "ends"])[group - 1]
    if name.endswith(".msh"):
        m = (
            ore.with_vertex_column("au", au)
            .with_face_column("domain", domain)
            .with_face_column("physical", names)
        )
    else:
        m = ore.with_face_column("ref", group)
    wf.write(tmp_path / name, m, skip_unsupported_columns=True, **kw)
    r = meshio.read(tmp_path / name)
    assert {c.type for c in r.cells} == {"triangle"}
    tri = np.concatenate([c.data for c in r.cells])
    assert np.array_equal(r.points, ore.coords) and np.array_equal(tri, ore.triangles)
    if name.endswith(".msh"):
        assert np.array_equal(r.point_data["au"], au)
        assert np.array_equal(np.concatenate(r.cell_data["domain"]), domain)
        tag_names = {int(tag): n for n, (tag, _) in r.field_data.items()}
        physical = np.concatenate(r.cell_data["gmsh:physical"])
        assert [tag_names[t] for t in physical] == names.tolist()
    else:
        assert np.array_equal(np.concatenate(r.cell_data["medit:ref"]), group)


@pytest.mark.parametrize(("name", "kw"), [("r_ascii.msh", {"ascii": True}), ("r.msh", {}), ("r.mesh", {})])
def test_round_trip_keeps_quads_columns_and_volume(tmp_path, box, name, kw):
    _, size, points = box
    quads = list(QUADS.values())
    tris = [[q[0], q[1], q[2]] for q in quads] + [[q[0], q[2], q[3]] for q in quads]
    order = np.argsort([k for k in range(6)] * 2, kind="stable")
    if name.endswith(".msh"):
        faces = {"physical": np.repeat(list(QUADS), 2)}
        vertices = {"w": points[:, 0] * 2}
    else:
        faces = {"ref": np.repeat(np.arange(1, 7), 2)}
        vertices = {}
    faces["polygon"] = np.repeat(np.arange(6), 2)
    m = wf.Mesh(points, np.array(tris)[order], vertex_attributes=vertices, face_attributes=faces)
    wf.write(tmp_path / name, m, **kw)
    back = wf.read_mesh(tmp_path / name)
    assert np.array_equal(back.coords, m.coords) and np.array_equal(back.triangles, m.triangles)
    assert back.column_names == m.column_names
    for c in m.column_names:
        assert back[c].tolist() == m[c].tolist()
    assert back.volume == pytest.approx(float(np.prod(size)), rel=1e-9)
