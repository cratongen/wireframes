"""Static matplotlib views: plan, section and 3D surface.

Every function takes ``ax=None``, creates a figure when it is omitted, and returns ``(fig, ax)``.
Needs matplotlib: ``pip install "wireframes[plot]"``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
except ImportError as e:
    raise ImportError('wireframes.plot needs matplotlib: pip install "wireframes[plot]"') from e

from ._wireframes import Mesh, MeshReport, PointSet, Polylines
from .errors import InvalidInput

__all__ = ["plan", "section", "surface3d"]


def _items(data: Any) -> list[Mesh | Polylines | PointSet]:
    items = list(data) if isinstance(data, Sequence) and not isinstance(data, str) else [data]
    for item in items:
        if not isinstance(item, (Mesh, Polylines, PointSet)):
            raise InvalidInput(f"plot data must be Mesh, Polylines or PointSet, not {type(item).__name__}")
    return items


def _figure(ax: Any, projection: str | None = None) -> tuple[Any, Any]:
    if ax is not None:
        return ax.figure, ax
    fig = plt.figure(figsize=(6.4, 5.2), layout="constrained")
    return fig, fig.add_subplot(projection=projection)


def _unit_label(items: list[Any], axis: str) -> str:
    unit = next((i.length_unit for i in items if i.length_unit), None)
    return f"{axis} ({unit})" if unit else axis


def _categories(raw: np.ndarray) -> tuple[np.ndarray, list[str] | None]:
    """Numbers to colour by, and the category names when `raw` is text: codes in first-appearance order,
    NaN for nulls."""
    if raw.dtype.kind in "biuf":
        return raw.astype(float), None
    items = raw.tolist()
    keys = list(dict.fromkeys(x for x in items if x is not None))
    index = {k: i for i, k in enumerate(keys)}
    return np.array([np.nan if x is None else index[x] for x in items], dtype=float), keys


def _limits(keys: list[str] | None) -> dict[str, float]:
    return {} if keys is None else {"vmin": -0.5, "vmax": max(len(keys), 1) - 0.5}


def _colorbar(fig: Any, ax: Any, art: Any, label: str, keys: list[str] | None) -> None:
    bar = fig.colorbar(art, ax=ax, shrink=0.8, label=label)
    if keys is not None:
        bar.set_ticks(range(len(keys)), labels=keys)


def _mesh_values(mesh: Mesh, values: Any) -> tuple[np.ndarray, bool, list[str] | None]:
    """``(values, per_face, categories)``; vertex z when `values` is None."""
    if values is None:
        return mesh.z, False, None
    if isinstance(values, str):
        per_face = values in mesh.face_attributes
        raw = mesh.face_attributes[values] if per_face else mesh[values]
    else:
        raw = np.asarray(values)
        if len(raw) not in (mesh.n_faces, mesh.n_vertices):
            raise InvalidInput(
                f"values must have one value per face ({mesh.n_faces}) or per vertex ({mesh.n_vertices})"
            )
        per_face = len(raw) == mesh.n_faces
    v, keys = _categories(raw)
    if keys is not None and not per_face:
        name = f" {values!r}" if isinstance(values, str) else ""
        raise InvalidInput(
            f"text vertex values{name} cannot shade triangles; colour by a face column or by numbers"
        )
    return v, per_face, keys


def _point_values(points: PointSet, values: Any) -> tuple[np.ndarray | None, list[str] | None]:
    if values is None:
        return None, None
    if isinstance(values, str):
        return _categories(points[values]) if values in points.attributes else (None, None)
    raw = np.asarray(values)
    return _categories(raw) if len(raw) == len(points) else (None, None)


def _rings(lines: Polylines) -> Iterator[np.ndarray]:
    for part, closed in zip(lines.parts, lines.closed, strict=True):
        yield np.vstack([part, part[:1]]) if closed else part


def _style_2d(ax: Any, items: list[Any], xlabel: str, ylabel: str, *, nbins: int | None = None) -> None:
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    if nbins is not None:
        ax.locator_params(nbins=nbins)
    ax.set_xlabel(_unit_label(items, xlabel))
    ax.set_ylabel(_unit_label(items, ylabel))


def plan(
    data: Mesh | Polylines | PointSet | Sequence[Mesh | Polylines | PointSet],
    values: str | Any | None = None,
    *,
    ax: Any = None,
    cmap: str = "viridis",
    edges: bool = False,
    label: bool = False,
) -> tuple[Any, Any]:
    """Plan view of meshes, polylines and points.

    Parameters
    ----------
    data : Mesh, Polylines, PointSet or sequence of them
        What to draw, bottom first.
    values : str or array_like, optional
        Colour of meshes and points: a face or vertex column name, or one value per face or vertex. None
        colours meshes by elevation. Text values, such as the DXF ``layer``, colour by category; on a mesh
        they must be per face.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; None creates a figure.
    cmap : str
        Colormap name.
    edges : bool
        Draw triangle edges.
    label : bool
        Write each polyline feature's index at its first vertex.

    Returns
    -------
    tuple of (Figure, Axes)

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from wireframes import plot
    >>> fig, ax = plot.plan([wf.datasets.orebody(), wf.datasets.drillholes(n=3)])
    >>> ax.get_xlabel()
    'x (m)'
    >>> plt.close(fig)
    """
    items = _items(data)
    fig, ax = _figure(ax)
    for item in items:
        if isinstance(item, Mesh):
            if item.n_faces == 0:
                continue
            v, per_face, keys = _mesh_values(item, values)
            style = {"cmap": cmap, "edgecolors": "0.3" if edges else "none", "linewidth": 0.2} | _limits(keys)
            if per_face:
                art = ax.tripcolor(item.x, item.y, item.triangles, facecolors=v, **style)
            else:
                art = ax.tripcolor(item.x, item.y, item.triangles, v, shading="gouraud", **style)
                if edges:
                    ax.triplot(item.x, item.y, item.triangles, color="0.3", linewidth=0.2)
            _colorbar(fig, ax, art, values if isinstance(values, str) else "z", keys)
        elif isinstance(item, Polylines):
            features = item.feature
            for p, line in enumerate(_rings(item)):
                ax.plot(line[:, 0], line[:, 1], color="k", linewidth=1.0)
                if label and (p == 0 or features[p] != features[p - 1]):
                    ax.annotate(str(features[p]), (line[0, 0], line[0, 1]), fontsize=7)
        else:
            c, keys = _point_values(item, values)
            if c is None:
                ax.scatter(item.x, item.y, color="k", s=8)
            else:
                art = ax.scatter(item.x, item.y, c=c, s=8, cmap=cmap, **_limits(keys))
                if keys is not None:
                    _colorbar(fig, ax, art, values if isinstance(values, str) else "", keys)
    _style_2d(ax, items, "x", "y", nbins=5)
    return fig, ax


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """``(u, v, unit_n, vertical)``: in-plane axes and unit normal; vertical planes use horizontal ``u`` and +z."""
    n = normal / np.linalg.norm(normal)
    if abs(n[2]) < 1e-12:
        u = np.array([-n[1], n[0], 0.0])
        return u / np.linalg.norm(u), np.array([0.0, 0.0, 1.0]), n, True
    axis = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(n, axis)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n, False


def section(
    data: Mesh | Polylines | PointSet | Sequence[Mesh | Polylines | PointSet],
    origin: Any,
    normal: Any,
    *,
    thickness: float | None = None,
    values: str | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Section view along the plane through `origin` with `normal`.

    Meshes are drawn as their ``slice_by_plane`` lines; polylines and points within ``thickness / 2`` of
    the plane are projected onto it. A vertical plane has the horizontal distance from `origin` and the
    elevation as axes; any other plane uses an in-plane basis.

    Parameters
    ----------
    data : Mesh, Polylines, PointSet or sequence of them
        What to draw.
    origin, normal : array_like
        The section plane.
    thickness : float, optional
        Width of the slab of polylines and points shown; None shows all of them.
    values : str, optional
        Feature column of the section lines (a face column of the mesh) that picks each line's colour.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; None creates a figure.

    Returns
    -------
    tuple of (Figure, Axes)

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from wireframes import plot
    >>> m = wf.datasets.orebody()
    >>> fig, ax = plot.section(m, m.centroid, [1, 0, 0])
    >>> ax.get_ylabel()
    'z (m)'
    >>> plt.close(fig)
    """
    items = _items(data)
    o = np.asarray(origin, dtype=float)
    n = np.asarray(normal, dtype=float)
    if o.shape != (3,) or n.shape != (3,) or not np.linalg.norm(n) > 0:
        raise InvalidInput("origin and normal must have 3 values and normal must be nonzero")
    u, v, unit_n, vertical = _basis(n)
    fig, ax = _figure(ax)

    def project(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = p - o
        return d @ u, (p[:, 2] if vertical else d @ v)

    def near(p: np.ndarray) -> np.ndarray:
        return np.ones(len(p), dtype=bool) if thickness is None else np.abs((p - o) @ unit_n) <= thickness / 2

    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for item in items:
        if isinstance(item, Mesh):
            lines = item.slice_by_plane(o, n)
            colors = ["k"] * len(lines)
            if values is not None and len(lines):
                labels = lines.attributes[values].tolist()
                keys = list(dict.fromkeys(labels))
                colors = [cycle[keys.index(x) % len(cycle)] for x in labels]
            for p, line in enumerate(_rings(lines)):
                s, z = project(line)
                ax.plot(s, z, color=colors[lines.feature[p]], linewidth=1.2)
        elif isinstance(item, Polylines):
            for line in _rings(item):
                s, z = project(line)
                keep = near(line)
                ax.plot(np.where(keep, s, np.nan), np.where(keep, z, np.nan), color="0.3", linewidth=0.8)
        else:
            ax.scatter(*project(item.coords[near(item.coords)]), s=8, color="0.2")
    _style_2d(ax, items, "distance along section" if vertical else "u", "z" if vertical else "v")
    return fig, ax


def surface3d(
    data: Mesh | Polylines | PointSet | Sequence[Mesh | Polylines | PointSet],
    values: str | Any | None = None,
    *,
    ax: Any = None,
    cmap: str = "viridis",
    problems: MeshReport | None = None,
    azim: float = -60.0,
    elev: float = 30.0,
) -> tuple[Any, Any]:
    """3D view of meshes as shaded triangles, with polylines and points.

    Parameters
    ----------
    data : Mesh, Polylines, PointSet or sequence of them
        What to draw.
    values : str or array_like, optional
        Colour of the meshes: a face or vertex column, or one value per face or vertex; None colours by
        elevation. Text face values colour by category.
    ax : mpl_toolkits.mplot3d.Axes3D, optional
        3D axes to draw on; None creates a figure.
    cmap : str
        Colormap name.
    problems : MeshReport, optional
        Validation of the first mesh: boundary and non-manifold edges are drawn in red, other problem
        faces in orange.
    azim, elev : float
        View angles in degrees.

    Returns
    -------
    tuple of (Figure, Axes3D)

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from wireframes import plot
    >>> topography = wf.datasets.topography(n=30)
    >>> fig, ax = plot.surface3d(topography, problems=topography.validate())
    >>> ax.name
    '3d'
    >>> plt.close(fig)
    """
    items = _items(data)
    fig, ax = _figure(ax, projection="3d")
    lo, hi, first_mesh = np.full(3, np.inf), np.full(3, -np.inf), True
    for item in items:
        if item.bounds is not None:
            lo, hi = np.minimum(lo, item.bounds[0]), np.maximum(hi, item.bounds[1])
        if isinstance(item, Mesh):
            if item.n_faces == 0:
                continue
            v, per_face, keys = _mesh_values(item, values)
            fv = v if per_face else v[item.triangles].mean(axis=1)
            norm = Normalize(**_limits(keys)) if keys is not None else Normalize(np.nanmin(fv), np.nanmax(fv))
            faces = colormaps[cmap](norm(fv))
            faces[:, :3] *= (0.6 + 0.4 * np.abs(item.face_normals[:, 2]))[:, None]
            segments = _mark_problems(item, problems, faces) if problems is not None and first_mesh else []
            ax.add_collection3d(
                Poly3DCollection(item.coords[item.triangles], facecolors=faces, edgecolors="none")
            )
            if segments:
                ax.computed_zorder = False
                ax.add_collection3d(Line3DCollection(segments, colors="red", linewidths=2.0, zorder=10))
            first_mesh = False
        elif isinstance(item, Polylines):
            for line in _rings(item):
                ax.plot(line[:, 0], line[:, 1], line[:, 2], color="k", linewidth=1.0)
        else:
            ax.scatter(item.x, item.y, item.z, s=6, color="k")
    if np.all(np.isfinite(lo)):
        for k, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            setter(lo[k], hi[k])
        ax.set_box_aspect(np.maximum(hi - lo, 1e-9 * max(np.max(hi - lo), 1.0)))
    ax.view_init(elev=elev, azim=azim)
    for axis, setter in zip("xyz", (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), strict=True):
        setter(_unit_label(items, axis))
    return fig, ax


def _mark_problems(mesh: Mesh, report: MeshReport, faces: np.ndarray) -> list[np.ndarray]:
    """Colours problem faces orange in `faces`; returns the boundary and non-manifold edges as segments."""
    t = report.problems
    segments = []
    for k, f, e, hf, he in zip(t["kind"], t["face"], t["edge"], t.mask("face"), t.mask("edge"), strict=True):
        if not hf or f >= mesh.n_faces:
            continue
        if k in ("boundary_edge", "non_manifold_edge") and he:
            tri = mesh.triangles[f]
            segments.append(mesh.coords[[tri[e], tri[(e + 1) % 3]]])
        else:
            faces[f] = (1.0, 0.55, 0.0, 1.0)
    return segments
