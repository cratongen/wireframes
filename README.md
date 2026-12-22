<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/wireframes/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/wireframes/main/docs/brand/mark-black.svg" alt="wireframes" width="120">
  </picture>
</p>

<h1 align="center">wireframes</h1>

<p align="center">
  Rust-core 3D solids, surfaces, and strings for mining, geology, and petroleum.<br>
  <a href="https://cratongen.github.io/wireframes/">Docs</a> ·
  <a href="https://cratongen.github.io/wireframes/examples/00-basics/">Examples</a> ·
  <a href="https://cratongen.github.io/wireframes/guide/containers/">Guide</a>
</p>

<p align="center">
  <a href="https://github.com/cratongen/wireframes/actions/workflows/release.yml"><img src="https://github.com/cratongen/wireframes/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://pypi.org/project/wireframes/"><img src="https://img.shields.io/pypi/v/wireframes?include_prereleases" alt="PyPI"></a>
  <a href="https://github.com/cratongen/wireframes/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
</p>

`wireframes` reads, writes, validates, repairs, plots, measures, queries, and combines 3D solids (`wf.Mesh`),
strings (`wf.Polylines`), and point clouds (`wf.PointSet`) in Python using exact adaptive-precision geometry.
It supports `.obj`, `.ply`, `.off`, `.stl`, `.dxf`, `.vtk`, `.vtu`, `.vtp`, `.msh`, `.mesh`, and Datamine
`_tr.csv`/`_pt.csv` pairs, and exchanges data with `boitata` via the `__minetypes__` protocol.

## Install

```sh
pip install --pre wireframes
```

Published on PyPI and imported as `import wireframes as wf`. Wheels for Linux (x86_64 and aarch64), macOS
(Intel and Apple silicon), and Windows (x64), Python ≥ 3.11. `numpy` is the only required dependency; add
`pip install --pre "wireframes[plot]"` for Matplotlib plotting (`wf.plot`).

## Agent plugin

Without help, a coding agent guesses at wireframes calls. The plugin gives it the library's rules and tells it to
read each signature from the installed package, so the code it writes matches your version. One plugin serves
Claude, Codex, ChatGPT and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/wireframes
/plugin install wireframes@wireframes
```

In [Codex](https://developers.openai.com/codex), and from there in the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/wireframes
codex plugin add wireframes@wireframes
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/wireframes/tree/main/packaging/plugin
```

## Examples

```python
import wireframes as wf

orebody = wf.datasets.orebody()
block = wf.datasets.box(wf.datasets.ORIGIN + [-50, -80, 150], wf.datasets.ORIGIN + [50, 80, 250])

inside = orebody & block
assert abs(inside.volume + (orebody - block).volume - orebody.volume) < 1e-6

wf.write("lens.dxf", orebody, skip_unsupported_columns=True)
fig, ax = wf.plot.section([orebody, inside], wf.datasets.ORIGIN, [0, 1, 0])
```

The [examples folder](https://github.com/cratongen/wireframes/tree/main/examples) holds worked scripts covering
file I/O, repair, exact booleans, drillhole and block queries, surface construction, open-pit reconciliation,
underground mine modeling, and `__minetypes__` interop; the
[docs render them with figures](https://cratongen.github.io/wireframes/examples/00-basics/).

## License

MIT
