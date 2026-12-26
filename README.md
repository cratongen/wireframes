<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/wireframes/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/wireframes/main/docs/brand/mark-black.svg" alt="wireframes" width="120">
  </picture>
</p>

<h1 align="center">wireframes</h1>

<p align="center">
  Rust-core 3D solids, surfaces and strings for mining, geology and petroleum.<br>
  <a href="https://cratongen.github.io/wireframes/">Docs</a> ·
  <a href="https://cratongen.github.io/wireframes/install/">Install</a> ·
  <a href="https://cratongen.github.io/wireframes/guide/containers/">Guide</a> ·
  <a href="https://cratongen.github.io/wireframes/examples/00-basics/">Examples</a>
</p>

<p align="center">
  <a href="https://github.com/cratongen/wireframes/actions/workflows/release.yml"><img src="https://github.com/cratongen/wireframes/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://pypi.org/project/wireframes/"><img src="https://img.shields.io/pypi/v/wireframes" alt="PyPI"></a>
  <a href="https://github.com/cratongen/wireframes/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
</p>

You use `wireframes` to read, write, validate, repair, plot, measure, query and combine 3D solids (`wf.Mesh`),
strings (`wf.Polylines`) and point clouds (`wf.PointSet`) in Python. A Rust core decides every topological test
with exact adaptive-precision predicates. The library reads and writes `.obj`, `.ply`, `.off`, `.stl`, `.dxf`,
`.vtk`, `.vtu`, `.vtp`, `.msh`, `.mesh` and Datamine `_tr.csv`/`_pt.csv` pairs, and exchanges geometry with
sibling packages through the `__minetypes__` protocol.

## Install

```sh
pip install wireframes
```

Import the package as `import wireframes as wf`. PyPI ships wheels for Linux (x86_64 and aarch64), macOS
(Intel and Apple silicon) and Windows (x64) on Python 3.11 and newer. NumPy is the only required dependency.
Install the Matplotlib extra when you want `wf.plot`:

```sh
pip install "wireframes[plot]"
```

See the [install guide](https://cratongen.github.io/wireframes/install/) for source builds with `mise`.

## Quick start

```python
import wireframes as wf

orebody = wf.datasets.orebody()
block = wf.datasets.box(wf.datasets.ORIGIN + [-50, -80, 150], wf.datasets.ORIGIN + [50, 80, 250])

inside = orebody & block
assert abs(inside.volume + (orebody - block).volume - orebody.volume) < 1e-6

wf.write("lens.dxf", orebody, skip_unsupported_columns=True)
fig, ax = wf.plot.section([orebody, inside], wf.datasets.ORIGIN, [0, 1, 0])
```

## Examples and case studies

The [examples](https://cratongen.github.io/wireframes/examples/00-basics/) cover containers, file I/O, validation
and repair, exact booleans, drillhole and block queries, and surface construction. Three
[case studies](https://cratongen.github.io/wireframes/examples/06-open-pit/) work through open-pit
reconciliation, underground tonnage reporting and messy multi-format exports with rendered figures.

## Coding agent plugin

Install the plugin so coding agents read signatures directly from your installed `_wireframes.pyi` stub instead
of guessing calls. One plugin works in Claude Code, Codex, ChatGPT and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/wireframes
/plugin install wireframes@wireframes
```

In [Codex](https://developers.openai.com/codex) and the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/wireframes
codex plugin add wireframes@wireframes
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/wireframes/tree/main/packaging/plugin
```

## License

MIT
