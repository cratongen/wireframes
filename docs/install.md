# Install

Install `wireframes` from PyPI with `pip` or `uv`. Import it as `import wireframes as wf`.

```sh
pip install wireframes
```

NumPy (`numpy>=1.26`) is the only required runtime dependency.

## Optional extras

Add the `plot` extra when you want static Matplotlib views through `wf.plot`:

```sh
pip install "wireframes[plot]"
```

Table conversion methods (`to_pandas()`, `to_polars()` and `to_pyarrow()`) import their library only when you
call them. Install those libraries separately if you use them.

## Supported platforms

PyPI provides prebuilt `abi3` wheels for CPython 3.11 and newer on these targets:

| Platform | Architecture | Minimum baseline |
|---|---|---|
| Linux | x86_64, aarch64 | manylinux 2.28 (glibc 2.28) |
| macOS | x86_64, arm64 | macOS 10.15 (Intel), macOS 11 (Apple silicon) |
| Windows | x64 | Windows 10 or newer |

On other platforms, `pip` builds from the source distribution, which requires a Rust toolchain.

## Build from source

To develop `wireframes` or build from a git checkout, use [mise](https://mise.jdx.dev) to install the pinned
Python, `uv` and Rust toolchains from `mise.toml` and `rust-toolchain.toml`:

```sh
git clone https://github.com/cratongen/wireframes
cd wireframes
mise install
mise run py:build
```

`mise run py:build` syncs the development environment into `.venv` and compiles the release extension with
`maturin`. Check the build with these tasks:

```sh
mise run test        # cargo test and pytest
mise run verify      # formatting, clippy, ruff and all tests
mise run examples    # execute examples and regenerate figures
mise run docs        # serve this site locally
```

## Coding agent plugin

Install the plugin so coding agents read signatures from your installed `_wireframes.pyi` stub rather than
guessing calls. One plugin works across Claude Code, Codex, ChatGPT and Antigravity.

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
