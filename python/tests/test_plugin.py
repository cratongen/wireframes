import importlib.util
import inspect
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import wireframes as wf

ROOT = Path(__file__).parents[2]
PLUGIN = ROOT / "packaging" / "plugin"
SKILL_DIR = PLUGIN / "skills" / "wireframes"
SKILL = SKILL_DIR / "SKILL.md"
REFERENCES_DIR = SKILL_DIR / "references"
CLAUDE = PLUGIN / ".claude-plugin" / "plugin.json"
PORTABLE = PLUGIN / "plugin.json"
CLAUDE_MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
CODEX_MARKETPLACE = ROOT / ".agents" / "plugins" / "marketplace.json"

pytestmark = pytest.mark.skipif(not PLUGIN.is_dir(), reason="packaging/plugin not present")

BANNED_SLOP_RE = re.compile(
    r"\b("
    r"additionally|boasts|comprehensive|crucial|cutting-edge|delve|empower|enhance|"
    r"foster|game-changer|holistic|landscape|leverage|pivotal|seamlessly|"
    r"serves\s+as|showcase|stands\s+as|streamline|synergy|tapestry|testament|"
    r"underscore|utilize|vibrant"
    r")\b",
    re.IGNORECASE,
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def skill_docs() -> list[Path]:
    docs = [SKILL]
    if REFERENCES_DIR.is_dir():
        docs.extend(sorted(REFERENCES_DIR.glob("*.md")))
    return docs


def frontmatter() -> dict[str, str]:
    head = SKILL.read_text(encoding="utf-8").split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.splitlines())


def extract_python_blocks() -> list[tuple[str, str, str | None]]:
    blocks: list[tuple[str, str, str | None]] = []
    fence_re = re.compile(r"```python\n(.*?)```", re.DOTALL)
    sibling_re = re.compile(r"^\s*#\s*sibling:\s*([A-Za-z_]\w*)\b")
    for doc in skill_docs():
        text = doc.read_text(encoding="utf-8")
        for idx, match in enumerate(fence_re.finditer(text), start=1):
            code = match.group(1)
            sibling = None
            for line in code.splitlines():
                if line.strip():
                    m = sibling_re.match(line)
                    if m:
                        sibling = m.group(1)
                    break
            blocks.append((f"{doc.name}#block-{idx}", code, sibling))
    return blocks


def test_manifests_carry_the_library_version():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert {load(CLAUDE)["version"], load(PORTABLE)["version"]} == {version}


def test_manifests_agree_on_what_the_plugin_is():
    claude, portable = load(CLAUDE), load(PORTABLE)
    for field in ("name", "description", "author", "homepage", "repository", "license", "keywords"):
        assert claude[field] == portable[field], field
    assert claude["name"] == "wireframes"
    assert portable["extensions"]["com.openai"]["interface"]["longDescription"] == portable["description"]
    assert load(CLAUDE_MARKETPLACE)["plugins"][0]["description"] == portable["description"]


def test_both_marketplaces_point_at_the_plugin_folder():
    claude = load(CLAUDE_MARKETPLACE)["plugins"]
    codex = load(CODEX_MARKETPLACE)["plugins"]
    assert [entry["name"] for entry in claude] == [entry["name"] for entry in codex] == ["wireframes"]
    assert (ROOT / claude[0]["source"]).resolve() == PLUGIN.resolve()
    assert (ROOT / codex[0]["source"]["path"]).resolve() == PLUGIN.resolve()
    assert {"installation", "authentication"} <= set(codex[0]["policy"])
    assert codex[0]["category"]


def test_portable_manifest_stays_within_the_listing_limits():
    portable = load(PORTABLE)
    interface = portable["extensions"]["com.openai"]["interface"]
    assert len(interface["displayName"]) <= 30
    assert len(interface["shortDescription"]) <= 30
    assert len(portable["suggestedPrompts"]) <= 3


def test_skill_frontmatter_is_the_part_every_agent_accepts():
    fields = frontmatter()
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"])
    assert 0 < len(fields["description"]) <= 1024
    assert not set("<>") & set(fields["description"])


def test_skill_length_and_prose_hygiene():
    skill_lines = SKILL.read_text(encoding="utf-8").splitlines()
    assert len(skill_lines) < 400, f"SKILL.md has {len(skill_lines)} lines (limit < 400)"

    forbidden_chars = {
        "\u2014": "em dash",
        "\u2013": "en dash",
        "\u2018": "left single curly quote",
        "\u2019": "right single curly quote",
        "\u201c": "left double curly quote",
        "\u201d": "right double curly quote",
    }
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

    for doc in skill_docs():
        text = doc.read_text(encoding="utf-8")
        for ch, label in forbidden_chars.items():
            assert ch not in text, f"{doc.name} contains {label} ({ch!r})"
        slop = sorted({m.group(0).lower() for m in BANNED_SLOP_RE.finditer(text)})
        assert not slop, f"{doc.name} contains banned AI slop words: {slop}"
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            assert (doc.parent / rel_path).exists(), f"{doc.name} has broken relative link: {target}"


def test_skill_names_only_what_the_library_exports():
    combined = "\n".join(doc.read_text(encoding="utf-8") for doc in skill_docs())

    named_top = set(re.findall(r"\bwf\.([A-Za-z_]\w*)", combined))
    missing_top = {name for name in named_top if not hasattr(wf, name)}
    assert missing_top == set(), f"unknown wf.* symbols: {sorted(missing_top)}"

    named_datasets = set(re.findall(r"\bwf\.datasets\.([A-Za-z_]\w*)", combined))
    missing_datasets = {name for name in named_datasets if not hasattr(wf.datasets, name)}
    assert missing_datasets == set(), f"unknown wf.datasets.* symbols: {sorted(missing_datasets)}"

    named_plot = set(re.findall(r"\bwf\.plot\.([A-Za-z_]\w*)", combined))
    missing_plot = {name for name in named_plot if not hasattr(wf.plot, name)}
    assert missing_plot == set(), f"unknown wf.plot.* symbols: {sorted(missing_plot)}"


def test_skill_covers_full_public_api():
    combined = "\n".join(doc.read_text(encoding="utf-8") for doc in skill_docs())

    missing_top = {name for name in wf.__all__ if not re.search(rf"\bwf\.{re.escape(name)}\b", combined)}
    assert missing_top == set(), f"missing wf.__all__ symbols: {sorted(missing_top)}"

    dataset_public = {
        name
        for name, obj in inspect.getmembers(wf.datasets)
        if not name.startswith("_")
        and (getattr(obj, "__module__", None) == wf.datasets.__name__ or name == "ORIGIN")
    }
    missing_datasets = {
        name for name in dataset_public if not re.search(rf"\bwf\.datasets\.{re.escape(name)}\b", combined)
    }
    assert missing_datasets == set(), f"missing wf.datasets symbols: {sorted(missing_datasets)}"

    missing_plot = {
        name for name in wf.plot.__all__ if not re.search(rf"\bwf\.plot\.{re.escape(name)}\b", combined)
    }
    assert missing_plot == set(), f"missing wf.plot.__all__ symbols: {sorted(missing_plot)}"


@pytest.mark.parametrize(
    ("block_id", "code", "sibling"),
    extract_python_blocks(),
    ids=[b[0] for b in extract_python_blocks()],
)
def test_skill_python_blocks_execute(block_id: str, code: str, sibling: str | None, tmp_path: Path):
    if sibling is not None and importlib.util.find_spec(sibling) is None:
        pytest.skip(f"optional sibling {sibling!r} is not installed")
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{block_id} failed (exit {proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
