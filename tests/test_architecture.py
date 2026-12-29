"""Import rules between the packages. A broken rule fails here, not in code review."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src"

# importer -> (what it must not import, why)
RULES = {
    "erasure_proof": (
        ("benchmark", "erasure_proof.cli"),
        (
            "The benchmark judges the tool, so the tool must not see it (006). "
            "The CLI is the outermost layer: move shared code out of it."
        ),
    ),
    "erasure_proof.stores": (
        tuple(
            f"erasure_proof.{m}"
            for m in ("find", "erase", "verify", "pipeline", "report", "suppress", "rescreen")
        ),
        "A store only reads and writes records. Put the decision in find, erase or pipeline.",
    ),
    "erasure_proof.find": (
        ("erasure_proof.erase", "erasure_proof.verify", "erasure_proof.pipeline"),
        "Find is read-only and knows nothing about what happens to a hit.",
    ),
    "erasure_proof.erase": (
        ("erasure_proof.verify", "erasure_proof.pipeline", "erasure_proof.report"),
        "Erase must not know how it is checked.",
    ),
    "erasure_proof.verify": (
        ("erasure_proof.erase", "erasure_proof.pipeline", "erasure_proof.report"),
        "Verify attacks the result. If it reads Erase's plan, it repeats Erase's mistakes (015).",
    ),
}
QDRANT_CLIENT_ONLY_IN = "erasure_proof.stores"


def inside(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def imports(source: str) -> set[str]:
    """Every module imported anywhere in the file, imports inside functions included."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "use absolute imports, so these rules can see them"
            out |= {node.module, *(f"{node.module}.{a.name}" for a in node.names)}
    return out


def modules() -> dict[str, set[str]]:
    out = {}
    for path in sorted(SRC.rglob("*.py")):
        name = ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
        out[name] = imports(path.read_text(encoding="utf-8"))
    return out


@pytest.mark.parametrize("package", RULES)
def test_forbidden_imports(package):
    banned, why = RULES[package]
    found = modules()
    assert any(inside(m, package) for m in found), f"{package} was renamed; update RULES"
    broken = [
        f"{module} imports {target}"
        for module, targets in found.items()
        if inside(module, package)
        for target in sorted(targets)
        if any(inside(target, b) for b in banned)
    ]
    assert not broken, f"{broken}. {why}"


def test_only_stores_talk_to_qdrant():
    broken = [
        module
        for module, targets in modules().items()
        if not inside(module, QDRANT_CLIENT_ONLY_IN)
        and any(inside(t, "qdrant_client") for t in targets)
    ]
    assert not broken, f"{broken} import qdrant_client. Add a method to QdrantStore instead."
