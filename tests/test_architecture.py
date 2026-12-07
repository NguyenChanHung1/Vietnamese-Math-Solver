"""Layering rules: the solver (services/) and data schemas (models/) stay free of the web layer,
so the CLI, eval scripts and fine-tuning code can import them without FastAPI."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
WEB = ("fastapi", "starlette", "uvicorn")
FIRST_PARTY = ("api", "core", "models", "services", "evaluation", "training", "main", "cli")

# package -> internal modules it may import (prefix match)
ALLOWED = {
    "services": ("services", "models", "core.config"),
    "models": ("models",),
    "evaluation": ("evaluation", "services", "models", "core.config"),
    "training": ("training", "evaluation", "services", "models", "core.config"),
}


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append(node.module)
    return out


@pytest.mark.parametrize("package", sorted(ALLOWED))
def test_package_imports_respect_layering(package):
    violations = []
    for path in sorted((SRC / package).rglob("*.py")):
        for mod in _imports(path):
            top = mod.split(".")[0]
            if top in WEB:
                violations.append(f"{path.relative_to(SRC)} imports web framework {mod}")
            elif top in FIRST_PARTY and not any(mod == a or mod.startswith(a + ".") for a in ALLOWED[package]):
                violations.append(f"{path.relative_to(SRC)} imports {mod}")
    assert not violations, "\n".join(violations)
