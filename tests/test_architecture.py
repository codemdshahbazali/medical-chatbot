import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXCLUDED = {".venv", "data"}
PYDANTIC_BASES = {"BaseModel", "BaseSettings"}


def class_definitions():
    for path in PROJECT_ROOT.rglob("*.py"):
        relative = path.relative_to(PROJECT_ROOT)
        if relative.parts[0] in EXCLUDED:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                yield f"{relative.as_posix()}:{node.name}", node


def test_only_pydantic_classes_are_defined():
    found = dict(class_definitions())
    violations = [
        name
        for name, node in found.items()
        if not PYDANTIC_BASES & {ast.unparse(base) for base in node.bases}
    ]

    assert found
    assert violations == []
