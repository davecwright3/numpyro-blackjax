"""Private Blackjax and NumPyro names are used only through _compat.py.

The package pins Blackjax to a commit on main. When the pin moves, private
names may vanish. Keeping them in one module makes that module the only place
to check, and importing it fails at once with the missing name.
"""

import ast
import pathlib

import numpyro_blackjax_samplers._compat as compat

PACKAGE = pathlib.Path(compat.__file__).parent
VENDORS = ("blackjax", "numpyro")


def _private_uses(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text())
    aliases = set()
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in VENDORS:
                    aliases.add(a.asname or a.name.split(".")[0])
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in VENDORS
        ):
            for a in node.names:
                if a.name.startswith("_"):
                    found.append(f"{path.name}:{node.lineno} import {a.name}")
                aliases.add(a.asname or a.name)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
        ):
            found.append(f"{path.name}:{node.lineno} {node.value.id}.{node.attr}")
    return found


def test_private_vendor_names_only_in_compat():
    found = [
        use
        for path in sorted(PACKAGE.rglob("*.py"))
        if path.name != "_compat.py"
        for use in _private_uses(path)
    ]
    assert found == []


def test_compat_exports_resolve():
    for name in compat.__all__:
        assert getattr(compat, name) is not None, name
