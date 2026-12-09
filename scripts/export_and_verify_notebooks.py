import ast
import json
import py_compile
import re
from pathlib import Path

NB_DIR = Path(r"e:\RUET DATATHON\notebooks")
EMBEDDED_VAR_NAMES = {"worker_code", "retriever_code", "offline_worker_code"}


def split_cells(py_text: str):
    """Split `# %% === ... ===` markers into (header_md, code_cells)."""
    parts = re.split(r"(?m)^# %%\s*", py_text)
    header = parts[0].strip()
    cells = []
    if header:
        # Turn top comment banner into a clean Markdown overview cell
        md_lines = [re.sub(r"^#\s?", "", line) for line in header.splitlines()]
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in md_lines[:-1]] + ([md_lines[-1]] if md_lines else []),
        })

    for block in parts[1:]:
        lines = block.splitlines()
        title_line = lines[0].strip() if lines else ""
        code_body = "\n".join(lines[1:]).strip()
        full_src = f"# {title_line}\n{code_body}" if title_line else code_body
        src_lines = full_src.splitlines()
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in src_lines[:-1]] + ([src_lines[-1]] if src_lines else []),
        })
    return cells


def main():
    py_files = sorted(NB_DIR.glob("0*.py"))
    assert len(py_files) == 8, f"Expected 8 notebooks, found {len(py_files)}"

    for py_path in py_files:
        # 1. Verify top-level syntax
        py_compile.compile(str(py_path), doraise=True)

        # 2. Verify any embedded worker/retriever scripts inside string assignments
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        embedded_checked = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in EMBEDDED_VAR_NAMES:
                        assert isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                        compile(node.value.value, f"{py_path.name}:{target.id}", "exec")
                        embedded_checked += 1

        # 3. Export .ipynb
        cells = split_cells(src)
        nb = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        ipynb_path = py_path.with_suffix(".ipynb")
        ipynb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        code_cells = sum(1 for c in cells if c["cell_type"] == "code")
        print(f"OK | {py_path.name:48s} -> {ipynb_path.name:50s} | code_cells={code_cells} | embedded_checked={embedded_checked}")

    print("\nALL 7 NOTEBOOKS PASSED SYNTAX VERIFICATION AND EXPORTED TO .ipynb!")


if __name__ == "__main__":
    main()
