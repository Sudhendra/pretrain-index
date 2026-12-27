#!/usr/bin/env python3
"""
AST & PyTorch footgun linter for all ```python code fences across techniques/.

Checks:
1. Every Python snippet parses cleanly with Python's `ast.parse`.
2. Flags silent PyTorch fancy/boolean-indexing in-place no-ops (e.g. `w[mask].mul_(...)`,
   `M[idx].add_(...)`, `x[a > b].zero_()`), where indexing returns a copy and the in-place
   mutation is silently discarded.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FENCE_RE = re.compile(r"```python[^\n]*\n(.*?)```", re.DOTALL)

INPLACE_TENSOR_METHODS = {
    "add_",
    "sub_",
    "mul_",
    "div_",
    "clamp_",
    "zero_",
    "fill_",
    "copy_",
    "lerp_",
    "addcmul_",
    "addcdiv_",
}

FANCY_INDEX_NAMES = {
    "mask",
    "idx",
    "idxs",
    "indices",
    "index",
    "selected",
    "rows",
    "cols",
    "active",
    "keep",
    "valid",
    "topk_idx",
}


SCALAR_INDEX_NAMES = {
    "layer_idx",
    "step_idx",
    "slot_idx",
    "stage_idx",
    "block_idx",
    "chunk_idx",
    "head_idx",
    "rank_idx",
    "batch_idx",
    "micro_idx",
}


def is_fancy_or_boolean_subscript(slice_node: ast.AST) -> bool:
    # In x[:, mask], one advanced index makes the entire selection a copy.
    if isinstance(slice_node, ast.Tuple):
        return any(is_fancy_or_boolean_subscript(axis) for axis in slice_node.elts)
    if isinstance(slice_node, (ast.Compare, ast.BoolOp, ast.List, ast.ListComp)):
        return True
    if isinstance(slice_node, ast.UnaryOp) and isinstance(slice_node.op, ast.Invert):
        return True
    if isinstance(slice_node, ast.Name):
        lower = slice_node.id.lower()
        if lower in SCALAR_INDEX_NAMES:
            return False
        return lower in FANCY_INDEX_NAMES or lower.endswith("_mask") or lower.endswith("_idxs") or lower.endswith("_indices")
    return False


def lint_file(path: pathlib.Path) -> tuple[int, list[str]]:
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT).as_posix()
    errors: list[str] = []
    block_count = 0

    for match in FENCE_RE.finditer(text):
        block_count += 1
        code = match.group(1)
        start_line = text[: match.start()].count("\n") + 2
        try:
            tree = ast.parse(code, filename=rel)
        except SyntaxError as exc:
            lineno = start_line + (exc.lineno or 1) - 1
            errors.append(f"{rel}:{lineno}: Python SyntaxError: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in INPLACE_TENSOR_METHODS
                and isinstance(func.value, ast.Subscript)
                and is_fancy_or_boolean_subscript(func.value.slice)
            ):
                lineno = start_line + node.lineno - 1
                errors.append(
                    f"{rel}:{lineno}: Possible silent PyTorch fancy/boolean-index in-place no-op "
                    f"(`...[{ast.unparse(func.value.slice)}].{func.attr}(...)`); assign back explicitly instead."
                )

    return block_count, errors


def main() -> int:
    files = sorted((ROOT / "techniques").rglob("*.md"))
    total_blocks = 0
    all_errors: list[str] = []

    for md in files:
        blocks, errs = lint_file(md)
        total_blocks += blocks
        all_errors.extend(errs)

    if all_errors:
        print(f"FAIL: {len(all_errors)} issue(s) across {total_blocks} Python snippet(s) in {len(files)} files:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    print(f"OK — {total_blocks} Python snippet(s) across {len(files)} technique files parsed cleanly (0 syntax/footgun errors).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
