#!/usr/bin/env python3
"""
Verify that architecture IDs stay in lockstep across C headers, C registry,
and Python binary format definitions:
  - include/core/tensor.h        (MINIAI_ARCH_*)
  - include/miniai/miniai_api.h  (MINIAI_ARCH_ID_*)
  - src/core/arch_registry.c     ([MINIAI_ARCH_*] = ...)
  - tools/miniai_format.py       (ARCH_* = N)
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent


def parse_c_enum(path: Path, prefix: str) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"\b{re.escape(prefix)}([A-Z0-9_]+)\s*=\s*(-?\d+)")
    out: dict[str, int] = {}
    for name, val in pattern.findall(text):
        iv = int(val)
        if iv >= 0:
            out[name] = iv
    return out


def parse_registry(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r"\[MINIAI_ARCH_([A-Z0-9_]+)\]\s*=", text))


def parse_python_archs(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for name, val in re.findall(r"^ARCH_([A-Z0-9_]+)\s*=\s*(\d+)", text, re.MULTILINE):
        out[name] = int(val)
    return out


def main() -> int:
    tensor_archs = parse_c_enum(ROOT / "include/core/tensor.h", "MINIAI_ARCH_")
    api_archs = parse_c_enum(ROOT / "include/miniai/miniai_api.h", "MINIAI_ARCH_ID_")
    registry_archs = parse_registry(ROOT / "src/core/arch_registry.c")
    py_archs = parse_python_archs(ROOT / "tools/miniai_format.py")

    errors: list[str] = []

    if tensor_archs != api_archs:
        missing = sorted(set(tensor_archs) - set(api_archs))
        extra = sorted(set(api_archs) - set(tensor_archs))
        mismatched = sorted(
            k for k in set(tensor_archs) & set(api_archs) if tensor_archs[k] != api_archs[k]
        )
        errors.append(
            f"include/miniai/miniai_api.h drift vs tensor.h: missing={missing}, extra={extra}, mismatched={mismatched}"
        )

    if set(tensor_archs) != registry_archs:
        missing = sorted(set(tensor_archs) - registry_archs)
        extra = sorted(registry_archs - set(tensor_archs))
        errors.append(
            f"src/core/arch_registry.c drift vs tensor.h: missing={missing}, extra={extra}"
        )

    if tensor_archs != py_archs:
        missing = sorted(set(tensor_archs) - set(py_archs))
        extra = sorted(set(py_archs) - set(tensor_archs))
        mismatched = sorted(
            k for k in set(tensor_archs) & set(py_archs) if tensor_archs[k] != py_archs[k]
        )
        errors.append(
            f"tools/miniai_format.py drift vs tensor.h: missing={missing}, extra={extra}, mismatched={mismatched}"
        )

    if errors:
        print("Architecture sync check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(tensor_archs)} architectures synchronized across "
        "tensor.h, miniai_api.h, arch_registry.c, and miniai_format.py."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
