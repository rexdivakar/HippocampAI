#!/usr/bin/env python3
"""Validate optional-dependency extras against pyproject metadata and uv.lock.

Checks:
- runtime extras declare unique normalized package names;
- the ``all`` extra is an exact superset of every runtime extra (excluding
  dev/test/docs tooling);
- every runtime extra package is present in uv.lock;
- optionally report which extras' import modules are currently installed.

Exit code is non-zero on validation failure. No network access is required.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NON_RUNTIME_EXTRAS = frozenset({"all", "dev", "test", "docs"})
REQUIRED_RUNTIME_EXTRAS = frozenset(
    {
        "saas",
        "all",
        "api",
        "web",
        "openai",
        "anthropic",
        "groq",
        "mcp",
        "parquet",
        "postgres",
        "rq",
        "prospective",
    }
)
EXTRA_IMPORT_MODULES: dict[str, tuple[str, ...]] = {
    "api": ("fastapi", "uvicorn"),
    "web": ("flask", "flask_cors"),
    "openai": ("openai",),
    "anthropic": ("anthropic",),
    "groq": ("groq",),
    "mcp": ("mcp",),
    "parquet": ("pyarrow",),
    "postgres": ("psycopg2",),
    "rq": ("rq",),
    "prospective": ("croniter",),
    "saas": (
        "typer",
        "fastapi",
        "uvicorn",
        "socketio",
        "flask",
        "celery",
        "redis",
        "asyncpg",
        "psycopg2",
        "aiosqlite",
        "bcrypt",
        "email_validator",
        "apscheduler",
        "duckdb",
        "alembic",
        "sqlalchemy",
    ),
}


def _normalize_package(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9._-]+)", requirement)
    return match.group(1).lower().replace("_", "-").replace(".", "-") if match else requirement


def validate_extras(
    pyproject_path: Path = ROOT / "pyproject.toml",
    lock_path: Path = ROOT / "uv.lock",
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not pyproject_path.is_file():
        return {"ok": False, "errors": [f"pyproject missing: {pyproject_path}"]}
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return {"ok": False, "errors": [f"invalid pyproject TOML: {exc}"]}
    extras = data.get("project", {}).get("optional-dependencies")
    if not isinstance(extras, dict):
        return {"ok": False, "errors": ["pyproject has no [project.optional-dependencies]"]}

    missing_required = sorted(REQUIRED_RUNTIME_EXTRAS - set(extras))
    if missing_required:
        errors.append(f"missing required extras: {missing_required}")

    normalized: dict[str, list[str]] = {}
    for name, requirements in extras.items():
        if not isinstance(requirements, list):
            errors.append(f"extra {name!r} is not a list")
            continue
        packages = [_normalize_package(str(req)) for req in requirements]
        normalized[name] = packages
        duplicates = sorted({pkg for pkg in packages if packages.count(pkg) > 1})
        if duplicates:
            errors.append(f"extra {name!r} declares duplicate packages: {duplicates}")

    all_requirements = set(extras.get("all", []))
    all_packages = set(normalized.get("all", []))
    for name, requirements in extras.items():
        if name in NON_RUNTIME_EXTRAS:
            continue
        for requirement in requirements:
            if requirement not in all_requirements and _normalize_package(requirement) not in all_packages:
                errors.append(f"extra {name!r} requirement {requirement!r} is missing from 'all'")
        packages = set(normalized.get(name, []))
        if packages and not packages <= all_packages:
            errors.append(
                f"extra {name!r} packages missing from 'all' package set: "
                f"{sorted(packages - all_packages)}"
            )
    if "saas" in extras:
        saas_missing = sorted(set(extras["saas"]) - all_requirements)
        if saas_missing:
            errors.append(f"'all' is not a superset of saas extras: {saas_missing}")

    lock_names: list[str] = []
    if lock_path.is_file():
        try:
            lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
            lock_names = sorted(
                {
                    str(pkg.get("name", "")).lower().replace("_", "-").replace(".", "-")
                    for pkg in lock.get("package", [])
                }
            )
            for name, requirements in extras.items():
                missing_lock = sorted(
                    {
                        _normalize_package(str(req))
                        for req in requirements
                        if _normalize_package(str(req)) not in lock_names
                    }
                )
                if missing_lock:
                    errors.append(
                        f"extra {name!r} packages absent from uv.lock: {missing_lock}"
                    )
        except (ValueError, OSError) as exc:
            errors.append(f"invalid uv.lock TOML: {exc}")
    else:
        warnings.append(f"uv.lock not found at {lock_path}; lock membership skipped")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "extras": sorted(extras),
        "runtime_extras": sorted(set(extras) - NON_RUNTIME_EXTRAS),
        "lock_package_count": len(lock_names),
    }


def installed_extra_status() -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, modules in EXTRA_IMPORT_MODULES.items():
        available = {module: importlib.util.find_spec(module) is not None for module in modules}
        missing = sorted(module for module, ok in available.items() if not ok)
        report[name] = {
            "installed": not missing,
            "available_modules": sorted(module for module, ok in available.items() if ok),
            "missing_modules": missing,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")
    parser.add_argument("--lock", type=Path, default=ROOT / "uv.lock")
    parser.add_argument(
        "--installed",
        action="store_true",
        help="Include current import module availability for extras.",
    )
    args = parser.parse_args(argv)
    result = validate_extras(args.pyproject, args.lock)
    if args.installed:
        result["installed"] = installed_extra_status()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
