"""Locate the source filenames used as identifiers in archived experiment plans."""
from functools import cache
from pathlib import Path


PACKAGES = ("dreamerv4", "evaluation", "experiments", "tools", "tests")


@cache
def source_index():
    """Run from the project root, including in an isolated retrained evaluation."""
    paths = {}
    for package in PACKAGES:
        for path in sorted(Path(package).rglob("*.py")):
            if path.name == "__init__.py":
                continue
            if path.name in paths:
                raise ValueError(f"Ambiguous source name: {paths[path.name]} and {path}")
            paths[path.name] = path
    return paths


def source_file(name):
    return source_index()[name]
