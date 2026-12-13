"""Static integrity checks. Run from the repository root with Python 3.12+."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import tomllib
import zipfile
from dreamerv4.sources import PACKAGES, source_file, source_index


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check_sources():
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    requirements = project["dependencies"] + sum(project["optional-dependencies"].values(), [])
    external = {re.split(r"[=<>\[]", r)[0].replace("-", "_") for r in requirements}
    external.add("PIL")
    graph, options, required = {}, {}, {}
    paths = source_index().values()
    modules = {".".join(p.with_suffix("").parts): p.stem for p in paths}
    sources = {p.stem: ast.parse(p.read_bytes(), filename=str(p)) for p in paths}
    for path in paths:
        for parent in path.parents:
            if parent != Path("."):
                assert (parent / "__init__.py").is_file(), parent
    for name, tree in sources.items():
        imports, flags, mandatory = set(), set(), set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    module = node.module if isinstance(node, ast.ImportFrom) else alias.name
                    top = module.split(".")[0]
                    if top in PACKAGES:
                        if module not in modules:
                            module += "." + alias.name
                        assert module in modules, (name, module)
                        imports.add(modules[module])
                    else:
                        assert top not in sources, (name, "unqualified local import", top)
                        imports.add(top)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value != "__init__.py" and re.fullmatch(r"\w+\.py", node.value):
                    assert source_file(node.value).is_file(), (name, node.value)
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                if isinstance(node.args[0], ast.JoinedStr) and name == "train":
                    config = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "Config")
                    flags.update("--" + a.target.id.replace("_", "-")
                                 for a in config.body if isinstance(a, ast.AnnAssign))
                    continue
                flag = ast.literal_eval(node.args[0])
                flags.add(flag)
                if any(k.arg == "required" and ast.literal_eval(k.value) for k in node.keywords):
                    mandatory.add(flag)
        missing = imports - sources.keys() - sys.stdlib_module_names - external
        assert not missing, (name, missing)
        graph[name] = imports & sources.keys()
        options[name], required[name] = flags, mandatory
    graph["series3_run"].update(n for n in sources if n.startswith("series3_") and n != "series3_run")
    graph["eval"].add("train")
    graph["signal_diagnostics_run"].update(n for n in sources if n.startswith("signal_diagnostics_")
                                            and n != "signal_diagnostics_run")
    for root in ("train_original_ft_full", "train_bc_frozen", "train_imagination", "evaluate_imagination",
                 "improvements_train", "signal_diagnostics_run", "series3_run", "final_evaluate", "final_forecast"):
        seen, pending = set(), [root]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph[node])
        print(root, len(seen), "modules including conditional imports")
    print(len(graph), "Python files")
    return options, required


def check_docs(options, required):
    commands = links = 0
    docs = [Path("README.md"), *Path("docs").glob("*.md"), Path("videos/README.md")]
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for url in re.findall(r"\]\(([^)]+)\)", text):
            if url.startswith("https://"):
                continue
            path = (doc.parent / url.split("#")[0]).resolve()
            assert path.is_relative_to(Path.cwd()) and path.exists(), (doc, url)
            links += 1
        for line in text.splitlines():
            if not line.startswith("python "):
                continue
            args = shlex.split(line)
            assert args[1] == "-m", line
            if args[2] == "unittest":
                assert all(Path(*m.split(".")).with_suffix(".py").exists() for m in args[3:])
                continue
            script = Path(*args[2].split(".")).with_suffix(".py")
            assert script.is_file(), line
            flags = {v for v in args if v.startswith("--")}
            assert required[script.stem] <= flags <= options[script.stem], line
            if script.name == "signal_diagnostics_run.py":
                assert script.with_name(f"signal_diagnostics_{args[3]}.py").is_file(), line
            if script.name == "series3_run.py":
                assert script.with_name(f"series3_{args[3]}.py").is_file(), line
            for value in args:
                if value.startswith("configs/"):
                    assert Path(value).is_file(), line
            commands += 1
    print(links, "relative links,", commands, "CLI invocations")


def reject_constant(token):
    raise ValueError(f"Non-standard JSON constant: {token}")


def check_records():
    files = [p for root in ("configs", "results", "splits", "videos", "figures")
             for p in Path(root).rglob("*") if p.is_file()]
    files.append(Path("checkpoints/manifest.json"))
    for path in files:
        if path.suffix == ".json":
            json.loads(path.read_bytes(), parse_constant=reject_constant)
        elif path.suffix == ".jsonl":
            for line in path.read_bytes().splitlines():
                json.loads(line, parse_constant=reject_constant)
        elif path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.reader(f, strict=True)
                header = next(reader)
                assert len(header) == len(set(header)), path
                assert all(len(row) == len(header) for row in reader) and reader.line_num > 1, path
        elif path.suffix == ".npz":
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None, path
        elif path.suffix == ".png":
            with path.open("rb") as f:
                assert f.read(8) == b"\x89PNG\r\n\x1a\n", path
    manifest = read("checkpoints/manifest.json")
    weights = {r["path"]: r for r in manifest["weights"]}
    assert len(weights) == len(manifest["weights"])
    for row in weights.values():
        assert Path(row["config"]).is_file()
    for row in manifest["sidecars"]:
        assert digest(Path(row["source"])) == row["sha256"]
    for path, expected in read("configs/signal/protocol.json")["weights"].items():
        assert weights[path]["sha256"] == expected
    # Keep the original plans immutable. Check the original and packaged versions
    # separately: the import paths changed, so their byte digests must differ.
    layout = read("checks/source-layout.json")
    pilot = read("configs/imagination/h16-1000.json")["source_sha256"]
    for path in read("configs/evaluation/probe-policies.json").values():
        assert path in weights, path
    from evaluation.final_protocol import OUT, sources, C, WEIGHTS
    plan = read(OUT / 'protocol.json')
    assert plan['config'] == C
    for records in (pilot, plan["sources"]):
        for name, expected in records.items():
            path = source_file(name)
            assert layout["original"][name] == expected, name
            assert digest(path) == layout["packaged"][path.as_posix()], path
    assert sources() == layout["packaged"]
    assert digest(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    assert WEIGHTS == plan['weights'] and len(WEIGHTS) == 12
    assert all(weights[p]['sha256'] == v for p,v in WEIGHTS.items())
    for row in read('checkpoints/final.json')['sidecars']:
        assert digest(Path(row['source'])) == row['sha256']
    for p,v in read('results/series3/archive.json')['files'].items():
        if p.endswith(".py"):
            path = source_file(p)
            assert layout["original"][p] == v, p
            assert digest(path) == layout["series3"][path.as_posix()], path
        else:
            assert digest(Path(p)) == v,p
    assert len(read('configs/series3/checkpoints.json')['weights']) == 70
    for name,row in read('videos/final/index.json').items():
        assert row['world']==C['start'] and digest(Path('videos/final')/(name+'.mp4'))==row['sha256']
    import xml.etree.ElementTree as ET
    plates=list(Path('figures/final').glob('*.png'))
    assert len(plates)==14
    for p in plates:
        ET.parse(p.with_suffix('.svg'))
    print(len(files), "reference files,", len(weights), "manifest entries")


if __name__ == "__main__":
    check_docs(*check_sources())
    check_records()
