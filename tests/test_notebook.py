"""The Lab 6 notebook: it is generated from scripts/make_lab6_notebook.py, so check that the .ipynb is current, that every
code cell parses, that no cell uses a name that nothing defines, and that every command-line flag it passes exists in the
script it calls. (There is no GPU server here; these checks are what catch a typo before it costs a run on the server.)"""

import ast
import builtins
import importlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "lab6_jupyterhub.ipynb"
# the shared options are passed to every training script by run_ablation.py
NOT_FLAGS_OF_SCRIPTS = {"--index-url", "--progress-bar", "--ff-only", "--query-gpu", "--format"}  # pip, git, nvidia-smi


def _generator():
    spec = importlib.util.spec_from_file_location("make_lab6_notebook", ROOT / "scripts" / "make_lab6_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _source(cell) -> str:
    return "".join(cell["source"])


def test_the_committed_notebook_is_what_the_generator_produces():
    generated = _generator().build()
    committed = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert committed == generated, "run: python scripts/make_lab6_notebook.py"


def test_every_code_cell_parses_and_none_uses_shell_magics():
    for i, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        source = _source(cell)
        ast.parse(source, filename=f"cell {i}")
        assert not re.search(r"^\s*[!%]", source, re.M), f"cell {i} uses a notebook magic: use pulmognosis.jobs instead"
        assert cell["outputs"] == [] and cell["execution_count"] is None  # committed clean: no output, no old paths


def _assigned_names(tree) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def test_no_cell_uses_a_name_that_nothing_defines():
    defined = set(dir(builtins))
    for i, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(_source(cell))
        defined |= _assigned_names(tree)  # a cell may use what it defines itself anywhere, or what earlier cells defined
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        assert not used - defined, f"cell {i} uses undefined names {sorted(used - defined)}"


def _script_flags(script: str) -> set[str]:
    return set(re.findall(r'"(--[a-z][a-z0-9-]*)"', (ROOT / "scripts" / script).read_text(encoding="utf-8")))


def test_every_flag_passed_to_a_script_exists_in_that_script():
    for i, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        source = re.sub(r"(?m)\s+#.*$", "", _source(cell))  # a flag mentioned in a comment is not passed to anything
        scripts = re.findall(r"scripts/([a-z0-9_]+\.py)", source)
        flags = set(re.findall(r'"(--[a-z][a-z0-9-]*)"', source)) - NOT_FLAGS_OF_SCRIPTS
        if not flags:
            continue
        if "SHARED" in source and not scripts:
            # passed to every experiment: the network script must know all of them; the baseline script ignores training-only
            # flags (--seeds, --epochs) on purpose but must honour the ones that decide WHICH patients it sees
            assert flags <= _script_flags("train_multitask.py"), f"cell {i}: {sorted(flags - _script_flags('train_multitask.py'))}"
            selecting = flags & {"--nsclc-cubes", "--lung-dx-cubes", "--exclude"}
            assert selecting <= _script_flags("run_baselines.py"), f"cell {i}: baselines would see other patients ({sorted(selecting)})"
            continue
        known = set().union(*(_script_flags(s) for s in scripts)) if scripts else set()
        assert scripts, f"cell {i} passes flags {sorted(flags)} but names no script"
        assert flags <= known, f"cell {i}: flags {sorted(flags - known)} are not options of {scripts}"


def test_every_script_the_notebook_calls_exists():
    for i, cell in enumerate(_cells()):
        for script in re.findall(r"scripts/([a-z0-9_]+\.py)", _source(cell)):
            assert (ROOT / "scripts" / script).is_file(), f"cell {i} calls missing scripts/{script}"


def test_the_demo_patients_are_excluded_by_default_and_the_settings_are_in_the_first_cell():
    first = next(_source(c) for c in _cells() if c["cell_type"] == "code")
    assert 'EXCLUDE = "R01-080,R01-007"' in first  # the app's held-out patients (scripts/download_demo_cases.py)
    assert "SHARED_LINK" in first and "INCLUDE_NO_PET" in first
    assert "SOURCE" not in first and "GDRIVE_FILE_ID" not in first  # the zip route was removed: the data is shared, not imported
    demo = re.search(r'PATIENTS = \(("R01-\d+"), ("R01-\d+")\)', (ROOT / "scripts" / "download_demo_cases.py").read_text())
    assert demo and {demo.group(1).strip('"'), demo.group(2).strip('"')} == {"R01-080", "R01-007"}


def _code_without_comments():
    for i, cell in enumerate(_cells()):
        if cell["cell_type"] == "code":
            yield i, re.sub(r"(?m)\s+#.*$", "", _source(cell))


def test_the_shared_read_only_folder_is_only_ever_a_source():
    """DATA_RO is read from (raw DICOM, metadata) or named as the place a link is created; nothing is written, moved or deleted there."""
    allowed = (r"^DATA_RO = ", r"workspace\.find_raw\(DATA, DATA_RO, ", r"workspace\.link_shared\(DATA_RO, SHARED_LINK\)",
               r"workspace\.copy_missing\(DATA_RO / \"metadata\", DATA / \"metadata\"", r"^print\(\"Date comune \(citire\):\", DATA_RO,")
    for i, source in _code_without_comments():
        for line in source.splitlines():
            if "DATA_RO" in line:
                assert any(re.search(pattern, line.strip()) for pattern in allowed), f"cell {i} uses DATA_RO in a way that may write: {line.strip()}"


def _run_environment_cell(monkeypatch, capsys, missing=(), force=False, pulmognosis_installed=True, pip_exit=0):
    """Execute the notebook's environment cell with pip replaced by a recorder; returns (pip commands, printed text)."""
    cell = next(_source(c) for c in _cells() if c["cell_type"] == "code" and "FORCE_INSTALL" in _source(c))
    if force:
        cell = cell.replace("FORCE_INSTALL = False", "FORCE_INSTALL = True")
    commands = []

    class FakeJobs:
        @staticmethod
        def run(command, **kwargs):
            commands.append(command)
            return pip_exit

    real_import = importlib.import_module
    present = types.SimpleNamespace()  # stands for any installed package; what exists on this laptop must not matter

    def fake_import(name, *args, **kwargs):
        if name in missing:
            raise ImportError(name)
        return present if name not in ("sys", "importlib") else real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    import importlib.metadata as metadata

    def version(name):
        if name == "pulmognosis" and not pulmognosis_installed:
            raise metadata.PackageNotFoundError(name)
        return "0.1.0"

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(sys, "base_prefix", "/not/this/prefix")  # pretend to run in a venv kernel
    for name, extra in (("torch", {"__version__": "2.x", "version": types.SimpleNamespace(cuda="12.1"),
                                   "cuda": types.SimpleNamespace(is_available=lambda: True)}),
                        ("monai", {"__version__": "1.x"})):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**extra))  # the cell's final `import torch, monai` stays light
    namespace = {"sys": sys, "jobs": FakeJobs, "py": lambda *args: "python " + " ".join(args)}
    exec(compile(cell, "environment cell", "exec"), namespace)
    return commands, capsys.readouterr().out


def test_the_environment_cell_runs_pip_only_for_what_is_missing_and_says_what_it_is_doing(monkeypatch, capsys):
    commands, out = _run_environment_cell(monkeypatch, capsys)
    assert commands == [] and "nu rulez pip" in out and "[" in out  # everything installed: no pip, and a timed progress line

    commands, out = _run_environment_cell(monkeypatch, capsys, missing=("idc_index",))
    assert len(commands) == 1 and "requirements-train.txt" in commands[0] and "--index-url" not in commands[0] and "idc_index" in out

    commands, out = _run_environment_cell(monkeypatch, capsys, pulmognosis_installed=False)
    assert len(commands) == 1 and "-e ." in commands[0]  # the scripts import pulmognosis, so it must be installed

    commands, _ = _run_environment_cell(monkeypatch, capsys, missing=("torch",))
    assert "download.pytorch.org/whl/cu121" in commands[0] and "requirements-train.txt" in commands[1]  # CUDA torch first, then the rest

    commands, _ = _run_environment_cell(monkeypatch, capsys, force=True)
    assert len(commands) == 1 and "requirements-train.txt" in commands[0]
    assert all("--progress-bar off" in c for c in commands)  # no progress-bar spam in the notebook output


def test_a_failing_pip_stops_the_environment_cell_instead_of_carrying_on(monkeypatch, capsys):
    with pytest.raises(RuntimeError, match="pip a eșuat"):
        _run_environment_cell(monkeypatch, capsys, missing=("monai",), pip_exit=1)


def test_a_missing_shared_path_does_not_stop_the_first_cell_and_a_missing_nsclc_is_flagged_before_a_68_gb_download(tmp_path, monkeypatch, capsys):
    cells = [_source(c) for c in _cells() if c["cell_type"] == "code"]
    first = cells[0]
    overview = next(c for c in cells if "found = {}" in c)
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(repo)
    # the first cell: SHARED_LINK points at a folder that does not exist; the repo's `data` entry is a plain folder here
    (repo / "data").mkdir()
    source = first.replace('SHARED_LINK = ""', f'SHARED_LINK = {str(tmp_path / "nowhere")!r}')
    source = source.replace("jobs.run(\"nvidia-smi", "pass  # jobs.run(\"nvidia-smi")  # no GPU tools needed to test the paths
    namespace: dict = {}
    exec(compile(source, "first cell", "exec"), namespace)  # must not raise
    out = capsys.readouterr().out
    assert "ATENȚIE: nu am putut crea legătura" in out and not (home / "pulmognosis_data").exists()

    exec(compile(overview, "overview cell", "exec"), namespace)
    out = capsys.readouterr().out
    assert "NSCLC-Radiogenomics nu a fost găsit" in out and "~68 GB" in out and "nu există încă" in out

    # with the shared NSCLC data visible the warning is gone
    shared = home / "pulmognosis_data" / "raw" / "nsclc_radiogenomics"
    for i in range(3):
        (shared / f"R01-00{i}").mkdir(parents=True)
        (shared / f"R01-00{i}" / "a.dcm").write_bytes(b"x")
    exec(compile(first, "first cell", "exec"), namespace)
    capsys.readouterr()
    exec(compile(overview, "overview cell", "exec"), namespace)
    out = capsys.readouterr().out
    assert "nu a fost găsit" not in out and "   3 pacienți" in out


def test_raw_folders_are_deleted_only_through_the_guard_and_the_clinical_model_never_overwrites_the_tracked_file():
    for i, source in _code_without_comments():
        if "rmtree" in source:
            assert "workspace.safe_to_delete(folder, DATA)" in source, f"cell {i} deletes without the guard"
        if "train_clinical.py" in source:
            assert '"--model-out"' in source and '"--exclude", EXCLUDE' in source, f"cell {i} would overwrite models/clinical_lr.json"
        assert "link.symlink_to" not in source  # the repository's data link is handled by workspace.point_data_link
