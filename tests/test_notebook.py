"""The Lab 6 notebook: it is generated from scripts/make_lab6_notebook.py, so check that the .ipynb is current, that every
code cell parses, that no cell uses a name that nothing defines, and that every command-line flag it passes exists in the
script it calls. (There is no GPU server here; these checks are what catch a typo before it costs a run on the server.)"""

import ast
import builtins
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "lab6_jupyterhub.ipynb"
# the shared options are passed to every training script by run_ablation.py
NOT_FLAGS_OF_SCRIPTS = {"--index-url", "--ff-only", "--continue", "--retries", "--query-gpu", "--format"}  # pip, git, gdown, nvidia-smi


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
    assert "SOURCE" in first and "GDRIVE_FILE_ID" in first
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


def test_raw_folders_are_deleted_only_through_the_guard_and_the_clinical_model_never_overwrites_the_tracked_file():
    for i, source in _code_without_comments():
        if "rmtree" in source:
            assert "workspace.safe_to_delete(folder, DATA)" in source, f"cell {i} deletes without the guard"
        if "train_clinical.py" in source:
            assert '"--model-out"' in source and '"--exclude", EXCLUDE' in source, f"cell {i} would overwrite models/clinical_lr.json"
        assert "link.symlink_to" not in source  # the repository's data link is handled by workspace.point_data_link
