"""Generate notebooks/lab6_jupyterhub.ipynb (run: python scripts/make_lab6_notebook.py).

The notebook is generated so that every code cell can be syntax-checked and every command-line flag it passes can be
checked against the script it calls (tests/test_notebook.py). Edit the cells here, not in the .ipynb.
"""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "lab6_jupyterhub.ipynb"
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", textwrap.dedent(text).strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", textwrap.dedent(text).strip("\n")))


# ------------------------------------------------------------------------------------------------ intro
md("""
# PulmoGnosis — Laboratorul 6 pe JupyterHub

Pregătește datele, antrenează și evaluează modelele proiectului și exportă tot ce are nevoie aplicația:

| Pas | Ce face |
|---|---|
| 0–3 | Mediul, regulile git, versiunea codului |
| 4 | **Datele**: descărcare selectivă din IDC **sau** arhiva ZIP de pe Google Drive |
| 5 | Metadate, cohortă, modelul clinic A, fold-urile |
| 6–7 | Cuburile 128³ (CT + PET, cu registrare) și verificarea lor vizuală |
| 8 | Volumele pentru segmentare și **3D U-Net** (localizarea tumorii) |
| 9 | **Clasificatorul 3D multi-sarcină** (histologie, EGFR, KRAS): test rapid, apoi toate experimentele |
| 10 | Tabelele și figurile pentru raport |
| 11 | Exportul modelelor pentru aplicație + arhiva de rezultate |

**Rulați celulele în ordine.** Pașii lungi (descărcare, cuburi, antrenări) pornesc **în fundal**, cu jurnal în `logs/`:
puteți închide browserul, iar celula „Progres" de după fiecare arată unde au ajuns. Dacă un pas se oprește
(deconectare, server repornit), rulați din nou celula lui: ce e gata se sare.

**Kernel-ul trebuie să fie `venv`** (dreapta-sus; altfel *Kernel → Change Kernel… → venv*).
Nimic de aici nu antrenează „în gol": fiecare antrenare are mai întâi un test rapid care arată dacă totul funcționează.
""")

md("## 0. Căi, setări, verificări")
md("""
**Două foldere de date.** `DATA` (`~/pulmognosis_lab6`) este al contului vostru: tot ce produce notebook-ul (cuburi, volume, descărcări noi, metadate)
se scrie acolo. `DATA_RO` (`~/pulmognosis_data`) este folderul **comun, doar pentru citire**: dacă un coleg a descărcat deja NSCLC-Radiogenomics
(~68 GB) și l-a partajat (legătura din ghidul echipei), notebook-ul citește DICOM-ul brut de acolo și **nu îl mai descarcă**. Nu scrie, nu mută
și nu șterge nimic în `DATA_RO`. Dacă legătura nu există încă, puneți în `SHARED_LINK` calea folderului comun și rulați celula (o creează).
""")
code("""
import os, sys, json, shutil, shlex, subprocess
from pathlib import Path

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))   # pachetul se poate importa și înainte de repornirea kernel-ului
from pulmognosis import jobs, workspace

# ------------------------------------------------------------------ setări (le puteți schimba)
SOURCE = "idc"                 # "idc": descărcare selectivă din IDC; "zip": arhiva de pe Google Drive (pasul 4b)
GDRIVE_FILE_ID = ""            # pentru SOURCE = "zip": ID-ul din linkul Drive (https://drive.google.com/file/d/<ID>/view)
SHARED_LINK = ""               # calea folderului comun cu datele (din ghidul echipei), dacă ~/pulmognosis_data nu există încă
EXCLUDE = "R01-080,R01-007"    # pacienții aplicației demo: ținuți în afara ORICĂRUI antrenament
SEEDS = "42,43,44"             # rulări repetate; rezultatul principal e media predicțiilor lor
LIDC_PATIENTS = 250            # pacienți LIDC-IDRI pentru preantrenarea U-Net
WORKERS = 4                    # pacienți construiți în paralel la cuburi
INCLUDE_NO_PET = True          # Lung-Dx: și pacienții fără PET (+188 pacienți, cel mult ~13 GB; fără ei lipsesc 32 din cei 61 scuamoși)
BRANCH = ""                    # gol = rămâneți pe ramura curentă a clonei
UNET_EXTRA = []                # opțiuni suplimentare pentru U-Net, de ex. ["--patch", "64"] dacă memoria GPU nu ajunge

# ------------------------------------------------------------------ foldere
DATA = Path.home() / "pulmognosis_lab6"      # al vostru: aici se scrie tot (datele stau ÎN AFARA repository-ului)
DATA_RO = Path.home() / "pulmognosis_data"   # comun, DOAR CITIRE (legătură către folderul altui cont sau propriile date din Etapa 2)
DATA.mkdir(parents=True, exist_ok=True)
LOGS = REPO / "logs"
LOGS.mkdir(exist_ok=True)
if SHARED_LINK:
    try:
        print(workspace.link_shared(DATA_RO, SHARED_LINK))
    except OSError as error:   # calea nu există sau nu are voie contul să o vadă: se continuă fără folderul comun
        print("ATENȚIE: nu am putut crea legătura către folderul comun:", error)
print(workspace.point_data_link(REPO / "data", DATA))   # data/ din repository -> DATA: scripturile își scriu acolo fișierele implicite

RAW = {"nsclc": workspace.find_raw(DATA, DATA_RO, "nsclc_radiogenomics"),
       "lung_dx": workspace.find_raw(DATA, DATA_RO, "lung_pet_ct_dx"),
       "lidc": workspace.find_raw(DATA, DATA_RO, "lidc_idri")}
NSCLC_CUBES = DATA / "processed" / "nsclc_radiogenomics"
LUNGDX_CUBES = DATA / "processed" / "lung_pet_ct_dx"
NSCLC_SEG, LIDC_SEG = DATA / "seg" / "nsclc", DATA / "seg" / "lidc"

def py(*args):
    return jobs.python_command(*args)

print("Repository:", REPO)
print("Date (scriere):      ", DATA)
print("Date comune (citire):", DATA_RO, "(există)" if DATA_RO.exists() else "(nu există)")
free = shutil.disk_usage(DATA).free / 1e9
print(f"Spațiu liber pe disc: {free:.0f} GB (o cotă pe utilizator poate fi mai mică)")
cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9 if hasattr(os, "sysconf") else float("nan")
print(f"Procesoare permise contului: {cpus} | RAM: {ram_gb:.0f} GB (verificați că e mașina aleasă la login)")
jobs.run("nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv")
""")

md("""
## 1. Mediul Python

Celula spune ce face și cât a trecut. **Prima rulare poate dura 5–20 de minute** (torch + bibliotecile CUDA sunt ~3 GB și se scriu pe discul de rețea;
prima importare a lui torch durează 1–3 minute chiar dacă totul e instalat). Dacă pachetele sunt deja instalate, pip nu mai rulează.
`FORCE_INSTALL = True` îl forțează (de ex. după un `git pull` care schimbă `requirements-train.txt`). Nu porniți celula de două ori în paralel.
""")
code("""
import importlib, importlib.metadata, time
FORCE_INSTALL = False
T0 = time.time()

def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)

def pip_install(*args):
    if jobs.run(py("-m", "pip", "install", "--progress-bar", "off", *args)):
        raise RuntimeError("pip a eșuat: citiți mesajul de mai sus (rețea? spațiu pe disc?)")

if sys.prefix == sys.base_prefix:
    raise RuntimeError("Kernel-ul folosește Python-ul sistemului. Alegeți kernel-ul 'venv' "
                       "(Kernel → Change Kernel… → venv), apoi rulați din nou celula 0 și această celulă.")

say("verific ce e instalat (prima importare a lui torch poate dura 1-3 minute)")
absent = []
for name in ["torch", "monai", "SimpleITK", "pydicom", "sklearn", "pandas", "idc_index", "gdown"]:
    try:
        importlib.import_module(name)
    except ImportError:
        absent.append(name)
try:
    importlib.metadata.version("pulmognosis")
except importlib.metadata.PackageNotFoundError:
    absent.append("pulmognosis (instalarea -e .)")

if "torch" in absent:
    say("instalez torch + torchvision, CUDA 12.1 (~3 GB, 5-15 minute; schimbați cu121 dacă serverul are altă versiune CUDA)")
    pip_install("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu121")
if absent or FORCE_INSTALL:
    say(f"instalez pachetele proiectului (lipsesc: {absent or 'nimic, FORCE_INSTALL'})")
    pip_install("-r", "requirements-train.txt", "-e", ".")
else:
    say("toate pachetele sunt deja instalate: nu rulez pip")
importlib.invalidate_caches()

import torch, monai
say(f"torch {torch.__version__} | CUDA {torch.version.cuda} | placă video vizibilă: {torch.cuda.is_available()} | MONAI {monai.__version__}")
print("Python:", sys.executable)
if torch.version.cuda is None:
    print("ATENȚIE: torch este varianta CPU; antrenarea ar fi extrem de lentă. Într-un terminal: "
          "pip uninstall -y torch torchvision && pip install torch torchvision "
          "--index-url https://download.pytorch.org/whl/cu121 ; apoi reporniți kernelul.")
elif not torch.cuda.is_available():
    print("ATENȚIE: torch are CUDA, dar nicio placă video nu e vizibilă. Verificați nvidia-smi și tipul de mașină ales la login. "
          "Descărcările și cuburile merg și fără GPU; antrenarea nu.")
""")

md("## 2. Reguli git locale (datele nu ajung niciodată în git)")
code("""
rules = ["/data/", "/checkpoints/", "/runs/", "/logs/", "/report_generated/", "/wandb/", "/mlruns/", ".venv/", "__pycache__/",
         "*.py[cod]", ".pytest_cache/", "*.egg-info/", ".env", "*.dcm", "*.nii", "*.nii.gz", "*.npz",
         "*.pt", "*.pth", "*.ckpt", ".ipynb_checkpoints/", "/data", "/huggingface/"]  # /data: legătura simbolică spre DATA
exclude_file = REPO / ".git" / "info" / "exclude"
present = exclude_file.read_text().splitlines() if exclude_file.exists() else []
with exclude_file.open("a") as f:
    for r in rules:
        if r not in present:
            f.write(r + "\\n")
jobs.run(f"git -C {REPO} status --short")
""")

md("""
## 3. Versiunea codului

Codul vine din GitHub (`git pull`). Dacă lucrați pe o ramură anume, scrieți-i numele în `BRANCH` (celula 0) și rulați celula.
Notați commit-ul afișat: rezultatele trebuie să poată fi legate de el.
""")
code("""
if BRANCH:
    q = shlex.quote(BRANCH)
    jobs.run(f"git -C {REPO} fetch origin && git -C {REPO} checkout {q} && git -C {REPO} pull --ff-only")
jobs.run(f"git -C {REPO} branch --show-current")
jobs.run(f"git -C {REPO} log -1 --oneline")
""")

# ------------------------------------------------------------------------------------------------ data
md("""
## 4. Datele

Alegeți **una** dintre rute, în `SOURCE` (celula 0):

- **4a · `idc`** (recomandat): descărcare selectivă din *NCI Imaging Data Commons*, direct pe server. Primiți exact ce trebuie
  pentru cele trei seturi: NSCLC-Radiogenomics (CT + mască + PET), Lung-PET-CT-Dx (casetele tumorale + CT-ul lor + PET) și
  LIDC-IDRI (noduli, pentru preantrenarea U-Net). Lung-PET-CT-Dx se descarcă în două faze, ca să nu aducă ~100 GB de serii CT inutile.
- **4b · `zip`**: arhiva de pe Google Drive. Conținutul ei se **diagnostichează** înainte de orice (celula de analiză spune ce este înăuntru
  și ce script urmează); dacă e doar setul Kaggle 2D, nu este un set 3D. Pentru o inspecție detaliată: `notebooks/00_inspect_dataset_zip.ipynb`.

**Date comune.** Dacă NSCLC-Radiogenomics există deja în folderul comun (`DATA_RO`, doar citire), celula de mai jos îl arată ca „comun" și
notebook-ul **nu îl mai descarcă**: cuburile CT + PET se construiesc din el în `DATA`. Cuburile din Etapa 2 din folderul comun (doar CT) nu se folosesc.
Se descarcă doar ce lipsește (de obicei Lung-PET-CT-Dx și LIDC-IDRI).
""")
code("""
# Ce date există și de unde se citesc (așteptat pentru NSCLC-Radiogenomics: 144 de pacienți)
found = {}
for name, folder in RAW.items():
    found[name] = sum(1 for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else 0
    where = "COMUN, doar citire" if workspace.is_read_only(folder) else ("propriu" if folder.exists() else "nu există încă")
    print(f"{name:8s} {found[name]:4d} pacienți  {where:20s} {folder}")
if found["nsclc"] == 0 and SOURCE == "idc":
    print("\\nATENȚIE: NSCLC-Radiogenomics nu a fost găsit, deci pasul 4a l-ar descărca (~68 GB). Dacă un coleg l-a partajat deja, "
          "creați legătura (într-un terminal: ln -s <calea din ghid> ~/pulmognosis_data, sau completați SHARED_LINK în celula 0), "
          "apoi rulați din nou celula 0 și această celulă. Dacă într-adevăr nu există nicăieri, continuați: descărcarea e normală.")
""")
md("### 4a · IDC")
code("""
# Doar afișează ce s-ar descărca și cât de mare e (nu descarcă nimic). Pentru Lung-Dx dimensiunea reală
# se vede după faza 1 (rapoartele), cea de aici e o limită superioară.
for dataset in ("nsclc", "lung_dx", "lidc"):
    print("=" * 30, dataset)
    if workspace.is_read_only(RAW[dataset]):
        print(f"folderul comun {RAW[dataset]} există și este doar pentru citire: se folosește ca atare, nu se descarcă")
        continue
    args = ["scripts/download_idc.py", "--dataset", dataset, "--out", str(RAW[dataset]), "--dry-run"]
    if dataset == "lidc":
        args += ["--lidc-patients", str(LIDC_PATIENTS)]
    if dataset == "lung_dx" and INCLUDE_NO_PET:
        args += ["--include-no-pet"]
    jobs.run(py(*args), tail_lines=14)
print(f"\\nSpațiu liber: {shutil.disk_usage(DATA).free / 1e9:.0f} GB")
""")
md("""
Descărcarea pornește în fundal, seturile unul după altul. Dacă se oprește, rulați celula din nou: fișierele existente sunt sărite.
Lista `DOWNLOAD` alege seturile (fără LIDC-IDRI, U-Net se antrenează doar pe NSCLC-Radiogenomics).
""")
code("""
DOWNLOAD = ["nsclc", "lung_dx", "lidc"]
if SOURCE != "idc":
    print("SOURCE nu este 'idc': sar peste această celulă (folosiți 4b).")
else:
    parts = []
    for dataset in DOWNLOAD:
        if workspace.is_read_only(RAW[dataset]):
            print(f"{dataset}: folderul comun {RAW[dataset]} e doar pentru citire, nu descarc")
            continue
        args = ["scripts/download_idc.py", "--dataset", dataset, "--out", str(RAW[dataset])]
        if dataset == "lidc":
            args += ["--lidc-patients", str(LIDC_PATIENTS)]
        if dataset == "lung_dx" and INCLUDE_NO_PET:
            args += ["--include-no-pet"]
        parts.append(py(*args))
    if not parts:
        print("Nimic de descărcat.")
    else:
        print("Descărcarea a pornit." if jobs.start("download", "; ".join(parts), LOGS, cwd=REPO) else "Descărcarea rulează deja.")
""")
code("""
# Progres descărcare: rulați oricând
print(jobs.status("download", LOGS, lines=10))
for dataset, folder in RAW.items():
    if folder.exists():
        n = sum(1 for p in folder.iterdir() if p.is_dir())
        print(f"{dataset}: {n} foldere de pacienți")
        if not workspace.is_read_only(folder):  # `du` pe folderul comun (zeci de mii de fișiere, NFS) durează minute
            jobs.run(f"du -sh {folder} 2>/dev/null")
print(f"Spațiu liber: {shutil.disk_usage(DATA).free / 1e9:.0f} GB")
""")

md("""
### 4b · Arhiva ZIP de pe Google Drive

1. Pe Drive, proprietarul fișierului pune accesul **„Oricine are linkul"** (Vizualizator) și copiază linkul; între `/d/` și `/view` este ID-ul.
2. Puneți ID-ul în `GDRIVE_FILE_ID` (celula 0) și rulați celulele de mai jos. Descărcarea se reia dacă se întrerupe.
3. **Verificarea** citește toată arhiva și controlează CRC-ul fiecărui fișier: prinde o descărcare întreruptă sau coruptă *înainte* de extragere.
4. **Extragerea** refuză orice cale care ar ieși din folderul țintă, nu scrie în gol dacă nu e loc pe disc și se poate relua.
""")
code("""
ZIP_PATH = DATA / "dataset.zip"
IMPORT_DIR = DATA / "imported"
if SOURCE != "zip":
    print("SOURCE nu este 'zip': sar peste 4b.")
elif GDRIVE_FILE_ID:
    started = jobs.start("gdown", py("-m", "gdown", "--continue", "--retries", "3", GDRIVE_FILE_ID, "-O", str(ZIP_PATH)), LOGS, cwd=REPO)
    print("Descărcarea a pornit." if started else "Descărcarea rulează deja.")
else:
    print(f"GDRIVE_FILE_ID e gol: completați-l în celula 0 sau copiați arhiva în {ZIP_PATH}")
""")
code("""
# Progres descărcare ZIP
print(jobs.status("gdown", LOGS, lines=4))
print(f"{ZIP_PATH}: {ZIP_PATH.stat().st_size / 1e9:.2f} GB" if ZIP_PATH.exists() else f"{ZIP_PATH} nu există încă")
""")
code("""
# Verificarea integrității (în fundal; citește toată arhiva)
verify = ("from pulmognosis.data.bundle import verify_zip\\n"
          f"r = verify_zip({str(ZIP_PATH)!r})\\n"
          "print('membri:', r.members)\\n"
          "print('ARHIVA OK' if r.ok else 'ARHIVA DEFECTĂ')\\n"
          "[print('  ', b) for b in r.bad]\\n"
          "print(r.error)\\n")
print("Verificarea a pornit." if jobs.start("verify_zip", py("-c", verify), LOGS, cwd=REPO) else "Verificarea rulează deja.")
""")
code("""
print(jobs.status("verify_zip", LOGS, lines=25))
# Dacă scrie ARHIVA DEFECTĂ: descărcați din nou (ștergeți fișierul) sau încercați o reparație:
#   zip -FF dataset.zip --out dataset_fixed.zip
""")
code("""
# Extragerea (în fundal; se poate relua)
extract = ("from pulmognosis.data.bundle import safe_extract\\n"
           f"print(safe_extract({str(ZIP_PATH)!r}, {str(IMPORT_DIR)!r}))\\n"
           "print('EXTRAGERE TERMINATĂ')\\n")
print("Extragerea a pornit." if jobs.start("extract", py("-c", extract), LOGS, cwd=REPO) else "Extragerea rulează deja.")
""")
code("""
print(jobs.status("extract", LOGS, lines=6))
if IMPORT_DIR.exists():
    from pulmognosis.data.bundle import detect_layout
    layout = detect_layout(IMPORT_DIR)
    print("conținut:", layout.counts)
    print("exemple: ", layout.examples)
    print("\\n>>>", layout.advice())
""")
md("""
După analiză, **spuneți notebook-ului unde sunt datele** (o singură dată). Exemple, în funcție de ce a găsit celula de mai sus:

- *DICOM*: mutați/legați folderele în `~/pulmognosis_lab6/raw/<set>/` (sau schimbați `RAW[...]` în celula 0) și continuați cu pasul 6;
- *cuburi `.npz`*: `NSCLC_CUBES = IMPORT_DIR / "calea/către/cuburi"` (și `LUNGDX_CUBES`), apoi sar peste cuburi (pasul 6) și merg la 7;
- *volume de segmentare*: `NSCLC_SEG = IMPORT_DIR / "..."`, apoi sar la 8.
""")
code("""
# Verificare: ce există acum în fiecare folder
for name, folder, pattern in [("NSCLC DICOM", RAW["nsclc"], "*.dcm"), ("Lung-Dx DICOM", RAW["lung_dx"], "*.dcm"),
                              ("LIDC DICOM", RAW["lidc"], "*.dcm"), ("cuburi NSCLC", NSCLC_CUBES, "*.npz"),
                              ("cuburi Lung-Dx", LUNGDX_CUBES, "*.npz"), ("volume NSCLC", NSCLC_SEG, "*.npz"),
                              ("volume LIDC", LIDC_SEG, "*.npz")]:
    n = sum(1 for _ in folder.rglob(pattern)) if folder.exists() else 0
    print(f"{name:16s} {n:>8d} fișiere  ({folder})")
""")

# ------------------------------------------------------------------------------------------------ metadata
md("""
## 5. Metadate, cohortă, modelul clinic A și fold-urile

Verifică mediul: trebuie să dea aceleași cifre ca în PLAN.md (cohortă 211 pacienți / 144 cu mască / EGFR 43 din 172; modelul A: EGFR AUC ≈ 0,72, KRAS ≈ 0,55).
Fold-urile combinate (`configs/splits/combined_5fold.csv`) vin din repository și **nu se regenerează**: toate rezultatele le folosesc.
""")
code("""
import urllib.request
names = ["NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv",
         "NSCLC_Radiogenomics-6-1-21-Version-4-nbia-digest.xlsx",
         "statistics-clinical-20201221.xlsx"]
state = workspace.copy_missing(DATA_RO / "metadata", DATA / "metadata", names)   # din folderul comun, dacă are fișierele
base = "https://www.cancerimagingarchive.net/wp-content/uploads"
for name in names:
    if state[name] == "lipsește":
        urllib.request.urlretrieve(f"{base}/{name}", DATA / "metadata" / name)
print(state)

jobs.run(py("scripts/build_cohort.py"))
# modelul A pentru aplicație se scrie în runs/, nu peste models/clinical_lr.json (fișier urmărit de git: ar murdări clona și ar include pacienții demo)
jobs.run(py("scripts/train_clinical.py", "--exclude", EXCLUDE, "--model-out", "runs/model_a_clinical/clinical_lr.json"))
splits = REPO / "configs" / "splits" / "combined_5fold.csv"
assert splits.exists(), "lipsește configs/splits/combined_5fold.csv: faceți git pull pe ramura corectă"
import pandas as pd
print(f"fold-uri combinate: {len(pd.read_csv(splits))} pacienți")
""")

# ------------------------------------------------------------------------------------------------ cubes
md("""
## 6. Cuburile 128³ (0,75 mm) în jurul tumorii, cu CT **și PET**

Pentru fiecare pacient: adnotarea (masca SEG la NSCLC-Radiogenomics, casetele din rapoartele SR la Lung-PET-CT-Dx) → CT-ul pe care a fost
desenată → centrul tumorii → cubul. PET-ul: dacă e în același sistem de coordonate ca CT-ul, se folosește direct; dacă e în alt studiu
(cazul frecvent la NSCLC-Radiogenomics), CT-ul studiului PET se **înregistrează rigid** pe CT-ul adnotat și PET-ul îl urmează;
dacă înregistrarea nu trece controlul de calitate, cubul rămâne fără PET (`has_pet = False`), nu cu un PET nealiniat.
""")
code("""
THREADS = max(1, cpus // (WORKERS * 2))    # fire ITK pe lucrător; `cpus` = procesoarele permise contului, nu ale întregii mașini
for name, raw, out, dataset in [("cubes_nsclc", RAW["nsclc"], NSCLC_CUBES, "nsclc"),
                                ("cubes_lung_dx", RAW["lung_dx"], LUNGDX_CUBES, "lung_dx")]:
    if not raw.exists():
        print(f"{name}: nu există {raw}, sar peste")
        continue
    cmd = py("scripts/build_cubes.py", "--raw", str(raw), "--out", str(out), "--dataset", dataset,
             "--workers", str(WORKERS), "--threads", str(THREADS))
    print(f"{name}:", "a pornit" if jobs.start(name, cmd, LOGS, cwd=REPO) else "rulează deja")
""")
code("""
# Progres cuburi: rulați oricând
for name in ("cubes_nsclc", "cubes_lung_dx"):
    print(jobs.status(name, LOGS, lines=4), "\\n")
""")
md("""
## 7. Verificarea cuburilor (obligatorie)

Pe aceste imagini se bazează tot ce urmează. Controlați: (1) cuburile `failed` și motivul; (2) câte cazuri au PET și de ce nu; (3) la cele
**`registered`**, valorile de corelație înainte/după registrare; (4) pozele de control: tumora **în centrul** cubului, iar punctul fierbinte
PET **peste** tumoră.

Pragurile registrării (corelație locală ≥ 0,40 și câștig ≥ 0,20, rotație ≤ 25°) sunt **euristice**, nefixate pe date reale; dacă imaginile arată
registrări bune respinse sau rele acceptate, modificați constantele din `src/pulmognosis/preprocessing/registration.py` *înainte* de a vedea vreun
rezultat al clasificării, apoi rulați din nou cuburile cu `--overwrite`.
""")
code("""
import pandas as pd
for name, out in [("NSCLC-Radiogenomics", NSCLC_CUBES), ("Lung-PET-CT-Dx", LUNGDX_CUBES)]:
    path = out / "build_log.csv"
    if not path.exists():
        print(name, ": încă nu există build_log.csv\\n")
        continue
    log = pd.read_csv(path)
    print("=" * 12, name, "—", len(log), "pacienți")
    print("stare:", log["status"].value_counts().to_dict())
    if "pet_status" in log:
        print(log["pet_status"].value_counts().to_string())
    cols = [c for c in ("registration_ncc_before", "registration_ncc_after", "registration_rotation_deg", "registration_seconds") if c in log]
    if cols:
        print(log[cols].describe().round(2).to_string())
    failed = log[log["status"] == "failed"]
    if len(failed):
        print("EȘUATE:\\n" + failed[["patient_id", "error"]].to_string(index=False))
    print()
""")
code("""
# Pozele de control: se arată mai întâi cazurile înregistrate (cele riscante), apoi altele
import matplotlib.pyplot as plt, matplotlib.image as mpimg
SHOW = 6
for name, out in [("NSCLC-Radiogenomics", NSCLC_CUBES), ("Lung-PET-CT-Dx", LUNGDX_CUBES)]:
    log_path = out / "build_log.csv"
    if not log_path.exists():
        continue
    log = pd.read_csv(log_path)
    registered = log[log["pet_status"] == "registered"] if "pet_status" in log else log.iloc[0:0]
    order = pd.concat([registered, log]).drop_duplicates("patient_id")
    pictures = [out / "qc" / f"{p}.png" for p in order["patient_id"] if (out / "qc" / f"{p}.png").exists()][:SHOW]
    if not pictures:
        continue
    fig, axes = plt.subplots(len(pictures), 1, figsize=(11, 3.2 * len(pictures)), squeeze=False)
    for ax, picture in zip(axes[:, 0], pictures):
        ax.imshow(mpimg.imread(picture))
        ax.axis("off")
    fig.suptitle(name)
    plt.tight_layout()
    plt.show()
print("Pozele sunt în <folder cuburi>/qc/; schimbați SHOW ca să vedeți mai multe.")
""")

# ------------------------------------------------------------------------------------------------ segmentation
md("""
## 8. Localizarea tumorii: 3D U-Net

**Volumele**: CT-ul întreg readus la 1,5 mm + masca tumorală, un fișier per pacient (NSCLC-Radiogenomics: masca radiologului; LIDC-IDRI:
consensul cititorilor, pentru preantrenare).
""")
code("""
parts = []
if RAW["nsclc"].exists():
    parts.append(py("scripts/build_seg_dataset.py", "--dataset", "nsclc", "--raw", str(RAW["nsclc"]), "--out", str(NSCLC_SEG)))
if RAW["lidc"].exists():
    parts.append(py("scripts/build_seg_dataset.py", "--dataset", "lidc", "--raw", str(RAW["lidc"]), "--out", str(LIDC_SEG)))
if parts:
    print("Volumele au pornit." if jobs.start("seg_volumes", "; ".join(parts), LOGS, cwd=REPO) else "Rulează deja.")
else:
    print("Nu există DICOM brut pentru NSCLC / LIDC; dacă ați primit volume gata făcute, setați NSCLC_SEG / LIDC_SEG în celula 0.")
""")
code("""
print(jobs.status("seg_volumes", LOGS, lines=6))
""")
md("""
**Test rapid** (un minut): pe 12 pacienți, câteva sute de iterații. Arată dacă datele, memoria GPU și scriptul funcționează; **numerele lui nu înseamnă nimic**.
""")
code("""
use_lidc = LIDC_SEG.exists() and any(LIDC_SEG.glob("*.npz"))
smoke = ["scripts/train_unet.py", "--nsclc-volumes", str(NSCLC_SEG), "--subset", "12", "--iterations", "100",
         "--no-cv", "--final", "--out", "runs/unet_smoke", "--exclude", EXCLUDE]
if use_lidc:
    smoke += ["--lidc-volumes", str(LIDC_SEG), "--lidc-max", "10", "--pretrain-iterations", "50"]
exit_code = jobs.run(py(*smoke, *UNET_EXTRA), tail_lines=12)
assert exit_code == 0, "testul U-Net a eșuat: citiți mesajul de mai sus înainte de antrenarea completă"
print("\\nOK: pipeline-ul U-Net funcționează.")
""")
md("""
**Antrenarea completă** (în fundal): preantrenare pe LIDC-IDRI (dacă există), apoi validare încrucișată pe cele 5 fold-uri
(Dice, detecția tumorii pe CT-ul întreg al pacienților nevăzuți) și, la final, modelul pe toți pacienții (`runs/unet/unet.pt`).
Numărul de iterații e fixat dinainte; se păstrează ultimele greutăți, nimic nu se alege pe date de test.
""")
code("""
full = ["scripts/train_unet.py", "--nsclc-volumes", str(NSCLC_SEG), "--out", "runs/unet", "--final", "--exclude", EXCLUDE]
if use_lidc:
    full += ["--lidc-volumes", str(LIDC_SEG), "--lidc-max", str(LIDC_PATIENTS)]
print("Antrenarea U-Net a pornit." if jobs.start("unet", py(*full, *UNET_EXTRA), LOGS, cwd=REPO) else "Rulează deja.")
""")
code("""
# Progres U-Net
print(jobs.status("unet", LOGS, lines=12, grep="fold"))
jobs.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv")
mp = REPO / "runs" / "unet" / "metrics.json"
if mp.exists():
    print(json.dumps(json.loads(mp.read_text()), indent=1))
""")

# ------------------------------------------------------------------------------------------------ classifier
md("""
## 9. Clasificatorul 3D multi-sarcină

3D ResNet-18 preantrenat MedicalNet, cu un al doilea canal PET (inițializat inert), ramură clinică opțională și trei ieșiri
(histologie: adenocarcinom vs. scuamos; EGFR; KRAS), pierdere mascată pe etichetele lipsă. Validare încrucișată la nivel de pacient pe
fold-urile combinate; calibrare Platt pe predicțiile din afara fold-ului; rezultatul principal = media predicțiilor seed-urilor.

**Pacienții demo (`EXCLUDE`) nu intră în nimic**: nici în antrenare, nici în validare, ca aplicația să-i arate ca pe cazuri nevăzute.
""")
code("""
SHARED = ["--nsclc-cubes", str(NSCLC_CUBES), "--exclude", EXCLUDE, "--seeds", SEEDS]
if LUNGDX_CUBES.exists() and any(LUNGDX_CUBES.glob("*.npz")):
    SHARED += ["--lung-dx-cubes", str(LUNGDX_CUBES)]
else:
    print("Nu există cuburi Lung-PET-CT-Dx: rulările cu validare externă vor eșua, restul merg doar pe NSCLC-Radiogenomics.")
EXTRA = []        # opțiuni suplimentare pentru toate rulările, de ex. ["--epochs", "40"]
print("opțiuni comune:", SHARED + EXTRA)
""")
md("""
**Test rapid**: 60 de pacienți, 3 epoci, un seed, toate cele trei ieșiri + PET + date clinice. Dacă trece, drumul complet (cuburi → rețea → validare → metrici) funcționează.
""")
code("""
smoke = ["scripts/train_multitask.py", "--nsclc-cubes", str(NSCLC_CUBES), "--exclude", EXCLUDE, "--subset", "60", "--epochs", "3",
         "--warmup-epochs", "1", "--seeds", "42", "--tasks", "histology,egfr,kras", "--pet", "--clinical", "--bootstrap", "200",
         "--out", "runs/smoke"]
if "--lung-dx-cubes" in SHARED:
    smoke += ["--lung-dx-cubes", SHARED[SHARED.index("--lung-dx-cubes") + 1]]
exit_code = jobs.run(py(*smoke), tail_lines=14)
assert exit_code == 0, "testul clasificatorului a eșuat: citiți mesajul de mai sus înainte de experimentele complete"
print("\\nOK: pipeline-ul clasificatorului funcționează (cifrele testului nu înseamnă nimic).")
""")
md("""
### Experimentele

`configs/experiments/ablation.json` definește toate rulările: referința (CT, MedicalNet), **ablațiile** (fără preantrenare, fără augmentare, pierdere focală, +date clinice,
multi-sarcină, +PET), **modelele simple de comparație** (doar clinic, doar dimensiunea tumorii, **doar parametrii de achiziție**: verificarea de scurtătură),
**validarea externă** între cele două spitale și modelul complet (`full`, cel exportat în aplicație). Fiecare rulare schimbă un singur lucru față de referință.

Prima celulă doar listează comenzile; a doua pornește totul în fundal (reluabil: ce are deja rezultate se sare).
""")
code("""
jobs.run(py("scripts/run_ablation.py", "--dry-run", *SHARED, *EXTRA), tail_lines=40)
""")
code("""
print("Experimentele au pornit." if jobs.start("ablation", py("scripts/run_ablation.py", *SHARED, *EXTRA), LOGS, cwd=REPO)
      else "Rulează deja.")
""")
code("""
# Progres experimente: rulați oricând
print(jobs.status("ablation", LOGS, lines=10, grep="done in"))
config = json.loads((REPO / "configs" / "experiments" / "ablation.json").read_text(encoding="utf-8"))
for name in config["runs"]:
    metrics_path = REPO / "runs" / name / "metrics.json"
    line = "gata" if metrics_path.exists() else "—"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text()).get("histology", {})
        if "auc" in m:
            line = f"AUC histologie {m['auc']:.2f} ({m['auc_ci95'][0]:.2f}–{m['auc_ci95'][1]:.2f}), {m['patients']} pacienți"
    print(f"{name:26s} {line}")
jobs.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv")
""")

md("""
## 10. Tabelele și figurile pentru raport

Toate cifrele sunt citite din rulări; ce nu s-a rulat apare ca „--". Rezultatele sunt cele care ies: dacă nu bat modelele simple sau dacă
verificarea de scurtătură (parametrii de achiziție) iese mult peste 0,5, **asta se scrie în raport așa cum e**.
""")
code("""
jobs.run(py("scripts/make_report_tables.py"))
out_dir = REPO / "report_generated"
for tex in sorted(out_dir.glob("*.tex")):
    print("=" * 10, tex.name)
    print(tex.read_text(encoding="utf-8"))
png = out_dir / "roc_histologie.png"
if png.exists():
    from IPython.display import Image, display
    display(Image(str(png)))
""")

# ------------------------------------------------------------------------------------------------ export
md("""
## 11. Exportul pentru aplicație și arhiva de rezultate

`export_for_app.py` verifică fișierele (citite cu încărcătorul sigur, cu rezultatele validării în ele), le pune în `checkpoints/` și
**spune ce va folosi aplicația**: un rezultat din imagine e folosit doar unde intervalul de încredere al AUC-ului trece de 0,5 (iar la EGFR/KRAS
și bate modelul clinic), altfel aplicația rămâne la modelul mai simplu și o spune.
""")
code("""
args = ["scripts/export_for_app.py", "--zip", str(Path.home() / "pulmognosis_modele.zip")]
if (REPO / "runs" / "full" / "final_model.pt").exists():
    args += ["--classifier", "runs/full/final_model.pt"]
if (REPO / "runs" / "unet" / "unet.pt").exists():
    args += ["--unet", "runs/unet/unet.pt"]
jobs.run(py(*args))
""")
code("""
# Arhiva de rezultate (metrici, predicții, configurații, jurnale, tabele; fără greutăți și fără imagini)
import zipfile
archive = Path.home() / "pulmognosis_rezultate_lab6.zip"
keep = ("metrics.json", "config.json", "oof.csv", "segmentation.csv", "train.log")
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted((REPO / "runs").rglob("*")):
        if path.is_file() and (path.name in keep or path.name.startswith("history")):
            z.write(path, path.relative_to(REPO))
    for path in sorted((REPO / "report_generated").glob("*")) if (REPO / "report_generated").exists() else []:
        z.write(path, path.relative_to(REPO))
    for path in sorted(LOGS.glob("*.log")):
        z.write(path, path.relative_to(REPO))
    for out in (NSCLC_CUBES, LUNGDX_CUBES, NSCLC_SEG, LIDC_SEG):
        if (out / "build_log.csv").exists():
            z.write(out / "build_log.csv", f"build_logs/{out.name}_build_log.csv")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    z.writestr("COMMIT.txt", commit + "\\n")
print(f"{archive} ({archive.stat().st_size / 1e6:.1f} MB): descărcați-l din panoul de fișiere (clic dreapta → Download)")
print(f"{Path.home() / 'pulmognosis_modele.zip'}: modelele pentru aplicație")
""")
md("""
### Pe laptop

1. `git pull`, apoi despachetați `pulmognosis_modele.zip` în rădăcina repository-ului (apare `checkpoints/`). Fișierele `*.pt` nu intră în git.
2. `python scripts/export_for_app.py` (fără opțiuni) arată ce va folosi aplicația; `streamlit run app/streamlit_app.py` pornește aplicația.
3. Pacienții demo (`python scripts/download_demo_cases.py`) nu au fost în nicio antrenare.

### [OPȚIONAL] Eliberarea spațiului

DICOM-ul brut e cel mai mare consumator de spațiu. După ce cuburile și volumele sunt verificate **și nu mai aveți nevoie de ele**, puteți șterge
folderele brute **descărcate de voi** (se pot descărca din nou). Folderul comun (`DATA_RO`) nu se șterge niciodată: celula refuză orice folder
care nu e real și în `DATA`. Nu ștergeți cuburile / volumele: antrenările le citesc pe ele.
""")
code("""
CONFIRM_DELETE_RAW = False      # puneți True doar dacă sunteți sigur
if CONFIRM_DELETE_RAW:
    for name, folder in RAW.items():
        if not folder.exists():
            continue
        if workspace.safe_to_delete(folder, DATA):
            shutil.rmtree(folder)
            print("șters:", folder)
        else:
            print("NU șterg (nu e un folder propriu din DATA):", folder)
else:
    print("Nimic șters (CONFIRM_DELETE_RAW = False).")
print(f"Spațiu liber: {shutil.disk_usage(DATA).free / 1e9:.0f} GB")
""")


# ------------------------------------------------------------------------------------------------ writing
def _lines(text: str) -> list[str]:
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def build() -> dict:
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"lab6-{i:03d}", "metadata": {}, "source": _lines(text)}
        if kind == "code":
            ast.parse(text, filename=f"cell {i}")  # a syntax error stops the build
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "venv", "language": "python", "name": "venv"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build()
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells, {sum(k == 'code' for k, _ in CELLS)} of them code)")


if __name__ == "__main__":
    main()
