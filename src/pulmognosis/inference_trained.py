"""The trained models in the app: the U-Net localiser, the multi-task classifier, and their composition.

`UNetLocaliser` finds the tumour centre in a whole CT without any annotation. `PulmoNetClassifier` turns the
cube around a centre (plus the clinical inputs) into histology / EGFR / KRAS estimates and a Grad-CAM map.
`TrainedPredictor` puts them behind the `Predictor` protocol, falling back to the earlier models (clinical
model A, histology probe C, heuristic localisation) for whatever has not been trained or exported.

Each output says where it comes from, including how it did in cross-validation, and an output that was not
shown to beat its alternative on held-out patients is not used (see `choose_source`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pulmognosis.inference import (ClinicalPredictor, HistologyProbe, Localisation, Prediction, PlaceholderPredictor,
                                   _SEX_CODE, _SMOKING_CODE)
from pulmognosis.pipeline import Case, ClinicalData, extract_model_patch_mm
from pulmognosis.preprocessing.spatial import to_array

OUTPUT_LABELS = {"histology": "histologie (adenocarcinom vs. scuamos)", "egfr": "EGFR mutant", "kras": "KRAS mutant"}


def choose_source(task: str, image_cv: dict | None, baseline_auc: float | None, min_gain: float = 0.0) -> bool:
    """Whether the image model's output should replace the baseline's for `task`.

    The rule, fixed in advance: use the image model only if its cross-validated AUC has a 95% interval that
    stays above chance (lower end > 0.5) AND its AUC is above the baseline's (by at least `min_gain`).
    With no baseline (histology has no clinical model) only the first condition applies.
    """
    if not image_cv or "auc" not in image_cv:
        return False
    lower = image_cv["auc_ci95"][0]
    if lower <= 0.5:
        return False
    return baseline_auc is None or image_cv["auc"] >= baseline_auc + min_gain


class UNetLocaliser:
    """Tumour centre from the CT alone. Loads lazily; runs on the GPU when there is one."""

    def __init__(self, checkpoint: str | Path):
        self.checkpoint = Path(checkpoint)
        self._model = None
        self._device = None
        self.blob: dict = {}

    def _load(self):
        if self._model is None:
            import torch

            from pulmognosis.segmentation.trainer import load_unet

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model, self.blob = load_unet(self.checkpoint, self._device)
        return self._model

    def localise(self, case: Case, progress=None) -> tuple[Localisation, dict]:
        """(Localisation, details): `details` has the peak probability and whether the detection is confident."""
        from pulmognosis.segmentation.unet import (MIN_COMPONENT_ML, locate_tumour, lung_region, predict_probability,
                                                   resample_volume)

        model = self._load()
        volume = resample_volume(case.ct, None, self.blob.get("spacing", 1.5))
        patch = tuple(self.blob["config"]["patch"])
        probability = predict_probability(model, volume.ct, self._device, progress=progress, patch=patch)
        # the lung filter: in cross-validation it raised detection from 40% to 71% (median centre error 111 -> 3.8 mm)
        region = lung_region(volume.ct, volume.spacing)
        detection = locate_tumour(probability, volume.origin, volume.spacing, region=region, min_ml=MIN_COMPONENT_ML)
        confident = detection.peak_probability >= 0.5
        center_mm = tuple(float(c) for c in detection.center_mm)
        method = ("3D U-Net (Etapa 1)" if confident
                  else "3D U-Net: nicio regiune sigură — se arată cel mai probabil punct, verificați manual")
        return Localisation(case.mm_to_index(center_mm), method, center_mm), {
            "peak_probability": detection.peak_probability, "confident": confident, "volume_ml": detection.volume_ml}

    def source(self) -> str:
        self._load()  # the cross-validation summary lives in the checkpoint, which is otherwise read on first use
        cv = self.blob.get("cv") or {}
        text = "3D U-Net (MONAI) + filtru de plămân"
        if cv:
            scores = {**cv, **cv.get("lung_filter", {})}  # the app locates with the filter, so its scores apply
            text += (f", validare încrucișată: tumora găsită la {scores['detection_sensitivity']:.0%} din {cv['patients']} pacienți, "
                     f"Dice {scores['dice_mean']:.2f}")
        return text


@dataclass
class ImageOutputs:
    values: dict[str, float]  # calibrated probability per task
    cam: np.ndarray | None  # Grad-CAM of the histology (or first) output on the cube
    cube_ct: np.ndarray
    cube_pet: np.ndarray | None


class PulmoNetClassifier:
    """Multi-task classifier from a `train_multitask.py --final` checkpoint."""

    def __init__(self, checkpoint: str | Path):
        self.checkpoint = Path(checkpoint)
        self._model = None
        self.blob: dict = {}

    def _load(self):
        if self._model is None:
            from pulmognosis.classification.trainer import load_checkpoint

            self._model, self.blob = load_checkpoint(self.checkpoint, "cpu")
        return self._model

    @property
    def tasks(self) -> tuple[str, ...]:
        self._load()
        return tuple(self.blob["architecture"]["tasks"])

    @property
    def uses_pet(self) -> bool:
        self._load()
        return self.blob["architecture"]["in_channels"] > 1

    def cv(self, task: str) -> dict | None:
        self._load()
        return (self.blob.get("cv") or {}).get(task)

    def predict(self, case: Case, center_mm, clinical: ClinicalData, with_cam: bool = True) -> ImageOutputs:
        import torch

        from pulmognosis.classification.data import PET_SUV_CAP
        from pulmognosis.evaluation.calibration import PlattCalibrator
        from pulmognosis.explain import grad_cam
        from pulmognosis.preprocessing.intensity import normalize_ct

        model = self._load()
        ct_cube, pet_cube = extract_model_patch_mm(case, center_mm)
        channels = [normalize_ct(ct_cube.astype(np.float32))]
        if self.uses_pet:
            channels.append(np.clip(pet_cube, 0.0, PET_SUV_CAP) / PET_SUV_CAP if pet_cube is not None else np.zeros_like(channels[0]))
        x = torch.from_numpy(np.stack(channels).astype(np.float32))[None]

        scaler = self.blob["clinical_scaler"]
        age_z = (clinical.age - scaler["age_mean"]) / scaler["age_std"]
        smoking_ever = 0.0 if _SMOKING_CODE[clinical.smoking] == "never" else 1.0
        clin = torch.tensor([[age_z, 1.0 if _SEX_CODE[clinical.sex] == "F" else 0.0, smoking_ever]], dtype=torch.float32)

        with torch.no_grad():
            logits = {t: float(z) for t, z in model(x, clin if model.use_clinical else None).items()}
        values = {}
        for task, logit in logits.items():
            calibration = (self.blob.get("calibrators") or {}).get(task)
            values[task] = float(PlattCalibrator(**calibration).predict([logit])[0]) if calibration else float(1 / (1 + np.exp(-logit)))
        cam = None
        if with_cam:
            cam_task = "histology" if "histology" in logits else next(iter(logits))
            cam = grad_cam(model, x, clin if model.use_clinical else None, task=cam_task)
        return ImageOutputs(values, cam, ct_cube, pet_cube if self.uses_pet else None)

    def source(self, task: str) -> str:
        self._load()
        info = self.blob["patients"].get(task, {})
        cfg = self.blob["config"]
        inputs = "CT + PET" if self.uses_pet else "doar CT"
        text = (f"model de imagine multi-sarcină (3D ResNet-18 MedicalNet, {inputs}" + (", + date clinice" if cfg.get("clinical") else "")
                + f"), antrenat pe {info.get('patients', '?')} pacienți ({info.get('positives', '?')} pozitivi)")
        cv = self.cv(task)
        if cv and "auc" in cv:
            lo, hi = cv["auc_ci95"]
            text += f"; AUC în validare încrucișată {cv['auc']:.2f} (IÎ 95% {lo:.2f}–{hi:.2f})"
        return text


class TrainedPredictor(ClinicalPredictor):
    """Everything that has been trained, on top of the earlier models as fallbacks.

    - localisation: U-Net when available, else the PET hotspot / manual (as before);
    - histology: PulmoNet if it beat chance in cross-validation, else the histology probe (Model C), else placeholder;
    - EGFR / KRAS: PulmoNet only if it beat the clinical model A (`choose_source`), else Model A.
    """

    def __init__(self, clinical_model, localiser: UNetLocaliser | None = None, classifier: PulmoNetClassifier | None = None,
                 probe: HistologyProbe | None = None):
        super().__init__(clinical_model)
        self.localiser, self.classifier, self.probe = localiser, classifier, probe

    # -- localisation
    def localise(self, case: Case) -> Localisation:
        if self.localiser is None:
            return super().localise(case)
        location, details = self.localiser.localise(case)
        location.details = details
        return location

    def can_localise_automatically(self) -> bool:
        return self.localiser is not None

    # -- classification
    def _uses_image_model(self, task: str) -> bool:
        if self.classifier is None or task not in self.classifier.tasks:
            return False
        baseline = None
        if task in ("egfr", "kras"):
            auc = self.model.cv_auc.get(task)
            baseline = auc[0] if auc else None
        return choose_source(task, self.classifier.cv(task), baseline)

    def predict(self, case: Case, location: Localisation, clinical: ClinicalData) -> Prediction:
        base = super().predict(case, location, clinical)  # clinical model A for EGFR / KRAS, placeholder histology
        histology, egfr, kras = base.histology, base.egfr, base.kras
        placeholder, sources, notes = set(base.placeholder_outputs), dict(base.sources), []
        extras: dict = {}

        center_mm = location.center_mm if location.center_mm is not None else case.index_to_mm(location.center_zyx)
        image = None
        if self.classifier is not None and any(self._uses_image_model(t) for t in self.classifier.tasks):
            image = self.classifier.predict(case, center_mm, clinical)
            extras.update(cam=image.cam, cube_ct=image.cube_ct, cube_pet=image.cube_pet)
        if image is not None and self._uses_image_model("histology"):
            p = image.values["histology"]
            histology = {"adenocarcinom": 1.0 - p, "carcinom scuamos": p}
            placeholder.discard("histology")
            sources["histology"] = self.classifier.source("histology")
        elif self.probe is not None:
            ct_cube, _ = extract_model_patch_mm(case, center_mm)
            p = self.probe.score(ct_cube)
            negative, positive = self.probe.model.classes
            histology = {negative: 1.0 - p, positive: p}
            placeholder.discard("histology")
            sources["histology"] = self.probe.source()
        if image is not None and self._uses_image_model("egfr"):
            egfr, sources["egfr"] = image.values["egfr"], self.classifier.source("egfr")
        if image is not None and self._uses_image_model("kras"):
            kras, sources["kras"] = image.values["kras"], self.classifier.source("kras")

        notes.append("Fiecare valoare indică sursa ei; modelele de imagine sunt folosite doar acolo unde au depășit întâmplarea "
                     "(și modelul clinic, pentru EGFR/KRAS) în validarea încrucișată.")
        if location.method.startswith("3D U-Net"):
            notes.append("Cubul a fost centrat automat de U-Net, fără adnotarea radiologului (la antrenare cubul era centrat pe masca radiologului).")
        return Prediction(histology=histology, egfr=egfr, kras=kras, note=" ".join(notes),
                          placeholder_outputs=frozenset(placeholder), sources=sources, extras=extras)


def discover_models(root: str | Path) -> dict[str, Path]:
    """Model files the app can use, looked up in `root`/models and `root`/checkpoints."""
    root = Path(root)
    found = {}
    for key, candidates in {
        "clinical": ["models/clinical_lr.json"],
        "probe": ["models/histology_probe.json"],
        "classifier": ["checkpoints/pulmonet.pt", "models/pulmonet.pt"],
        "localiser": ["checkpoints/unet.pt", "models/unet.pt"],
    }.items():
        for rel in candidates:
            if (root / rel).exists():
                found[key] = root / rel
                break
    return found


def describe_models(root: str | Path) -> list[str]:
    """What the app will do with the model files under `root`, one line per output (for a check before a demo)."""
    found = discover_models(root)
    lines = []
    if "clinical" not in found:
        return ["models/clinical_lr.json is missing: the app runs on placeholder values only."]
    clinical = ClinicalPredictor.from_file(found["clinical"]).model
    lines.append("EGFR / KRAS: clinical model A (age, sex, smoking)")
    if "localiser" in found:
        loc = UNetLocaliser(found["localiser"])
        lines.append("Tumour localisation: " + loc.source() + " (button in step 4)")
    else:
        lines.append("Tumour localisation: PET hotspot / manual (no checkpoints/unet.pt)")
    if "classifier" in found:
        clf = PulmoNetClassifier(found["classifier"])
        for task in clf.tasks:
            cv = clf.cv(task)
            baseline = None
            if task in ("egfr", "kras"):
                auc = clinical.cv_auc.get(task)
                baseline = auc[0] if auc else None
            used = choose_source(task, cv, baseline)
            result = f"CV AUC {cv['auc']:.2f} (95% CI {cv['auc_ci95'][0]:.2f}-{cv['auc_ci95'][1]:.2f})" if cv and "auc" in cv else "no CV result in the checkpoint"
            reason = "" if used else (" (lower CI end <= 0.5)" if cv and "auc" in cv and cv["auc_ci95"][0] <= 0.5 else
                                      f" (not above the clinical model's {baseline:.2f})" if baseline is not None and cv and "auc" in cv and cv["auc"] < baseline else "")
            lines.append(f"{task}: {'USED' if used else 'NOT used'} from the image classifier — {result}{reason}")
    elif "probe" in found:
        lines.append("Histology: linear probe on frozen MedicalNet features (Model C)")
    else:
        lines.append("Histology: placeholder (no classifier and no probe)")
    return lines
