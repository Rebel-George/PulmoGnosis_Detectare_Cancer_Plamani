"""The Streamlit app, driven headlessly through its five steps (streamlit.testing.v1.AppTest).

Three situations: no model files at all, only the clinical model, and the trained models (a tiny U-Net and a tiny
multi-task classifier saved with the real checkpoint writers, so the loading path of the app is the real one).
Model discovery is redirected to temporary files; nothing is downloaded.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import pulmognosis.data.synthetic as synthetic  # noqa: E402
import pulmognosis.inference_trained as inference_trained  # noqa: E402
from pulmognosis.classification.data import ClinicalScaler  # noqa: E402
from pulmognosis.classification.multitask import PulmoNet  # noqa: E402
from pulmognosis.classification.trainer import TrainConfig, save_checkpoint  # noqa: E402
from pulmognosis.segmentation.trainer import SegConfig, save_unet  # noqa: E402
from pulmognosis.segmentation.unet import build_unet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
CLINICAL_MODEL = ROOT / "models" / "clinical_lr.json"
STEP = {1: "1 · Încărcare", 2: "2 · Vizualizare CT + PET", 3: "3 · Date clinice", 4: "4 · Localizarea tumorii", 5: "5 · Rezultate"}


@pytest.fixture
def make_app(monkeypatch):
    """Factory: an AppTest whose model discovery returns the given files, on the small synthetic phantom."""
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    original = synthetic.write_demo_case
    monkeypatch.setattr(synthetic, "write_demo_case", lambda root, *a, **k: original(root, synthetic.TEST))  # 60x160x160, fast
    monkeypatch.syspath_prepend(str(ROOT / "app"))

    def make(models: dict) -> AppTest:
        monkeypatch.setattr(inference_trained, "discover_models", lambda root: models)
        return AppTest.from_file(APP, default_timeout=600)

    yield make
    st.cache_resource.clear()
    st.cache_data.clear()


def click(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def go(at: AppTest, step: int) -> AppTest:
    return at.sidebar.radio[0].set_value(STEP[step]).run()


def reach_step(at: AppTest, step: int) -> AppTest:
    """Load the phantom case, save clinical data, and open `step`."""
    at.run()
    assert not at.exception, at.exception
    click(at, "Pregătește cazul")
    assert "case" in at.session_state, [e.value for e in at.error]
    go(at, 3)
    click(at, "Salvează")
    assert "clinical" in at.session_state
    return go(at, step)


def tiny_checkpoints(folder: Path) -> dict:
    """A tiny U-Net and a tiny multi-task classifier, written by the real checkpoint writers."""
    seg_cfg = SegConfig(patch=(32, 32, 32), channels=(8, 16, 32))
    unet = save_unet(folder / "unet.pt", build_unet(seg_cfg.channels), seg_cfg,
                     {"cv": {"dice_mean": 0.61, "detection_sensitivity": 0.8, "patients": 138}})
    cfg = TrainConfig(pretrained="none", clinical=True, tasks=("histology",), epochs=2, warmup_epochs=0)
    model = PulmoNet(1, "none", use_clinical=True, tasks=("histology",))
    rows = pd.DataFrame({"histology": [0.0, 1.0, 1.0, 0.0], "source": ["NSCLC-R"] * 4})
    cv = {"histology": {"auc": 0.80, "auc_ci95": [0.70, 0.90], "patients": 100, "positives": 30}}  # beats chance: the app uses it
    classifier = save_checkpoint(folder / "pulmonet.pt", model.eval(), ClinicalScaler(65.0, 9.0), cfg, {}, cv, rows)
    return {"clinical": CLINICAL_MODEL, "localiser": unet, "classifier": classifier}


def test_without_any_model_the_app_runs_end_to_end_and_says_the_results_are_a_demo(make_app):
    at = reach_step(make_app({}), 4)
    assert not at.exception and not [b for b in at.button if "U-Net" in b.label]  # no automatic localisation offered
    at = go(at, 5)
    assert not at.exception, at.exception
    assert any("DEMO" in e.value for e in at.error)
    assert "Grad-CAM" in " ".join(s.value for s in at.subheader)
    assert at.session_state.prediction.is_placeholder and "cam" not in at.session_state.prediction.extras


def test_with_only_the_clinical_model_egfr_and_kras_are_real_and_histology_stays_a_placeholder(make_app):
    at = go(reach_step(make_app({"clinical": CLINICAL_MODEL}), 4), 5)
    assert not at.exception, at.exception
    prediction = at.session_state.prediction
    assert "egfr" not in prediction.placeholder_outputs and "histology" in prediction.placeholder_outputs
    assert 0.0 < prediction.egfr < 1.0


def test_trained_models_localise_automatically_and_explain_their_answer(make_app, tmp_path):
    at = reach_step(make_app(tiny_checkpoints(tmp_path)), 4)
    assert not at.exception, at.exception
    assert "Modele încărcate" in " ".join(c.value for c in at.sidebar.caption) and "U-Net" in " ".join(c.value for c in at.sidebar.caption)
    before = tuple(at.session_state.location.center_zyx)
    assert at.session_state.location.method != "3D U-Net (Etapa 1)"  # starts from the heuristic: the U-Net is slow, so on demand

    at = click(at, "Localizare automată (3D U-Net)")
    assert not at.exception, at.exception
    location = at.session_state.location
    assert location.method.startswith("3D U-Net") and {"peak_probability", "confident"} <= set(location.details)
    assert any("Model: 3D U-Net" in c.value and "Dice 0.61" in c.value for c in at.caption)  # the CV result is shown with it
    if not location.details["confident"]:
        assert any("nicio regiune" in w.value for w in at.warning)  # an unconfident detection is flagged, not presented as fact

    at = go(at, 5)
    assert not at.exception, at.exception
    prediction = at.session_state.prediction
    assert "histology" not in prediction.placeholder_outputs  # the classifier beat chance in its CV, so it is used
    assert "model de imagine multi-sarcină" in prediction.sources["histology"] and "0.80" in prediction.sources["histology"]
    cam, cube = prediction.extras["cam"], prediction.extras["cube_ct"]
    assert cam.shape == cube.shape == (128, 128, 128) and 0.0 <= cam.min() and cam.max() <= 1.0
    assert abs(sum(prediction.histology.values()) - 1.0) < 1e-6
    assert not any("Grad-CAM este disponibilă doar" in i.value for i in at.info)  # the map is drawn, not explained away
    assert before != tuple(location.center_zyx) or location.details  # (the centre may coincide by chance, the details cannot)


def test_a_classifier_that_did_not_beat_chance_is_not_used(make_app, tmp_path):
    models = tiny_checkpoints(tmp_path)
    blob = torch.load(models["classifier"], weights_only=False)
    blob["cv"]["histology"]["auc_ci95"] = [0.45, 0.65]  # the interval includes 0.5
    torch.save(blob, models["classifier"])
    at = go(reach_step(make_app(models), 4), 5)
    assert not at.exception, at.exception
    prediction = at.session_state.prediction
    assert "histology" in prediction.placeholder_outputs and "cam" not in prediction.extras
