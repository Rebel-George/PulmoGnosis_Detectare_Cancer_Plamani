# Meeting with the project owner — 11 December 2026

**Where:** Oncology Hospital (in person)
**Who:** Nicolas Musat (project owner) and the PulmoGnosis team
**Purpose:** learn how CT scans are read in practice, present our results so far, and agree on the next steps

---

## 1. What we learned about CT scans

The project owner gave us a practical introduction to reading chest CT scans:

- **Hounsfield units (HU):** every voxel of a CT has a density value on a standard scale — air about −1000, fat about −100, water 0, soft tissue and tumours roughly +20 to +60, bone up to +1000 and above. Choosing a *window* (a range of HU to display) decides what is visible: a lung window shows the airways and nodules, a mediastinal window shows soft tissue and vessels.
- **The three planes:** a CT is a 3D volume that can be read in the **axial** plane (horizontal slices, seen from the feet), the **coronal** plane (front view) and the **sagittal** plane (side view). A finding should be checked in all three before calling it a tumour.
- **Anatomy in a chest CT:** how to recognise each organ — the lungs (dark, full of air), the heart and the large vessels in the middle (mediastinum), the airways, the spine and ribs. In the lower slices the **liver** (and sometimes the stomach and spleen) appears under the diaphragm; it must not be confused with a lung lesion.
- **How to find a tumour:** what to look at — the **location** (inside the lung, near the airways, touching the chest wall or the mediastinum), the density compared with the surrounding lung, the shape and edges, and whether the finding is continuous across neighbouring slices (vessels are, small round nodules are not).

He also gave us a **tool for segmenting CT scans** (outlining structures such as the tumour by hand or semi-automatically), which we can use to create or check tumour outlines on our own data.

## 2. What we presented

We showed the app and our current results (patient-level 5-fold cross-validation, AUC with 95% confidence intervals; 0.5 = chance, 1 = perfect):

| Task | Model | Result |
|---|---|---|
| Tumour localisation | 3D U-Net + lung filter | tumour found in **71%** of patients, median centre error **3.8 mm** (141 patients) |
| Histology (adeno vs. squamous) | best 3D image network | AUC **0.70** (0.64–0.76), 449 patients |
| Histology | image model C (in the app) | AUC **0.64** (0.53–0.74) |
| Histology | simple model: tumour size + age, sex, smoking | AUC **0.74** (0.68–0.79) |
| EGFR mutation | clinical model A (age, sex, smoking) | AUC **0.72** (0.62–0.81) |
| EGFR mutation | full model (CT + PET + clinical, multi-task) | AUC **0.60** (0.46–0.74) |
| KRAS mutation | clinical model A | AUC **0.55** (0.45–0.65), chance level |

We were open about the weak points: the final image-based model is **worse than the simple linear models**, it does not transfer from one hospital's data to the other's (AUC about 0.5), and the fusion model turned out to ignore the image and rely only on the clinical data.

## 3. Feedback from the project owner

- **Focus on EGFR.** EGFR is the mutation that matters most clinically (it decides whether the patient gets targeted therapy), so the project should concentrate on it rather than spreading effort over KRAS and histology.
- **More data is needed.** With only about 115 patients with a known EGFR status and a tumour cube (22 of them mutant), the final model cannot learn more than the simple model; the current results are what one would expect at this size.
- **The final model must beat the simple one.** At the moment the full model (EGFR AUC 0.60) is below the linear model on clinical data (0.72); retraining on more data is the way to change that.
- Apart from this, the approach, the app and the evaluation method were considered fine.

## 4. New data

The project owner provided **new data with more examples**, which will allow retraining the final model on a larger set. The details of the new dataset (size, contents, labels) will be documented separately once it has been reviewed.

## 5. Action items

| # | Action | Notes |
|---|---|---|
| 1 | Review the new data: what it contains, how it is labelled, and how it fits with the datasets we already use | EGFR labels are the priority |
| 2 | Prepare the new data with the existing pipeline: tumour localisation with our U-Net, outlines checked or corrected with the segmentation tool we received, tumour cubes for the classifier | |
| 3 | **Retrain the final model with the focus on EGFR**, on the old and the new data together, and check that the image actually contributes | target: beat the clinical model (AUC 0.72) |
| 4 | Re-evaluate with the same method (patient-level cross-validation, confidence intervals, comparison with the simple models) | |
