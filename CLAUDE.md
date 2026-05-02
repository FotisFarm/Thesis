# Thesis — EEG-Based Authentication

Master's thesis by Fotis Farmakis.  
Topic: designing and evaluating an EEG-based user authentication protocol.

## Project Goal

Produce a reproducible EEG authentication pipeline and a protocol/guideline document
that addresses the gaps identified in existing literature:
cross-session robustness, standardised evaluation, and practical deployment.

## Repository Layout

```
Thesis/
├── CLAUDE.md                          ← this file
├── README.md
├── EEG_AUTHENTICATION_PIPELINE.md     ← full pipeline walkthrough with code
├── _refs/
│   ├── REFERENCES.md                  ← annotated bibliography by pipeline step
│   ├── 00_surveys/
│   ├── 01_acquisition_and_datasets/
│   ├── 02_preprocessing/
│   ├── 03_feature_extraction/         ← Gui-Jin-Xu paper (WPD + NN)
│   ├── 04_enrollment/
│   ├── 05_authentication_and_classification/  ← Hernandez-Alvarez 2023 paper
│   ├── 06_evaluation/
│   ├── 07_continuous_authentication/
│   └── 99_unrelated/
├── src/                               ← (to be created) Python implementation
│   ├── acquisition/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   └── evaluation/
└── data/                              ← (to be created) datasets; gitignored
```

## Research Context

### The Three Existing Papers

| Paper | Key contribution | Main gap |
|---|---|---|
| Hernández-Álvarez et al. (2023) | Hybrid Isolation Forest + Random Forest; 14-ch Emotiv | Within-session only; no cross-session test |
| Gui, Jin & Xu | 4-scenario WPD + NN framework; 6 midline channels | Small dataset (32 subjects); lab conditions only |
| Hine, Maiorana & Campisi | Resting-state non-stationarity analysis over time | Focuses on analysis, not a deployable system |

### Core Research Gaps to Address

1. **Cross-session robustness** — EEG is non-stationary; no paper tests authentication weeks apart
2. **Recording duration standardisation** — conflicting recommendations (90s / 2min / 5min)
3. **Spoof resistance** — only random/substitution attacks tested; GAN-based spoofing unexplored
4. **Population diversity** — all studies use university-age populations

### Pipeline Steps

1. Signal Acquisition → hardware choice, paradigm, duration
2. Preprocessing → filter, ICA, re-reference, epoch
3. Feature Extraction → wavelet (db2 level 5), PSD bands, AR model
4. Enrollment → Isolation Forest per user
5. Authentication → Hybrid IF + Random Forest
6. Evaluation → FAR, FRR, EER, ROC
7. Continuous Re-authentication → sliding window + adaptive template

## Key Decisions Made So Far

- **Dataset:** PhysioNet EEG Motor Imagery (109 subjects, 64ch) — primary; open access
- **Hardware target:** consumer-grade (Emotiv Epoc+ equivalent, ≤ 14 channels)
- **Language:** Python
- **Key libraries:** MNE-Python, PyWavelets, scikit-learn, BrainFlow
- **Classifier approach:** Hybrid one-class (enrollment) + multi-class (verification)

## Development Notes

- `data/` is gitignored — never commit raw EEG recordings
- `.claude/settings.local.json` is gitignored — contains `GITHUB_TOKEN` env var
- All references live in `_refs/`; add downloaded PDFs to the correct numbered subfolder
- See `_refs/REFERENCES.md` for the full annotated bibliography with DOI links

## Useful Commands

```bash
# Install the full Python stack
pip install mne brainflow PyWavelets statsmodels scikit-learn matplotlib numpy pandas

# Download PhysioNet dataset via MNE
python -c "from mne.datasets import eegbci; eegbci.load_data(subject=1, runs=[1,2])"
```
