# EEG Authentication System — Full Pipeline

A structured walkthrough of every step in an EEG-based authentication system: what each step does, which technologies are involved, and how to implement them in Python.

---

## Pipeline Overview

```
EEG Hardware (Emotiv / OpenBCI / clinical)
        │
        ▼  [brainflow / pylsl]
Raw Signal Stream
        │
        ▼  [MNE-Python]
Step 2 — Preprocessing
  notch filter → bandpass → ICA → re-reference → epoch
        │
        ▼  [scipy / pywavelets / MNE]
Step 3 — Feature Extraction
  wavelet decomposition · PSD band power · statistical features · AR model
        │
        ▼  [scikit-learn]
Step 4 — Enrollment
  one-class model trained per user → template saved to disk
        │
        ▼  [scikit-learn]
Step 5 — Authentication / Matching
  hybrid Isolation Forest + Random Forest → threshold → Accept / Reject
        │
        ▼
Step 6 — Decision & Threshold Tuning
  FAR · FRR · EER · ROC curve
        │
        ▼  (optional)
Step 7 — Continuous Re-authentication
  sliding window → periodic re-verification during session
```

---

## Step 1 — Signal Acquisition

### What it does
Records raw electrical brain activity from electrodes placed on the scalp.  
The signal is measured in microvolts (µV) at a sampling rate of 128–2048 Hz depending on hardware.

### Hardware options

| Device | Channels | Sampling Rate | Cost | Use case |
|---|---|---|---|---|
| Emotiv Epoc+ | 14 | 128 Hz | ~$800 | Consumer / research |
| OpenBCI Cyton | 8–16 | 250 Hz | ~$500 | Open-source research |
| BrainProducts actiCHamp | 32–160 | up to 100 kHz | ~$15k+ | Clinical / high accuracy |
| g.USBamp | 16–256 | 2400 Hz | ~$8k | Research grade |

### Paradigms (what the user does during recording)

| Paradigm | Description | Accuracy | Practicality |
|---|---|---|---|
| **Resting state (eyes closed)** | Sit still, no task | Good | Best — fully passive |
| **Resting state (eyes open)** | Sit still, look at fixation cross | Moderate | Passive |
| **Motor imagery** | Imagine moving a hand/foot | Very good | Requires mental effort |
| **P300 (oddball)** | Count rare target stimuli in a sequence | Excellent | Needs stimulus screen |
| **SSVEP** | Focus on a flickering visual stimulus | Excellent | Needs stimulus screen |

### Implementation

```python
# Option A: OpenBCI via BrainFlow (cross-device)
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds

params = BrainFlowInputParams()
params.serial_port = 'COM3'   # Windows; /dev/ttyUSB0 on Linux
board = BoardShim(BoardIds.CYTON_BOARD, params)
board.prepare_session()
board.start_stream()

import time
time.sleep(30)                     # record for 30 seconds

data = board.get_board_data()      # numpy array: channels × samples
board.stop_stream()
board.release_session()

# Option B: Lab Streaming Layer (LSL) — works with Emotiv, OpenBCI, etc.
from pylsl import StreamInlet, resolve_stream

streams = resolve_stream('type', 'EEG')
inlet = StreamInlet(streams[0])

samples, timestamps = inlet.pull_chunk(timeout=30.0, max_samples=4096)
```

### Key decisions for your protocol
- **Duration:** minimum 2 minutes; first 2 minutes are most discriminative (per literature)
- **Reference electrode:** linked mastoids or Cz for clinical; Emotiv uses internal reference
- **Sampling rate:** 256 Hz is sufficient for authentication (highest useful band is ~45 Hz)

---

## Step 2 — Preprocessing

### What it does
Removes noise and biological artifacts so only clean neural signal reaches the feature extractor.

### Artifact types and removal methods

| Artifact | Source | Frequency | Removal |
|---|---|---|---|
| Eye blinks | EOG | < 4 Hz bursts | ICA |
| Eye movement | EOG | < 1 Hz | ICA |
| Muscle noise | EMG | > 30 Hz | Bandpass + ICA |
| Power line | Electrical | 50 / 60 Hz | Notch filter |
| Electrode drift | Poor contact | < 0.5 Hz | High-pass filter |
| Reference noise | Common reference | Broadband | CAR re-referencing |
| Bad channels | Broken electrode | All bands | Interpolation |

### Implementation

```python
import mne

# --- Load raw data ---
raw = mne.io.read_raw_edf('subject01.edf', preload=True)
# or from PhysioNet:
from mne.datasets import eegbci
fnames = eegbci.load_data(subject=1, runs=[1, 2])
raw = mne.io.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in fnames])

# --- 1. Notch filter: remove power line noise ---
raw.notch_filter(freqs=50.0)      # 50 Hz for Europe; 60.0 for US

# --- 2. Bandpass filter: keep biologically relevant range ---
raw.filter(l_freq=0.5, h_freq=45.0)

# --- 3. Identify and interpolate bad channels ---
raw.plot()                        # visual inspection
raw.info['bads'] = ['F8', 'T8']   # mark bad channels
raw.interpolate_bads()

# --- 4. Re-reference to Common Average Reference (CAR) ---
raw.set_eeg_reference('average', projection=True)
raw.apply_proj()

# --- 5. ICA: remove eye and muscle artifacts ---
from mne.preprocessing import ICA

ica = ICA(n_components=20, random_state=42, max_iter='auto')
ica.fit(raw)

# Find eye-blink components automatically using EOG correlation
eog_indices, eog_scores = ica.find_bads_eog(raw)
ica.exclude = eog_indices

ica.plot_components()             # visual check before applying
ica.apply(raw)

# --- 6. Epoch into fixed-length windows ---
epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=0.5)
# Result: array of shape (n_epochs, n_channels, n_timepoints)
```

---

## Step 3 — Feature Extraction

### What it does
Converts each raw EEG epoch (a 2D time-series matrix) into a compact 1D feature vector
that captures the individual's neural "fingerprint."

### EEG frequency bands

| Band | Range | Relevance to identity |
|---|---|---|
| Delta (δ) | 1–4 Hz | Low — dominated by sleep/artifacts |
| Theta (θ) | 4–8 Hz | Moderate — cognitive load |
| Alpha (α) | 8–13 Hz | High — strong individual differences at rest |
| Beta (β) | 13–30 Hz | Very high — motor and cognitive state |
| Gamma (γ) | 30–45 Hz | Very high — most discriminative per literature |

### Most discriminative channels (per Hernández-Álvarez 2023)
Right hemisphere posterior: **P8, T8, FC6, F4** — plus midline: **Cz, Pz, Oz**

### Method A: Power Spectral Density (PSD)

```python
import numpy as np
from mne.time_frequency import psd_welch

psds, freqs = psd_welch(epochs, fmin=1, fmax=45, n_fft=256)
# shape: (n_epochs, n_channels, n_freqs)

def band_power(psds, freqs, fmin, fmax):
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return psds[:, :, idx].mean(axis=-1)   # (n_epochs, n_channels)

delta = band_power(psds, freqs, 1,  4)
theta = band_power(psds, freqs, 4,  8)
alpha = band_power(psds, freqs, 8,  13)
beta  = band_power(psds, freqs, 13, 30)
gamma = band_power(psds, freqs, 30, 45)

# Concatenate bands → feature vector per epoch
features_psd = np.concatenate([delta, theta, alpha, beta, gamma], axis=1)
# shape: (n_epochs, n_channels × 5)
```

### Method B: Wavelet Decomposition (used in your papers)

5-level Daubechies (db2) decomposition gives sub-bands that roughly match EEG bands.
Extract 6 statistical features per coefficient array per channel.

```python
import pywt
import scipy.stats

def wavelet_features(epoch_data, wavelet='db2', level=5):
    """
    epoch_data: (n_channels, n_timepoints)
    returns: 1D feature vector
    """
    features = []
    for ch_signal in epoch_data:
        coeffs = pywt.wavedec(ch_signal, wavelet, level=level)
        for c in coeffs:
            features.extend([
                np.mean(c),
                np.std(c),
                np.var(c),
                np.mean(np.abs(c)),
                np.sqrt(np.mean(c**2)),          # RMS energy
                scipy.stats.entropy(np.abs(c) + 1e-10),  # spectral entropy
                scipy.stats.skew(c),
                scipy.stats.kurtosis(c),
            ])
    return np.array(features)

data = epochs.get_data()    # (n_epochs, n_channels, n_times)
features_wavelet = np.array([wavelet_features(ep) for ep in data])
# shape: (n_epochs, n_channels × n_coefficient_arrays × 8)
```

### Method C: AutoRegressive (AR) Model

Fits a parametric model to each channel; reflection coefficients capture spectral shape.

```python
from statsmodels.regression.linear_model import burg

def ar_features(epoch_data, order=12):
    features = []
    for ch_signal in epoch_data:
        coeffs, noise_var = burg(ch_signal, order=order)
        features.extend(coeffs.real)
        features.append(noise_var)
    return np.array(features)

features_ar = np.array([ar_features(ep) for ep in data])
```

### Combining features

```python
# Stack multiple feature types for richer representation
features = np.concatenate([features_psd, features_wavelet], axis=1)

# Optionally reduce dimensionality
from sklearn.decomposition import PCA
pca = PCA(n_components=50)
features_reduced = pca.fit_transform(features)
```

---

## Step 4 — Enrollment (Template Creation)

### What it does
Registers a user by training a personal model on their EEG feature vectors.
This model defines the "boundary" of what that user's brain activity looks like.

### Key decisions
- **How many epochs to enrol on:** 30–100 epochs from a 2–5 min session is typical
- **One-class vs multi-class:** one-class is more realistic (you only have data for the genuine user at enrolment time)
- **Template refresh:** re-enrol periodically to account for EEG drift over months

### Implementation

```python
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

# Assume `features` is the (n_epochs, n_features) array for the enrolling user

# Normalise
scaler = StandardScaler()
X_enrol = scaler.fit_transform(features)

# Train one-class model
#   contamination: expected fraction of outliers seen during training
#   0.1–0.3 is a reasonable starting range; tune via EER on validation set
iso = IsolationForest(n_estimators=200, contamination=0.2, random_state=42)
iso.fit(X_enrol)

# Save model and scaler for this user
joblib.dump({'scaler': scaler, 'model': iso}, 'enrolled_users/user_001.pkl')
```

---

## Step 5 — Authentication & Matching

### What it does
Takes a new EEG sample from a claimant, extracts features, and decides Accept or Reject
by comparing against the enrolled template.

### Two operational modes

| Mode | Question | Against |
|---|---|---|
| **Verification (1:1)** | "Is this person User X?" | One specific enrolled template |
| **Identification (1:N)** | "Who is this person?" | All enrolled templates |

### Approach A: One-class (Isolation Forest) — verification

```python
import joblib
import numpy as np

def verify_user(user_id, new_eeg_features):
    bundle = joblib.load(f'enrolled_users/{user_id}.pkl')
    scaler = bundle['scaler']
    model  = bundle['model']

    X = scaler.transform(new_eeg_features.reshape(1, -1))
    score    = model.decision_function(X)[0]   # higher = more normal
    decision = model.predict(X)[0]             # +1 = accept, -1 = reject
    return decision == 1, score

accepted, score = verify_user('user_001', new_features)
print("ACCEPTED" if accepted else "REJECTED", f"| score: {score:.4f}")
```

### Approach B: Hybrid one-class + multi-class (best accuracy per literature)

Isolation Forest flags gross impostors; Random Forest among enrolled users refines the decision.

```python
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline

# --- Training (done with all enrolled users' data) ---
# X_all: features from all users concatenated
# y_all: user ID labels

rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(X_all, y_all)

# --- Verification ---
def hybrid_verify(user_id, new_features, iso_model, scaler, rf_model, threshold=0.0):
    X = scaler.transform(new_features.reshape(1, -1))

    # Gate 1: is this sample even plausibly from the claimed user?
    iso_score = iso_model.decision_function(X)[0]
    if iso_score < threshold:
        return False, iso_score   # rejected as anomaly

    # Gate 2: does the RF agree on the claimed identity?
    predicted_user = rf_model.predict(X)[0]
    return predicted_user == user_id, iso_score
```

---

## Step 6 — Decision & Threshold Tuning

### What it does
Sets the operating point of the classifier to balance security (low FAR) against
usability (low FRR).

### Key metrics

| Metric | Definition | Desired |
|---|---|---|
| **FAR** (False Acceptance Rate) | Impostors wrongly accepted | Minimize for security |
| **FRR** (False Rejection Rate) | Genuine users wrongly rejected | Minimize for usability |
| **EER** (Equal Error Rate) | Point where FAR = FRR | Lower = better system |
| **AUC** | Area under ROC curve | Higher = better |

### Implementation

```python
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np

def compute_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fnr - fpr))
    return fpr[eer_idx], thresholds[eer_idx]

# y_true: 1 for genuine user, 0 for impostor
# y_scores: decision_function output from your model

eer, eer_threshold = compute_eer(y_true, y_scores)
print(f"EER: {eer:.4f} at threshold: {eer_threshold:.4f}")

# Plot ROC
fpr, tpr, _ = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.2f})')
plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Acceptance Rate'); plt.ylabel('True Acceptance Rate')
plt.title('ROC Curve'); plt.legend(); plt.show()

# Choose threshold based on use case:
#   high security (banking)  → pick threshold where FAR < 0.01
#   convenience (device lock) → pick EER threshold
```

### Operating point guidance from literature

| Use case | FAR target | Expected FRR |
|---|---|---|
| Device unlock (low risk) | < 5% | < 20% |
| Application login | < 2% | < 15% |
| Sensitive data access | < 1% | < 25% |
| High-security facility | < 0.1% | accept high FRR |

---

## Step 7 — Continuous Re-authentication (Advanced)

### What it does
Silently re-verifies the user throughout an active session using a sliding window,
without requiring any explicit login action.
This is the property that makes EEG fundamentally different from passwords or tokens.

### Implementation

```python
import time
from collections import deque

WINDOW_DURATION = 2.0    # seconds per epoch
STEP_DURATION   = 5.0    # re-check every 5 seconds
REJECT_STREAK   = 3      # lock out after 3 consecutive rejections

def continuous_auth_loop(user_id, eeg_stream, model_bundle, lock_callback):
    rejections = deque(maxlen=REJECT_STREAK)

    while True:
        # Pull a fresh epoch from the live EEG stream
        raw_epoch = eeg_stream.get_epoch(duration=WINDOW_DURATION)

        # Preprocess + extract features (same pipeline as enrollment)
        features = extract_features(preprocess(raw_epoch))

        accepted, score = verify_user(user_id, features, model_bundle)
        rejections.append(not accepted)

        if all(rejections):          # N consecutive rejections
            lock_callback()          # lock screen / terminate session
            break

        time.sleep(STEP_DURATION)

# Challenge: cognitive state changes (fatigue, stress) raise FRR over time.
# Mitigation: use a rolling adaptation window that slowly updates the template
# with confidently accepted epochs.
```

### Rolling template adaptation

```python
CONFIDENCE_THRESHOLD = 0.3   # only update template with high-confidence epochs

def adaptive_update(model_bundle, new_features, score):
    if score > CONFIDENCE_THRESHOLD:
        # Add high-confidence sample to the enrollment buffer
        model_bundle['buffer'].append(new_features)
        if len(model_bundle['buffer']) >= 20:
            # Periodically retrain on recent + original data
            X_update = np.vstack(model_bundle['buffer'])
            X_update = model_bundle['scaler'].transform(X_update)
            model_bundle['model'].fit(X_update)
            model_bundle['buffer'].clear()
```

---

## Full End-to-End Skeleton

```python
# enrol.py — run once per user
from pipeline import load_eeg, preprocess, extract_features, enrol_user

raw     = load_eeg('recordings/user_001_session1.edf')
cleaned = preprocess(raw)
feats   = extract_features(cleaned)
enrol_user('user_001', feats)
print("User 001 enrolled.")

# auth.py — run at login
from pipeline import load_eeg, preprocess, extract_features, verify_user

raw      = load_eeg('recordings/live_sample.edf')
cleaned  = preprocess(raw)
feats    = extract_features(cleaned)
ok, score = verify_user('user_001', feats)
print("Access GRANTED" if ok else "Access DENIED", f"(score={score:.3f})")
```

---

## Recommended Stack

| Layer | Library | Install |
|---|---|---|
| Hardware I/O | `brainflow` or `pylsl` | `pip install brainflow` |
| Signal processing | `mne` | `pip install mne` |
| Wavelets | `pywavelets` | `pip install PyWavelets` |
| AR model | `statsmodels` | `pip install statsmodels` |
| ML classifiers | `scikit-learn` | `pip install scikit-learn` |
| Model persistence | `joblib` | included with scikit-learn |
| Evaluation plots | `matplotlib` | `pip install matplotlib` |
| Data handling | `numpy`, `pandas` | `pip install numpy pandas` |

```bash
pip install mne brainflow PyWavelets statsmodels scikit-learn matplotlib numpy pandas
```
