# EEG Authentication — Reference Library

Papers are organised to match the authentication pipeline.  
Save downloaded PDFs into the corresponding numbered folder.

---

## 00 — Surveys & Foundations

| # | Citation | Access |
|---|---|---|
| S1 | Campisi, P. & La Rocca, D. (2014). *Brain Waves for Automatic Biometric-Based User Recognition*. IEEE Transactions on Information Forensics and Security, 9(5), 782–800. | [DOI](https://doi.org/10.1109/TIFS.2014.2308640) |
| S2 | Bidgoly, A.J., Bidgoly, H.J. & Arezoumand, Z. (2020). *A Survey on Methods and Challenges in EEG Based Authentication*. Computers & Security, 93, 101788. | [DOI](https://doi.org/10.1016/j.cose.2020.101788) |
| S3 | La Rocca, D., Campisi, P. & Scarano, G. (2014). *Human Brain Distinctiveness Based on EEG Spectral Coherence Connectivity*. IEEE Transactions on Biomedical Engineering, 61(9), 2406–2415. | [DOI](https://doi.org/10.1109/TBME.2014.2317881) |

---

## 01 — Signal Acquisition & Datasets

| # | Citation | Access |
|---|---|---|
| A1 | Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N. & Wolpaw, J.R. (2004). *BCI2000: A General-Purpose Brain-Computer Interface System*. IEEE Transactions on Biomedical Engineering, 51(6), 1034–1043. | [DOI](https://doi.org/10.1109/TBME.2004.827556) |
| A2 | Goldberger, A.L. et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals*. Circulation, 101(23), e215–e220. | [DOI](https://doi.org/10.1161/01.CIR.101.23.e215) · [Dataset](https://physionet.org/content/eegmmidb/1.0.0/) |
| A3 | Stober, S., Sternin, A., Owen, A.M. & Grahn, J.A. (2015). *Deep Feature Learning for EEG Recordings*. arXiv preprint. | [arXiv](https://arxiv.org/abs/1511.04306) |

> **Recommended dataset to start with:** PhysioNet EEG Motor Imagery Database (link in A2) — 109 subjects, 64 channels, freely available, widely cited.

---

## 02 — Preprocessing

| # | Citation | Access |
|---|---|---|
| P1 | Jung, T.P. et al. (2000). *Removing Electroencephalographic Artifacts by Blind Source Separation*. Psychophysiology, 37(2), 163–178. | [DOI](https://doi.org/10.1111/1469-8986.3720163) |
| P2 | Urigüen, J.A. & Garcia-Zapirain, B. (2015). *EEG Artifact Removal — State-of-the-Art and Guidelines*. Journal of Neural Engineering, 12(3), 031001. | [DOI](https://doi.org/10.1088/1741-2560/12/3/031001) |
| P3 | Delorme, A. & Makeig, S. (2004). *EEGLAB: An Open Source Toolbox for Analysis of Single-Trial EEG Dynamics*. Journal of Neuroscience Methods, 134(1), 9–21. | [DOI](https://doi.org/10.1016/j.jneumeth.2003.10.009) |
| P4 | Nolan, H., Whelan, R. & Reilly, R.B. (2010). *FASTER: Fully Automated Statistical Thresholding for EEG Artifact Rejection*. Journal of Neuroscience Methods, 192(1), 152–162. | [DOI](https://doi.org/10.1016/j.jneumeth.2010.07.015) |

> **Tool:** [MNE-Python](https://mne.tools/stable/) covers everything in this step.

---

## 03 — Feature Extraction

| # | Citation | Access |
|---|---|---|
| F1 | **[IN FOLDER]** Gui, Q., Jin, Z. & Xu, W. *Exploring EEG-Based Biometrics for User Identification and Authentication*. | Local copy: `03_feature_extraction/Gui-Jin-Xu_WPD-NN-EEG-Biometrics.pdf` |
| F2 | Palaniappan, R. & Mandic, D.P. (2007). *Biometrics from Brain Electrical Activity: A Machine Learning Approach*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 29(4), 738–742. | [DOI](https://doi.org/10.1109/TPAMI.2007.1080) |
| F3 | Subasi, A. & Gursoy, M.I. (2010). *EEG Signal Classification Using PCA, ICA, LDA and Support Vector Machines*. Expert Systems with Applications, 37(12), 8659–8666. | [DOI](https://doi.org/10.1016/j.eswa.2010.06.065) |
| F4 | Poulos, M., Rangoussi, M., Chrissikopoulos, V. & Evangelou, A. (1999). *Person Identification from the EEG Using Nonlinear Signal Classification*. Methods of Information in Medicine, 38(4–5), 313–318. | [Scholar search](https://scholar.google.com/scholar?q=Poulos+Person+Identification+EEG+Nonlinear+Signal+Classification+1999) |

> **Tool:** [PyWavelets](https://pywavelets.readthedocs.io/) for wavelet decomposition (Daubechies db2, level 5).

---

## 04 — Enrollment & Template Creation

| # | Citation | Access |
|---|---|---|
| E1 | Tax, D.M.J. & Duin, R.P.W. (2004). *Support Vector Data Description*. Machine Learning, 54(1), 45–66. | [DOI](https://doi.org/10.1023/B:MACH.0000008084.60811.49) |
| E2 | Liu, F.T., Ting, K.M. & Zhou, Z.H. (2008). *Isolation Forest*. Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), 413–422. | [DOI](https://doi.org/10.1109/ICDM.2008.17) |

---

## 05 — Authentication & Classification

| # | Citation | Access |
|---|---|---|
| C1 | **[IN FOLDER]** Hernández-Álvarez, L. et al. (2023). *EEG Authentication System Based on One- and Multi-Class ML Classifiers*. | Local copy: `05_authentication_and_classification/Hernandez-Alvarez_2023_OC-MC-Hybrid-EEG-Auth.pdf` |
| C2 | Marcel, S. & Millan, J.R. (2007). *Person Authentication Using Brainwaves (EEG) and Maximum A Posteriori Model Adaptation*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 29(4), 743–748. | [DOI](https://doi.org/10.1109/TPAMI.2007.1081) |
| C3 | Yeom, S.K., Fazli, S., Müller, K.R. & Lee, S.W. (2013). *Person Authentication from Neural Activity of Face-Specific Visual Self-Representation*. Pattern Recognition, 46(4), 1159–1169. | [DOI](https://doi.org/10.1016/j.patcog.2012.10.023) |
| C4 | Lawhern, V.J. et al. (2018). *EEGNet: A Compact Convolutional Neural Network for EEG-Based Brain–Computer Interfaces*. Journal of Neural Engineering, 15(5), 056013. | [DOI](https://doi.org/10.1088/1741-2552/aace8c) · [arXiv](https://arxiv.org/abs/1611.08024) |
| C5 | Schirrmeister, R.T. et al. (2017). *Deep Learning with Convolutional Neural Networks for EEG Decoding and Visualization*. Human Brain Mapping, 38(11), 5391–5420. | [DOI](https://doi.org/10.1002/hbm.23730) · [arXiv](https://arxiv.org/abs/1703.05051) |

---

## 06 — Evaluation & Threshold Tuning

| # | Citation | Access |
|---|---|---|
| V1 | **[IN FOLDER]** Hine, G., Maiorana, E. & Campisi, P. *Resting-State EEG: Non-Stationarity for Biometric Applications*. | Local copy: `03_feature_extraction/` *(move if needed)* |
| V2 | Maiorana, E., La Rocca, D. & Campisi, P. (2016). *On the Permanence of EEG Signals for Biometric Recognition*. IEEE Transactions on Information Forensics and Security, 11(1), 163–175. | [DOI](https://doi.org/10.1109/TIFS.2015.2481870) |
| V3 | Prabhakar, S., Jain, A.K. & Pankanti, S. (2002). *Learning Fingerprint Minutiae Location and Type*. Pattern Recognition, 36(8), 1847–1857. *(Read for FAR/FRR/EER methodology)* | [Scholar search](https://scholar.google.com/scholar?q=Prabhakar+Jain+biometric+FAR+FRR+EER+evaluation) |

---

## 07 — Continuous Authentication

| # | Citation | Access |
|---|---|---|
| T1 | Chuang, J., Nguyen, H., Wang, C. & Johnson, B. (2013). *I Think, Therefore I Am: Usability and Security of Authentication Using Brainwaves*. Financial Cryptography and Data Security Workshops. | [Scholar search](https://scholar.google.com/scholar?q=Chuang+I+Think+Therefore+I+Am+EEG+Authentication+2013) |
| T2 | Armstrong, B.C. et al. (2015). *The Mandarin Brainprint: Individual Differences in Neural Correlates of Language Learning in a Novel Calligraphic Paradigm*. *(See Brainprint series for longitudinal stability)* | [Scholar search](https://scholar.google.com/scholar?q=Brainprint+EEG+biometric+longitudinal+stability) |

---

## Tools & Libraries

| Tool | Purpose | Link |
|---|---|---|
| MNE-Python | Full EEG processing pipeline | https://mne.tools/stable/ |
| PyWavelets | Wavelet decomposition | https://pywavelets.readthedocs.io/ |
| scikit-learn | ML classifiers (IF, SVM, RF) | https://scikit-learn.org/ |
| PhysioNet EEGMMIDB | Open EEG dataset (109 subjects) | https://physionet.org/content/eegmmidb/1.0.0/ |
| EEGLAB | MATLAB preprocessing reference | https://sccn.ucsd.edu/eeglab/ |
| BrainFlow | Cross-device EEG streaming (OpenBCI etc.) | https://brainflow.org/ |
