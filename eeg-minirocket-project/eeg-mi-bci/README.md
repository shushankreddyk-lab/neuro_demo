# NeuroDecoder MI-BCI: Cross-Paradigm EEG Decoding Framework

Reproducible PyTorch + Streamlit implementation benchmarking **MiniRocket** (with Ridge and MLP heads), **EEGNet+Attention**, **CNN-LSTM**, **CNN-Transformer**, **EEG-Conformer**, and classical **CSP-Var+LDA** across six public EEG datasets spanning motor imagery (gross limb & 5-finger) and executed grasp-and-lift movements.

## Environment Setup
- **Python:** 3.11+ (`D:\eeg-minirocket-project\.venv\Scripts\python.exe`)
- **Core Stack:** PyTorch 2.14.0+cu126 (NVIDIA RTX 3050 CUDA), MNE-Python, SciPy, NumPy, Pandas, scikit-learn, Streamlit, Plotly.

## Datasets & Licences
All six datasets are de-identified open-access public cohorts:
1. **PhysioNet EEGMMIDB** (`.edf`, 64 ch, 160 Hz, 4 classes, ODC-By)
2. **BCI Competition IV-2a** (`.gdf`, 22 EEG ch, 250 Hz, 4 classes)
3. **NEMAR / OpenNeuro `on008446` Left/Right Hand** (`.csv`, 62 ch, 512 Hz, 5 classes)
4. **Kaya et al. (2018)** *Sci. Data* 5:180211 (`.mat`, 22 ch, 1,000 Hz, 5 finger classes `1..5`, CC-BY 4.0)
5. **WAY-EEG-GAL** (Luciw et al., *Sci. Data* 2014, `.csv`, 32 ch, 500 Hz, 7 grasp-and-lift phases, non-overlapping `stride=656`)

## Reproducing Experiments & Paper Results
1. **Leak-Free Within-Subject CV (Base-Paper Parity), Subject-Disjoint LOSO + Euclidean Alignment, Soft-Voting Coverage Curve, & Latency:**
   ```bash
   python run_rigorous_experiments.py
   ```
   Outputs `rigorous_results.json` (`random_state=42`, 5-fold within-subject CV, strict subject-disjoint LOSO with/without Euclidean Alignment, Soft-Voting Accuracy-vs-Coverage across $\tau \in [0.25, 0.75]$, and 20-trial CPU latency).
2. **Launch Streamlit Dashboard (11 Tabs):**
   ```bash
   streamlit run dashboard/app.py
   ```
