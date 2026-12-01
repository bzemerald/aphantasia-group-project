# Aphantasia EEG dataset: non-obvious facts

Source paper: `paper.pdf` = Arnold et al. (2025) *Cortex* 183:53–65, "Don't think of a pink elephant".
Raw data + the authors' MATLAB analysis scripts: https://doi.org/10.48610/8c236f2 (UQ eSpace).

## Reading the files
- Every `.mat` is **MATLAB v7.3 (HDF5)**: use `h5py`; `scipy.io.loadmat` cannot read them.
- h5py returns dimensions in **reverse order** relative to MATLAB. Shapes below are in MATLAB order.
- `.gdf` files are GDF 2.20, Biosemi ActiveTwo, **2048 Hz**, 74 channels: `STATUS` (trigger code), 64 10-20 electrodes, `EX1–EX8`, `photodiode`. `mne` is not installed on this machine.
- The zips total about 11 GB. Spectra, EOG and questionnaires are extracted to `data/` (git-ignored) and read via [analysis/aphantasia_data.py](analysis/aphantasia_data.py). Raw gdf files do not need extracting: `ad.load_raw_trial(pid, t)` reads them straight from the zips.
- On this machine pandas, sklearn and nbconvert are broken (NumPy 2 conflict, missing `bleach`). Use only numpy, scipy, h5py and matplotlib; execute notebooks with nbclient and export HTML with `analysis/export_html.py`.

## Design
- 5 trial types, 36 each, 180 in total, randomly interleaved: DO_AUD, DONT_AUD, DO_VIS, DONT_VIS, REST.
- Eyes closed throughout. Each trial records **3 s**, starting 0.4 s after the last instruction phrase ends.
- After each trial the subject picks 1 of 6 options: 1 rested / thought of nothing, 2 tried but no sensation, 3 vague, 4 realistic, 5 as vivid as real, 6 mind wandered.
  **Intrusion** = choosing 3–5 on a Don't trial.
- The paper treats **VVIQ-2 as continuous** and defines no aphantasia group. VVIQ-2 ranges 32–160; 32 is the minimum.

## Pitfalls by file
- **The raw gdf files carry no labels at all**: file names do not encode the condition, the `STATUS` channel is constant (7936), and there is no event table. A trial's condition can only be inferred from the condition-sorted Spectra/EOG, e.g. by matching the EX channels to the EOG. **Which object was imagined is not recorded in any local file**, so per-object analysis is impossible.
- Subjects with fewer than 180 raw trial files: P1 175, P3 179, P6 165, P9 177, P10 172, P14 **117**, P16 162, P17 178, P19 173, P35 168, P37 **138**. Which conditions are missing cannot be determined (no triggers).
- `<P>_Test.gdf` (no T): about 0.3 s, looks like a test recording.
- `_T90_S1…S9.gdf`: present for P4, 5, 17 (T27), 18, 22, 32, 33, 46, 47; fragments left by restarting the recording mid-session (at trial 90), mostly only tens of KB.
- **Spectra**: `64 channels × 106 frequencies × trials`. The frequency axis is **not stored in the files**; it is **5:1/3:40 Hz**. Already 0.001–40 Hz filtered, FFT'd, ±1 Hz smoothed and artifact-rejected (about 34 trials per condition).
  - P11, P13: all NaN.
  - P19's VIS conditions have only 1 trial, so the array collapses to 2-D `64×106`. Handle this when stacking.
  - P27's DO_AUD has 1 NaN trial; filter trial by trial before computing.
  - ⚠️ **P3, P18, P22, P30, P39 and P46 have faulty recordings and should be excluded** (`ad.QC_EXCLUDE`). Their raw gdf files carry a huge common-mode signal (raw channel SD from 280 to over 100,000 µV, versus about 17 µV normally); their Spectra are comb-like, and P22's power is about 2.5 orders of magnitude too low. These 6 are exactly the subjects without EOG files. After excluding them, 34 subjects remain for the visual analyses.
  - **The Spectra were not re-referenced; they use the Biosemi CMS reference**, so parieto-occipital power (near CMS) is suppressed. Interpret electrode-level spatial patterns with care; for real topographies, recompute from the gdf files with an average reference.
  - After excluding those 6, the ICC of global log power is 0.48–0.77, between-subject variance is 49–72%, and the Do vs Don't condition difference is at most 2.3%. (An earlier "ICC 0.81–0.94" was inflated by the 6 faulty subjects.) Models should still use within-subject contrasts.
  - There is slow drift across trials: median lag-1 autocorrelation 0.16 (assuming file order = recording order).
  - The `REST/` folder also contains 38 `N_REST_Eyes.mat` files: these are **EOG**, not spectra.
- **EOG** (`P_Eye_Muscles/`): `6144 samples × 2 channels × 36 trials`; the 2 channels are the electrodes above and below the right eye, i.e. `EX3` and `EX5` in the raw gdf (the other EX channels are floating). EOG activity is clearly higher on DONT_VIS than on DO_VIS trials (paired t = 4.35). Only 40 subjects; missing 3, 11, 13, 18, 22, 30, 39, 46. ⚠️ **EOG files contain leftover trials from the previous subject**: the authors' script did not clear its array, so trailing trials are carried over from the previously processed subject. About 930 trials are byte-identical across subjects.
  - **Use only the first N trials, N = the Spectra trial count for the same subject and condition** (`ad.load_eog_aligned` does this and also handles NaN trials). Example: P14 REST has 13 Spectra trials, and its EOG is identical to P12's from index 13 (0-based) on.
  - The Spectra do not have this problem: no trials are duplicated across subjects.
  - The EOG trial count (36 or fewer) is therefore **not** the real trial count.
- **Questionnaires** (`Qs/P<n>_BEH_DATA.mat`, struct `BEH_DATA`): VVIQ_II (32 items), CAIS (16 items), AQ (50 items), Age, Attention_Scores.
  - **P7 is missing**. The paper mentions 1 "computer malfunction", yet P7's EEG and Spectra exist.
  - `Identity` (1/2) **is gender, not group**; presumably 2 = male.
- **The trial-by-trial 6-option responses are not in any local file.** Intrusion rates and attention measures depend on them; download them from the DOI.
- There are 15 instruction recordings per type, but the paper's methods say "12 scenarios × 3 repeats", contradicting "15 scenarios" in its discussion.

## Modelling pitfalls (see analysis/02–04 notebooks)
- **With a small sample and strong shrinkage, cross-validated r is not centred on 0 under the null**: about −0.5 for leave-one-subject-out, −0.35 for 5-fold. Significance must be assessed against the permutation null of the same pipeline (`models.perm_pipeline`), not against 0. The same holds for classification AUC: stratified folds (`ridge_kfold(..., stratify=True)`) reduce the bias and are more sensitive, but the null median is still only 0.27–0.4.
- Dichotomising VVIQ (median split, tertile or quartile extremes) does **not** increase detection power: the smallest d detectable with a median split is about 0.99, similar to the continuous VVIQ analysis (|r| ≥ .46); extreme groups have higher thresholds. All groupings gave null results (see `03_vviq_group_splits.ipynb`).
- **Within-subject Do-vis vs Rest separability comes mainly from EOG**: EOG alone decodes at 0.576; after regressing out EOG, EEG drops to 0.529. Any "imagine vs rest" conclusion needs an EOG-regression control (`models.residualize`).
- The paper's alpha cluster (Don't − Do, 11.3–14.3 Hz) correlates with VVIQ (r = .42) **entirely because of P4 and P36**: r = .12 without them, r = .09 within controls.
- Shared subject-level features live in `analysis/features.py`; notebook 02 still has its own inline copies of the same computations.

## Reproducing the paper
- The paper's final sample is **37** (27 women, 10 men, mean age 20.2). Exclusion rule: trials with Fp1+Fpz+Fp2 > 525 µV are rejected; subjects with fewer than 10 trials in any condition are excluded. The paper writes the unit as mV, a typo.
  Applying this rule to the Spectra trial counts gives 41 subjects (excluding 6, 11, 13, 19, 20, 33, 48), **not 37**. The exact list must come from the authors' scripts.
- The core analysis uses only the visual trials: the Visual (Don't − Do) power difference, averaged over the 64 electrodes, correlated with VVIQ and with intrusion rate at every frequency by permutation (1000). Significant clusters at 11.33–14.33, 20.67–22 and 34–36.67 Hz.
- The auditory part (CAIS) is essentially null; in the paper it mainly serves as a control and as classes in the 5-way decoding.
- Decoding: leave-one-out nearest neighbour on 64 electrodes × frequencies, using the summed absolute residual to the 5 class-mean spectra. Accuracy 0.26, chance 0.2.
- Only P4, P36 and P48 have the typical-aphantasia score (VVIQ = 32), and P48 is excluded.
