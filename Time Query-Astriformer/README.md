# Time-Query Astriformer

Raw phenolic measurements, independent analysis scripts and trained Time-Query Astriformer checkpoints.

## Prediction

Python 3.12.2 and the package versions in `requirements.txt` were used for the local checks.

```bash
python -m pip install -r requirements.txt
python Time_Query_Astriformer.py --panelists P01 --output-dir predictions
```

`Time_Query_Astriformer.py` contains the complete Astriformer encoder and six descriptor heads, adapter, Time Query decoder, input transformation and prediction interface. It imports only standard Python and installed scientific packages. No other project source file is required for inference.

```python
import pandas as pd
from Time_Query_Astriformer import TimeQueryAstriformer, Astriformer

samples = pd.read_csv("data/phenolics.csv")
samples = samples.drop(columns="technical_replicate").groupby("wine_id", as_index=False).mean()

model = TimeQueryAstriformer("models/Time_Query_Astriformer.pt")
result = model.predict(samples, panelists="P01")
print(result.descriptors)
print(result.trajectories)
result.save("predictions")

teacher = Astriformer("models/Time_Query_Astriformer.pt")
descriptors = teacher.predict(samples, panelists="P01").descriptors
```

The `Astriformer` interface calls the descriptor teacher inside the same Time Query checkpoint. `model.predict_descriptors(...)` provides the same descriptor-only output. The independent descriptor-reference model is trained by `code/08_train_descriptors.py`; its weights are not supplied.

Inputs are analytical concentrations in mg/L with columns GC, GA, EGC, PB1, C, CA, EGCG, EC, PB2, VL, ECG, FA, p_CA, Q and KF. The aliases p-CA and K are accepted. Input division, fitted standardisation, descriptor inverse transformation and trajectory-prior restoration are applied automatically. Set `input_space="model"` only if the compound-specific division has already been applied. Arrays follow `model.feature_names` order; DataFrames, dictionaries and CSV paths are also accepted.

Panelists use the known codes P01 to P18. One code applies to every row; a list assigns one code per row. A `panelist_code` column can be supplied instead. The default trajectory grid runs from 0 to 29.8 s at 0.2 s intervals. Custom query times must lie within this range. Descriptor order is TI, Tm, Pt, Im, Tc and FI. Descriptor outputs are predictions from the six heads, in their original units. Trajectory intensity is returned without clipping.

```bash
python Time_Query_Astriformer.py --input samples.csv --panelists P01,P02 --times 0,5,10,15,20,25,29.8 --output-dir predictions
python Time_Query_Astriformer.py --descriptors-only --panelists P01 --output-dir descriptors
python Time_Query_Astriformer.py --checkpoint models/repeat0_fold0.pt --panelists P01 --output-dir fold_predictions
```

The command-line interface averages extraction replicates by wine when `technical_replicate` is present. With a `panelist_code` column it predicts the specified wine-panelist rows; otherwise all known panelists are evaluated. Outputs are created only when the code is run.

## Files

| Location | Contents |
|---|---|
| `Time_Query_Astriformer.py` | Complete model and prediction interface. |
| `data/phenolics.csv` | 112 extraction measurements from 56 wines. |
| `data/compounds.csv` | Compound names, abbreviations and model-input divisors. |
| `code` | Separate analysis and training scripts with shared computational functions. |
| `code/configs` | Software-independent settings, random seeds, tuning candidates and wine-fold assignments. |
| `models/Time_Query_Astriformer.pt` | Internal-confirmation model fitted to 54 wines, excluding W13 and W16. |
| `models/repeat0_fold0.pt` | Outer-fold model used by the embedding-clustering and descriptor-SHAP scripts. |

Each checkpoint contains the complete model weights, architecture, input and output scales, feature order and panelist trajectory prior. The fold-0 checkpoint also includes its frozen teacher. The third-party license below applies to the incorporated HyperConnections implementation.

## Independent scripts

| Script | Analysis |
|---|---|
| `01_chemical_summary.py` | Chemical summaries and correlations. |
| `03_embedding_clusters.py` | Teacher embeddings and clustering. |
| `04_kernel_shap.py` | Six-descriptor Kernel SHAP. |
| `05_information_audit.py` | Information hierarchy and curve baselines. |
| `06_feature_selection.py` | Group deletion, compound deletion and reduced panels. |
| `07_train_time_query.py` | Teacher, decoder and controlled fine-tuning. |
| `08_train_descriptors.py` | Independent descriptor-reference training. |
| `09_temporal_attribution.py` | Chemical replacement and temporal prediction changes. |
| `10_baseline_models.py` | Descriptor and curve baselines. |
| `11_refit_internal_confirmation.py` | Internal-confirmation refit. |
| `12_tune_audit_baselines.py` | Inner-fold baseline tuning. |
| `13_shap_summary.py` | SHAP rankings and rank correlations. |
| `14_train_ablation.py` | Architecture ablation training. |
| `15_evaluate_time_query.py` | Held-out wine errors and descriptor-trajectory agreement. |

Each script is run separately. For example:

```bash
python code/01_chemical_summary.py --output-dir chemical_summary
python code/03_embedding_clusters.py --output-dir embeddings
python code/04_kernel_shap.py --output-dir shap
python code/09_temporal_attribution.py --output-dir temporal_attribution
```

Embedding clustering and descriptor SHAP use the repeat-0 fold-0 Astriformer teacher. The supplied checkpoint does not reproduce the manuscript's reported cluster memberships. SHAP uses four K-means groups, seed 3407, the representative nearest each centroid, up to 80 background rows and 300 coalition samples, and explains scaled descriptor outputs.

## Training and evaluation

Individual sensory records are not distributed. Full retraining and empirical prediction-error calculation require authorised sensory input outside this directory. Loading the supplied checkpoints and making predictions require no training records.

```bash
python code/07_train_time_query.py --repeat 0 --fold 0 --restricted-dir /path/to/input --output-dir /path/to/results --device cuda
```

The two supplied checkpoints support prediction and the embedding-based analyses. Complete cross-validation and architecture-ablation evaluation require training the corresponding models with authorised sensory input. For each repeat and fold, `07_train_time_query.py` exports a complete checkpoint under `time_query/development/repeatR_foldF/Time_Query_Astriformer.pt`.

```bash
python code/15_evaluate_time_query.py --restricted-dir /path/to/input --checkpoints-dir /path/to/results/time_query/development --output-dir /path/to/evaluation
python code/09_temporal_attribution.py --oof --restricted-dir /path/to/input --checkpoints-dir /path/to/results/time_query/development --output-dir /path/to/attribution
```

The evaluation script requires all 21 fold checkpoints. It also accepts a directory of files named `repeatR_foldF.pt`. Ablation training uses the teacher from the same output directory; fold 0 can use the supplied checkpoint directly. For other folds, train the matching fold first or supply `--teacher-checkpoint`.

The default temporal-attribution entry point applies chemical replacement to the supplied model. Its `--oof` mode uses only each fold's outer-test records, replaces each standardised compound with zero, and averages absolute residual-trajectory changes within wine, across repeats and across the 54 development wines. Stage summaries use 50 time points per interval, 5,000 wine-bootstrap resamples with seed 20260816, and Benjamini-Hochberg adjustment of the pairwise stage contrasts.

The input directory contains `retraining_dataset.npz` and `descriptors.csv`. The NPZ schema is read by `code/audit/data_e.py`. Descriptor CSV columns are `wine_id`, `panelist_index`, TI, Tm, Pt, Im, Tc and FI. Independent descriptor-reference training uses `descriptor_table.csv` with panelist and wine identifiers first, six targets next, followed by GC through KF.

The teacher is selected by scaled validation descriptor error. Decoder selection uses wine-macro validation curve RMSE. Controlled fine-tuning is accepted when curve error improves and descriptor macro R² decreases by no more than 0.01. Stage training exports a complete `Time_Query_Astriformer.pt` that can be loaded by the single-file interface. Epoch limits, optimisers, schedules and losses are in the training scripts; seeds and wine assignments are in `code/configs`.

Direct-model tuning evaluates the 30 supplied candidates on five inner wine folds. Reduced-panel selection uses inner-fold forward inclusion and refinement with a one-standard-error rule. Bootstrap inference uses wines as units. Other models are provided as training and analysis code; trained parameter files are limited to Time Query Astriformer.

## Third-party license

MIT License

Copyright (c) 2024 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
