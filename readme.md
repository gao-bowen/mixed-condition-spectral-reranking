# Thirty-view mixed-condition training for spectral candidate reranking

Method code accompanying **Robust small-molecule identification from incomplete, degraded, and inconsistent spectra: multimodal mixed-condition training using simulated spectra**.

The package provides spectral transformations, staged view sampling, concatenation (Concat) and mixture-of-experts (MoE) fusion, candidate scoring, auxiliary losses, and ranking metrics. Four experiment configurations combine Concat/MoE with clean/mixed training. An executable example uses synthetic spectra and lightweight trainable encoders. The `results/` directory contains the study's benchmark summaries.

## Installation

Use Python 3.11 or newer. The package is tested with Python 3.14 and the dependency versions in `pyproject.toml`.

From this repository's root:

```bash
python -m pip install -e '.[dev]'
```

All runtime configuration uses Hydra YAML and `key=value` overrides. Configuration files are distributed inside the Python package, so commands also work from another directory after installation.

## Run the synthetic example

Run all four combinations on CPU:

```bash
for experiment in concat_clean concat_mixed moe_clean moe_mixed; do
  python -m spectral_robustness.train experiment="$experiment"
done
```

The example uses 48 training, 16 validation, and 16 test samples, 16 candidates per sample, 19 epochs, and four steps per epoch. It selects the checkpoint with the highest clean-view validation MRR and evaluates it on all 30 test views.

A short run that exercises both sampling stages:

```bash
python -m spectral_robustness.train experiment=moe_mixed run.epochs=2 run.warmup_epochs=1 run.steps_per_epoch=2
```

Use one GPU:

```bash
python -m spectral_robustness.train experiment=moe_mixed run.device=cuda
```

Use two GPU processes with the same global batch size:

```bash
torchrun --standalone --nproc-per-node=2 -m spectral_robustness.train experiment=moe_mixed run.device=cuda
```

CPU distributed execution uses the same command with `run.device=cpu`. The global batch size must be divisible by the number of processes. Sampling produces a single global batch and partitions it across ranks; evaluation assigns every sample to exactly one rank. Only the main process creates progress bars and writes outputs. MoE load balancing and masked losses use global statistics.

Evaluate a saved example checkpoint:

```bash
python -m spectral_robustness.train experiment=moe_mixed run.task=evaluate run.checkpoint=outputs/moe_mixed/best.pt run.output_dir=outputs/moe_mixed_evaluation
```

Each training run writes the following under `outputs/<fusion>_<strategy>/`:

| File | Contents |
|---|---|
| `best.pt` | Selected example model state and model/data settings |
| `training_history.csv` | Epoch loss, clean validation MRR, and learning rate |
| `config.json` | Resolved training configuration |
| `per_view_metrics.csv` | Test metrics for each of the 30 views |
| `summary.json` | View-equal averages, sample count, and experiment identity |

Use `run.output_dir` to keep separate runs. Generated outputs are excluded by `.gitignore`.

## Thirty-view protocol

The channel order is **IR, ¹H NMR, ¹³C NMR, MS/MS positive, MS/MS negative**. The two MS/MS channels form one modality for fixed missing-input conditions.

| Family | Views | Definition |
|---|---:|---|
| Clean | 1 | All five channels |
| Missing | 8 | Four single-modality and four leave-one-modality-out masks |
| Random dropout | 1 | Independent channel dropout with probability 0.25; empty masks are resampled |
| Noisy | 15 | One affected channel, three severity levels per channel |
| Conflict | 5 | One channel replaced by another molecule's corresponding spectrum |

`src/spectral_robustness/configs/protocol/thirty_views.yaml` is the authoritative source for masks, perturbation parameters, sampling weights, and method settings. View names are generated from that configuration.

**Perturbations operate on initially normalized spectra, before encoding.** IR uses intensity scaling, a linear baseline, Gaussian noise, and point dropout. NMR uses a common chemical shift for the dense spectrum and numeric peak coordinates, Gaussian broadening, scaling, and signal/annotation dropout; retained categories remain aligned with retained peaks. MS/MS uses independent per-peak mass jitter and log-normal scaling, peak dropout, intensity filtering, and stable mass sorting. If all MS/MS peaks are filtered, the strongest transformed peak is retained. Full severity values follow Supporting Information Table S4 and are stored in the YAML.

Conflict source types have probabilities 0.30 for shared formula, 0.25 for shared scaffold, 0.25 for high fingerprint Tanimoto similarity, 0.15 for similar functional groups, and 0.05 for random selection. Selection is uniform within up to eight candidates of the chosen type. If that type is unavailable, the first available type in this order is used. Donors must be different molecules in the same split; the other four channels retain the query's spectra.

`build_donor_pools` constructs pools from supplied metadata and binary features. Formula and scaffold pools are ranked by fingerprint Tanimoto; similarity pools use descending Tanimoto or functional-group Jaccard with positive overlap. Ties use molecule identity. Random pools use a seeded permutation. Existing ranked donor pools can also be passed directly to `apply_view`.

Views and donor assignments depend on the configured seed, sample identity, and view identity. They are shared across model comparisons and independent of DDP rank. Keep sample identifiers unique across splits. Source arrays are treated as read-only.

### Training schedule

Clean training always selects complete input. Mixed training uses the following bucket probabilities, with uniform sampling among the views within each bucket:

| Stage | Clean | Fixed missing | Random dropout | Noisy | Conflict |
|---|---:|---:|---:|---:|---:|
| Epochs 1–6 | 30% | 63⅓% | 6⅔% | 0% | 0% |
| Epochs 7–19 | 12% | 39% | 9% | 20% | 20% |

The low, medium, and high noisy buckets receive 8%, 7%, and 5% of all samples during the second stage. Integer YAML weights are normalized once when constructing sampling probabilities. Training identities are sampled with replacement.

The protocol records the study budget of 32 samples per global batch and 19,857 steps per epoch, giving 377,283 steps over 19 epochs. `run.steps_per_epoch` controls the executable synthetic example's budget. The learning-rate warmup is separate from the view-sampling warmup.

## Model and loss interfaces

`CandidateReranker` accepts a dict with the following tensors:

| Key | Shape | Meaning |
|---|---|---|
| `slot_embeddings` | `[B, 5, H]` | Encoded channel representations |
| `modality_mask` | `[B, 5]` | Boolean availability; at least one channel per query |
| `candidate_embeddings` | `[B, K, H]` | Candidate representations |

`compute_losses` additionally consumes:

| Key | Shape | Meaning |
|---|---|---|
| `candidate_is_valid` | `[B, K]` | Boolean mask excluding candidate padding |
| `target_candidate_index` | `[B]` | Correct candidate index, which must be valid |
| `targets.fingerprint` | `[B, 2048]` | Query molecule's binary fingerprint |
| `targets.functional_group` | `[B, 19]` | Query molecule's group labels |
| `targets.sample_conflict` | `[B]` | Whether any input has an incorrect molecular source |
| `targets.slot_conflict` | `[B, 5]` | Channel-level source mismatch |
| `targets.reliability` | `[B, 5]` | Present channel, correct source, and no added noise |

`H=256` in the method configuration. Concat masks unavailable embeddings before projection. MoE selects two of six experts; each expert performs gated pooling over available channels, and router weights combine expert outputs before layer normalization. A projected query scores candidates as `16 * dot(query, candidate) / sqrt(256)`.

Training combines candidate cross-entropy with fingerprint, functional-group, sample-conflict, channel-conflict, and reliability losses, each weighted by 0.2. MoE adds load balancing weighted by 0.01. Channel losses include only available channels. `compute_losses` returns component losses and their weighted `total`.

The synthetic data generator produces artificial spectra, molecular-group identifiers, candidate vectors, and supervision. Its example encoders combine dense or binned spectra with four peak statistics and train linear projections. NMR spectra use 10,000 bins throughout generation, perturbation, and encoding, spanning 12 ppm for ¹H and 240 ppm for ¹³C. The Table S4 broadening widths of 1, 2, and 4 bins correspond to 0.0012, 0.0024, and 0.0048 ppm for ¹H, and 0.024, 0.048, and 0.096 ppm for ¹³C. IR and binned MS/MS features use 64 bins in the example.

Example batches store `spectral_features` as a channel-name dict: each NMR tensor has shape `[B, 10004]`, and the other channel tensors have shape `[B, 68]`. Every channel is projected to the shared embedding dimension. To use other encoders, supply their channel and candidate embeddings through the interface above. The study uses ChemBERTa and DreaMS with the final two Transformer layers trainable, and local IR/NMR encoders trained from initialization.

## Evaluation and paper results

Ranking assigns `1 + number of valid candidates scoring strictly above the correct candidate`. Thus an exact tie receives its best rank. Metrics include MRR, R@1/5/10, and ECE using 15 equal-width confidence bins. Overall values equally weight all 30 views. `paired_bootstrap` accepts aligned contributions shaped `[models, samples, 30]` and jointly resamples sample identities after averaging views within each sample.

The paper evaluates 79,462 test samples with up to 128 hard candidates per sample. Its simulated spectra originate from [MSSD v3](https://doi.org/10.5281/zenodo.14770232).

| Model | MRR | R@1 (%) | R@5 (%) | R@10 (%) |
|---|---:|---:|---:|---:|
| Concat-clean | 0.9214 | 89.57 | 95.22 | 96.75 |
| Concat-mixed | 0.9738 | 95.99 | 99.17 | 99.62 |
| MoE-clean | 0.9203 | 89.50 | 95.06 | 96.59 |
| MoE-mixed | 0.9763 | 96.36 | 99.24 | 99.63 |

| Result file | Contents |
|---|---|
| `results/benchmark_summary.csv` | Overall and family summaries for the four fitted models |
| `results/benchmark_per_view.csv` | 120 model–view summaries |
| `results/benchmark_paired_effects.csv` | Training, fusion, and interaction estimates with reported paired bootstrap intervals |

CSV recall and ECE values are fractions; the table above displays recall percentages. These files contain aggregate study results. Synthetic runs write their own results to `outputs/` and label the data source as `synthetic`.

## Validation

```bash
python -m pytest
torchrun --standalone --nproc-per-node=2 tests/ddp_check.py
python -m black --check --workers 1 src tests
python -m isort --check-only src tests
```

Tests cover view construction, source pairing, annotation alignment, sampling probabilities and rank partitioning, both fusion architectures, loss gradients, padding, exact ties, calibration, paired resampling, and benchmark aggregation.

The distributed check compares losses and parameter gradients against a full batch, including unequal per-rank sample and available-channel counts.

## License

The source code in this repository is licensed under the GNU General Public License, version 3 only (GPL-3.0-only). See [LICENSE](LICENSE).
