# SAiDL Summer Assignment 2026

Code for the SAiDL summer assignment, in two parts: transformer architecture experiments built from scratch in
PyTorch (`core_ml/`), and mechanistic interpretability of DistilGPT-2 with sparse autoencoders (SAEs)
(`mechanistic_interpretability/`), including a study of how weight quantisation changes the features an SAE finds.

## Repository layout

| Path | What it contains |
|---|---|
| `core_ml/models/` | Transformer blocks, feed-forward layers, and pluggable attention and positional-encoding modules |
| `core_ml/models/attention/` | Vanilla, GQA, ReLU, sliding-window, sparse and Performer attention |
| `core_ml/models/positional/` | Sinusoidal, RoPE, ALiBi and relative-bias positional encodings |
| `core_ml/train/` | Dataset, training loop and trainer |
| `core_ml/configs/` | Hydra configs for attention, positional encoding, model and training choices |
| `mechanistic_interpretability/models/` | Sparse autoencoder (`sae.py`), activation hooks (`hooks.py`) and a quantiser (`quantizer.py`) |
| `mechanistic_interpretability/pipeline/` | Activation extraction, SAE training and quantisation scripts |
| `mechanistic_interpretability/train/` | SAE trainer and utilities |
| `mechanistic_interpretability/analysis/` | Clustering, spectral analysis, neuron analysis and visualisation |
| `mechanistic_interpretability/study/` | The weight-quantisation study (see below) |
| `mechanistic_interpretability/configs/` | Hydra configs for data, model, quantisation, SAE and training |
| `tests/` | Unit tests for the quantisation study |

## Setup

```bash
pip install -r requirements.txt
```

The study runs on CPU. The Hydra configs under `mechanistic_interpretability/configs/` default to CUDA for the
main pipeline.

## Weight-quantisation study

The study asks how much 8, 6, 4, 3 and 2-bit weight quantisation of DistilGPT-2 changes its layer-3 residual
stream, as seen through a fixed Top-k SAE trained on that stream. It also tests whether restoring the most-damaged
SAE features recovers the lost behaviour.

Run the whole study end to end:

```bash
python -m mechanistic_interpretability.study.run_study --out results/quant_study
```

The run is cached under `<out>/cache`, so an interrupted run resumes where it stopped. The stages are:

1. Document-disjoint train and evaluation token splits from OpenWebText.
2. Layer-3 activations for SAE training.
3. Top-k SAE training with held-out evaluation.
4. Representation sweep: bit width and scaling granularity (per-channel and per-tensor), with a fixed SAE.
5. Behaviour sweep: perplexity and next-token KL, quantising blocks 0–2 only or all blocks.
6. Feature repair: restoring the most-damaged SAE features, against random and high-magnitude controls.
7. `results.json`, figures and `report.md` under the output folder.

Main options (all have defaults): `--bits`, `--per-tensor-bits`, `--repair-bits`, `--repair-sizes`, `--train-tokens`,
`--sae-steps`, `--random-seeds`, `--threads`, `--seed`. Run with `--help` for the full list.

## Tests

```bash
python -m pytest
```

The tests cover the weight quantiser, the metrics and the data and activation helpers. The SAE training, analysis
and end-to-end runner do not have unit tests yet.

## Status

- The quantisation study code is written and was checked with a small smoke run. The full run and its written
  report are not in the repository yet, so no final results are reported here.
- `core_ml/` contains the attention and positional-encoding modules, the training code and a benchmark script. Its
  experiment notebooks (`Experiments_core_ml.ipynb`, `experiments_runner.ipynb`, `extrapolation_and_hybrid.ipynb`) are in `core_ml/`.
