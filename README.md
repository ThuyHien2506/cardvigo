# CardViGo: Cardinality-aware emotion detection on ViGoEmotions

Current status: M0 baseline plus experimental M1/M2/M3 variants. Results and
the reproduction protocol are summarized in [docs/results.md](docs/results.md)
and [docs/reproduction_plan.md](docs/reproduction_plan.md).

## Data (not included, license forbids redistribution)
ViGoEmotions is gated: request access and accept the terms at
https://huggingface.co/datasets/uitnlp/vigoemotions. Use only an authorized copy
of the CSV splits; the dataset is not included or redistributed here.

## Environment
    pip install -r requirements.txt     # plus a CUDA build of torch for GPU training

## Run M0 in Google Colab
Open [notebooks/M0.ipynb](notebooks/M0.ipynb), select a GPU runtime, and run the
cells in order. Upload your authorized `train.csv`, `val.csv`, and `test.csv`
at the first prompt. At the second prompt, upload `patterns.json` and
`teencode4.txt` from the [Colab input bundle](notebooks/cardvigo-colab-inputs.zip).
Edit the configuration cell in the notebook to change the M0 settings.
The notebook uses the same training pipeline as the M2 notebooks and downloads
the run report and the `best.pt` checkpoint for M4. The notebook and input
bundles contain code and configuration files only.

## Run M0 (from this folder)
    python -m src.train --config configs/m0.yaml --seed 42      # trains, saves probs, evaluates
    python -m src.evaluate --run results/m0/seed42 --config configs/m0.yaml
    # quick smoke test: --epochs 1 --max_samples 64 --out results/smoke

Pause / resume (e.g. laptop battery, Colab disconnects): a full training state `last.pt` is written
atomically after every epoch.
    python -m src.train --config configs/m0.yaml --seed 42 --stop_after 4   # pause cleanly after epoch 4
    python -m src.train --config configs/m0.yaml --seed 42 --resume         # continue (same seed/epochs required)
Also works after a crash or power loss: just rerun with `--resume`. Verified: a run paused after epoch 1 and
resumed gives bit-identical val/test probabilities to an uninterrupted run (CPU, tiny subset).

Outputs in `results/m0/seed<k>/`: `best.pt`, `val/test_probs.npy`, `run.json`, `eval.json`.
Test is scored once, from the checkpoint chosen by val macro-F1@0.5.

## Run M4 (two-stage)
M4 requires a trained M0 checkpoint. Train M0 first, then run the dedicated two-stage
trainer (do not use `src.train`, which trains the emotion model end-to-end):
    python -m src.twostage --config configs/m4.yaml --seed 42

## Attribution
Preprocessing (`src/preprocess.py`), `resources/*` and the model/training recipe follow the official
ViGoEmotions notebook `model/ViSoBERT.ipynb` (Hung et al., EACL 2026). Modified: regex precompiled + cache,
dynamic padding, seeding, AMP/gradient accumulation, `state_dict` checkpoints, decoders and metrics are new.
