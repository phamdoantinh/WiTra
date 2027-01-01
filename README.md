# WiTra: A Compact Transformer for Hierarchical WiFi Indoor Localization

WiTra jointly predicts building, floor and 2D coordinates from a WiFi RSSI
fingerprint. Only the access points (APs) detected in a scan become tokens, so
the arithmetic cost follows the scan and not the AP vocabulary of the site.
Three task-specific readout tokens pass through the shared Transformer encoder
with them, and the predicted floor probabilities condition an expectation-based
coordinate decoder. Uncertainty weighting balances the task losses. During
training, the token of each detected AP is removed with probability 0.30.

This repository contains the code for the revised manuscript submitted to
*Results in Engineering*: data preparation, the model, training, evaluation and
all configurations reported in the paper.

![WiTra architecture](assets/witra_architecture.png)

## Repository layout

```text
src/
  run.py                  command-line entry point (train / evaluate / aggregate)
  trainer.py              training, validation-selected evaluation, aggregation
  configs.py              configurations of the ablation study (labels of the paper)
  sparse_tokens.py        variable-length input with detected APs only
  uncertainty_weighting.py LibMTL uncertainty weighting and PCGrad (bundled, MIT license)
  prepare_data.py         splits, training-fitted preprocessing, TUT augmentation, detected-AP masks
  model/witra.py          embedding, encoder, task heads
  dataprocess/            RSSI normalization and dataset readers
  scripts/                setup, data preparation and run launchers
```

## Setup

Python 3.12 with PyTorch 2.8 (CUDA). BF16 training needs a GPU with BF16 support.

```bash
bash src/scripts/setup.sh                       # creates src/.venv
export WITRA_PYTHON="$PWD/src/.venv/bin/python"  # or the python of an existing environment
export WITRA_DEVICE=cuda:0
```

## Data

Raw datasets are not redistributed. Download UJIIndoorLoc, UTSIndoorLoc and
Tampere (TUT2017) and arrange them as:

```text
indoorloc/
  uji_data/raw/{trainingData.csv,validationData.csv}
  UTSIndoorLoc-dataset/uts_data/raw/{UTS_training.csv,UTS_test.csv}
  tampere_data/raw/{Training_rss.csv,Training_coordinates.csv,Test_rss.csv,Test_coordinates.csv}
```

Prepare each dataset once; all training seeds share these partitions:

```bash
export WITRA_DATA_ROOT=/absolute/path/to/indoorloc
export WITRA_PREPARED_ROOT="$PWD/prepared"
bash src/scripts/prepare_data.sh uji
bash src/scripts/prepare_data.sh uts
bash src/scripts/prepare_data.sh tampere
```

The official UJIIndoorLoc validation file is the test set. Internal validation
is fold 0 of a five-fold stratified group split of the official training data
(split seed 42; identical fingerprints stay in one fold). AP filtering,
coordinate bounds and the mean-centred RSSI transform are fitted on the
internal training partition. For TUT, KNN augmentation (k = 5, eight samples
per fingerprint) is applied to the internal training partition only. `detected`
marks the APs with a reading in the raw fingerprint; a synthetic TUT sample
takes the union of its two parents.

With `--full-train`, `prepare_data.py` keeps every official training sample for
training and fits the preprocessing to all of them. No validation partition
remains, so `run.py` keeps the weights of the last epoch.

## Reproducing the paper

`run.py` defaults to the paper's settings: depth 2, width 160, FFN ratio 1,
eight heads, 100 bins per axis, AdamW (weight decay 0.01), cosine schedule to
zero, 300 epochs, BF16 with SDPA, learning rate 8e-4 / 1e-4 / 1e-4 and batch
size 32 / 32 / 16 for UJIIndoorLoc / UTS / TUT.

```bash
export WITRA_RUNS="$PWD/runs"
bash src/scripts/run.sh train uji 42            # dataset, seed [width]
bash src/scripts/run.sh test  uji 42
bash src/scripts/run.sh train uts 43 40         # embedding width 40
bash src/scripts/run.sh train uts 42 160 D      # configuration D of the paper
bash src/scripts/run.sh test  uts 42 160 D
```

Repeat for seeds 42, 43 and 44 and for `uji`, `uts` and `tampere`. Widths are
160, 64 and 40. The last argument selects a configuration of the paper:

| Name | Label in the paper | Difference from WiTra |
|---|---|---|
| `WiTra` | A | none (default) |
| `B` | B | one token for each retained AP, detected or not; masked APs are set to zero in training |
| `C` | C | masked APs keep a token with value zero in training |
| `D` | D | equal loss weights |
| `E` | E | one shared readout token |
| `F` | F | no coordinate-loss gradient through the floor input |
| `G` | G | constant floor input 1/F |
| `H` | H | equal loss weights and one shared readout token |
| `I` | I | baseline: equal loss weights, one shared readout token, no floor input |
| `J` | J | I with uncertainty weighting |
| `K` | K | I with the constant floor input |
| `B_PCGRAD` | PCGrad | B with PCGrad on the encoder and the floor head |

The rows "WiTra (full training)" of the comparison tables use all official
training samples:

```bash
cd src
python prepare_data.py --dataset tampere --data-root "$WITRA_DATA_ROOT" \
  --output-dir "$WITRA_PREPARED_ROOT/tampere_full" --full-train
python run.py train --prepared "$WITRA_PREPARED_ROOT/tampere_full" \
  --output-root "$WITRA_RUNS/full" --config WiTra --seed 42
python run.py evaluate --run-dir "$WITRA_RUNS/full/tampere/WiTra/seed_42"
```

Mean and sample standard deviation across seeds:

```bash
cd src
python run.py aggregate --output-root "$WITRA_RUNS/d160" \
  --config WiTra --datasets uji uts tampere --seeds 42 43 44 --output "$WITRA_RUNS/d160/WiTra.json"
```

## Outputs

```text
runs/d160/uji/WiTra/seed_42/
  manifest.json     configuration, software, data and source hashes, selected epoch
  history.json      per-epoch training losses and validation metrics
  best.pt           validation-selected checkpoint (last epoch with --full-train)
  metrics.json      test metrics (after evaluate)
  predictions.csv   per-sample predictions and errors (after evaluate)
```

Mean 2D error is the Euclidean distance between predicted and true horizontal
coordinates in metres. Runs are never overwritten. Evaluation verifies that the
current source files match the hashes recorded at training time; evaluate a run
with the code revision that trained it.

## License

The bundled LibMTL files keep their MIT license (`src/LibMTL/LICENSE`).
