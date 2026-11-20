# Machine Learning for Laser-Induced Damage Detection from Paired Surface Images

Code, datasets, results, and a trained ConvNeXt-Base model for detecting laser-induced damage from paired surface images.

We compare image-based methods for detecting laser-induced damage from camera images acquired before and after exposure. Damage includes clear damage and discoloration confirmed by microscopy. The selected ConvNeXt-Base uses positive, negative, and absolute components of the intensity difference.

## Data and model

- [Datasets and frozen predictions](https://github.com/yildirimozew/paired-lidt-damage-detection/releases/tag/paper-data-v1): 1,161 development pairs from 26 sessions and 203 independent evaluation pairs from three sessions.
- [Trained ConvNeXt-Base](https://huggingface.co/yildirimozew2/lidt-convnext-base): weights and fixed calibration settings.
- [Data documentation](DATA.md): labels, manifests, folds, and checksums.
- `results/`: evaluation tables and uncertainty estimates.

## Setup

Requires Python 3.10 or newer. Install the package and download the data and model:

```bash
git clone https://github.com/yildirimozew/paired-lidt-damage-detection.git
cd paired-lidt-damage-detection
pip install -e .
python scripts/download_data.py --predictions
hf download yildirimozew2/lidt-convnext-base convnext_base_ema.pt --local-dir checkpoints
```

Downloads do not require an account or login. Archive and image checksums are verified automatically.

## Inference

```bash
predict-lidt-pair \
  --before examples/clear_damage_01/before.png \
  --after examples/clear_damage_01/after.png \
  --checkpoint checkpoints/convnext_base_ema.pt
```

Returns the calibrated damage probability and binary decision. See [MODEL_CARD.md](MODEL_CARD.md) for model details and limitations.

## Training and evaluation

```bash
# Evaluate using the predefined session folds.
python scripts/run_grouped_evaluation.py --output outputs/grouped_convnext

# Refit on the complete development dataset.
python scripts/train_model.py --manifest data/development.csv --output outputs/final_model

# Evaluate the released model without adaptation.
python scripts/evaluate_independent.py \
  --checkpoint checkpoints/convnext_base_ema.pt \
  --output outputs/independent_predictions.csv
```

The evaluation uses the released outer assignments and loads inner assignments from `data/inner_folds.csv` by sample ID, rather than regenerating them. Each outer fold uses two inner folds for calibration and threshold selection. Annotation profiles are estimated from training images only. A newly trained model requires calibration from its own development predictions.

Use `--model variance`, `--model p99`, or `--model logistic` for the baselines. Training duration and random initialization are controlled with `--epochs` and `--scratch`. Full settings are in `configs/training_protocol.json`.

The compact implementation covers ConvNeXt-Base and the three baselines. Other architecture comparisons and design studies are documented by their source tables and archived predictions.

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff).

