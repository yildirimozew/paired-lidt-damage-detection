# Data

The [paper-data-v1 release](https://github.com/yildirimozew/paired-lidt-damage-detection/releases/tag/paper-data-v1) contains the camera images and frozen predictions used in the study.

| Dataset | Sessions | Clear damage | Discoloration | No damage | Pairs |
|---|---:|---:|---:|---:|---:|
| Development | 26 | 598 | 153 | 410 | 1,161 |
| Independent evaluation | 3 | 74 | 26 | 103 | 203 |

Each pair contains a Before and an After image. The binary label is `damage` for clear damage or discoloration, and `no_damage` otherwise. Microscope morphology is retained for reporting but is not a model input.

## Download

```bash
python scripts/download_data.py --predictions
```

Downloads are checked against the archive hashes in `data/assets.json` and the image hashes in the manifests. Images preserve the original experiment bytes. The two datasets share no identical image hashes.

## Manifests and folds

- `data/development.csv` and `data/independent_evaluation.csv`: pair identifiers, sessions, labels, morphology, relative image paths, and checksums.
- `data/outer_folds.csv`: the five predefined development folds.
- `data/inner_folds.csv`: calibration folds within each outer training split.

Image paths are relative to the manifest directory. Use the supplied folds to reproduce the reported comparisons. The independent evaluation set is not used for training, model selection, calibration, or threshold selection.

## Examples and predictions

`examples/` contains one clear-damage, one discoloration, and one no-damage pair, with corresponding microscope images. Microscope images are not model inputs.

The optional prediction archive contains corrected neural and baseline predictions, ConvNeXt-Base inner calibration logits, and predictions for the independent evaluation set. Original prediction files use the internal morphology labels `CD`, `DIS`, and `NO`.

