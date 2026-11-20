---
library_name: pytorch
pipeline_tag: image-classification
tags:
  - laser-induced-damage
  - paired-images
  - optical-surfaces
  - convnext
---

# ConvNeXt-Base for laser-induced damage detection

This model classifies paired grayscale surface images acquired before and after laser exposure. It returns one binary damage probability. The positive class includes clear damage and microscope-confirmed discoloration; the negative class is no damage.

The model is intended as an operator aid. It does not replace microscopy, locate damage, estimate the physical damage threshold, or directly control laser operation.

## Files

- `convnext_base_ema.pt`: final exponential-moving-average checkpoint.
- `config.json`: locked preprocessing, calibration, and threshold settings.
- `SHA256SUMS`: checkpoint integrity digest.

Training and inference code, compact result tables, and example image pairs are maintained in the [GitHub code repository](https://github.com/yildirimozew/paired-lidt-damage-detection).

## Input representation

The code constructs a signed After-minus-Before intensity difference. The difference is scaled using its valid-pixel 99th percentile with a minimum scale of 16 grayscale levels. Positive, negative, and absolute changes form three channels, followed by fixed ImageNet normalization.

Images no larger than 224 by 224 pixels retain their native scale and are centered on a black canvas. Larger images are reduced with their aspect ratio preserved. No exposure correction, gain correction, histogram matching, or registration is applied.

## Model and decision rule

- Architecture: ImageNet-pretrained ConvNeXt-Base
- Output: two logits for `no_damage` and `damage`
- Temperature: `2.0812259182154498`
- Damage threshold: `0.7789226283033103`
- Training epochs: `22`
- Augmentation: none

## Data

The model was fitted on 1,161 labeled pairs from 26 acquisition sessions:

- 598 clear-damage pairs;
- 153 discoloration pairs;
- 410 no-damage pairs.

The [GitHub data release](https://github.com/yildirimozew/paired-lidt-damage-detection/releases/tag/paper-data-v1) provides all 1,161 development pairs, 203 independent evaluation pairs, and frozen predictions. The code repository also includes three example pairs with corresponding microscope images. Downloads do not require a login.

## Evaluation

On a separately collected 203-pair evaluation set, the model achieved:

| Metric | Value |
|---|---:|
| Accuracy | 0.828 |
| AUROC | 0.857 |
| Combined damage recall | 0.720 |
| Clear-damage recall | 0.865 |
| Discoloration recall | 0.308 |
| Specificity | 0.932 |

The evaluation set was not used for model fitting, probability calibration, or threshold selection.

## Loading

Install the inference package from the code repository:

```bash
git clone https://github.com/yildirimozew/paired-lidt-damage-detection.git
cd paired-lidt-damage-detection
pip install -e .
```

Then download the checkpoint and predict from a Before/After pair:

```python
from huggingface_hub import hf_hub_download
from lidt_detection import DamagePredictor

checkpoint = hf_hub_download(
    repo_id="yildirimozew2/lidt-convnext-base",
    filename="convnext_base_ema.pt",
)
predictor = DamagePredictor(checkpoint)
result = predictor.predict_pair("before.png", "after.png")
print(result)
```

## Limitations

- Discoloration is substantially harder to detect than clear damage.
- The data cover a limited set of optics and acquisition conditions.
- Calibration can change under new imaging conditions.
- Inputs outside the documented acquisition protocol require validation.
