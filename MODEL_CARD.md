# ConvNeXt-Base laser-induced damage classifier

## Intended use

The model provides an advisory binary assessment of whether a paired Before/After surface image shows laser-induced damage. It is intended to support an operator and does not replace microscopy or an established safety procedure.

## Input

- Two corresponding 8-bit grayscale images.
- Images are kept at native scale when they fit within 224 by 224 pixels.
- Larger images are reduced with their aspect ratio preserved.
- Smaller images are centered on a black 224 by 224 canvas.
- No exposure correction, gain correction, or histogram matching is applied.

The signed After-minus-Before intensity difference is scaled by its valid-pixel 99th percentile with a minimum scale of 16 grayscale levels. Positive, negative, and absolute changes form the three model channels.

## Output

The two model logits are divided by temperature `2.0812259182154498` and converted to a damage probability. Probability at or above `0.7789226283033103` is classified as `damage`.

## Training data

The final model was trained on 1,161 labelled image pairs from 26 acquisition sessions:

- 598 clear-damage pairs;
- 153 discoloration pairs;
- 410 no-damage pairs.

The model was initialized from ImageNet-1K weights and trained for 22 epochs. Batches balanced the binary classes and sampled acquisition sessions uniformly within each class. Discoloration was included at its observed frequency and was not separately oversampled.

## Reported evaluation

Development evaluation uses five fixed outer folds and two independent inner calibration folds inside each outer training split. Across three runs, mean utility is 0.827, accuracy 0.827, AUROC 0.879, damage recall 0.826, and specificity 0.829. These are development/model-selection results, not an independent evaluation of the entire architecture-selection process.

The independent evaluation set contains 203 pairs: 74 clear damage, 26 discoloration, and 103 no damage. The final checkpoint, temperature, threshold, and independent predictions did not change during the correction to development calibration.

On the independent evaluation set, the model achieved accuracy `0.828`, AUROC `0.857`, combined damage recall `0.720`, clear-damage recall `0.865`, discoloration recall `0.308`, and specificity `0.932`.

## Limitations

- Discoloration is substantially harder to detect than clear damage.
- The data represent a limited set of optics and acquisition conditions.
- Probability calibration can change under new imaging conditions.
- The classifier does not locate damage or estimate the physical damage threshold.
- Inputs outside the documented acquisition and preprocessing protocol require validation.
- Wilson intervals do not account for dependence within sessions. Three independent evaluation sessions are insufficient to estimate variability on future sessions reliably.

## Access

Model weights and dataset downloads are linked from README.md.

