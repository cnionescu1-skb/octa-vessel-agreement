# Retinal OCTA vessel agreement

Methods excerpt for *Retinal Neural and Microvascular Characteristics in Neuro-Otology:
A Comparative Oculomics Study with AI-Assisted Vessel Segmentation*.

Delia Maria Ormenișan, Karin Ursula Horváth, Cristian-Norbert Ionescu,
Andreea Elena Manescu and Angela Borda.

For research only. This is not a medical device. This repository implements the
binary-mask comparison step only. It cannot train a network or perform inference.
It contains no patient records, source images, real masks, trained models or credentials.

## Reproduce the synthetic checks

Use a fresh Python 3.13 virtual environment. Install the two direct dependencies
with `python -m pip install -r requirements.txt`. Run `python -m unittest -v`.
Run `python example.py` for one artificial vessel traced at different widths.
The example and tests construct small arrays in memory. These are not study results.

## Interpreting the outputs

`per_eye_summary(model, r1, r2, r3)` averages the three model–reader scores
and the three reader–reader scores separately for one eye and one layer.
It reports model area minus the mean reader area in percentage points.
It does not use a majority mask for these means. To summarise a layer across
eyes, average the eye-level scores for that layer with equal weight per eye.
This code does not reproduce the cohort statistics, group classifiers, network
training, annotation workflow or uncertainty estimates.

## Inputs and low-level functions

Use `compare(a, b)` with two aligned 2-D masks in {0, 1} or {0, 255}. No resizing,
thresholding, registration or intensity interpretation is performed. The caller must
verify laterality, orientation, alignment and slab. Empty inputs raise a ValueError.
The signed area difference is first minus second, relative to the full field in
percentage points. Dice and binary clDice are percentages, not fractions.
Skeletons are calculated with scikit-image on each binary mask separately.

`three_readers(model, r1, r2, r3)` returns reader pairs in order 12, 13, 23,
three model-reader results, and one model-vote comparison. The pixel vote requires
two readers and is not an independent ground truth. An empty vote returns None for
that comparison. Average within eye and slab first. Do not treat reader pairs as
independent observations or equate area fraction with clinical vessel density.

Reference: Shit et al., clDice, CVPR 2021, doi:10.1109/CVPR46437.2021.01629.
This implementation concerns the binary evaluation metric, not the training loss.
Software development included OpenAI Codex assistance.
