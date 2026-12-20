# Phase 3 — interpretability, error analysis and artefact checks

Analysis plan, committed before any analysis was run:
[`configs/experiments/phase3_plan.yaml`](../../../configs/experiments/phase3_plan.yaml).
Tables: [`tables_phase3.md`](tables_phase3.md). Per-image and per-sample data: the CSV files in
this folder. Figures: [`docs/figures/phase3/`](../../figures/phase3/), adapted micrographs under
CC BY 3.0 US (attribution in each figure and in the folder's README).

Phase 3 is descriptive: no model was trained or tuned.

## How to read this report

- **What the maps show.** The maps show where in an image the model's evidence lies. They do not
  show why, and they are not mechanistic explanations.
- **Metallurgical readings are hypotheses.** Every metallurgical reading of a map below is marked
  as *hypothesis (to be validated by experts)*. None has been validated.
- **How to read the numbers.** mean ± std describes variability across images, folds or repeats;
  it is not a confidence interval.

## 1. What was explained, and the reproduction check

- **Model explained.** The E3 ResNet18 linear probe, out of fold: each image (repeat 0) is
  explained by the probe of the fold in which it was in validation. The five probes were refitted
  with their recorded C on one BLAS thread.
- **Reproduction check.** Before any map was used, the recomputed embeddings matched the cached
  ones (max difference 5.4e-7). The recomputed image probabilities matched the stored E3
  out-of-fold probabilities (max difference 2.7e-7), and every predicted class was identical.
- **Fine-tuned model.** E7 was explained with its own fold model, only on that fold's validation
  images.
- **Deployment model.** It was fitted on all images, so it was not used for explanations here.

## 2. Maps

- **CAM on `layer4`** (7×7 per 224 px patch). For a GAP + linear model, the class map
  `M_c = Σ_k w'_ck f_k + b'_c` decomposes the logit exactly: its spatial mean is the logit, and a
  unit test verifies this against scikit-learn's `decision_function`. The figures show the
  *discriminative* map `D_c = M_c − mean over classes of M_c'`:
  - red marks evidence for the class;
  - blue marks evidence against it.
- **Grad-CAM on `layer3`** (14×14 per patch). A complement at higher resolution. **It does not
  decompose the logit exactly**, unlike the `layer4` CAM, so read it as a qualitative indication.
- **Patch seams.** Maps are computed per patch and stitched over the 3×3 grid, averaging the
  overlaps. Seams at patch borders are visible in some figures; they come from processing patch
  by patch, not from the image.

### Sanity checks (per image, predicted class; 759 images)

| check | mean ± std | median | reading |
|---|---|---|---|
| Spearman(D, map with feature-permuted weights) | 0.125 ± 0.221 | 0.162 | low: the maps depend on the learned weights, not only on where activations are large |
| Spearman(D of top-1 class, D of top-2 class) | −0.108 ± 0.228 | −0.126 | class-specific: evidence for the two leading classes tends to sit in different places |
| Spearman(CAM `layer4` upsampled, Grad-CAM `layer3`), per patch | 0.189 ± 0.103 | 0.175 | weak agreement between layers: the two maps should not be read as interchangeable |

The randomisation correlation is low but not zero. All ResNet features are non-negative, so part
of the spatial structure (where the activations are large) survives any reweighting. The weak
agreement between `layer4` and `layer3` means that, beyond the exact `layer4` decomposition, the
finer spatial detail is uncertain.

### Committed figures (selection fixed by the plan)

| # | true class | selection | E3 prediction (p) |
|---|---|---|---|
| 01 | spheroidite | most confident correct | spheroidite (1.00) |
| 02 | spheroidite | most confident error | spheroidite+widmanstatten (0.88) |
| 03 | network | most confident correct | network (1.00) |
| 04 | network | least confident correct (no E3 error in repeat 0) | network (0.27) |
| 05 | spheroidite+widmanstatten | most confident correct | spheroidite+widmanstatten (0.99) |
| 06 | spheroidite+widmanstatten | most confident error | spheroidite (0.88) |
| 07 | pearlite | most confident correct | pearlite (1.00) |
| 08 | pearlite | most confident error | pearlite+spheroidite (0.81) |
| 09 | pearlite+spheroidite | most confident correct | pearlite+spheroidite (0.97) |
| 10 | pearlite+spheroidite | most confident error | spheroidite (0.96) |
| 11–12 | network (`uhcsdb-47`) | E7 errors with the highest E7 confidence | E3: network (0.61, 0.49); E7: pearlite+spheroidite (0.84 both) |

**Observations from the figures (descriptive).**
- **Spread of the evidence.** In most figures the positive evidence is spread over much of the
  usable area rather than on one small region. Neither map's mass concentrates on the image
  borders (section 4).
- **Figure 06.** The image is labelled `spheroidite+widmanstatten` and predicted `spheroidite`.
  The positive `layer4` evidence for `spheroidite` sits mostly around the small bright particles.
  The elongated features get little positive evidence, and the large dark region in the centre
  argues against it. *Hypothesis (to be validated by experts):* the probe weighs the particle
  population more than the elongated morphology, which would fit the frequent
  `spheroidite+widmanstatten → spheroidite` confusion.
- **Figures 11–12 (`uhcsdb-47`).** On the same 98x images, the E7 maps for
  `pearlite+spheroidite` are positive over most of the image. The E3 maps for `network` are more
  localised. *Hypothesis (to be validated by experts):* fine-tuning on random 224 px crops, without
  the scale context of low-magnification `network` images, may have made the model read these
  textures as a finer-scale microstructure. This is consistent with E9 (section 6), but not shown
  by it.

## 3. Error analysis

### By class

- **Mixed classes are confused with their components.** 80 % of the
  `spheroidite+widmanstatten` errors are predicted as `spheroidite`. 69 % of the
  `pearlite+spheroidite` errors go to `pearlite` or `spheroidite`. In E7 the shares are 72 % and
  65 %. Most errors are therefore between a mixed class and its own components, which is
  consistent with ambiguous or partial labels rather than with arbitrary confusions.
- **Recall by magnification** (E3, pooled per repeat):
  - `spheroidite+widmanstatten` is recognised mainly at 200–1000x (0.76), and much less at
    1000–3000x (0.44) and 3000–10000x (0.09, 11 images).
  - `pearlite+spheroidite` is weakest at 200–1000x (0.18, 15 images).
  - `spheroidite` drops to 0.73 at 200–1000x.
  - `network` (0.996 below 200x) and `pearlite` (≥ 0.95 above 3000x) are easy where they occur.
  - Several cells have very few images (for example `pearlite` at 200–1000x, 2 images); see the
    table.

### By sample

- **Samples are not single-class.** Only 6 of the 43 samples contain one label; most hold images
  of 2–5 classes (per-image labels). The tables therefore list every label of a sample.
- **Errors are concentrated but not dominated by one sample.** In E3 (300 errors over 3
  repeats), the worst sample accounts for 17 % of the errors, the worst 3 for 35 % and the worst 5
  for 45 %. Only one sample has an error rate ≥ 0.5: `uhcsdb-5`, at 0.67, mostly
  `pearlite+spheroidite` images predicted as `spheroidite`.
- **E7 spreads the hardness across more samples.** E7 has 132 errors over one repeat. 5 samples
  have an error rate ≥ 0.5 (`uhcsdb-5`, `-14`, `-15`, `-21`, `-41`).
- **`uhcsdb-47`** has 84 images: 45 pearlite, 33 network, 3 spheroidite+widmanstatten,
  2 spheroidite and 1 pearlite+spheroidite, at 32–63833x.
  - **E3:** error rate 0.05.
  - **E7:** error rate 0.20 in repeat 0. Its 11 misclassified `network` images account for most
    of E7's `network` errors (11 of 16). This explains most of the drop in `network` recall in E7
    (1.00 → 0.91).

## 4. Artefact and shortcut checks

- **SEM data bar and image borders, on average.** The positive CAM mass in each 10 % border band
  is close to the 0.10 expected for a uniform map: bottom 0.090 ± 0.028, top 0.081 ± 0.033, left
  0.082 ± 0.032, right 0.107 ± 0.034. On average there is no sign that the model draws evidence
  from the cropped data bar (bottom) or from the borders.
- **Individual images with non-microstructure content are a different story.** This finding is
  post hoc: the per-image thresholds below were not in the plan and were chosen after seeing
  figure 08.
  - In figure 08 (`pearlite` predicted as `pearlite+spheroidite`), the strongest positive evidence
    sits on a dark, blurred region at the right edge that does not look like microstructure.
  - 23 of 759 images (3 %) have ≥ 20 % of their positive CAM mass in a single border band. Their
    repeat-0 error rate is 0.39, against 0.13 for the rest.
  - At ≥ 25 % there are 6 images, and 5 of them are errors. The list is in
    [`posthoc_edge_concentrated_images.csv`](posthoc_edge_concentrated_images.csv).
  - I reviewed two of them. In `micrograph1640` (left band) the evidence sits on debris or fibres
    at the edge. In `micrograph231` (top band) it sits on what look like polishing scratches, and
    the image is predicted `spheroidite+widmanstatten`.

  *Hypothesis (to be validated by experts):* preparation artefacts and non-specimen regions
  (scratches, debris, specimen edges) can drive individual errors, and linear scratches may
  resemble the elongated features of `widmanstatten`. The numbers are small. They justify
  flagging such inputs (Phase 4 domain warnings), not a general claim.
- **Intensity shortcut.** A probe with the same protocol on per-image intensity statistics only
  (mean, std, 7 percentiles) reaches a five-class macro-F1 of 0.354 ± 0.052. That is below the
  magnification-only control (0.498 ± 0.066) and far below E3 (0.752 ± 0.079); with four classes
  it gives 0.322 vs 0.371 vs 0.707. Brightness and contrast alone do not explain the results.
- **Detector.** Accuracy is 0.857 for SE (674 images), 0.943 for BSE (53) and 0.99 for unknown
  (32). BSE and unknown images come mostly from easier classes and samples (BSE: 27 of its 53 are
  `network`). The gap is not evidence of a detector shortcut, and it cannot be separated from
  class composition with these numbers.
- **Low-texture patches.** In the lowest decile of intensity std, patch accuracy is 0.865 and the
  mean max-probability 0.875; the other patches give 0.806 and 0.877. The model is not more
  overconfident on flat patches.
- **Near duplicates across samples.** The pre-registered threshold (cosine ≥ 0.95 between
  per-image mean embeddings) flags 455 cross-sample pairs. It turns out to be uninformative for
  this embedding: the nearest neighbour of an image has a cosine of 0.949 ± 0.044 within its own
  sample and 0.929 ± 0.029 in another sample, because ResNet features are non-negative and
  similar textures give high cosines. I reviewed the 4 most similar pairs visually (cosine
  0.973–0.981): they are all different fields of view of low-magnification (46–118x) `network`
  micrographs, not duplicates. No duplicated image was found. With this embedding, the check
  cannot rule out partial overlaps between fields of view. A pixel-level check (for example
  perceptual hashing) would be needed for that.
- **Incidental observation.** One of those reviewed images (`micrograph728`) shows a dark
  vertical band and a dark smudge at its left edge, apparently from acquisition. It was not
  analysed further.

## 5. Limitations

- **Coarse maps.** The `layer4` maps have 7×7 cells per 224 px patch (32 px each).
- **Explanations are of the probe.** They concern the E3 probe (repeat 0 folds), not the
  deployment model fitted on all images; the two share the backbone and the procedure.
- **Selected examples.** The committed figures are fixed by a selection rule; they illustrate,
  they do not measure.
- **Small subsets.** Per-class × magnification recall and per-sample error rates rest on small
  counts.

## 6. Links to earlier results

- **E9.** The probe is sensitive to downscaling (×0.75: −0.033 ± 0.071 macro-F1, concentrated at
  200–1000x, where `spheroidite` and `pearlite+spheroidite` recall is already lowest). It is
  barely sensitive to upscaling (×1.25: −0.005 ± 0.040).
- **E7.** The `network` drop of the fine-tuned model is almost entirely `uhcsdb-47` (section 3).

## 7. Project owner's observations

> *(Reserved for the project owner's review: comments on the maps, the error analysis and the
> hypotheses above.)*
>
> -
