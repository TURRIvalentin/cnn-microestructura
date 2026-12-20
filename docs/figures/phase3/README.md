# Phase 3 explanation figures

**Attribution.** All micrographs come from the *Ultrahigh Carbon Steel Micrographs* dataset
(UHCSDB), NIST handle [11256/940](http://hdl.handle.net/11256/940), licensed under
[CC BY 3.0 US](http://creativecommons.org/licenses/by/3.0/us/). Cite:

> B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm, *UHCSDB (UltraHigh
> Carbon Steel micrograph DataBase): tools for exploring large heterogeneous microstructure
> datasets*. Integrating Materials and Manufacturing Innovation, 6(2):197–205, 2017.
> doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0)

**Changes made (these are adaptations, not the original images).** The SEM data bar was cropped,
images were downscaled to 50 %, and class-activation overlays were added:
- the discriminative CAM from `layer4`, in red where the evidence supports the predicted class
  and in blue where it argues against it;
- Grad-CAM from `layer3`, in orange.

**How the figures were chosen.** The selection rule in `configs/experiments/phase3_plan.yaml` was
fixed before any figure was made:
- for each class, the most confident correct image and the most confident error (or the least
  confident correct image when the class has no error);
- the 2 `uhcsdb-47` network images that E7 misclassified with the highest confidence.

The exact list is in [`docs/results/phase3/figure_selection.csv`](../../results/phase3/figure_selection.csv).

**How to read them.** The maps show *where* in the image the model's evidence lies. They do not
explain *why*. Any metallurgical reading of a map is a hypothesis to be validated by experts. The
`layer4` CAM decomposes the logit exactly (its spatial mean is the logit difference). The `layer3`
Grad-CAM has higher resolution but does not match the logit exactly.
