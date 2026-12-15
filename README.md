# Does abstention protect the worst group?

Selective prediction for dermoscopic melanoma classification under artifact shortcuts (course project, computer vision).

**Question.** A melanoma classifier trained on images where an imaging artifact (dark corners, hair) is correlated
with the diagnosis learns the artifact as a shortcut. If the model abstains on its least-confident images, does
that protect the *worst* artifact × class group (where the artifact contradicts the diagnosis) as much as it
improves the *average*? Does artifact-aware training (GroupDRO, counterfactual artifact insertion) change this?

**Input / output.** A dermoscopic image → melanoma or benign, plus a confidence score; the system answers only
when the confidence clears a threshold chosen on validation data, otherwise it abstains (refers the case).

## Main results (ResNet-50, trained at artifact–label correlation 0.9, test on unseen lesions, mean of 3 seeds)

| | Dark corners | Hair |
|---|---|---|
| ERM worst group, accuracy | benign *with* dark corners: 44% (69% at correlation 0) | melanoma *without* hair: 51% |
| Abstention at 80% coverage (MSP): mean-group gain | +4.8 pp | +3.7 pp |
| … worst-group gain | +1.2 pp [−1.2, 3.6] | −2.1 pp [−7.9, 3.0] |
| Gap (mean − worst), 95% lesion-bootstrap CI | 3.6 pp [1.2, 6.0] | 5.8 pp [1.9, 10.3] |
| Worst-group AURC, ERM → GroupDRO (MSP) | 0.399 → 0.272 (−32%) | 0.538 → 0.185 (−66%) |
| Worst-group AURC, ERM → artifact insertion (MSP) | 0.399 → 0.504 (+27%, worse) | 0.538 → 0.353 (−34%) |

Shortcut errors are made with high confidence, so confidence-based abstention removes few of them: the worst
group gains little or even loses. GroupDRO lowers worst-group risk at every coverage; insertion helps for hair
but not for dark corners. Full tables (all four confidence scores, both correlation levels):
[`results/tables.md`](results/tables.md); figures in [`results/figures`](results/figures).

![group curves](results/figures/fig_group_curves_bias09.png)
![demo](results/figures/demo_dark_corner.png)

## Setup

Python 3.12, one CUDA GPU (8 GB is enough; tested on an RTX 3070 Ti).

```
python -m venv venv
venv\Scripts\activate              (Linux/macOS: source venv/bin/activate)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m trapsel.prepare --download
```

`prepare --download` fetches HAM10000 from Harvard Dataverse (doi:10.7910/DVN/DBW86T, ~2.7 GB) and the inferred
artifact labels `isic_inferred_wocarcinoma.csv` from
[alceubissoto/artifact-generalization-skin](https://github.com/alceubissoto/artifact-generalization-skin), then
writes `data/`. Already downloaded? `python -m trapsel.prepare --ham-zips <part1.zip> <part2.zip> --ham-meta
<HAM10000_metadata.csv> --labels <isic_inferred_wocarcinoma.csv>`, or point the `DERM_DATA` variable to a folder
with the same layout.

## Reproduce

| Step | Command | Output | Time |
|---|---|---|---|
| Leakage checks | `python -m tests.test_data` | 4 × ok | seconds |
| Train all 36 runs | `python -m trapsel.train` | `results/runs/*.npz, *.json` (resumable) | ~1.7 h on RTX 3070 Ti |
| Evaluate | `python -m trapsel.evaluate` | `results/summary.json`, `tables.md`, `figures/` | ~2 min, CPU |
| Demo figure | `python -m trapsel.demo` | `results/figures/demo_*.png` | ~1 min |
| Demo, one image | `python -m trapsel.demo --image <file.jpg> --artifact dark_corner --arm erm` | answer or abstain | seconds |

The predictions of all 36 runs are committed (`results/runs/*.npz`, 2 MB), so `evaluate` reproduces every table and
figure without a GPU. Model weights are not committed (47 MB each); `train` writes the seed-0 weights that the
single-image demo uses.

## Code

```
trapsel/data.py      metadata + labels, lesion-grouped pools (60/10/30), trap-set builder
trapsel/train.py     2 artifacts x 2 correlation levels x 3 arms x 3 seeds; logits + MC-dropout probabilities
trapsel/evaluate.py  group-wise selective metrics, AURC, lesion bootstrap, hypothesis verdicts
trapsel/figures.py   figures
trapsel/demo.py      abstention demo
trapsel/prepare.py   data download and preparation
tests/test_data.py   no lesion in two pools; trap sets have the exact group counts and come from one pool
```

## Protocol and key settings

- **Task:** melanoma vs benign (nv, bkl, df, vasc); carcinomas (akiec, bcc) excluded, as in Bissoto et al. (2022).
  8,953 images, 6,853 lesions.
- **Artifact labels:** inferred probabilities of Bissoto et al. (2022); present if > 0.5. Groups: 0 benign/no
  artifact, 1 benign/artifact, 2 melanoma/no artifact, 3 melanoma/artifact.
- **Splits by lesion** (`lesion_id`), fixed seed: 60% train pool, 10% validation pool, 30% test pool
  (2,658 test images, 2,056 lesions). No lesion is in two pools.
- **Trap sets:** 300 melanoma + 1,200 benign training images. At correlation b, a share (0.5 + b/2) of
  melanomas and (0.5 − b/2) of benign images carry the artifact; b = 0 is the no-shortcut ablation. A group smaller
  than its quota is used whole and topped up with repeats. Validation trap set: 60 + 240 at the same b, shared by
  all seeds. Test: the whole test pool, all four groups.
- **Model:** ResNet-50 (timm, ImageNet weights), 224 px crops of the 256 px frame, AdamW (lr 2e-4, weight decay
  1e-4), one-cycle schedule, 6 epochs, batch 64, fp16, dropout 0.2 before the classifier. Same budget for every arm.
- **Arms:** ERM with class weights (baseline); online GroupDRO over the four groups (η = 0.1); artifact
  insertion (synthetic vignette or hair drawn on a random half of training images, independent of the label).
- **Confidence scores:** max softmax (MSP), energy (logsumexp), MC dropout (20 head samples), deep ensemble of the
  3 seeds.
- **Abstention:** threshold that keeps 80% of the validation trap set; realised test coverage is reported.
- **Metrics:** accuracy per group before and after abstention, mean and worst group (pp); AURC and worst-group AURC
  (max over groups of the AURC inside each group); melanoma AUROC. 95% intervals from 1,000 lesion-level bootstrap
  resamples of the test pool (seed means held fixed).

## Limitations

HAM10000 only (no external test set); inferred, noisy artifact labels that could not be checked against manual
labels (the manual set shares no images with HAM10000); two artifacts and two correlation levels; short training
(6 epochs); MC dropout acts on the classifier head only and behaves like MSP; synthetic hair is denser than real hair.

## Credits

- HAM10000: Tschandl, Rosendahl, Kittler, *Sci. Data* 5, 180161 (2018), CC BY-NC 4.0. Example images in the figures
  are from this dataset.
- Artifact labels and the trap-set idea: Bissoto, Barata, Valle, Avila, *Artifact-Based Domain Generalization of
  Skin Lesion Models*, ECCV Workshops 2022.
- GroupDRO: Sagawa et al., ICLR 2020. Selective classification and risk–coverage: Geifman & El-Yaniv, NeurIPS 2017.
  Energy score: Liu et al., NeurIPS 2020. MC dropout: Gal & Ghahramani, ICML 2016. Deep ensembles:
  Lakshminarayanan et al., NeurIPS 2017.
- ResNet-50 ImageNet weights via timm (Wightman).
- AI assistance: code and text were drafted with Claude (Anthropic) and reviewed, run and checked by the team.
