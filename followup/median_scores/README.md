# Median-over-paraphrase cell scores

Eq. (3.3) of the manuscript defines the score of a cell as the median, over prompt
paraphrases and random seeds, of its probe-set scores. The original analysis code
(`crosslingual/code/zz_robust.py`, `zz_analyze.py`) pools all paraphrases and items of a
cell into one accuracy. This directory recomputes every analysis that depends on
paraphrased prompts with the median, as reported in the current manuscript
(`sec:protocol`, `sec:ex-pythia`, `supp:sec:ex-pythia`, `fig:pythia`). Decoding is
greedy, so every cell has one seed, and the median runs over the cell's one to three
paraphrases. Bootstrap units, seeds, thresholds, criteria and permutation tests are
unchanged.

The paraphrase-level score of a cell is the score of the original code restricted to
one paraphrase: accuracy for vertices and edges; for the joint two-cells of the
forgetting study, the minimum over the two override variants of the joint accuracy;
for the route two-cells of the grokking study, the share of items on which all route
tasks are correct; for the Pythia two-cells, the share of items whose two composition
paths are both correct. `median_models.py` implements these scores as drop-in
replacements of `zz_robust.ScoreModel` and `zz_robust.PublicScoreModel`.

## Results

| Study | Paraphrases per cell | Pooled versus median |
|---|---|---|
| Forgetting, six confirmation arms; continued-pretraining variant (X2) | two for vertices and edges, one for two-cells; equal item counts | Identical scores at every checkpoint, also on bootstrap replicates, so every reported number is unchanged. |
| Cross-lingual, eight arms | two per language (the main templates) | Scores differ by up to 0.125 where the two paraphrases have different item counts. The counts of `sec:ex-count` (97 changes of the cell count, 48 with unchanged Betti numbers: 30 increases and 18 decreases), the final cell counts 17–33 and the steps from which every arm keeps (1, 0) are identical. |
| Grokking, ten arms | two for edges and two-cells; vertices are always present | Route two-cell scores differ by up to 0.5, but the point estimates, bootstrap supports, robust criteria, birth steps and temporal p-values are identical (`comparison.txt`). |
| Pythia-1.4B, 55 checkpoints | three for edges, two for vertices and two-cells | Scores change; see below. |
| Explicit-operand study (E4); composition; seven-operator worlds | one prompt format | Not affected: one paraphrase, or scores of whole programs. |

Pythia-1.4B at 55 checkpoints, pooled → median:

| Quantity | Pooled | Median |
|---|---|---|
| Point-estimate exits; robust exits; preregistered hypothesis | 47; 0; not met | 49; 0; not met |
| Finite degree-zero bars at θ = 0.6, union zigzag / historical union | 8 / 5 | 10 / 5 |
| Bars found only by the zigzag; their bootstrap supports | 3; 0.67–0.71 | 5; 0.46–0.79 |
| Temporal test: observed endpoints, null median, p | 53.1, 167.1, 1/1001 | 60.6, 171.1, 1/1001 |
| Robust component merges at θ = 0.6 (support ≥ 0.95) | steps 7000, 8000, 9000, 19000, 22000 | steps 7000, 8000, 9000, 22000 |
| Degree-one classes | one transition class each at θ = 0.85 and 0.9 | one class at θ = 0.75 (death support 0.15); four transition classes at θ = 0.85 and five at θ = 0.9, supports 0.13–0.44 |

In the median version the five bars found only by the zigzag come from three string
conversions that put a word, a Caesar-shifted word or a reversed word into upper
case; their scores move between 0.53 and 0.72. The first 33 checkpoints give
30 point-estimate exits (pooled: 22) and no robust exit.

## Files

| File | Content |
|---|---|
| `median_models.py` | Median score models; `patch()` makes `zz_robust` use them. |
| `check_scores.py` | Pooled and median scores per run, computed directly from the evaluation rows and checked against `median_models.py`; differing capability complexes on the threshold grid and sweep; bootstrap replicates. |
| `rerun_robust.py` | `zz_robust.analyse_run` with median scores (same arguments as `zz_robust.py`). |
| `crosslingual_counts.py` | Cross-lingual cell and Betti counts of `sec:ex-count` from pooled and median trajectories. |
| `pythia_h0_bars.py` | Runs `paper_sec4/pythia_h0_bars.py` with median scores. |
| `pythia_details.py` | Cells that oscillate around θ = 0.6, the cells behind the zigzag-only bars, the date cells and the degree-one bars with their bootstrap supports. |
| `make_fig_pythia.py` | Figure `fig:pythia` from the median outputs, with `paper_scripts/make_figures.py`. |
| `compare_results.py` | Pooled versus median results for grokking and Pythia, against the pooled files already in the repository. |
| `run_all.py` | Runs all steps in order. |
| `outputs/` | All results: `score_check.txt`, `grokking_confirm_posthoc/`, `pythia_runs_55/`, `pythia_runs_33/`, `crosslingual/` and `crosslingual_counts.txt`, `pythia_h0_bars_55.json`, `pythia_numbers.tex` (macros of the supplement), `fig_pythia.pdf`, `pythia_details.txt`, `comparison.txt`. |

## Running

From the repository root, with the dependencies of `requirements.txt`:

```sh
python followup/median_scores/run_all.py            # about 2 hours on a 4-core CPU, mostly pythia_h0_bars.py
python followup/median_scores/run_all.py compare    # a single step
```

The evaluation files of all studies are in this repository; no model is run.
