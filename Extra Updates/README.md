# Extra Updates - three advanced techniques + ablation study

This folder extends the existing NeuralProject **without changing any existing file**
(`src/`, `outputs/`, `data/`, the original notebook and README are untouched). All new results go to
`EXTRA_outputs/`. The Colab notebook is `notebooks/NeuralProject_Extra_Updates.ipynb`.

> **Status: written and reviewed statically only. Nothing here has been executed** - no training, no
> test, no download. Every component listed under "Needs runtime verification" has to be confirmed by
> the first Colab run.

## Research question

Do (1) semantic label encoding, (2) pairwise ranking learning and (3) AST structural features improve
hallucination **detection** (Task A) and **categorisation** (Task B) for the two strongest existing
models: **CodeT5-small (last 2 encoder blocks fine-tuned)** and **CodeBERT (last 4 layers fine-tuned)**?

## Files

| File | Purpose |
|---|---|
| `ast_features.py` | Tree-sitter parsing of `prompt + completion + suffix` for the 7 Delulu languages, 44-dimensional structural vector (36 features + 8 missing-value indicators), validated per-split cache, parse statistics, train-only standardisation |
| `semantic_labels.py` | Fixed category descriptions, sentence embeddings of them, `SemanticLabelScorer` (trainable projection + cosine scores), zero-shot cosine baseline |
| `pairwise_learning.py` | Pair construction from `pair_id`, leakage checks, margin ranking loss, pairwise accuracy |
| `extended_models.py` | The model (`ExtendedHead` / `ExtendedClassifier`), data loaders, training loop with resume, evaluation, individual classification reports + per-language metrics (`write_reports`, `regenerate_reports`), experiment registry |
| `run_ablations.py` | Command line: data check, preparation, one experiment at a time, ablation tables, the master report `extra_classification_report.md` and figures |

Reused from `src/` (imported, not copied): tokenisation and the input window, completion pooling,
layer freezing and its safety check (`verify_trainable_layers`), checkpoint helpers, metric functions,
bootstrap intervals, plotting.

## The experiments

| Id | Task | Backbone setup | Addition | Source |
|---|---|---|---|---|
| Id | Task | Backbone setup | Addition | Run files | Report stem (`EXTRA_outputs/metrics/`) |
|---|---|---|---|---|---|
| A1 | A | existing | none | `outputs/` (read-only): `codet5_small_finetuned_last2`, `codebert_finetuned_last4` | `taskA_<bb>_baseline` |
| A2 | A | new | pairwise ranking loss | `EXTRA_outputs/*/taskA_<backbone>/A2_<backbone>_*` | `taskA_<bb>_pairwise` |
| A3 | A | new | AST features | `.../A3_<backbone>_*` | `taskA_<bb>_ast` |
| A4 | A | new | pairwise + AST in ONE model | `.../A4_<backbone>_*` | `taskA_<bb>_pairwise_ast` |
| B1 | B | new | none (4-class neural baseline) | `EXTRA_outputs/*/taskB_<backbone>/B1_<backbone>_*` | `taskB_<bb>_baseline` |
| B2 | B | new | semantic label encoding | `.../B2_<backbone>_*` | `taskB_<bb>_semantic` |
| B3 | B | new | AST features | `.../B3_<backbone>_*` | `taskB_<bb>_ast` |
| B4 | B | new | semantic labels + AST in ONE model | `.../B4_<backbone>_*` | `taskB_<bb>_semantic_ast` |
| A1r | A | new (optional) | none - baseline re-run in the new pipeline | `.../A1r_<backbone>_*` | `taskA_<bb>_baseline_rerun` |
| B0 | B | none (optional) | zero-shot cosine baseline | `EXTRA_outputs/*/taskB_shared/B0_shared_*` | `taskB_shared_zero_shot_cosine` |

Backbone ids: `codet5_small`, `codebert`. In report names `<bb>` is `codet5` or `codebert`.

## Model

```text
input window (prompt tail | completion | suffix head)  -> pretrained encoder, last N layers trainable
  -> mean+max pooling over the completion tokens (2 x hidden)
  [-> concatenate  Linear(44 -> 64)-ReLU-Dropout of the AST vector]
  -> Dropout -> Linear(.,256) -> ReLU -> Dropout -> output
       Task A: Linear(256,1)                         logit            BCE  [+ lambda * margin ranking]
       Task B: Linear(256,4)                         4 scores         cross-entropy
               SemanticLabelScorer: Linear(256,384) -> cosine with 4 FIXED label embeddings x scale
```

* **Pairwise (A2, A4).** A training batch holds 8 pairs = 16 sequences (golden first, hallucinated second)
  that pass through the same encoder. `L = BCE + lambda * mean(max(0, margin + s_g - s_h))` on raw logits,
  `margin = 1.0`, `lambda = 1.0` (`EXTRA_CONFIG["pairwise"]`). Pairs come from `pair_id`, training split only;
  the run stops if a pair is incomplete or a `pair_id` appears in two splits.
* **Semantic labels (B2, B4).** The four given descriptions are embedded once with
  `sentence-transformers/all-MiniLM-L6-v2` (loaded through `transformers`, no new package). The code
  representation is mapped by a trainable layer `W` into that space and compared with the fixed embeddings
  by cosine similarity (learnable scale, initially 10); softmax + cross-entropy. `W` is needed because code
  features and sentence embeddings come from different encoders.
* **AST fusion (A3, A4, B3, B4).** `H_final = concat(H_code, projection(H_AST))`. The AST vector is built only
  from prompt, candidate completion and suffix (never from the golden completion of a hallucinated candidate).
  Exactly the seven Delulu languages are parsed (`DELULU_LANGUAGES`, the codes of the dataset's `language`
  column): `python` (tree-sitter-python), `typescript` (tree-sitter-typescript, its own TypeScript grammar),
  `go`, `rust`, `java`, `csharp` (tree-sitter-c-sharp) and `cpp` (tree-sitter-cpp). The dataset has no JavaScript,
  so no JavaScript grammar is used. All grammar node names live in `LANGUAGE_SPECS`, so adding a language later
  needs one entry there and one `lang_<name>` column.
  The 36 raw features fall into three groups:
  - parse quality (11): `parser_available`, the 7-language one-hot, `parse_ok`, whether an error node touches
    the completion, and the number of error nodes;
  - syntactic counts (15, exact): identifier references, variable / parameter / function / class declarations,
    calls, method calls, attribute accesses, call arguments, keyword arguments, imports, imported names, nodes, depth;
  - *heuristic* name-matching checks (10, approximate): unresolved and unseen identifiers, unresolved calls,
    unseen attribute / keyword names, argument-count mismatches, invalid keyword arguments, new imports. They are
    not a type checker.

  Some features can't be extracted reliably in some languages. Keyword arguments exist only in Python, the
  "unresolved" checks are skipped for C++ and C#, and so are C++ include names. Those values are stored as NaN.
  After standardisation they become 0 (the training mean), and 8 `missing_<feature>` indicators tell the network
  which values were missing. If a grammar fails to load, the example gets the same missing-value fallback with
  `parser_available = 0`. No example is ever dropped.
* **Combined models (A4, B4)** use both techniques inside one network and one loss; predictions are not averaged.

## Fairness rules used

* Same saved split (`data/processed/`), seed 42, positive class 1 = hallucinated, same input window.
* Same fine-tuning recipe as the original runs (`config.get_finetune_config`): encoder LR 2e-5 (CodeBERT) / 5e-5 (CodeT5),
  weight decay 0.01, warm-up 10%, effective batch 32 sequences, fp16 for CodeBERT and fp32 for CodeT5, only the final
  2 (CodeT5) / 4 (CodeBERT) encoder layers + head trainable - checked by `verify_trainable_layers`, which stops the run otherwise.
* **Checkpoint selection on validation loss only** (BCE for Task A, cross-entropy for Task B); the test split is
  predicted once, after selection, and never used for tuning. The pairwise loss is *not* used for selection, so
  A2-A4 are selected with the same criterion as A1.
* **Initialisation.** Backbone = the public pretrained weights, never a Task-A checkpoint. Task A: the head starts from
  the same Phase-4 head as the A1 baseline (for the fusion models the AST columns start at zero, so every Task A model
  begins as exactly the baseline function). Task B: new head, random initialisation, for all of B1-B4.
* The brand-new AST projection has learning rate 1e-3, the Task A head 1e-4 (as the original), the Task B head 1e-3
  (a new head, like the Phase-4 head); Task B trains up to 15 epochs (patience 4) because it has half as many examples.
  These are assumptions, documented in `EXTRA_CONFIG`; nothing was tuned.
* **A1 vs A2-A4:** A1 was produced by `src/finetuning.py`; A2-A4 use the new loop. Both use the same recipe, but batch
  composition (pairs) and implementation differ, so A1 and A2-A4 are not guaranteed to be bit-comparable. Run **A1r**
  (baseline inside the new pipeline) to measure that effect directly.

## How to run

Notebook: `notebooks/NeuralProject_Extra_Updates.ipynb` (recommended). Command line, from the project root:

```bash
pip install -q -r requirements.txt
pip install -q "tree-sitter>=0.23" tree-sitter-python tree-sitter-typescript \
    tree-sitter-go tree-sitter-rust tree-sitter-java tree-sitter-c-sharp tree-sitter-cpp

python "Extra Updates/run_ablations.py" --step verify-data
python "Extra Updates/run_ablations.py" --step prepare-ast
python "Extra Updates/run_ablations.py" --step prepare-semantic
python "Extra Updates/run_ablations.py" --experiment A2 --backbone codet5_small
python "Extra Updates/run_ablations.py" --experiment B1 B2 B3 B4 --backbone codebert
python "Extra Updates/run_ablations.py" --experiment A3 --backbone codebert --mode evaluate   # saved checkpoint only
python "Extra Updates/run_ablations.py" --experiment A4 --backbone codebert --mode check      # verify frozen layers only
python "Extra Updates/run_ablations.py" --step summary                 # reports + master report + figures
python "Extra Updates/run_ablations.py" --step summary --regenerate    # also rewrite existing reports
```

`--force` retrains. Finished runs are skipped; an interrupted run resumes after its last completed epoch
(`models/.../*_resume.pt`, deleted when training finishes). Resumed runs are not bit-identical to uninterrupted ones.

## Reports

* **Individual reports** are written for every experiment from its held-out **test** predictions. The best
  checkpoint is chosen on validation first; the test split is never used for selection. They are written in two
  places:
  - by `save_task_a_outputs` / `save_task_b_outputs` right after evaluation, which call `write_reports`;
  - by `--step summary`, which calls `regenerate_reports` and rebuilds the reports from the saved predictions
    without loading any model.

  A1 is read read-only from `outputs/metrics/predictions/`; its reports are written only to `EXTRA_outputs/`.
* **Task A** reports list the classes correct (0) and hallucinated (1), with precision, recall, F1, support,
  macro and weighted averages. They also give accuracy, ROC-AUC, PR-AUC, the F1 95% bootstrap interval, and
  pairwise accuracy from probabilities (comparable with A1) and from raw logits (new runs only).
* **Task B** reports always use the fixed order undefinedvariable, import, method, parameter. All four classes
  are shown even if they are never predicted (zero_division = 0). They give accuracy, macro P/R/F1, weighted F1,
  the confusion matrix and the macro-F1 interval. The model's internal label ids are unchanged
  (`config.CATEGORY_NAMES`); only the display order is fixed.
* **Per-language results** cover the 7 languages. Each language gets its sample count, the metrics above and its
  AST parse rates, taken from the current AST cache (n/a if `prepare-ast` was not run). Task B also gets
  per-class metrics inside each language. Results are flagged `reliable = False` when a language has fewer than
  30 test examples, or a class within a language has a support below 10.
* **The master report** `EXTRA_outputs/extra_classification_report.md` is rebuilt after every train / evaluate
  run and by `--step summary`. It has six sections: overview, Task A, Task B, AST parsing analysis, ablation
  comparison, and observations. Missing experiments are shown as **Pending**.
* After `prepare-ast`, run `--step summary --regenerate` once, so that reports written earlier also get the
  AST parse rates.

## Output layout (`EXTRA_outputs/`)

```text
extra_classification_report.md                         master report (generated)
models/task<A|B>_<backbone>/<id>_<backbone>_best.pt    trainable parameters only (CodeBERT last-4 ~115 MB!)
                                    _resume.pt         only while a run is unfinished
metrics/task<A|B>_<bb>_<slug>_classification_report.{txt,json}
metrics/task<A|B>_<bb>_<slug>_per_language.{csv,json}
metrics/taskB_<bb>_<slug>_per_class.csv, ..._per_language_per_class.csv
metrics/ablation_task{A,B}_summary.csv, ablation_deltas_task{A,B}.csv,
        ablation_per_language_task{A,B}.csv, ablation_per_language_deltas_task{A,B}.csv, data_verification.json
metrics/task<A|B>_<backbone>/<id>_<backbone>_{metrics,history,config}.json, _predictions_{validation,test}.csv
figures/task<A|B>_<backbone>/<id>_<backbone>_{loss_curve,confusion_matrix,roc_curve,pr_curve}.png   (ROC/PR: Task A)
figures/ablation_*.png, per_language_task{A,B}_<backbone>.png, ast_parse_statistics.png
features/ast_features_<split>.csv, ast_cache_info.json, ast_parse_stats.csv, ast_scaler_task{A,B}.json,
         label_embeddings.pt
logs/<id>_<backbone>.log (training + validation), ast_parsing.log, errors_and_warnings.log
.gitignore                                             ignores models/ (GitHub rejects files > 100 MB)
```

## Needs runtime verification (not tested)

* The Tree-sitter calls: package versions and ABI compatibility, plus the node-type names of each of the 7
  grammars, which matter most for Go, Rust, Java, C# and C++. The run stops with a clear message if no grammar
  loads or if more than half of all examples crash the extractor. It prints a warning per language if a grammar
  is missing, if examples crash, or if fewer than 50% of a language's examples contain a recognised identifier,
  which suggests a node-name mismatch. **Check `ast_parse_stats.csv` before training A3/A4/B3/B4.**
* Loss-curve figures reuse `src.visualization.plot_loss_curves`, whose y-axis label says "Binary cross-entropy".
  For Task B the plotted loss is the 4-class cross-entropy.
* Resume logic, mixed precision of the new head, the first epoch of each experiment, and GPU memory with 8 pairs per batch.
* `sentence-transformers/all-MiniLM-L6-v2` is downloaded from Hugging Face on first use.
* All numbers in the ablation tables are produced only by the saved predictions; the study uses one seed and a ~300-item
  test set, so small differences can be noise (the tables print bootstrap intervals).
