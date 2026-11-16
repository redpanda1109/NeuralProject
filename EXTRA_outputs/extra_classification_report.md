# Extra experiments - consolidated classification report

_Generated 2026-11-15 23:49 from the saved test predictions. Every number comes from those files; nothing is typed in by hand. Experiments without results are marked **Pending**. Regenerate with `python "Extra Updates/run_ablations.py" --step summary` (no training)._

## 1. Project and experiment overview

- **Project:** Detecting Hallucinations in LLM-Generated Code Using Neural Networks and Pretrained Code Models
- **Dataset:** Delulu (paired golden / hallucinated completions)
- **Dataset languages:** seven - python, typescript, go, rust, java, csharp, cpp

Benchmark items per language and split (Task A has two examples per item, Task B one):

| language | train | validation | test | total |
|---|---|---|---|---|
| python | 252 | 63 | 55 | 370 |
| typescript | 300 | 63 | 57 | 420 |
| go | 207 | 42 | 42 | 291 |
| rust | 176 | 34 | 42 | 252 |
| java | 163 | 40 | 40 | 243 |
| csharp | 171 | 37 | 38 | 246 |
| cpp | 86 | 17 | 22 | 125 |

- **Task A** - binary detection: 0 = correct (golden) completion, 1 = hallucinated completion (positive class).
- **Task B** - four-class categorisation of the hallucinated completions only: undefinedvariable, import, method, parameter (fixed report order).

| Backbone | Pretrained model | Fine-tuned layers | Encoder LR | Precision |
|---|---|---|---|---|
| CodeT5-small (last 2 layers) | `Salesforce/codet5-small` | last 2 + head | 5e-05 | fp32 |
| CodeBERT (last 4 layers) | `microsoft/codebert-base` | last 4 + head | 2e-05 | fp16 mixed |

| Id | Task | Configuration |
|---|---|---|
| A1 | A | A1 original baseline (existing, read-only) |
| A1r | A | A1r baseline re-run (extended pipeline) (optional) |
| A2 | A | A2 + pairwise |
| A3 | A | A3 + AST |
| A4 | A | A4 + pairwise + AST |
| B0 | B | B0 zero-shot cosine (optional) |
| B1 | B | B1 neural baseline |
| B2 | B | B2 + semantic labels |
| B3 | B | B3 + AST |
| B4 | B | B4 + semantic + AST |

Pairwise settings: margin 1.0, lambda 1.0. AST vector: 44 inputs. Model selection: lowest validation loss; the test split is predicted once afterwards.

## 2. Task A - binary hallucination detection

### Summary (test split)

| backbone | experiment | setup | status | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | roc_auc | pr_auc | pairwise_accuracy | pairwise_accuracy_logits | f1_ci_low | f1_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| codet5_small | A1 | A1 original baseline | completed | 0.7973 | 0.8077 | 0.7804 | 0.7938 | 0.7972 | 0.7972 | 0.8730 | 0.8316 | 0.9341 | n/a | 0.7660 | 0.8222 |
| codet5_small | A2 | A2 + pairwise | completed | 0.7669 | 0.7782 | 0.7466 | 0.7621 | 0.7668 | 0.7668 | 0.8627 | 0.8176 | 0.9375 | 0.9375 | 0.7298 | 0.7911 |
| codet5_small | A3 | A3 + AST | completed | 0.7855 | 0.7965 | 0.7669 | 0.7814 | 0.7854 | 0.7854 | 0.8741 | 0.8495 | 0.9459 | 0.9459 | 0.7487 | 0.8115 |
| codet5_small | A4 | A4 + pairwise + AST | completed | 0.7872 | 0.8058 | 0.7568 | 0.7805 | 0.7870 | 0.7870 | 0.8788 | 0.8427 | 0.9561 | 0.9561 | 0.7482 | 0.8111 |
| codebert | A1 | A1 original baseline | completed | 0.7720 | 0.7927 | 0.7365 | 0.7636 | 0.7717 | 0.7717 | 0.8745 | 0.8664 | 0.9003 | n/a | 0.7276 | 0.7958 |
| codebert | A2 | A2 + pairwise | completed | 0.7804 | 0.8217 | 0.7162 | 0.7653 | 0.7795 | 0.7795 | 0.8727 | 0.8515 | 0.9206 | 0.9206 | 0.7280 | 0.7979 |
| codebert | A3 | A3 + AST | completed | 0.7872 | 0.8542 | 0.6926 | 0.7649 | 0.7852 | 0.7852 | 0.8803 | 0.8683 | 0.9358 | 0.9358 | 0.7262 | 0.7993 |
| codebert | A4 | A4 + pairwise + AST | completed | 0.8007 | 0.8090 | 0.7872 | 0.7979 | 0.8006 | 0.8006 | 0.8868 | 0.8614 | 0.9392 | 0.9392 | 0.7660 | 0.8275 |

A1 is the original experiment (`outputs/`, read-only). Pairwise accuracy (probabilities) is comparable across all rows; the logit version exists only for the new runs. AST rows: A3, A4.

### CodeT5-small (last 2 layers)

Per-language f1 (rows = languages, columns = experiments):

| language | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| python | 0.7547 | 0.7115 | 0.7455 | 0.7255 |
| typescript | 0.7333 | 0.7009 | 0.7742 | 0.7541 |
| go | 0.7595 | 0.7073 | 0.7160 | 0.7160 |
| rust | 0.8056 | 0.8219 | 0.6970 | 0.7164 |
| java | 0.7895 | 0.7895 | 0.8219 | 0.8219 |
| csharp | 0.9231 | 0.8462 | 0.9091 | 0.9500 |
| cpp | 0.8627 | 0.8400 | 0.8400 | 0.8163 |

#### A1 original baseline - CodeT5-small (last 2 layers)

Test examples: 592 | files: `taskA_codet5_baseline_classification_report.txt`, `taskA_codet5_baseline_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7876 | 0.8142 | 0.8007 | 296.0000 |
| hallucinated | 0.8077 | 0.7804 | 0.7938 | 296.0000 |
| macro avg | 0.7976 | 0.7973 | 0.7972 | 592.0000 |
| weighted avg | 0.7976 | 0.7973 | 0.7972 | 592.0000 |
| accuracy |  |  | 0.7973 | 592.0000 |

ROC-AUC 0.8730 | PR-AUC 0.8316 | pairwise accuracy (probabilities) 0.9341 | pairwise accuracy (logits) n/a (no logits saved) | F1 95% CI [0.7660, 0.8222]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7636 | 0.7843 | 0.7273 | 0.7547 | 0.7633 | 0.7633 | 0.8727 | 0.9636 | True |
| typescript | 114 | 0.7193 | 0.6984 | 0.7719 | 0.7333 | 0.7185 | 0.7185 | 0.9561 | 1.0000 | True |
| go | 84 | 0.7738 | 0.8108 | 0.7143 | 0.7595 | 0.7730 | 0.7730 | 0.9048 | 0.8571 | True |
| rust | 84 | 0.8333 | 0.9667 | 0.6905 | 0.8056 | 0.8299 | 0.8299 | 0.9524 | 0.9286 | True |
| java | 80 | 0.8000 | 0.8333 | 0.7500 | 0.7895 | 0.7995 | 0.7995 | 0.9500 | 1.0000 | True |
| csharp | 76 | 0.9211 | 0.9000 | 0.9474 | 0.9231 | 0.9210 | 0.9210 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.8409 | 0.7586 | 1.0000 | 0.8627 | 0.8368 | 0.8368 | 0.9091 | 1.0000 | True |

#### A2 + pairwise - CodeT5-small (last 2 layers)

Test examples: 592 | files: `taskA_codet5_pairwise_classification_report.txt`, `taskA_codet5_pairwise_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7565 | 0.7872 | 0.7715 | 296.0000 |
| hallucinated | 0.7782 | 0.7466 | 0.7621 | 296.0000 |
| macro avg | 0.7673 | 0.7669 | 0.7668 | 592.0000 |
| weighted avg | 0.7673 | 0.7669 | 0.7668 | 592.0000 |
| accuracy |  |  | 0.7669 | 592.0000 |

ROC-AUC 0.8627 | PR-AUC 0.8176 | pairwise accuracy (probabilities) 0.9375 | pairwise accuracy (logits) 0.9375 | F1 95% CI [0.7298, 0.7911]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7273 | 0.7551 | 0.6727 | 0.7115 | 0.7265 | 0.7265 | 0.8727 | 0.9636 | True |
| typescript | 114 | 0.6930 | 0.6833 | 0.7193 | 0.7009 | 0.6928 | 0.6928 | 0.9561 | 1.0000 | True |
| go | 84 | 0.7143 | 0.7250 | 0.6905 | 0.7073 | 0.7141 | 0.7141 | 0.9048 | 0.8571 | True |
| rust | 84 | 0.8452 | 0.9677 | 0.7143 | 0.8219 | 0.8425 | 0.8425 | 0.9524 | 0.9286 | True |
| java | 80 | 0.8000 | 0.8333 | 0.7500 | 0.7895 | 0.7995 | 0.7995 | 0.9500 | 1.0000 | True |
| csharp | 76 | 0.8421 | 0.8250 | 0.8684 | 0.8462 | 0.8420 | 0.8420 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.8182 | 0.7500 | 0.9545 | 0.8400 | 0.8147 | 0.8147 | 0.9545 | 1.0000 | True |

#### A3 + AST - CodeT5-small (last 2 layers)

Test examples: 592 | files: `taskA_codet5_ast_classification_report.txt`, `taskA_codet5_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7752 | 0.8041 | 0.7894 | 296.0000 |
| hallucinated | 0.7965 | 0.7669 | 0.7814 | 296.0000 |
| macro avg | 0.7859 | 0.7855 | 0.7854 | 592.0000 |
| weighted avg | 0.7859 | 0.7855 | 0.7854 | 592.0000 |
| accuracy |  |  | 0.7855 | 592.0000 |

ROC-AUC 0.8741 | PR-AUC 0.8495 | pairwise accuracy (probabilities) 0.9459 | pairwise accuracy (logits) 0.9459 | F1 95% CI [0.7487, 0.8115]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7455 | 0.7455 | 0.7455 | 0.7455 | 0.7455 | 0.7455 | 0.8909 | 0.9636 | True |
| typescript | 114 | 0.7544 | 0.7164 | 0.8421 | 0.7742 | 0.7525 | 0.7525 | 0.9825 | 1.0000 | True |
| go | 84 | 0.7262 | 0.7436 | 0.6905 | 0.7160 | 0.7258 | 0.7258 | 0.9286 | 0.8571 | True |
| rust | 84 | 0.7619 | 0.9583 | 0.5476 | 0.6970 | 0.7504 | 0.7504 | 0.9524 | 0.9286 | True |
| java | 80 | 0.8375 | 0.9091 | 0.7500 | 0.8219 | 0.8362 | 0.8362 | 0.9500 | 1.0000 | True |
| csharp | 76 | 0.9079 | 0.8974 | 0.9211 | 0.9091 | 0.9079 | 0.9079 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.8182 | 0.7500 | 0.9545 | 0.8400 | 0.8147 | 0.8147 | 0.9091 | 1.0000 | True |

#### A4 + pairwise + AST - CodeT5-small (last 2 layers)

Test examples: 592 | files: `taskA_codet5_pairwise_ast_classification_report.txt`, `taskA_codet5_pairwise_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7707 | 0.8176 | 0.7934 | 296.0000 |
| hallucinated | 0.8058 | 0.7568 | 0.7805 | 296.0000 |
| macro avg | 0.7882 | 0.7872 | 0.7870 | 592.0000 |
| weighted avg | 0.7882 | 0.7872 | 0.7870 | 592.0000 |
| accuracy |  |  | 0.7872 | 592.0000 |

ROC-AUC 0.8788 | PR-AUC 0.8427 | pairwise accuracy (probabilities) 0.9561 | pairwise accuracy (logits) 0.9561 | F1 95% CI [0.7482, 0.8111]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7455 | 0.7872 | 0.6727 | 0.7255 | 0.7441 | 0.7441 | 0.9091 | 0.9636 | True |
| typescript | 114 | 0.7368 | 0.7077 | 0.8070 | 0.7541 | 0.7355 | 0.7355 | 0.9825 | 1.0000 | True |
| go | 84 | 0.7262 | 0.7436 | 0.6905 | 0.7160 | 0.7258 | 0.7258 | 0.9286 | 0.8571 | True |
| rust | 84 | 0.7738 | 0.9600 | 0.5714 | 0.7164 | 0.7641 | 0.7641 | 0.9762 | 0.9286 | True |
| java | 80 | 0.8375 | 0.9091 | 0.7500 | 0.8219 | 0.8362 | 0.8362 | 0.9500 | 1.0000 | True |
| csharp | 76 | 0.9474 | 0.9048 | 1.0000 | 0.9500 | 0.9472 | 0.9472 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.7955 | 0.7407 | 0.9091 | 0.8163 | 0.7928 | 0.7928 | 0.9545 | 1.0000 | True |

### CodeBERT (last 4 layers)

Per-language f1 (rows = languages, columns = experiments):

| language | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| python | 0.6863 | 0.7429 | 0.7083 | 0.7477 |
| typescript | 0.7193 | 0.7500 | 0.7611 | 0.8033 |
| go | 0.7606 | 0.6875 | 0.7164 | 0.7429 |
| rust | 0.7500 | 0.7013 | 0.7429 | 0.7500 |
| java | 0.7945 | 0.8286 | 0.8235 | 0.8421 |
| csharp | 0.9114 | 0.9091 | 0.8767 | 0.9231 |
| cpp | 0.7692 | 0.7347 | 0.7347 | 0.7843 |

#### A1 original baseline - CodeBERT (last 4 layers)

Test examples: 592 | files: `taskA_codebert_baseline_classification_report.txt`, `taskA_codebert_baseline_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7539 | 0.8074 | 0.7798 | 296.0000 |
| hallucinated | 0.7927 | 0.7365 | 0.7636 | 296.0000 |
| macro avg | 0.7733 | 0.7720 | 0.7717 | 592.0000 |
| weighted avg | 0.7733 | 0.7720 | 0.7717 | 592.0000 |
| accuracy |  |  | 0.7720 | 592.0000 |

ROC-AUC 0.8745 | PR-AUC 0.8664 | pairwise accuracy (probabilities) 0.9003 | pairwise accuracy (logits) n/a (no logits saved) | F1 95% CI [0.7276, 0.7958]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7091 | 0.7447 | 0.6364 | 0.6863 | 0.7075 | 0.7075 | 0.8000 | 0.9636 | True |
| typescript | 114 | 0.7193 | 0.7193 | 0.7193 | 0.7193 | 0.7193 | 0.7193 | 0.9211 | 1.0000 | True |
| go | 84 | 0.7976 | 0.9310 | 0.6429 | 0.7606 | 0.7927 | 0.7927 | 0.8571 | 0.8571 | True |
| rust | 84 | 0.7619 | 0.7895 | 0.7143 | 0.7500 | 0.7614 | 0.7614 | 0.9286 | 0.9286 | True |
| java | 80 | 0.8125 | 0.8788 | 0.7250 | 0.7945 | 0.8111 | 0.8111 | 0.9250 | 1.0000 | True |
| csharp | 76 | 0.9079 | 0.8780 | 0.9474 | 0.9114 | 0.9078 | 0.9078 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.7273 | 0.6667 | 0.9091 | 0.7692 | 0.7179 | 0.7179 | 0.9091 | 1.0000 | True |

#### A2 + pairwise - CodeBERT (last 4 layers)

Test examples: 592 | files: `taskA_codebert_pairwise_classification_report.txt`, `taskA_codebert_pairwise_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7485 | 0.8446 | 0.7937 | 296.0000 |
| hallucinated | 0.8217 | 0.7162 | 0.7653 | 296.0000 |
| macro avg | 0.7851 | 0.7804 | 0.7795 | 592.0000 |
| weighted avg | 0.7851 | 0.7804 | 0.7795 | 592.0000 |
| accuracy |  |  | 0.7804 | 592.0000 |

ROC-AUC 0.8727 | PR-AUC 0.8515 | pairwise accuracy (probabilities) 0.9206 | pairwise accuracy (logits) 0.9206 | F1 95% CI [0.7280, 0.7979]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7545 | 0.7800 | 0.7091 | 0.7429 | 0.7540 | 0.7540 | 0.8364 | 0.9636 | True |
| typescript | 114 | 0.7544 | 0.7636 | 0.7368 | 0.7500 | 0.7543 | 0.7543 | 0.9561 | 1.0000 | True |
| go | 84 | 0.7619 | 1.0000 | 0.5238 | 0.6875 | 0.7476 | 0.7476 | 0.8810 | 0.8571 | True |
| rust | 84 | 0.7262 | 0.7714 | 0.6429 | 0.7013 | 0.7243 | 0.7243 | 0.9286 | 0.9286 | True |
| java | 80 | 0.8500 | 0.9667 | 0.7250 | 0.8286 | 0.8476 | 0.8476 | 0.9500 | 1.0000 | True |
| csharp | 76 | 0.9079 | 0.8974 | 0.9211 | 0.9091 | 0.9079 | 0.9079 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.7045 | 0.6667 | 0.8182 | 0.7347 | 0.7007 | 0.7007 | 0.9091 | 1.0000 | True |

#### A3 + AST - CodeBERT (last 4 layers)

Test examples: 592 | files: `taskA_codebert_ast_classification_report.txt`, `taskA_codebert_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7415 | 0.8818 | 0.8056 | 296.0000 |
| hallucinated | 0.8542 | 0.6926 | 0.7649 | 296.0000 |
| macro avg | 0.7978 | 0.7872 | 0.7852 | 592.0000 |
| weighted avg | 0.7978 | 0.7872 | 0.7852 | 592.0000 |
| accuracy |  |  | 0.7872 | 592.0000 |

ROC-AUC 0.8803 | PR-AUC 0.8683 | pairwise accuracy (probabilities) 0.9358 | pairwise accuracy (logits) 0.9358 | F1 95% CI [0.7262, 0.7993]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7455 | 0.8293 | 0.6182 | 0.7083 | 0.7413 | 0.7413 | 0.8727 | 0.9636 | True |
| typescript | 114 | 0.7632 | 0.7679 | 0.7544 | 0.7611 | 0.7631 | 0.7631 | 0.9474 | 1.0000 | True |
| go | 84 | 0.7738 | 0.9600 | 0.5714 | 0.7164 | 0.7641 | 0.7641 | 0.9048 | 0.8571 | True |
| rust | 84 | 0.7857 | 0.9286 | 0.6190 | 0.7429 | 0.7796 | 0.7796 | 1.0000 | 0.9286 | True |
| java | 80 | 0.8500 | 1.0000 | 0.7000 | 0.8235 | 0.8465 | 0.8465 | 0.9250 | 1.0000 | True |
| csharp | 76 | 0.8816 | 0.9143 | 0.8421 | 0.8767 | 0.8814 | 0.8814 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.7045 | 0.6667 | 0.8182 | 0.7347 | 0.7007 | 0.7007 | 0.9091 | 1.0000 | True |

#### A4 + pairwise + AST - CodeBERT (last 4 layers)

Test examples: 592 | files: `taskA_codebert_pairwise_ast_classification_report.txt`, `taskA_codebert_pairwise_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| correct | 0.7928 | 0.8142 | 0.8033 | 296.0000 |
| hallucinated | 0.8090 | 0.7872 | 0.7979 | 296.0000 |
| macro avg | 0.8009 | 0.8007 | 0.8006 | 592.0000 |
| weighted avg | 0.8009 | 0.8007 | 0.8006 | 592.0000 |
| accuracy |  |  | 0.8007 | 592.0000 |

ROC-AUC 0.8868 | PR-AUC 0.8614 | pairwise accuracy (probabilities) 0.9392 | pairwise accuracy (logits) 0.9392 | F1 95% CI [0.7660, 0.8275]

Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | pairwise_accuracy | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| python | 110 | 0.7545 | 0.7692 | 0.7273 | 0.7477 | 0.7544 | 0.7544 | 0.8545 | 0.9636 | True |
| typescript | 114 | 0.7895 | 0.7538 | 0.8596 | 0.8033 | 0.7884 | 0.7884 | 0.9649 | 1.0000 | True |
| go | 84 | 0.7857 | 0.9286 | 0.6190 | 0.7429 | 0.7796 | 0.7796 | 0.9048 | 0.8571 | True |
| rust | 84 | 0.7619 | 0.7895 | 0.7143 | 0.7500 | 0.7614 | 0.7614 | 1.0000 | 0.9286 | True |
| java | 80 | 0.8500 | 0.8889 | 0.8000 | 0.8421 | 0.8496 | 0.8496 | 0.9500 | 1.0000 | True |
| csharp | 76 | 0.9211 | 0.9000 | 0.9474 | 0.9231 | 0.9210 | 0.9210 | 1.0000 | 1.0000 | True |
| cpp | 44 | 0.7500 | 0.6897 | 0.9091 | 0.7843 | 0.7435 | 0.7435 | 0.9091 | 1.0000 | True |

## 3. Task B - four-class hallucination categorisation

### Summary (test split)

| backbone | experiment | setup | status | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | macro_f1_ci_low | macro_f1_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| codet5_small | B1 | B1 neural baseline | completed | 0.8649 | 0.8649 | 0.8670 | 0.8616 | 0.8647 | 0.8211 | 0.8969 |
| codet5_small | B2 | B2 + semantic labels | completed | 0.8784 | 0.8735 | 0.8743 | 0.8735 | 0.8772 | 0.8360 | 0.9105 |
| codet5_small | B3 | B3 + AST | completed | 0.8953 | 0.8941 | 0.8969 | 0.8923 | 0.8953 | 0.8544 | 0.9261 |
| codet5_small | B4 | B4 + semantic + AST | completed | 0.9122 | 0.9088 | 0.9095 | 0.9090 | 0.9115 | 0.8756 | 0.9405 |
| codebert | B1 | B1 neural baseline | completed | 0.9122 | 0.9081 | 0.9102 | 0.9087 | 0.9122 | 0.8750 | 0.9383 |
| codebert | B2 | B2 + semantic labels | completed | 0.9020 | 0.8989 | 0.8972 | 0.8974 | 0.9022 | 0.8627 | 0.9311 |
| codebert | B3 | B3 + AST | completed | 0.9088 | 0.9061 | 0.9080 | 0.9054 | 0.9095 | 0.8691 | 0.9371 |
| codebert | B4 | B4 + semantic + AST | completed | 0.8986 | 0.8976 | 0.8990 | 0.8961 | 0.8992 | 0.8584 | 0.9310 |
| shared | B0 | B0 zero-shot cosine | completed | 0.3953 | 0.4079 | 0.3701 | 0.3586 | 0.3759 | 0.3088 | 0.4095 |

Per-class F1 (test):

| backbone | experiment | status | f1_undefinedvariable | f1_import | f1_method | f1_parameter |
|---|---|---|---|---|---|---|
| codet5_small | B1 | completed | 0.8267 | 0.9875 | 0.7832 | 0.8489 |
| codet5_small | B2 | completed | 0.8571 | 0.9875 | 0.7752 | 0.8741 |
| codet5_small | B3 | completed | 0.8758 | 0.9875 | 0.8345 | 0.8714 |
| codet5_small | B4 | completed | 0.8982 | 0.9875 | 0.8397 | 0.9104 |
| codebert | B1 | completed | 0.9136 | 0.9875 | 0.8382 | 0.8955 |
| codebert | B2 | completed | 0.9157 | 0.9875 | 0.8201 | 0.8661 |
| codebert | B3 | completed | 0.9172 | 0.9875 | 0.8345 | 0.8824 |
| codebert | B4 | completed | 0.8846 | 0.9875 | 0.8252 | 0.8872 |
| shared | B0 | completed | 0.4800 | 0.5938 | 0.2524 | 0.1081 |

AST rows: B3, B4. B0 (if shown) is the zero-shot cosine baseline.

### CodeT5-small (last 2 layers)

Per-language macro_f1 (rows = languages, columns = experiments):

| language | B1 | B2 | B3 | B4 |
|---|---|---|---|---|
| python | 0.8854 | 0.8854 | 0.9225 | 0.9265 |
| typescript | 0.7154 | 0.7283 | 0.8369 | 0.8421 |
| go | 0.8379 | 0.8405 | 0.8843 | 0.8862 |
| rust | 0.9564 | 0.9781 | 0.9564 | 0.9781 |
| java | 0.8675 | 0.9092 | 0.8675 | 0.8816 |
| csharp | 0.8750 | 0.8475 | 0.8750 | 0.8995 |
| cpp | 0.8482 | 0.8814 | 0.8482 | 0.9226 |

#### B1 neural baseline - CodeT5-small (last 2 layers)

Test examples: 296 | files: `taskB_codet5_baseline_classification_report.txt`, `taskB_codet5_baseline_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9394 | 0.7381 | 0.8267 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.7368 | 0.8358 | 0.7832 | 67.0000 |
| parameter | 0.8082 | 0.8939 | 0.8489 | 66.0000 |
| macro avg | 0.8649 | 0.8670 | 0.8616 | 296.0000 |
| weighted avg | 0.8739 | 0.8649 | 0.8647 | 296.0000 |
| accuracy |  |  | 0.8649 | 296.0000 |

Macro precision 0.8649 | macro recall 0.8670 | macro F1 0.8616 | weighted F1 0.8647 | macro-F1 95% CI [0.8211, 0.8969]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 62 | 1 | 15 | 6 |
| import | 0 | 79 | 0 | 0 |
| method | 2 | 1 | 56 | 8 |
| parameter | 2 | 0 | 5 | 59 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9455 | 0.8854 | 0.8854 | 0.8854 | 0.9455 | 0.9636 | True |
| typescript | 57 | 0.7544 | 0.7476 | 0.7607 | 0.7154 | 0.7445 | 1.0000 | True |
| go | 42 | 0.8333 | 0.8628 | 0.8409 | 0.8379 | 0.8302 | 0.8571 | True |
| rust | 42 | 0.9524 | 0.9583 | 0.9615 | 0.9564 | 0.9526 | 0.9286 | True |
| java | 40 | 0.8500 | 0.8657 | 0.8767 | 0.8675 | 0.8517 | 1.0000 | True |
| csharp | 38 | 0.8947 | 0.8662 | 0.9060 | 0.8750 | 0.8960 | 1.0000 | True |
| cpp | 22 | 0.8182 | 0.8571 | 0.8452 | 0.8482 | 0.8214 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codet5_baseline_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B2 + semantic labels - CodeT5-small (last 2 layers)

Test examples: 296 | files: `taskB_codet5_semantic_classification_report.txt`, `taskB_codet5_semantic_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.8571 | 0.8571 | 0.8571 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.8065 | 0.7463 | 0.7752 | 67.0000 |
| parameter | 0.8551 | 0.8939 | 0.8741 | 66.0000 |
| macro avg | 0.8735 | 0.8743 | 0.8735 | 296.0000 |
| weighted avg | 0.8767 | 0.8784 | 0.8772 | 296.0000 |
| accuracy |  |  | 0.8784 | 296.0000 |

Macro precision 0.8735 | macro recall 0.8743 | macro F1 0.8735 | weighted F1 0.8772 | macro-F1 95% CI [0.8360, 0.9105]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 72 | 1 | 7 | 4 |
| import | 0 | 79 | 0 | 0 |
| method | 10 | 1 | 50 | 6 |
| parameter | 2 | 0 | 5 | 59 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9455 | 0.8854 | 0.8854 | 0.8854 | 0.9455 | 0.9636 | True |
| typescript | 57 | 0.7719 | 0.7433 | 0.7726 | 0.7283 | 0.7567 | 1.0000 | True |
| go | 42 | 0.8333 | 0.8508 | 0.8409 | 0.8405 | 0.8329 | 0.8571 | True |
| rust | 42 | 0.9762 | 0.9773 | 0.9808 | 0.9781 | 0.9763 | 0.9286 | True |
| java | 40 | 0.9000 | 0.9111 | 0.9124 | 0.9092 | 0.9014 | 1.0000 | True |
| csharp | 38 | 0.8684 | 0.8409 | 0.8782 | 0.8475 | 0.8661 | 1.0000 | True |
| cpp | 22 | 0.8636 | 0.8810 | 0.8869 | 0.8814 | 0.8601 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codet5_semantic_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B3 + AST - CodeT5-small (last 2 layers)

Test examples: 296 | files: `taskB_codet5_ast_classification_report.txt`, `taskB_codet5_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9710 | 0.7976 | 0.8758 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.8056 | 0.8657 | 0.8345 | 67.0000 |
| parameter | 0.8243 | 0.9242 | 0.8714 | 66.0000 |
| macro avg | 0.8941 | 0.8969 | 0.8923 | 296.0000 |
| weighted avg | 0.9020 | 0.8953 | 0.8953 | 296.0000 |
| accuracy |  |  | 0.8953 | 296.0000 |

Macro precision 0.8941 | macro recall 0.8969 | macro F1 0.8923 | weighted F1 0.8953 | macro-F1 95% CI [0.8544, 0.9261]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 67 | 1 | 11 | 5 |
| import | 0 | 79 | 0 | 0 |
| method | 0 | 1 | 58 | 8 |
| parameter | 2 | 0 | 3 | 61 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9636 | 0.9167 | 0.9479 | 0.9225 | 0.9663 | 0.9636 | True |
| typescript | 57 | 0.8596 | 0.8503 | 0.8631 | 0.8369 | 0.8613 | 1.0000 | True |
| go | 42 | 0.8810 | 0.8937 | 0.8864 | 0.8843 | 0.8788 | 0.8571 | True |
| rust | 42 | 0.9524 | 0.9583 | 0.9615 | 0.9564 | 0.9526 | 0.9286 | True |
| java | 40 | 0.8500 | 0.8657 | 0.8767 | 0.8675 | 0.8517 | 1.0000 | True |
| csharp | 38 | 0.8947 | 0.8662 | 0.9060 | 0.8750 | 0.8960 | 1.0000 | True |
| cpp | 22 | 0.8182 | 0.8571 | 0.8452 | 0.8482 | 0.8214 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codet5_ast_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B4 + semantic + AST - CodeT5-small (last 2 layers)

Test examples: 296 | files: `taskB_codet5_semantic_ast_classification_report.txt`, `taskB_codet5_semantic_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9036 | 0.8929 | 0.8982 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.8594 | 0.8209 | 0.8397 | 67.0000 |
| parameter | 0.8971 | 0.9242 | 0.9104 | 66.0000 |
| macro avg | 0.9088 | 0.9095 | 0.9090 | 296.0000 |
| weighted avg | 0.9113 | 0.9122 | 0.9115 | 296.0000 |
| accuracy |  |  | 0.9122 | 296.0000 |

Macro precision 0.9088 | macro recall 0.9095 | macro F1 0.9090 | weighted F1 0.9115 | macro-F1 95% CI [0.8756, 0.9405]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 75 | 1 | 6 | 2 |
| import | 0 | 79 | 0 | 0 |
| method | 6 | 1 | 55 | 5 |
| parameter | 2 | 0 | 3 | 61 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9636 | 0.9308 | 0.9375 | 0.9265 | 0.9624 | 0.9636 | True |
| typescript | 57 | 0.8596 | 0.8357 | 0.8619 | 0.8421 | 0.8578 | 1.0000 | True |
| go | 42 | 0.8810 | 0.8879 | 0.8864 | 0.8862 | 0.8808 | 0.8571 | True |
| rust | 42 | 0.9762 | 0.9773 | 0.9808 | 0.9781 | 0.9763 | 0.9286 | True |
| java | 40 | 0.8750 | 0.8833 | 0.8812 | 0.8816 | 0.8748 | 1.0000 | True |
| csharp | 38 | 0.9211 | 0.8974 | 0.9252 | 0.8995 | 0.9230 | 1.0000 | True |
| cpp | 22 | 0.9091 | 0.9226 | 0.9226 | 0.9226 | 0.9091 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codet5_semantic_ast_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

### CodeBERT (last 4 layers)

Per-language macro_f1 (rows = languages, columns = experiments):

| language | B1 | B2 | B3 | B4 |
|---|---|---|---|---|
| python | 0.8775 | 0.8487 | 0.9062 | 0.9062 |
| typescript | 0.8557 | 0.8560 | 0.8580 | 0.8380 |
| go | 0.9115 | 0.8625 | 0.9331 | 0.8879 |
| rust | 0.9564 | 0.9148 | 0.9149 | 0.9149 |
| java | 0.8608 | 0.8849 | 0.8812 | 0.8867 |
| csharp | 0.8987 | 0.8987 | 0.8987 | 0.8987 |
| cpp | 0.9615 | 0.9615 | 0.8786 | 0.8786 |

#### B1 neural baseline - CodeBERT (last 4 layers)

Test examples: 296 | files: `taskB_codebert_baseline_classification_report.txt`, `taskB_codebert_baseline_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9487 | 0.8810 | 0.9136 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.8261 | 0.8507 | 0.8382 | 67.0000 |
| parameter | 0.8824 | 0.9091 | 0.8955 | 66.0000 |
| macro avg | 0.9081 | 0.9102 | 0.9087 | 296.0000 |
| weighted avg | 0.9133 | 0.9122 | 0.9122 | 296.0000 |
| accuracy |  |  | 0.9122 | 296.0000 |

Macro precision 0.9081 | macro recall 0.9102 | macro F1 0.9087 | weighted F1 0.9122 | macro-F1 95% CI [0.8750, 0.9383]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 74 | 1 | 7 | 2 |
| import | 0 | 79 | 0 | 0 |
| method | 3 | 1 | 57 | 6 |
| parameter | 1 | 0 | 5 | 60 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9455 | 0.8826 | 0.8750 | 0.8775 | 0.9440 | 0.9636 | True |
| typescript | 57 | 0.8772 | 0.8654 | 0.8798 | 0.8557 | 0.8806 | 1.0000 | True |
| go | 42 | 0.9048 | 0.9333 | 0.9091 | 0.9115 | 0.9073 | 0.8571 | True |
| rust | 42 | 0.9524 | 0.9583 | 0.9599 | 0.9564 | 0.9536 | 0.9286 | True |
| java | 40 | 0.8500 | 0.8601 | 0.8633 | 0.8608 | 0.8522 | 1.0000 | True |
| csharp | 38 | 0.9211 | 0.8974 | 0.9252 | 0.8987 | 0.9230 | 1.0000 | True |
| cpp | 22 | 0.9545 | 0.9643 | 0.9643 | 0.9615 | 0.9545 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codebert_baseline_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B2 + semantic labels - CodeBERT (last 4 layers)

Test examples: 296 | files: `taskB_codebert_semantic_classification_report.txt`, `taskB_codebert_semantic_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9268 | 0.9048 | 0.9157 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.7917 | 0.8507 | 0.8201 | 67.0000 |
| parameter | 0.9016 | 0.8333 | 0.8661 | 66.0000 |
| macro avg | 0.8989 | 0.8972 | 0.8974 | 296.0000 |
| weighted avg | 0.9036 | 0.9020 | 0.9022 | 296.0000 |
| accuracy |  |  | 0.9020 | 296.0000 |

Macro precision 0.8989 | macro recall 0.8972 | macro F1 0.8974 | weighted F1 0.9022 | macro-F1 95% CI [0.8627, 0.9311]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 76 | 1 | 6 | 1 |
| import | 0 | 79 | 0 | 0 |
| method | 4 | 1 | 57 | 5 |
| parameter | 2 | 0 | 9 | 55 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9455 | 0.8611 | 0.8438 | 0.8487 | 0.9432 | 0.9636 | True |
| typescript | 57 | 0.8772 | 0.8625 | 0.8664 | 0.8560 | 0.8792 | 1.0000 | True |
| go | 42 | 0.8571 | 0.8833 | 0.8636 | 0.8625 | 0.8560 | 0.8571 | True |
| rust | 42 | 0.9048 | 0.9286 | 0.9199 | 0.9148 | 0.9085 | 0.9286 | True |
| java | 40 | 0.8750 | 0.8844 | 0.8932 | 0.8849 | 0.8764 | 1.0000 | True |
| csharp | 38 | 0.9211 | 0.8974 | 0.9252 | 0.8987 | 0.9230 | 1.0000 | True |
| cpp | 22 | 0.9545 | 0.9643 | 0.9643 | 0.9615 | 0.9545 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codebert_semantic_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B3 + AST - CodeBERT (last 4 layers)

Test examples: 296 | files: `taskB_codebert_ast_classification_report.txt`, `taskB_codebert_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9863 | 0.8571 | 0.9172 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.8056 | 0.8657 | 0.8345 | 67.0000 |
| parameter | 0.8571 | 0.9091 | 0.8824 | 66.0000 |
| macro avg | 0.9061 | 0.9080 | 0.9054 | 296.0000 |
| weighted avg | 0.9137 | 0.9088 | 0.9095 | 296.0000 |
| accuracy |  |  | 0.9088 | 296.0000 |

Macro precision 0.9061 | macro recall 0.9080 | macro F1 0.9054 | weighted F1 0.9095 | macro-F1 95% CI [0.8691, 0.9371]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 72 | 1 | 9 | 2 |
| import | 0 | 79 | 0 | 0 |
| method | 0 | 1 | 58 | 8 |
| parameter | 1 | 0 | 5 | 60 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9636 | 0.9062 | 0.9062 | 0.9062 | 0.9636 | 0.9636 | True |
| typescript | 57 | 0.8772 | 0.8631 | 0.8798 | 0.8580 | 0.8788 | 1.0000 | True |
| go | 42 | 0.9286 | 0.9464 | 0.9318 | 0.9331 | 0.9299 | 0.8571 | True |
| rust | 42 | 0.9048 | 0.9286 | 0.9215 | 0.9149 | 0.9075 | 0.9286 | True |
| java | 40 | 0.8750 | 0.8812 | 0.8812 | 0.8812 | 0.8750 | 1.0000 | True |
| csharp | 38 | 0.9211 | 0.8974 | 0.9252 | 0.8987 | 0.9230 | 1.0000 | True |
| cpp | 22 | 0.8636 | 0.9018 | 0.8810 | 0.8786 | 0.8610 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codebert_ast_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B4 + semantic + AST - CodeBERT (last 4 layers)

Test examples: 296 | files: `taskB_codebert_semantic_ast_classification_report.txt`, `taskB_codebert_semantic_ast_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.9583 | 0.8214 | 0.8846 | 84.0000 |
| import | 0.9753 | 1.0000 | 0.9875 | 79.0000 |
| method | 0.7763 | 0.8806 | 0.8252 | 67.0000 |
| parameter | 0.8806 | 0.8939 | 0.8872 | 66.0000 |
| macro avg | 0.8976 | 0.8990 | 0.8961 | 296.0000 |
| weighted avg | 0.9043 | 0.8986 | 0.8992 | 296.0000 |
| accuracy |  |  | 0.8986 | 296.0000 |

Macro precision 0.8976 | macro recall 0.8990 | macro F1 0.8961 | weighted F1 0.8992 | macro-F1 95% CI [0.8584, 0.9310]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 69 | 1 | 12 | 2 |
| import | 0 | 79 | 0 | 0 |
| method | 1 | 1 | 59 | 6 |
| parameter | 2 | 0 | 5 | 59 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.9636 | 0.9062 | 0.9062 | 0.9062 | 0.9636 | 0.9636 | True |
| typescript | 57 | 0.8596 | 0.8515 | 0.8497 | 0.8380 | 0.8607 | 1.0000 | True |
| go | 42 | 0.8810 | 0.8969 | 0.8864 | 0.8879 | 0.8825 | 0.8571 | True |
| rust | 42 | 0.9048 | 0.9286 | 0.9215 | 0.9149 | 0.9075 | 0.9286 | True |
| java | 40 | 0.8750 | 0.8849 | 0.8946 | 0.8867 | 0.8777 | 1.0000 | True |
| csharp | 38 | 0.9211 | 0.8974 | 0.9252 | 0.8987 | 0.9230 | 1.0000 | True |
| cpp | 22 | 0.8636 | 0.9018 | 0.8810 | 0.8786 | 0.8610 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_codebert_semantic_ast_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

#### B0 zero-shot cosine - shared

Test examples: 296 | files: `taskB_shared_zero_shot_cosine_classification_report.txt`, `taskB_shared_zero_shot_cosine_classification_report.json`

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| undefinedvariable | 0.3614 | 0.7143 | 0.4800 | 84.0000 |
| import | 0.7755 | 0.4810 | 0.5938 | 79.0000 |
| method | 0.3611 | 0.1940 | 0.2524 | 67.0000 |
| parameter | 0.1333 | 0.0909 | 0.1081 | 66.0000 |
| macro avg | 0.4079 | 0.3701 | 0.3586 | 296.0000 |
| weighted avg | 0.4210 | 0.3953 | 0.3759 | 296.0000 |
| accuracy |  |  | 0.3953 | 296.0000 |

Macro precision 0.4079 | macro recall 0.3701 | macro F1 0.3586 | weighted F1 0.3759 | macro-F1 95% CI [0.3088, 0.4095]

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | undefinedvariable | import | method | parameter |
|---|---|---|---|---|
| undefinedvariable | 60 | 4 | 10 | 10 |
| import | 16 | 38 | 3 | 22 |
| method | 43 | 4 | 13 | 7 |
| parameter | 47 | 3 | 10 | 6 |


Per language (`reliable = False`: fewer than 30 test examples, not conclusive):

| language | n_examples | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | ast_parse_success_rate | reliable |
|---|---|---|---|---|---|---|---|---|
| python | 55 | 0.5818 | 0.4447 | 0.4634 | 0.4278 | 0.6071 | 0.9636 | True |
| typescript | 57 | 0.3860 | 0.4926 | 0.4054 | 0.3799 | 0.3985 | 1.0000 | True |
| go | 42 | 0.3810 | 0.2912 | 0.4040 | 0.3222 | 0.2952 | 0.8571 | True |
| rust | 42 | 0.2619 | 0.1931 | 0.2247 | 0.1888 | 0.2134 | 0.9286 | True |
| java | 40 | 0.4250 | 0.3173 | 0.4134 | 0.3361 | 0.3106 | 1.0000 | True |
| csharp | 38 | 0.3421 | 0.0855 | 0.2500 | 0.1275 | 0.1744 | 1.0000 | True |
| cpp | 22 | 0.2727 | 0.1528 | 0.2440 | 0.1542 | 0.1773 | 1.0000 | False |

Per-language per-class precision / recall / F1 / support: `taskB_shared_zero_shot_cosine_per_language_per_class.csv` (classes with support < 10 in a language are flagged).

## 4. AST parsing analysis

Overall (all splits, 3894 examples): parsed without any syntax error 95.2%, tree built with error nodes 187 examples, fallback vector used (failure) 0.0% (0 grammar unavailable, 0 extractor errors, 0 unsupported language).

| language | total | ok | parse_errors | unsupported_language | parser_unavailable | extraction_error | success_rate | parsed_rate | failure_rate | pct_completion_parse_error | pct_with_identifier_refs | pct_with_calls | pct_structural_features_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| python | 740 | 690 | 50 | 0 | 0 | 0 | 0.9324 | 1.0000 | 0.0000 | 0.0216 | 0.4757 | 0.5568 | 0.0000 |
| typescript | 840 | 829 | 11 | 0 | 0 | 0 | 0.9869 | 1.0000 | 0.0000 | 0.0131 | 0.6798 | 0.7357 | 0.0000 |
| go | 582 | 545 | 37 | 0 | 0 | 0 | 0.9364 | 1.0000 | 0.0000 | 0.0017 | 0.6220 | 0.8282 | 0.0000 |
| rust | 504 | 461 | 43 | 0 | 0 | 0 | 0.9147 | 1.0000 | 0.0000 | 0.0456 | 0.6409 | 0.7738 | 0.0000 |
| java | 486 | 479 | 7 | 0 | 0 | 0 | 0.9856 | 1.0000 | 0.0000 | 0.0123 | 0.5391 | 0.8148 | 0.0000 |
| csharp | 492 | 466 | 26 | 0 | 0 | 0 | 0.9472 | 1.0000 | 0.0000 | 0.0488 | 0.8476 | 0.8780 | 0.0000 |
| cpp | 250 | 237 | 13 | 0 | 0 | 0 | 0.9480 | 1.0000 | 0.0000 | 0.0240 | 0.5360 | 0.7640 | 0.0000 |

- `success_rate` = no error node anywhere in prompt + completion + suffix; `parsed_rate` also counts trees with error nodes (Tree-sitter is error tolerant, features are still extracted); `failure_rate` = fallback vector.
- `pct_completion_parse_error` = an error / missing node touches the completion (incomplete fragments or syntax the grammar does not accept).
- **Parser failure is not a zero count.** A failed example has `parser_available = 0` and NaN (missing) structural features, which become 0 after standardisation together with a `missing_<feature>` indicator; a genuine zero count has `parser_available = 1`.

Features that are not extracted (marked missing) per language:

| Language | Features marked missing |
|---|---|
| python | none |
| typescript | log_invalid_kwargs, log_keyword_args, log_unseen_kwarg_names |
| go | log_invalid_kwargs, log_keyword_args, log_unseen_kwarg_names |
| rust | log_invalid_kwargs, log_keyword_args, log_unseen_kwarg_names |
| java | log_invalid_kwargs, log_keyword_args, log_unseen_kwarg_names |
| csharp | frac_unresolved_identifiers, log_invalid_kwargs, log_keyword_args, log_unresolved_calls, log_unresolved_identifiers, log_unseen_kwarg_names |
| cpp | frac_unresolved_identifiers, log_import_names, log_invalid_kwargs, log_keyword_args, log_new_module_imports, log_unresolved_calls, log_unresolved_identifiers, log_unseen_kwarg_names |

Parser warnings (`logs/ast_parsing.log`):

- [ast] WARNING: only 48% of the 'python' examples contain a recognised identifier reference - the node-type mapping of this language may not match the installed grammar version (LANGUAGE_SPECS['python']).

Structural counts are read from the syntax tree; the heuristic checks (unresolved / unseen names, argument-count mismatch, new imports) are approximate name matching, not a compiler or type checker, and cannot detect every semantic hallucination.

## 5. Ablation study comparison

Differences are variant minus reference on the test split. 'improved on all listed metrics' needs every listed metric to increase; one higher metric alone is not called an improvement.

### Task A

| backbone | variant | reference | comparison | delta_accuracy | delta_f1 | delta_macro_f1 | delta_weighted_f1 | delta_roc_auc | verdict | f1_intervals_overlap |
|---|---|---|---|---|---|---|---|---|---|---|
| codet5_small | A2 | A1 | effect of pairwise learning | -0.0304 | -0.0317 | -0.0304 | -0.0304 | -0.0102 | no improvement on any listed metric | True |
| codet5_small | A3 | A1 | effect of AST features | -0.0118 | -0.0124 | -0.0118 | -0.0118 | 0.0011 | mixed | True |
| codet5_small | A4 | A1 | pairwise + AST vs baseline | -0.0101 | -0.0133 | -0.0103 | -0.0103 | 0.0058 | mixed | True |
| codet5_small | A4 | A2 | adding AST to pairwise learning | 0.0203 | 0.0184 | 0.0202 | 0.0202 | 0.0160 | improved on all listed metrics | True |
| codet5_small | A4 | A3 | adding pairwise learning to AST | 0.0017 | -0.0009 | 0.0016 | 0.0016 | 0.0047 | mixed | True |
| codebert | A2 | A1 | effect of pairwise learning | 0.0084 | 0.0018 | 0.0078 | 0.0078 | -0.0018 | mixed | True |
| codebert | A3 | A1 | effect of AST features | 0.0152 | 0.0014 | 0.0136 | 0.0136 | 0.0057 | improved on all listed metrics | True |
| codebert | A4 | A1 | pairwise + AST vs baseline | 0.0287 | 0.0344 | 0.0290 | 0.0290 | 0.0123 | improved on all listed metrics | True |
| codebert | A4 | A2 | adding AST to pairwise learning | 0.0203 | 0.0326 | 0.0211 | 0.0211 | 0.0141 | improved on all listed metrics | True |
| codebert | A4 | A3 | adding pairwise learning to AST | 0.0135 | 0.0330 | 0.0154 | 0.0154 | 0.0066 | improved on all listed metrics | True |

Per-language change of f1 (only languages with at least 30 test examples; full table in `ablation_per_language_deltas_taskA.csv`):

| backbone | variant | reference | languages_improved | languages_compared | mean_delta |
|---|---|---|---|---|---|
| codebert | A2 | A1 | 3 | 7 | -0.0053 |
| codebert | A3 | A1 | 3 | 7 | -0.0040 |
| codebert | A4 | A1 | 5 | 7 | 0.0289 |
| codebert | A4 | A2 | 7 | 7 | 0.0342 |
| codebert | A4 | A3 | 7 | 7 | 0.0328 |
| codet5_small | A2 | A1 | 1 | 7 | -0.0302 |
| codet5_small | A3 | A1 | 2 | 7 | -0.0178 |
| codet5_small | A4 | A1 | 3 | 7 | -0.0183 |
| codet5_small | A4 | A2 | 5 | 7 | 0.0119 |
| codet5_small | A4 | A3 | 2 | 7 | -0.0005 |

### Task B

| backbone | variant | reference | comparison | delta_accuracy | delta_macro_f1 | delta_weighted_f1 | verdict | macro_f1_intervals_overlap |
|---|---|---|---|---|---|---|---|---|
| codet5_small | B2 | B1 | effect of semantic labels | 0.0135 | 0.0119 | 0.0124 | improved on all listed metrics | True |
| codet5_small | B3 | B1 | effect of AST features | 0.0304 | 0.0307 | 0.0306 | improved on all listed metrics | True |
| codet5_small | B4 | B1 | semantic labels + AST vs baseline | 0.0473 | 0.0474 | 0.0468 | improved on all listed metrics | True |
| codet5_small | B4 | B2 | adding AST to semantic labels | 0.0338 | 0.0355 | 0.0344 | improved on all listed metrics | True |
| codet5_small | B4 | B3 | adding semantic labels to AST | 0.0169 | 0.0166 | 0.0162 | improved on all listed metrics | True |
| codebert | B2 | B1 | effect of semantic labels | -0.0101 | -0.0113 | -0.0101 | no improvement on any listed metric | True |
| codebert | B3 | B1 | effect of AST features | -0.0034 | -0.0033 | -0.0027 | no improvement on any listed metric | True |
| codebert | B4 | B1 | semantic labels + AST vs baseline | -0.0135 | -0.0126 | -0.0130 | no improvement on any listed metric | True |
| codebert | B4 | B2 | adding AST to semantic labels | -0.0034 | -0.0012 | -0.0030 | no improvement on any listed metric | True |
| codebert | B4 | B3 | adding semantic labels to AST | -0.0101 | -0.0093 | -0.0103 | no improvement on any listed metric | True |

Per-language change of macro_f1 (only languages with at least 30 test examples; full table in `ablation_per_language_deltas_taskB.csv`):

| backbone | variant | reference | languages_improved | languages_compared | mean_delta |
|---|---|---|---|---|---|
| codebert | B2 | B1 | 2 | 6 | -0.0158 |
| codebert | B3 | B1 | 4 | 6 | 0.0052 |
| codebert | B4 | B1 | 2 | 6 | -0.0047 |
| codebert | B4 | B2 | 4 | 6 | 0.0111 |
| codebert | B4 | B3 | 1 | 6 | -0.0100 |
| codet5_small | B2 | B1 | 4 | 6 | 0.0085 |
| codet5_small | B3 | B1 | 3 | 6 | 0.0341 |
| codet5_small | B4 | B1 | 6 | 6 | 0.0461 |
| codet5_small | B4 | B2 | 4 | 6 | 0.0375 |
| codet5_small | B4 | B3 | 6 | 6 | 0.0119 |

## 6. Final observations

- Best Task A model by f1 among the completed ones: **A4 + pairwise + AST - CodeBERT (last 4 layers)** (f1 0.7979); its 95% interval overlaps with ['A1/codet5_small', 'A2/codet5_small', 'A3/codet5_small', 'A4/codet5_small', 'A1/codebert', 'A2/codebert', 'A3/codebert'], so it is not clearly better than those.
- Best Task B model by macro_f1 among the completed ones: **B4 + semantic + AST - CodeT5-small (last 2 layers)** (macro_f1 0.9090); its 95% interval overlaps with ['B1/codet5_small', 'B2/codet5_small', 'B3/codet5_small', 'B1/codebert', 'B2/codebert', 'B3/codebert', 'B4/codebert'], so it is not clearly better than those.
- Does pairwise learning improve Task A?
  - CodeT5-small (last 2 layers): no improvement on any listed metric (accuracy -0.0304, f1 -0.0317, macro_f1 -0.0304, weighted_f1 -0.0304, roc_auc -0.0102); bootstrap intervals overlap - the difference may be noise; f1 higher in 1 of 7 languages with enough test examples.
  - CodeBERT (last 4 layers): mixed (accuracy +0.0084, f1 +0.0018, macro_f1 +0.0078, weighted_f1 +0.0078, roc_auc -0.0018); bootstrap intervals overlap - the difference may be noise; f1 higher in 3 of 7 languages with enough test examples.
- Do semantic labels improve Task B?
  - CodeT5-small (last 2 layers): improved on all listed metrics (accuracy +0.0135, macro_f1 +0.0119, weighted_f1 +0.0124); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 4 of 6 languages with enough test examples.
  - CodeBERT (last 4 layers): no improvement on any listed metric (accuracy -0.0101, macro_f1 -0.0113, weighted_f1 -0.0101); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 2 of 6 languages with enough test examples.
- Do AST features improve Task A?
  - CodeT5-small (last 2 layers): mixed (accuracy -0.0118, f1 -0.0124, macro_f1 -0.0118, weighted_f1 -0.0118, roc_auc +0.0011); bootstrap intervals overlap - the difference may be noise; f1 higher in 2 of 7 languages with enough test examples.
  - CodeBERT (last 4 layers): improved on all listed metrics (accuracy +0.0152, f1 +0.0014, macro_f1 +0.0136, weighted_f1 +0.0136, roc_auc +0.0057); bootstrap intervals overlap - the difference may be noise; f1 higher in 3 of 7 languages with enough test examples.
- Do AST features improve Task B?
  - CodeT5-small (last 2 layers): improved on all listed metrics (accuracy +0.0304, macro_f1 +0.0307, weighted_f1 +0.0306); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 3 of 6 languages with enough test examples.
  - CodeBERT (last 4 layers): no improvement on any listed metric (accuracy -0.0034, macro_f1 -0.0033, weighted_f1 -0.0027); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 4 of 6 languages with enough test examples.
- Does the combined A4 beat pairwise alone (A2)?
  - CodeT5-small (last 2 layers): improved on all listed metrics (accuracy +0.0203, f1 +0.0184, macro_f1 +0.0202, weighted_f1 +0.0202, roc_auc +0.0160); bootstrap intervals overlap - the difference may be noise; f1 higher in 5 of 7 languages with enough test examples.
  - CodeBERT (last 4 layers): improved on all listed metrics (accuracy +0.0203, f1 +0.0326, macro_f1 +0.0211, weighted_f1 +0.0211, roc_auc +0.0141); bootstrap intervals overlap - the difference may be noise; f1 higher in 7 of 7 languages with enough test examples.
- Does the combined A4 beat AST alone (A3)?
  - CodeT5-small (last 2 layers): mixed (accuracy +0.0017, f1 -0.0009, macro_f1 +0.0016, weighted_f1 +0.0016, roc_auc +0.0047); bootstrap intervals overlap - the difference may be noise; f1 higher in 2 of 7 languages with enough test examples.
  - CodeBERT (last 4 layers): improved on all listed metrics (accuracy +0.0135, f1 +0.0330, macro_f1 +0.0154, weighted_f1 +0.0154, roc_auc +0.0066); bootstrap intervals overlap - the difference may be noise; f1 higher in 7 of 7 languages with enough test examples.
- Does the combined B4 beat semantic labels alone (B2)?
  - CodeT5-small (last 2 layers): improved on all listed metrics (accuracy +0.0338, macro_f1 +0.0355, weighted_f1 +0.0344); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 4 of 6 languages with enough test examples.
  - CodeBERT (last 4 layers): no improvement on any listed metric (accuracy -0.0034, macro_f1 -0.0012, weighted_f1 -0.0030); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 4 of 6 languages with enough test examples.
- Does the combined B4 beat AST alone (B3)?
  - CodeT5-small (last 2 layers): improved on all listed metrics (accuracy +0.0169, macro_f1 +0.0166, weighted_f1 +0.0162); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 6 of 6 languages with enough test examples.
  - CodeBERT (last 4 layers): no improvement on any listed metric (accuracy -0.0101, macro_f1 -0.0093, weighted_f1 -0.0103); bootstrap intervals overlap - the difference may be noise; macro_f1 higher in 1 of 6 languages with enough test examples.

**Limitations.** One seed; about 300 test items (22-57 per language), so per-language results are noisy and small differences are often inside the bootstrap intervals. The new runs use a new training loop (compare A1r with A1 to see the effect of the pipeline alone).
