"""
RUN THE ABLATION STUDY - one experiment at a time, plus data checks, reports and the final comparison.

Run from the project root (the notebook does this for you):

    python "Extra Updates/run_ablations.py" --step verify-data
    python "Extra Updates/run_ablations.py" --step prepare-ast
    python "Extra Updates/run_ablations.py" --step prepare-semantic          # label embeddings + B0 cosine baseline
    python "Extra Updates/run_ablations.py" --experiment A2 --backbone codet5_small
    python "Extra Updates/run_ablations.py" --experiment B1 B2 B3 B4 --backbone both
    python "Extra Updates/run_ablations.py" --experiment A2 --backbone codebert --mode evaluate   # saved checkpoint only
    python "Extra Updates/run_ablations.py" --experiment A3 --backbone codebert --mode check      # verify frozen layers only
    python "Extra Updates/run_ablations.py" --step summary                   # reports + tables + figures (no training)
    python "Extra Updates/run_ablations.py" --step summary --regenerate      # also rewrite existing individual reports

Experiment ids (rows of the ablation tables):
    Task A   A1 original baseline (EXISTING, read from outputs/, never retrained)   A2 +pairwise
             A3 +AST     A4 +pairwise +AST     (A1r = optional re-run of the baseline in the new pipeline)
    Task B   B1 neural baseline   B2 +semantic labels   B3 +AST   B4 +semantic labels +AST
             (B0 = optional zero-shot cosine baseline, independent of the backbone)

Finished experiments are skipped (--force retrains); an interrupted run resumes from the last epoch.
After every training / evaluation run the summary step runs automatically, so the individual reports and
EXTRA_outputs/extra_classification_report.md are always up to date. The summary step reads ONLY saved
predictions: it never trains, never loads a model, and marks every experiment without results as "Pending".
Every result goes to EXTRA_outputs/ - nothing in outputs/ is ever written.
"""

import argparse
import gc
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE, _HERE.parent):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import ast_features                                                 # noqa: E402
import semantic_labels                                              # noqa: E402
from extended_models import (AST_LOG, BACKBONE_TITLES, ERROR_LOG, EXISTING_BASELINE, EXPERIMENTS,   # noqa: E402
                             EXTRA_CONFIG, EXTRA_DIRS, EXTRA_ROOT, MASTER_REPORT, MIN_CLASS_SUPPORT,
                             MIN_LANGUAGE_EXAMPLES, REPORT_CLASS_ORDER, SPLITS, bootstrap_macro_f1_interval,
                             check_split_integrity, ensure_extra_dirs, is_finished, load_task_data,
                             prediction_file, regenerate_reports, report_paths, run_cosine_baseline,
                             run_experiment, run_paths, saved_run_matches_spec, task_a_metrics, task_b_metrics,
                             training_config)
from src import config                                             # noqa: E402
from src import visualization as viz                                # noqa: E402
from src.evaluation import bootstrap_f1_interval, load_test_predictions   # noqa: E402
from src.preprocessing import load_binary_splits                    # noqa: E402
from src.utils import get_device, load_json, markdown_table, save_json   # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve       # noqa: E402

TASK_A_ROWS = ["A1", "A2", "A3", "A4", "A1r"]
TASK_B_ROWS = ["B1", "B2", "B3", "B4"]
BACKBONES = list(EXTRA_CONFIG["backbones"])
LANGUAGES = ast_features.DELULU_LANGUAGES            # the seven dataset languages, fixed order

A_METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1", "roc_auc", "pr_auc",
             "pairwise_accuracy", "pairwise_accuracy_logits"]
B_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
PRIMARY = {"A": "f1", "B": "macro_f1"}                 # metric used to name the best model of each task
CI_PREFIX = {"A": "f1", "B": "macro_f1"}               # bootstrap interval stored for this metric
DELTA_METRICS = {"A": ["accuracy", "f1", "macro_f1", "weighted_f1", "roc_auc"],
                 "B": ["accuracy", "macro_f1", "weighted_f1"]}
# (variant, reference, what the comparison measures) - the rows of the ablation comparison
COMPARISONS = {
    "A": [("A2", "A1", "effect of pairwise learning"), ("A3", "A1", "effect of AST features"),
          ("A4", "A1", "pairwise + AST vs baseline"), ("A4", "A2", "adding AST to pairwise learning"),
          ("A4", "A3", "adding pairwise learning to AST"), ("A1r", "A1", "pipeline only (re-run vs original)")],
    "B": [("B2", "B1", "effect of semantic labels"), ("B3", "B1", "effect of AST features"),
          ("B4", "B1", "semantic labels + AST vs baseline"), ("B4", "B2", "adding AST to semantic labels"),
          ("B4", "B3", "adding semantic labels to AST")],
}
PROJECT_TITLE = "Detecting Hallucinations in LLM-Generated Code Using Neural Networks and Pretrained Code Models"


def _log_error(context):
    """Append the current exception to EXTRA_outputs/logs/errors_and_warnings.log."""
    ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | ERROR in {context}\n{traceback.format_exc()}\n")


# ---------------------------------------------------------------------------
# Preparation steps
# ---------------------------------------------------------------------------
def verify_data():
    """Check that the saved split is reused, pairs are complete and disjoint, Task B matches Task A, and the
    data contains exactly the seven languages of ast_features.DELULU_LANGUAGES."""
    ensure_extra_dirs()
    data_a, data_b = load_task_data("A"), load_task_data("B")
    report = check_split_integrity(data_a, data_b)
    languages = pd.concat({s: d[d["completion_type"] == "hallucinated"]["language"].value_counts()
                           for s, d in data_a.items()}, axis=1).fillna(0).astype(int)
    languages["ast_parser_specification"] = [str(language) in ast_features.LANGUAGE_SPECS
                                             for language in languages.index]
    print("Splits (from data/processed/, no new split is created):")
    for split, info in report.items():
        print(f"  {split:<10} {info}")
    print("\nBenchmark items per language and whether an AST specification exists:")
    print(languages.to_string())
    present = set(languages.index)
    missing, unexpected = sorted(set(LANGUAGES) - present), sorted(present - set(LANGUAGES))
    if missing:
        print(f"WARNING: dataset languages without any item: {missing}")
    if unexpected:
        print(f"WARNING: languages in the data that are NOT one of the seven dataset languages: {unexpected} "
              f"- they get the missing-value fallback vector and are reported separately.")
    if not missing and not unexpected:
        print(f"\nThe data contains exactly the seven dataset languages: {LANGUAGES}")
    print("Whether each grammar actually LOADS is checked in the next step (prepare-ast).")
    save_json({"splits": report, "languages": LANGUAGES, "missing_languages": missing,
               "unexpected_languages": unexpected, "outputs_dir_untouched": str(config.OUTPUT_DIR),
               "extra_outputs_dir": str(EXTRA_ROOT)}, EXTRA_DIRS["metrics"] / "data_verification.json")
    print("\nAll checks passed.")


def prepare_ast(force=False):
    """Parse every example once (CPU) and cache the structural features + parse statistics."""
    ensure_extra_dirs()
    tables = ast_features.get_ast_features(load_binary_splits(), EXTRA_DIRS["features"], force=force,
                                           log_file=AST_LOG)
    stats = ast_features.parse_statistics(tables)
    print(f"\nAST vector: {len(ast_features.FEATURE_NAMES)} raw features + {len(ast_features.MASKED_FEATURES)} "
          f"missing-value indicators = {ast_features.AST_DIM} inputs per example")
    print("\nParse statistics (nothing is dropped; failures use the fallback vector):")
    print(stats.to_string(index=False))
    print(f"\nSaved: {EXTRA_DIRS['features'] / 'ast_parse_stats.csv'}   log: {AST_LOG}")
    plot_ast_statistics()


def prepare_semantic(force=False):
    """Embed the four category descriptions once and run the optional zero-shot cosine baseline (B0)."""
    ensure_extra_dirs()
    embeddings = semantic_labels.get_label_embeddings(config.CATEGORY_NAMES, EXTRA_DIRS["features"] / "label_embeddings.pt",
                                                      get_device(), force=force)
    similarity = (embeddings @ embeddings.T).numpy()
    print("Category descriptions:")
    for name in config.CATEGORY_NAMES:
        print(f"  {name:<18} {semantic_labels.CATEGORY_DESCRIPTIONS[name]}")
    print(f"\nLabel embeddings {tuple(embeddings.shape)} saved -> {EXTRA_DIRS['features'] / 'label_embeddings.pt'}")
    print("Cosine similarity between the category embeddings:\n" +
          pd.DataFrame(similarity, index=config.CATEGORY_NAMES, columns=config.CATEGORY_NAMES).round(3).to_string())
    run_cosine_baseline(force=force)


# ---------------------------------------------------------------------------
# Running experiments
# ---------------------------------------------------------------------------
def run_many(experiments, backbones, mode="train", force=False):
    """Experiments run one after another; GPU memory is released after each. Then the reports are refreshed."""
    for backbone in backbones:
        for exp_id in experiments:
            try:
                if exp_id == "A1":
                    print("A1 is the EXISTING baseline - it is read from outputs/ and never retrained: "
                          f"{EXISTING_BASELINE[backbone]}")
                elif exp_id == "B0":
                    run_cosine_baseline(force=force)
                else:
                    run_experiment(exp_id, backbone, mode=mode, force=force)
            except Exception:
                _log_error(f"{exp_id} / {backbone} / mode {mode}")
                raise
            gc.collect()
    if mode != "check":
        try:                                          # a report problem must not hide a finished training run
            make_summary()
        except Exception:
            _log_error("summary after the experiments")
            print(f"WARNING: the summary step failed (see {ERROR_LOG}). The experiment outputs are saved; "
                  f"re-run it with:  --step summary")


# ---------------------------------------------------------------------------
# Ablation tables (read saved predictions only)
# ---------------------------------------------------------------------------
def _saved_predictions(exp_id, backbone):
    """(test predictions or None, status). A1 = the existing baseline, read-only from outputs/."""
    if EXPERIMENTS[exp_id].get("existing"):
        return load_test_predictions(EXISTING_BASELINE[backbone])
    if not is_finished(exp_id, backbone):
        return None, "Pending"
    if not saved_run_matches_spec(exp_id, backbone):
        return None, "stale (config mismatch)"
    return pd.read_csv(prediction_file(run_paths(exp_id, backbone), "test")), None


def build_task_a_table():
    rows = []
    for backbone in BACKBONES:
        for exp_id in TASK_A_ROWS:
            predictions, status = _saved_predictions(exp_id, backbone)
            if exp_id == "A1r" and predictions is None:
                continue                                           # optional row: only shown when it was run
            row = {"backbone": backbone, "experiment": exp_id, "setup": EXPERIMENTS[exp_id]["title"],
                   "display_name": EXPERIMENTS[exp_id]["title"], "status": status or "completed"}
            if predictions is None:
                row.update({m: np.nan for m in A_METRICS + ["f1_ci_low", "f1_ci_high"]})
            else:
                metrics = task_a_metrics(predictions)
                low, high = bootstrap_f1_interval(predictions)
                row.update({m: np.nan if metrics[m] is None else metrics[m] for m in A_METRICS})
                row.update({"f1_ci_low": low, "f1_ci_high": high})
            rows.append(row)
    return pd.DataFrame(rows)


def build_task_b_table():
    rows = []
    for backbone in BACKBONES + ["shared"]:
        for exp_id in (["B0"] if backbone == "shared" else TASK_B_ROWS):
            row = {"backbone": backbone, "experiment": exp_id, "setup": EXPERIMENTS[exp_id]["title"],
                   "display_name": EXPERIMENTS[exp_id]["title"]}
            predictions, status = _saved_predictions(exp_id, backbone)
            if predictions is None:
                if backbone != "shared":                           # B0 is optional: only shown when it was run
                    rows.append({**row, "status": status, **{m: np.nan for m in B_METRICS}})
                continue
            metrics = task_b_metrics(predictions["label"], predictions["pred"])
            low, high = bootstrap_macro_f1_interval(predictions["label"], predictions["pred"])
            row.update({"status": "completed", **{m: metrics[m] for m in B_METRICS},
                        "macro_f1_ci_low": low, "macro_f1_ci_high": high})
            for name, scores in metrics["per_class"].items():
                for key in ["precision", "recall", "f1", "support"]:
                    row[f"{key}_{name}"] = scores[key]
            rows.append(row)
    return pd.DataFrame(rows)


def load_per_language(table):
    """Long table (backbone, experiment, language, metrics...) from the per-language CSVs of completed runs."""
    frames = []
    for _, row in table[table["status"] == "completed"].iterrows():
        path = report_paths(row["experiment"], row["backbone"])["per_language_csv"]
        if path.exists():
            frames.append(pd.read_csv(path).assign(backbone=row["backbone"], experiment=row["experiment"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_delta_table(task, table):
    """Every comparison of COMPARISONS[task]: metric differences, verdict and bootstrap-interval overlap."""
    rows, metrics, ci = [], DELTA_METRICS[task], CI_PREFIX[task]
    for backbone in BACKBONES:
        done = table[(table["backbone"] == backbone) & (table["status"] == "completed")].set_index("experiment")
        for variant, reference, meaning in COMPARISONS[task]:
            row = {"backbone": backbone, "variant": variant, "reference": reference, "comparison": meaning}
            if variant not in done.index or reference not in done.index:
                if variant == "A1r" and variant not in done.index:
                    continue                                       # optional comparison
                rows.append({**row, "verdict": "Pending"})
                continue
            a, b = done.loc[variant], done.loc[reference]
            deltas = {f"delta_{m}": float(a[m] - b[m]) for m in metrics}
            if all(d > 0 for d in deltas.values()):
                verdict = "improved on all listed metrics"
            elif all(d <= 0 for d in deltas.values()):
                verdict = "no improvement on any listed metric"
            else:
                verdict = "mixed"
            overlap = not (a[f"{ci}_ci_low"] > b[f"{ci}_ci_high"] or b[f"{ci}_ci_low"] > a[f"{ci}_ci_high"])
            rows.append({**row, **deltas, "verdict": verdict,
                         f"{ci}_intervals_overlap": overlap})
    return pd.DataFrame(rows)


def build_language_deltas(task, per_language):
    """Per language: change of the primary metric for every comparison (only reliable languages are counted)."""
    rows, metric = [], PRIMARY[task]
    if per_language.empty:
        return pd.DataFrame()
    for backbone in BACKBONES:
        for variant, reference, meaning in COMPARISONS[task]:
            a = per_language[(per_language["backbone"] == backbone) & (per_language["experiment"] == variant)]
            b = per_language[(per_language["backbone"] == backbone) & (per_language["experiment"] == reference)]
            if a.empty or b.empty:
                continue
            a, b = a.set_index("language"), b.set_index("language")
            for language in [l for l in LANGUAGES if l in a.index and l in b.index]:
                rows.append({"backbone": backbone, "variant": variant, "reference": reference,
                             "comparison": meaning, "language": language,
                             f"{reference}_{metric}": b.loc[language, metric],
                             f"{variant}_{metric}": a.loc[language, metric],
                             "delta": a.loc[language, metric] - b.loc[language, metric],
                             "n_examples": int(a.loc[language, "n_examples"]),
                             "reliable": bool(a.loc[language, "reliable"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------
def _md(df, columns, pending_status=True):
    """Markdown table; rows that are not completed show 'Pending' instead of numbers, missing values 'n/a'."""
    if df.empty:
        return "_No rows yet._"
    columns = [c for c in columns if c in df.columns]
    shown = df[columns].astype(object).where(pd.notna(df[columns]), "n/a")
    if pending_status and "status" in df.columns:
        metric_columns = [c for c in columns if c not in ("backbone", "experiment", "setup", "status")]
        shown.loc[df["status"] != "completed", metric_columns] = "Pending"
    return markdown_table(shown, index=False, float_format="{:.4f}")


def _report_section(exp_id, backbone, task, status):
    """Classification report (from the individual JSON) + per-language table of one experiment."""
    title = f"{EXPERIMENTS[exp_id]['title']} - {BACKBONE_TITLES.get(backbone, backbone)}"
    files = report_paths(exp_id, backbone)
    lines = [f"#### {title}", ""]
    if status != "completed" or not files["json"].exists():
        command = (f"`--experiment {exp_id} --backbone {backbone}`" if not EXPERIMENTS[exp_id].get("existing")
                   else "the original baseline predictions in `outputs/metrics/predictions/`")
        return lines + [f"**Pending** - no test predictions yet ({status}); needs {command}.", ""]
    report = load_json(files["json"])
    metrics, class_report = report["metrics"], report["classification_report"]
    rows = [{"class": name, **{k: class_report[name][k] for k in ["precision", "recall", "f1-score", "support"]}}
            for name in report["class_order"]]
    for average in ["macro avg", "weighted avg"]:
        rows.append({"class": average, **{k: class_report[average][k] for k in ["precision", "recall", "f1-score",
                                                                                 "support"]}})
    rows.append({"class": "accuracy", "precision": "", "recall": "", "f1-score": metrics["accuracy"],
                 "support": report["n_examples"]})
    lines += [f"Test examples: {report['n_examples']} | files: `{files['txt'].name}`, `{files['json'].name}`", "",
              markdown_table(pd.DataFrame(rows), index=False, float_format="{:.4f}"), ""]
    if task == "A":
        logits = metrics.get("pairwise_accuracy_logits")
        lines.append(f"ROC-AUC {metrics['roc_auc']:.4f} | PR-AUC {metrics['pr_auc']:.4f} | pairwise accuracy "
                     f"(probabilities) {metrics['pairwise_accuracy']:.4f} | pairwise accuracy (logits) "
                     f"{'n/a (no logits saved)' if logits is None else f'{logits:.4f}'} | F1 95% CI "
                     f"[{metrics['f1_ci_low']:.4f}, {metrics['f1_ci_high']:.4f}]")
        language_columns = ["language", "n_examples", "accuracy", "precision", "recall", "f1", "macro_f1",
                            "weighted_f1", "pairwise_accuracy", "ast_parse_success_rate", "reliable"]
    else:
        lines.append(f"Macro precision {metrics['macro_precision']:.4f} | macro recall {metrics['macro_recall']:.4f} | "
                     f"macro F1 {metrics['macro_f1']:.4f} | weighted F1 {metrics['weighted_f1']:.4f} | macro-F1 95% CI "
                     f"[{metrics['macro_f1_ci_low']:.4f}, {metrics['macro_f1_ci_high']:.4f}]")
        lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                  markdown_table(pd.DataFrame(report["confusion_matrix"]["rows_true_columns_predicted"],
                                              index=report["class_order"], columns=report["class_order"])
                                 .rename_axis("true \\ predicted")), ""]
        language_columns = ["language", "n_examples", "accuracy", "macro_precision", "macro_recall", "macro_f1",
                            "weighted_f1", "ast_parse_success_rate", "reliable"]
    per_language = pd.DataFrame(report["per_language"])
    lines += ["", f"Per language (`reliable = False`: fewer than {MIN_LANGUAGE_EXAMPLES} test examples, not "
                  f"conclusive):", "", _md(per_language, language_columns, pending_status=False), ""]
    if task == "B":
        lines += [f"Per-language per-class precision / recall / F1 / support: `{files['per_language_per_class_csv'].name}` "
                  f"(classes with support < {MIN_CLASS_SUPPORT} in a language are flagged).", ""]
    return lines


def _language_pivot(per_language, task, backbone):
    """Primary metric: rows = languages, columns = experiments (one backbone)."""
    if per_language.empty:
        return pd.DataFrame()
    part = per_language[per_language["backbone"] == backbone]
    if part.empty:
        return pd.DataFrame()
    pivot = part.pivot_table(index="language", columns="experiment", values=PRIMARY[task])
    order = [l for l in LANGUAGES if l in pivot.index]
    columns = [e for e in (TASK_A_ROWS if task == "A" else TASK_B_ROWS) if e in pivot.columns]
    return pivot.loc[order, columns]


def _ast_language_table():
    """Parse statistics aggregated over the three splits, one row per dataset language (None if not prepared)."""
    path = EXTRA_DIRS["features"] / "ast_parse_stats.csv"
    if not path.exists():
        return None, None
    stats = pd.read_csv(path)
    counts = ["total", "ok", "parse_errors", "unsupported_language", "parser_unavailable", "extraction_error"]
    rates = [c for c in ["pct_completion_parse_error", "pct_with_identifier_refs", "pct_with_calls",
                         "pct_structural_features_missing"] if c in stats]
    rows = []
    for language, group in stats.groupby("language"):
        totals = {c: int(group[c].sum()) for c in counts}
        weights = group["total"].to_numpy()
        row = {"language": language, **totals,
               "success_rate": totals["ok"] / totals["total"],
               "parsed_rate": (totals["ok"] + totals["parse_errors"]) / totals["total"],
               "failure_rate": 1 - (totals["ok"] + totals["parse_errors"]) / totals["total"]}
        row.update({c: float((group[c].to_numpy() * weights).sum() / weights.sum()) for c in rates})
        rows.append(row)
    table = pd.DataFrame(rows)
    order = [l for l in LANGUAGES if l in set(table["language"])] + sorted(set(table["language"]) - set(LANGUAGES))
    table = table.set_index("language").loc[order].reset_index()
    overall = {c: int(table[c].sum()) for c in counts}
    overall["success_rate"] = overall["ok"] / overall["total"]
    overall["parsed_rate"] = (overall["ok"] + overall["parse_errors"]) / overall["total"]
    overall["failure_rate"] = 1 - overall["parsed_rate"]
    return table, overall


def _best_line(table, task):
    done = table[(table["status"] == "completed") & (table["backbone"] != "shared")]
    if done.empty:
        return f"- Best Task {task} model by {PRIMARY[task]}: **Pending** (no completed experiment)."
    metric, ci = PRIMARY[task], CI_PREFIX[task]
    best = done.loc[done[metric].idxmax()]
    close = [f"{r['experiment']}/{r['backbone']}" for _, r in done.iterrows()
             if (r["experiment"], r["backbone"]) != (best["experiment"], best["backbone"])
             and r[f"{ci}_ci_high"] >= best[f"{ci}_ci_low"]]
    note = (f"its 95% interval overlaps with {close}, so it is not clearly better than those" if close
            else "its 95% interval does not overlap with any other completed model")
    return (f"- Best Task {task} model by {metric} among the completed ones: **{best['setup']} - "
            f"{BACKBONE_TITLES[best['backbone']]}** ({metric} {best[metric]:.4f}); {note}.")


def _effect_lines(task, deltas, language_deltas, variant, reference, question):
    lines = [f"- {question}"]
    rows = deltas[(deltas["variant"] == variant) & (deltas["reference"] == reference)] if not deltas.empty else deltas
    for backbone in BACKBONES:
        row = rows[rows["backbone"] == backbone] if not rows.empty else rows
        if row.empty or row.iloc[0]["verdict"] == "Pending":
            lines.append(f"  - {BACKBONE_TITLES[backbone]}: **Pending** ({variant} or {reference} not available).")
            continue
        row = row.iloc[0]
        ci = f"{CI_PREFIX[task]}_intervals_overlap"
        changes = ", ".join(f"{m} {row[f'delta_{m}']:+.4f}" for m in DELTA_METRICS[task])
        consistency = ""
        if not language_deltas.empty:
            part = language_deltas[(language_deltas["backbone"] == backbone) & (language_deltas["variant"] == variant)
                                   & (language_deltas["reference"] == reference) & language_deltas["reliable"]]
            if len(part):
                consistency = (f"; {PRIMARY[task]} higher in {int((part['delta'] > 0).sum())} of {len(part)} languages "
                               f"with enough test examples")
        lines.append(f"  - {BACKBONE_TITLES[backbone]}: {row['verdict']} ({changes}); bootstrap intervals "
                     f"{'overlap - the difference may be noise' if row[ci] else 'do not overlap'}{consistency}.")
    return lines


# ---------------------------------------------------------------------------
# The master report
# ---------------------------------------------------------------------------
def write_master_report(table_a, table_b, per_language_a, per_language_b, deltas, language_deltas):
    lines = [f"# Extra experiments - consolidated classification report", "",
             f"_Generated {datetime.now():%Y-%m-%d %H:%M} from the saved test predictions. Every number comes from "
             f"those files; nothing is typed in by hand. Experiments without results are marked **Pending**. "
             f"Regenerate with `python \"Extra Updates/run_ablations.py\" --step summary` (no training)._", ""]

    # ---- Section 1 ----
    counts = {s: pd.read_csv(config.PROCESSED_DIR / f"{s}.csv", usecols=["language"])["language"].value_counts()
              for s in SPLITS}
    language_counts = pd.DataFrame(counts).reindex(LANGUAGES).fillna(0).astype(int)
    language_counts["total"] = language_counts.sum(axis=1)
    lines += ["## 1. Project and experiment overview", "",
              f"- **Project:** {PROJECT_TITLE}", "- **Dataset:** Delulu (paired golden / hallucinated completions)",
              f"- **Dataset languages:** seven - {', '.join(LANGUAGES)}", "",
              "Benchmark items per language and split (Task A has two examples per item, Task B one):", "",
              markdown_table(language_counts.rename_axis("language")), "",
              "- **Task A** - binary detection: 0 = correct (golden) completion, 1 = hallucinated completion "
              "(positive class).",
              f"- **Task B** - four-class categorisation of the hallucinated completions only: "
              f"{', '.join(REPORT_CLASS_ORDER)} (fixed report order).", "",
              "| Backbone | Pretrained model | Fine-tuned layers | Encoder LR | Precision |", "|---|---|---|---|---|"]
    for backbone in BACKBONES:
        cfg = training_config(backbone, "A")
        lines.append(f"| {BACKBONE_TITLES[backbone]} | `{config.PRETRAINED_MODELS[backbone]}` | last "
                     f"{EXTRA_CONFIG['backbones'][backbone]} + head | {cfg['encoder_learning_rate']} | "
                     f"{'fp16 mixed' if config.ENCODER_SPECS[backbone]['use_amp'] else 'fp32'} |")
    lines += ["", "| Id | Task | Configuration |", "|---|---|---|"]
    lines += [f"| {exp_id} | {spec['task']} | {spec['title']}{' (optional)' if spec.get('optional') else ''}"
              f"{' (existing, read-only)' if spec.get('existing') else ''} |" for exp_id, spec in EXPERIMENTS.items()]
    lines += ["", f"Pairwise settings: margin {EXTRA_CONFIG['pairwise']['margin']}, lambda "
                  f"{EXTRA_CONFIG['pairwise']['lambda']}. AST vector: {ast_features.AST_DIM} inputs. Model selection: "
                  f"lowest validation loss; the test split is predicted once afterwards.", ""]

    # ---- Sections 2 and 3 ----
    for task, table, per_language, rows, metrics in [("A", table_a, per_language_a, TASK_A_ROWS, A_METRICS),
                                                     ("B", table_b, per_language_b, TASK_B_ROWS, B_METRICS)]:
        heading = ("## 2. Task A - binary hallucination detection" if task == "A"
                   else "## 3. Task B - four-class hallucination categorisation")
        ci = CI_PREFIX[task]
        lines += [heading, "", "### Summary (test split)", "",
                  _md(table, ["backbone", "experiment", "setup", "status"] + metrics + [f"{ci}_ci_low", f"{ci}_ci_high"]),
                  ""]
        if task == "A":
            lines += ["A1 is the original experiment (`outputs/`, read-only). Pairwise accuracy (probabilities) "
                      "is comparable across all rows; the logit version exists only for the new runs. AST rows: "
                      "A3, A4.", ""]
        else:
            per_class = [f"{k}_{c}" for c in REPORT_CLASS_ORDER for k in ["f1"]]
            lines += ["Per-class F1 (test):", "", _md(table, ["backbone", "experiment", "status"] + per_class), "",
                      "AST rows: B3, B4. B0 (if shown) is the zero-shot cosine baseline.", ""]
        for backbone in BACKBONES:
            lines += [f"### {BACKBONE_TITLES[backbone]}", ""]
            pivot = _language_pivot(per_language, task, backbone)
            if not pivot.empty:
                lines += [f"Per-language {PRIMARY[task]} (rows = languages, columns = experiments):", "",
                          markdown_table(pivot.astype(object).where(pd.notna(pivot), "n/a"), float_format="{:.4f}"), ""]
            for exp_id in rows:
                part = table[(table["backbone"] == backbone) & (table["experiment"] == exp_id)]
                if part.empty:
                    continue
                lines += _report_section(exp_id, backbone, task, part.iloc[0]["status"])
        if task == "B" and ((table["backbone"] == "shared") & (table["status"] == "completed")).any():
            lines += _report_section("B0", "shared", "B", "completed")

    # ---- Section 4 ----
    lines += ["## 4. AST parsing analysis", ""]
    ast_table, overall = _ast_language_table()
    if ast_table is None:
        lines += ["**Pending** - run `--step prepare-ast` first.", ""]
    else:
        lines += [f"Overall (all splits, {overall['total']} examples): parsed without any syntax error "
                  f"{overall['success_rate']:.1%}, tree built with error nodes {overall['parse_errors']} examples, "
                  f"fallback vector used (failure) {overall['failure_rate']:.1%} "
                  f"({overall['parser_unavailable']} grammar unavailable, {overall['extraction_error']} extractor "
                  f"errors, {overall['unsupported_language']} unsupported language).", "",
                  _md(ast_table, list(ast_table.columns), pending_status=False), "",
                  "- `success_rate` = no error node anywhere in prompt + completion + suffix; `parsed_rate` also counts "
                  "trees with error nodes (Tree-sitter is error tolerant, features are still extracted); "
                  "`failure_rate` = fallback vector.",
                  "- `pct_completion_parse_error` = an error / missing node touches the completion (incomplete "
                  "fragments or syntax the grammar does not accept).",
                  "- **Parser failure is not a zero count.** A failed example has `parser_available = 0` and NaN "
                  "(missing) structural features, which become 0 after standardisation together with a "
                  "`missing_<feature>` indicator; a genuine zero count has `parser_available = 1`.", "",
                  "Features that are not extracted (marked missing) per language:", "",
                  "| Language | Features marked missing |", "|---|---|"]
        lines += [f"| {language} | {', '.join(sorted(ast_features.LANGUAGE_SPECS[language]['unavailable'])) or 'none'} |"
                  for language in LANGUAGES]
        warnings_found = []
        if AST_LOG.exists():
            warnings_found = list(dict.fromkeys(line.strip() for line in AST_LOG.read_text(encoding="utf-8").splitlines()
                                                if "WARNING" in line))
        lines += ["", "Parser warnings (`logs/ast_parsing.log`):", ""]
        lines += [f"- {w}" for w in warnings_found[-20:]] or ["- none recorded"]
        lines += ["", "Structural counts are read from the syntax tree; the heuristic checks (unresolved / unseen "
                  "names, argument-count mismatch, new imports) are approximate name matching, not a compiler or "
                  "type checker, and cannot detect every semantic hallucination.", ""]

    # ---- Section 5 ----
    lines += ["## 5. Ablation study comparison", "",
              "Differences are variant minus reference on the test split. 'improved on all listed metrics' needs "
              "every listed metric to increase; one higher metric alone is not called an improvement.", ""]
    for task in ["A", "B"]:
        part = deltas[task]
        ci = f"{CI_PREFIX[task]}_intervals_overlap"
        lines += [f"### Task {task}", "",
                  _md(part, ["backbone", "variant", "reference", "comparison"] +
                      [f"delta_{m}" for m in DELTA_METRICS[task]] + ["verdict", ci], pending_status=False), ""]
        if not language_deltas[task].empty:
            summary = (language_deltas[task][language_deltas[task]["reliable"]]
                       .groupby(["backbone", "variant", "reference"])["delta"]
                       .agg(languages_improved=lambda d: int((d > 0).sum()), languages_compared="count",
                            mean_delta="mean").reset_index())
            lines += [f"Per-language change of {PRIMARY[task]} (only languages with at least {MIN_LANGUAGE_EXAMPLES} "
                      f"test examples; full table in `ablation_per_language_deltas_task{task}.csv`):", "",
                      _md(summary, list(summary.columns), pending_status=False), ""]

    # ---- Section 6 ----
    pending = [f"{r['experiment']}/{r['backbone']}" for t in (table_a, table_b) for _, r in t.iterrows()
               if r["status"] != "completed"]
    lines += ["## 6. Final observations", "", _best_line(table_a, "A"), _best_line(table_b, "B")]
    lines += _effect_lines("A", deltas["A"], language_deltas["A"], "A2", "A1", "Does pairwise learning improve Task A?")
    lines += _effect_lines("B", deltas["B"], language_deltas["B"], "B2", "B1", "Do semantic labels improve Task B?")
    lines += _effect_lines("A", deltas["A"], language_deltas["A"], "A3", "A1", "Do AST features improve Task A?")
    lines += _effect_lines("B", deltas["B"], language_deltas["B"], "B3", "B1", "Do AST features improve Task B?")
    lines += _effect_lines("A", deltas["A"], language_deltas["A"], "A4", "A2", "Does the combined A4 beat pairwise alone (A2)?")
    lines += _effect_lines("A", deltas["A"], language_deltas["A"], "A4", "A3", "Does the combined A4 beat AST alone (A3)?")
    lines += _effect_lines("B", deltas["B"], language_deltas["B"], "B4", "B2", "Does the combined B4 beat semantic labels alone (B2)?")
    lines += _effect_lines("B", deltas["B"], language_deltas["B"], "B4", "B3", "Does the combined B4 beat AST alone (B3)?")
    lines += ["", "**Limitations.** One seed; about 300 test items (22-57 per language), so per-language results are "
              "noisy and small differences are often inside the bootstrap intervals. The new runs use a new training "
              "loop (compare A1r with A1 to see the effect of the pipeline alone)."]
    if pending:
        lines += ["", f"**Incomplete results:** {len(pending)} experiment(s) are Pending or stale ({', '.join(pending)}). "
                      "Any observation that involves them is not available yet, and the conclusions above are "
                      "preliminary."]
    MASTER_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved the master report: {MASTER_REPORT}")


# ---------------------------------------------------------------------------
# Summary step: individual reports -> tables -> master report -> figures
# ---------------------------------------------------------------------------
def make_summary(regenerate=False):
    """Reads saved predictions only. regenerate=True rewrites individual reports that already exist."""
    ensure_extra_dirs()
    print("Individual reports (from saved test predictions):")
    for backbone in BACKBONES:
        for exp_id in TASK_A_ROWS + TASK_B_ROWS:
            status = regenerate_reports(exp_id, backbone, force=regenerate)
            if not (exp_id == "A1r" and status == "Pending"):
                print(f"  {report_paths(exp_id, backbone)['stem']:<34} {status}")
    status_b0 = regenerate_reports("B0", "shared", force=regenerate)
    if status_b0 != "Pending":
        print(f"  {report_paths('B0', 'shared')['stem']:<34} {status_b0}")

    table_a, table_b = build_task_a_table(), build_task_b_table()
    per_language_a, per_language_b = load_per_language(table_a), load_per_language(table_b)
    deltas = {"A": build_delta_table("A", table_a), "B": build_delta_table("B", table_b)}
    language_deltas = {"A": build_language_deltas("A", per_language_a), "B": build_language_deltas("B", per_language_b)}
    metrics_dir = EXTRA_DIRS["metrics"]
    table_a.to_csv(metrics_dir / "ablation_taskA_summary.csv", index=False)
    table_b.to_csv(metrics_dir / "ablation_taskB_summary.csv", index=False)
    for task, per_language in [("A", per_language_a), ("B", per_language_b)]:
        per_language.to_csv(metrics_dir / f"ablation_per_language_task{task}.csv", index=False)
        deltas[task].to_csv(metrics_dir / f"ablation_deltas_task{task}.csv", index=False)
        language_deltas[task].to_csv(metrics_dir / f"ablation_per_language_deltas_task{task}.csv", index=False)
    write_master_report(table_a, table_b, per_language_a, per_language_b, deltas, language_deltas)
    make_figures(table_a, table_b, per_language_a, per_language_b)
    plot_ast_statistics()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_ast_statistics():
    """Bar chart of parse success / partial parse / failure per dataset language."""
    ast_table, _ = _ast_language_table()
    if ast_table is None:
        return
    chart = ast_table.assign(display_name=ast_table["language"])
    metrics = ["success_rate", "parsed_rate", "failure_rate"] + (
        ["pct_completion_parse_error"] if "pct_completion_parse_error" in chart else [])
    viz.plot_grouped_metrics(chart, metrics, "AST parsing per language (all splits)",
                             EXTRA_DIRS["figures"] / "ast_parse_statistics.png")


def make_figures(table_a, table_b, per_language_a, per_language_b):
    figures = EXTRA_DIRS["figures"]
    for backbone in BACKBONES:
        done = table_a[(table_a["backbone"] == backbone) & (table_a["status"] == "completed")]
        if len(done) >= 2:
            viz.plot_grouped_metrics(done, ["accuracy", "precision", "recall", "f1", "roc_auc", "pairwise_accuracy"],
                                     f"Task A ablation - {BACKBONE_TITLES[backbone]}",
                                     figures / f"ablation_taskA_{backbone}.png")
            roc_curves, pr_curves = [], []
            for _, row in done.iterrows():
                predictions, _ = _saved_predictions(row["experiment"], backbone)
                fpr, tpr, _ = roc_curve(predictions["label"], predictions["score"])
                precision, recall, _ = precision_recall_curve(predictions["label"], predictions["score"])
                roc_curves.append((row["display_name"], fpr, tpr, row["roc_auc"]))
                pr_curves.append((row["display_name"], recall, precision, row["pr_auc"]))
            viz.plot_curves(roc_curves, "roc", figures / f"ablation_taskA_{backbone}_roc.png")
            viz.plot_curves(pr_curves, "pr", figures / f"ablation_taskA_{backbone}_pr.png")
        done_b = table_b[(table_b["backbone"] == backbone) & (table_b["status"] == "completed")]
        if len(done_b) >= 2:
            viz.plot_grouped_metrics(done_b, ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"],
                                     f"Task B ablation - {BACKBONE_TITLES[backbone]}",
                                     figures / f"ablation_taskB_{backbone}.png")
            per_class = pd.DataFrame({row["display_name"]: [row[f"recall_{c}"] for c in REPORT_CLASS_ORDER]
                                      for _, row in done_b.iterrows()}, index=REPORT_CLASS_ORDER).T
            viz.plot_per_category(per_class, f"Task B per-class recall - {BACKBONE_TITLES[backbone]}",
                                  figures / f"ablation_taskB_{backbone}_per_class_recall.png")
        # Per-language charts: languages on the x axis, one bar per completed experiment.
        for task, per_language in [("A", per_language_a), ("B", per_language_b)]:
            pivot = _language_pivot(per_language, task, backbone)
            if pivot.empty:
                continue
            chart = pivot.reset_index().assign(display_name=lambda d: d["language"])
            viz.plot_grouped_metrics(chart, list(pivot.columns),
                                     f"Task {task} per-language {PRIMARY[task]} - {BACKBONE_TITLES[backbone]}",
                                     figures / f"per_language_task{task}_{backbone}.png")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extended ablation study (run from the project root).")
    parser.add_argument("--step", default="run",
                        choices=["run", "verify-data", "prepare-ast", "prepare-semantic", "summary"])
    parser.add_argument("--experiment", nargs="+", default=[], choices=list(EXPERIMENTS),
                        help="experiment id(s), e.g. A2 or B1 B2 B3 B4")
    parser.add_argument("--backbone", default="codet5_small", choices=BACKBONES + ["both"])
    parser.add_argument("--mode", default="train", choices=["train", "evaluate", "check"])
    parser.add_argument("--force", action="store_true", help="retrain / recompute even if results exist")
    parser.add_argument("--regenerate", action="store_true",
                        help="summary: rewrite individual reports that already exist (from saved predictions)")
    args = parser.parse_args()
    if args.step == "verify-data":
        verify_data()
    elif args.step == "prepare-ast":
        prepare_ast(args.force)
    elif args.step == "prepare-semantic":
        prepare_semantic(args.force)
    elif args.step == "summary":
        make_summary(regenerate=args.regenerate)
    else:
        if not args.experiment:
            parser.error("--experiment is required for --step run (e.g. --experiment A2)")
        run_many(args.experiment, BACKBONES if args.backbone == "both" else [args.backbone], args.mode, args.force)
