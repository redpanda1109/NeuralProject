"""
EXTENDED MODELS - the model, the data pipeline, the training loop and the evaluation of the
extended ablation study (CodeT5-small last 2 layers, CodeBERT last 4 layers).

Everything that already existed in `src/` is REUSED, not copied:
    tokenisation + input window ........ src.pretrained_models.encode_examples / make_collate_fn
    completion pooling (mean+max) ...... src.training.pool_completion
    layer freezing + safety check ...... src.finetuning.unfreeze_last_n_layers / verify_trainable_layers
    checkpoint helpers ................. src.training.save_trainable_state / load_trainable_state
    metrics, bootstrap CI, pair metric . src.evaluation
    plots .............................. src.visualization
and nothing in `outputs/` is written: all new files go to `EXTRA_outputs/`.

The model is the ORIGINAL architecture with three optional additions
--------------------------------------------------------------------
    input window -> pretrained encoder (last N layers trainable) -> mean+max pooling over the
    completion tokens  (2 x hidden)
        [+ AST vector -> Linear -> ReLU -> Dropout   (64)]            <- AST fusion (feature 3)
    -> Dropout -> Linear(.., 256) -> ReLU -> Dropout -> output layer
        Task A : Linear(256, 1)  one hallucination LOGIT  (BCE, optionally + pairwise ranking loss)
        Task B : Linear(256, 4)  four class scores        (cross-entropy)
                 or SemanticLabelScorer(256 -> 384 -> cosine with the label embeddings)  (feature 1)

With no addition switched on, Task A is exactly the original head (2H -> 256 -> 1).

Experiment ids (see EXPERIMENTS):  A1 A2 A3 A4 (Task A)   B1 B2 B3 B4 (Task B)
"""

import gc
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_curve)
from torch import nn
from torch.utils.data import DataLoader

# "Extra Updates" contains a space, so it cannot be imported as a package: its folder (and the
# project root, for `from src import ...`) are put on sys.path instead.
_HERE = Path(__file__).resolve().parent
for _folder in (_HERE, _HERE.parent):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import ast_features          # noqa: E402  (Extra Updates/ast_features.py)
import pairwise_learning     # noqa: E402
import semantic_labels       # noqa: E402

from src import config                                                                  # noqa: E402
from src import visualization as viz                                                    # noqa: E402
from src.evaluation import (bootstrap_f1_interval, compute_binary_metrics, load_test_predictions,  # noqa: E402
                            pairwise_accuracy, prediction_path)
from src.finetuning import unfreeze_last_n_layers, verify_trainable_layers              # noqa: E402
from src.preprocessing import hallucinated_only, load_binary_splits, load_split         # noqa: E402
from src.pretrained_models import (encode_examples, load_tokenizer_and_encoder,         # noqa: E402
                                   make_collate_fn, prefix_token_ids, uses_amp)
from src.training import (count_parameters, load_trainable_state, move_to_device,       # noqa: E402
                          pool_completion, save_trainable_state)
from src.utils import get_device, load_json, save_json, set_seed                        # noqa: E402

SPLITS = ["train", "validation", "test"]

# ---------------------------------------------------------------------------
# Configuration of the extended study (everything tunable is here)
# ---------------------------------------------------------------------------
EXTRA_CONFIG = {
    # backbone -> number of final Transformer layers that are fine-tuned (same as the A1 baselines)
    "backbones": {"codet5_small": 2, "codebert": 4},
    "ast_projection_dim": 64,            # AST vector (AST_DIM) -> 64 before it is concatenated
    "new_module_learning_rate": 1e-3,    # AST projection is brand new -> larger LR (same as the Phase-4 head LR)
    "pairwise": {
        "margin": 1.0,                   # m in max(0, m + s_g - s_h); logits, so 1.0 = "clearly higher"
        "lambda": 1.0,                   # weight of the ranking loss
        "pairs_per_batch": 8,            # 8 pairs = 16 sequences per forward pass = the baseline batch size
    },
    "semantic": {"init_scale": 10.0},    # initial temperature of the cosine scores
    "eval_batch_size": 32,
    # Task-specific training budget. Task A reuses the original fine-tuning recipe
    # (config.get_finetune_config); only the head learning rate / epochs for Task B differ because
    # its head is trained from scratch on half as many examples.
    "train": {
        "A": {"batch_size": 16, "grad_accumulation_steps": 2, "max_epochs": 10, "patience": 3,
              "head_learning_rate": 1e-4, "init_head_from_frozen": True},
        "B": {"batch_size": 16, "grad_accumulation_steps": 2, "max_epochs": 15, "patience": 4,
              "head_learning_rate": 1e-3, "init_head_from_frozen": False},
    },
}

# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------
# "slug" names the report files: EXTRA_outputs/metrics/task<A|B>_<codet5|codebert>_<slug>_classification_report.*
EXPERIMENTS = {
    "A1":  {"task": "A", "pairwise": False, "ast": False, "semantic": False, "existing": True,
            "slug": "baseline", "title": "A1 original baseline"},
    "A1r": {"task": "A", "pairwise": False, "ast": False, "semantic": False, "optional": True,
            "slug": "baseline_rerun", "title": "A1r baseline re-run (extended pipeline)"},
    "A2":  {"task": "A", "pairwise": True, "ast": False, "semantic": False, "slug": "pairwise",
            "title": "A2 + pairwise"},
    "A3":  {"task": "A", "pairwise": False, "ast": True, "semantic": False, "slug": "ast", "title": "A3 + AST"},
    "A4":  {"task": "A", "pairwise": True, "ast": True, "semantic": False, "slug": "pairwise_ast",
            "title": "A4 + pairwise + AST"},
    "B0":  {"task": "B", "pairwise": False, "ast": False, "semantic": True, "zero_shot": True,
            "optional": True, "slug": "zero_shot_cosine", "title": "B0 zero-shot cosine"},
    "B1":  {"task": "B", "pairwise": False, "ast": False, "semantic": False, "slug": "baseline",
            "title": "B1 neural baseline"},
    "B2":  {"task": "B", "pairwise": False, "ast": False, "semantic": True, "slug": "semantic",
            "title": "B2 + semantic labels"},
    "B3":  {"task": "B", "pairwise": False, "ast": True, "semantic": False, "slug": "ast", "title": "B3 + AST"},
    "B4":  {"task": "B", "pairwise": False, "ast": True, "semantic": True, "slug": "semantic_ast",
            "title": "B4 + semantic + AST"},
}
BACKBONE_SHORT = {"codet5_small": "codet5", "codebert": "codebert", "shared": "shared"}   # used in report names

# Fixed class order of EVERY Task B report (tables, confusion matrices). The model's label ids still follow
# config.CATEGORY_NAMES (alphabetical: import=0, method=1, parameter=2, undefinedvariable=3); only the
# display order changes, so no label mapping of the original project is touched.
REPORT_CLASS_ORDER = ["undefinedvariable", "import", "method", "parameter"]
REPORT_CLASS_IDS = [config.CATEGORY_NAMES.index(name) for name in REPORT_CLASS_ORDER]

# Per-language / per-class results with fewer test examples than this are flagged as not conclusive.
MIN_LANGUAGE_EXAMPLES = 30
MIN_CLASS_SUPPORT = 10
# The existing Task A experiments that play the role of A1 (read-only: outputs/ is never modified).
EXISTING_BASELINE = {"codet5_small": "codet5_small_finetuned_last2", "codebert": "codebert_finetuned_last4"}
BACKBONE_TITLES = {"codet5_small": "CodeT5-small (last 2 layers)", "codebert": "CodeBERT (last 4 layers)"}

# ---------------------------------------------------------------------------
# Output folders: EVERYTHING new goes below EXTRA_outputs/, never into outputs/
# ---------------------------------------------------------------------------
EXTRA_ROOT = config.PROJECT_ROOT / "EXTRA_outputs"
# models/ = the ONLY checkpoint folder (best checkpoints + resume files: trainable encoder layers + heads).
EXTRA_DIRS = {name: EXTRA_ROOT / name for name in ["models", "metrics", "figures", "logs", "features"]}
MASTER_REPORT = EXTRA_ROOT / "extra_classification_report.md"
AST_LOG = EXTRA_DIRS["logs"] / "ast_parsing.log"
ERROR_LOG = EXTRA_DIRS["logs"] / "errors_and_warnings.log"
if EXTRA_ROOT.resolve() == Path(config.OUTPUT_DIR).resolve():
    raise RuntimeError("EXTRA_outputs must never be the same folder as the original outputs/.")


def ensure_extra_dirs():
    for folder in EXTRA_DIRS.values():
        folder.mkdir(parents=True, exist_ok=True)
    ignore = EXTRA_ROOT / ".gitignore"
    if not ignore.exists():  # model checkpoints can exceed GitHub's 100 MB file limit
        ignore.write_text("# Large model checkpoints stay on Drive / local disk, not on GitHub\n"
                          "models/\n", encoding="utf-8")
    if (EXTRA_ROOT / "checkpoints").exists():  # folder name of an earlier version of this code
        print("WARNING: EXTRA_outputs/checkpoints/ is no longer used - move its sub-folders into "
              "EXTRA_outputs/models/ to reuse or resume those runs.")


def report_paths(exp_id, backbone):
    """Individual report files (flat in EXTRA_outputs/metrics/), e.g. taskA_codet5_pairwise_classification_report.txt"""
    spec = EXPERIMENTS[exp_id]
    stem = f"task{spec['task']}_{BACKBONE_SHORT[backbone]}_{spec['slug']}"
    folder = EXTRA_DIRS["metrics"]
    return {"stem": stem,
            "txt": folder / f"{stem}_classification_report.txt",
            "json": folder / f"{stem}_classification_report.json",
            "per_language_csv": folder / f"{stem}_per_language.csv",
            "per_language_json": folder / f"{stem}_per_language.json",
            "per_class_csv": folder / f"{stem}_per_class.csv",                            # Task B only
            "per_language_per_class_csv": folder / f"{stem}_per_language_per_class.csv"}  # Task B only


def run_paths(exp_id, backbone):
    """All file locations of one experiment. Names contain the experiment id + backbone, so nothing can collide."""
    task = EXPERIMENTS[exp_id]["task"]
    group, run = f"task{task}_{backbone}", f"{exp_id}_{backbone}"
    models = EXTRA_DIRS["models"] / group
    metrics, figures = EXTRA_DIRS["metrics"] / group, EXTRA_DIRS["figures"] / group
    return {"run": run, "group": group, "task": task, "exp_id": exp_id, "backbone": backbone,
            "checkpoint": models / f"{run}_best.pt", "resume": models / f"{run}_resume.pt",
            "metrics_dir": metrics, "figures_dir": figures,
            "metrics": metrics / f"{run}_metrics.json", "history": metrics / f"{run}_history.json",
            "config": metrics / f"{run}_config.json", "reports": report_paths(exp_id, backbone)}


def prediction_file(paths, split):
    return paths["metrics_dir"] / f"{paths['run']}_predictions_{split}.csv"


def get_extra_logger(run):
    """Like src.utils.get_logger, but the log file goes to EXTRA_outputs/logs/."""
    ensure_extra_dirs()
    logger = logging.getLogger(f"extra.{run}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    log_file = logging.FileHandler(EXTRA_DIRS["logs"] / f"{run}.log", encoding="utf-8")   # training + validation
    log_file.setFormatter(formatter)
    logger.addHandler(log_file)
    # Every warning of every run is also collected in one shared file.
    warnings_file = logging.FileHandler(ERROR_LOG, encoding="utf-8")
    warnings_file.setFormatter(logging.Formatter(f"%(asctime)s | {run} | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    warnings_file.addFilter(lambda record: record.levelno >= logging.WARNING or "WARNING" in record.getMessage())
    logger.addHandler(warnings_file)
    logger.propagate = False
    return logger


def training_config(backbone, task):
    """Original fine-tuning recipe of the backbone (learning rates, decay, warm-up, clipping) + task budget."""
    return {**config.get_finetune_config(backbone), **EXTRA_CONFIG["train"][task]}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_task_data(task):
    """
    Task A: the binary splits of the project (golden = 0, hallucinated = 1; both members of a pair
            in the same split, because src/data_split.py splits BEFORE expanding the pairs).
    Task B: ONLY the hallucinated completions, labelled with their category (0..3 = config.CATEGORY_NAMES).
    The saved train/validation/test CSVs of data/processed/ are used; no new split is ever created.
    """
    if task == "A":
        return load_binary_splits()
    data = {}
    for split in SPLITS:
        df = hallucinated_only(load_split(split))       # raises if a category is unknown
        df["completion_type"] = "hallucinated"          # needed to look up the AST features
        data[split] = df
    return data


def check_split_integrity(data_a, data_b=None):
    """No pair/benchmark id may be in two splits; every pair is complete; Task B uses the same items as Task A."""
    pairwise_learning.check_pairs_disjoint(data_a)
    report = {}
    for split, df in data_a.items():
        pairs = pairwise_learning.build_pairs(df)       # raises if a pair is incomplete / duplicated
        report[split] = {"pairs": len(pairs), "binary_examples": len(df)}
        if data_b is not None:
            if set(data_b[split]["pair_id"]) != set(df["pair_id"]) or len(data_b[split]) != len(pairs):
                raise RuntimeError(f"Task B '{split}' does not contain exactly the items of Task A.")
            report[split]["taskB_examples"] = len(data_b[split])
            report[split]["taskB_categories"] = data_b[split]["category"].value_counts().to_dict()
    return report


def get_task_ast_matrices(task, data, logger, force=False):
    """
    Standardised AST feature matrices {split: float32 (n, AST_DIM)} aligned with the rows of `data`.
    The raw features are computed once for the Task A rows (golden AND hallucinated) and cached; Task B
    simply picks the hallucinated rows. The scaler is fitted on the TRAINING split of this task only.
    """
    binary = data if task == "A" else load_binary_splits()
    tables = ast_features.get_ast_features(binary, EXTRA_DIRS["features"], force=force, log_file=AST_LOG)
    raw = {}
    for split, df in data.items():
        if task == "A":
            raw[split] = ast_features.feature_matrix(tables[split])
        else:
            indexed = tables[split].set_index(["pair_id", "completion_type"])
            rows = indexed.loc[list(zip(df["pair_id"], df["completion_type"]))]
            raw[split] = rows[ast_features.FEATURE_NAMES].to_numpy(dtype=np.float32)
    scaler = ast_features.fit_scaler(raw["train"])
    ast_features.save_scaler(scaler, EXTRA_DIRS["features"] / f"ast_scaler_task{task}.json")
    logger.info(f"  AST features: {ast_features.AST_DIM} per example, standardised with TRAIN statistics")
    return {split: ast_features.apply_scaler(matrix, scaler) for split, matrix in raw.items()}


def build_examples(df, tokenizer, backbone, ast_matrix=None):
    """Token ids + completion mask (existing code) and, optionally, the AST vector of each example."""
    cfg = config.TRANSFORMER_INPUT_CONFIG
    examples = encode_examples(df, tokenizer, cfg["max_len"], cfg["completion_max_tokens"],
                               prefix_token_ids(backbone, tokenizer))
    if ast_matrix is not None:
        for example, vector in zip(examples, ast_matrix):
            example["ast"] = vector.tolist()
    return examples


def make_loaders(data, examples, tokenizer, spec, cfg, logger):
    """
    Training loader: single examples (shuffled) - or, for the pairwise experiments, PAIRS of
    (golden, hallucinated) examples built from the training split only. Validation/test loaders are
    always independent single examples in the original order.
    """
    base_collate = make_collate_fn(tokenizer.pad_token_id)

    def collate(batch):
        out = base_collate(batch)
        if spec["ast"]:
            out["ast"] = torch.tensor([example["ast"] for example in batch], dtype=torch.float)
        return out

    generator = torch.Generator().manual_seed(config.SEED)
    if spec["pairwise"]:
        pairs = pairwise_learning.build_pairs(data["train"])
        pair_items = [(examples["train"][g], examples["train"][h]) for g, h in pairs]
        pair_batch = EXTRA_CONFIG["pairwise"]["pairs_per_batch"]
        train_loader = DataLoader(pair_items, batch_size=pair_batch, shuffle=True, generator=generator,
                                  collate_fn=pairwise_learning.make_pair_collate(collate))
        logger.info(f"  pairwise training: {len(pairs)} training pairs, {pair_batch} pairs "
                    f"({2 * pair_batch} sequences) per batch")
    else:
        train_loader = DataLoader(examples["train"], batch_size=cfg["batch_size"], shuffle=True,
                                  generator=generator, collate_fn=collate)
    loaders = {"train": train_loader}
    for split in ("validation", "test"):
        loaders[split] = DataLoader(examples[split], batch_size=EXTRA_CONFIG["eval_batch_size"],
                                    shuffle=False, collate_fn=collate)
    for split in SPLITS:
        logger.info(f"  {split:<10}: {len(examples[split])} examples")
    return loaders


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ExtendedHead(nn.Module):
    """
    pooled (2H) [+ AST projection] -> Dropout -> Linear(.,256) -> ReLU -> Dropout -> output layer.
    Task A output: Linear(256, 1) -> logit.  Task B output: Linear(256, 4) or SemanticLabelScorer.
    """

    def __init__(self, encoder_hidden_size, hidden_dim, dropout, task, ast_dim=0, ast_projection_dim=64,
                 label_embeddings=None):
        super().__init__()
        self.task = task
        in_features = 2 * encoder_hidden_size                      # mean + max pooling
        if ast_dim > 0:
            # (B, ast_dim) -> (B, 64): lets the network re-weight the structural features before fusion
            self.ast_projection = nn.Sequential(nn.Linear(ast_dim, ast_projection_dim), nn.ReLU(),
                                                nn.Dropout(dropout))
            in_features += ast_projection_dim                      # H_final = concat(H_code, H_AST)
        else:
            self.ast_projection = None
        self.body = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, hidden_dim), nn.ReLU(),
                                  nn.Dropout(dropout))
        if label_embeddings is not None:
            self.output = semantic_labels.SemanticLabelScorer(hidden_dim, label_embeddings,
                                                              EXTRA_CONFIG["semantic"]["init_scale"])
        else:
            self.output = nn.Linear(hidden_dim, 1 if task == "A" else len(config.CATEGORY_NAMES))

    def forward(self, pooled, ast=None):
        if self.ast_projection is not None:
            pooled = torch.cat([pooled.float(), self.ast_projection(ast).float()], dim=-1)   # H_final
        out = self.output(self.body(pooled))
        return out.squeeze(-1) if self.task == "A" else out        # A: (B,) logit   B: (B, 4) scores


class ExtendedClassifier(nn.Module):
    """Pretrained encoder (`backbone`) + completion pooling + ExtendedHead (`head`). Same layout as TransformerClassifier."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, input_ids, attention_mask, completion_mask, ast=None):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(pool_completion(hidden, completion_mask), ast)    # (B, L, H) -> (B, 2H) -> output


def warm_start_head(head, backbone, logger):
    """
    Task A only. The original A1 baselines start from the Phase-4 head (outputs/models/<backbone>_frozen/head.pt).
    To keep the ablation fair, A2-A4 start from THE SAME head: the first layer's pooled-feature columns and the
    output layer are copied; the AST columns of the first layer start at 0, so a fusion model initially computes
    exactly the same function as the baseline and then learns how much to use the AST features.
    """
    path = config.MODELS_DIR / f"{backbone}_frozen" / "head.pt"
    if not path.exists():
        logger.info(f"  WARNING: {path} not found - head initialised randomly (differs from the A1 baseline!).")
        return False
    state = torch.load(path, map_location="cpu")
    first, out = state["net.1.weight"], state["net.4.weight"]
    linear = head.body[1]
    if first.shape[0] != linear.weight.shape[0] or first.shape[1] > linear.weight.shape[1] or out.shape[0] != 1:
        logger.info("  WARNING: Phase-4 head has an unexpected shape - head initialised randomly.")
        return False
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, :first.shape[1]] = first
        linear.bias.copy_(state["net.1.bias"])
        head.output.weight.copy_(out)
        head.output.bias.copy_(state["net.4.bias"])
    logger.info(f"  Head initialised from the Phase-4 head ({path.name}); AST columns start at 0.")
    return True


def build_extended_model(backbone, spec, cfg, label_embeddings, logger):
    """Load the PUBLIC pretrained backbone, attach the head, unfreeze only the final N layers + head."""
    tokenizer, encoder = load_tokenizer_and_encoder(backbone)
    hidden_size = encoder.config.hidden_size if hasattr(encoder.config, "hidden_size") else encoder.config.d_model
    head_cfg = config.FROZEN_CONFIG                       # same head width / dropout as every other experiment
    head = ExtendedHead(hidden_size, head_cfg["head_hidden_dim"], head_cfg["head_dropout"], spec["task"],
                        ast_dim=ast_features.AST_DIM if spec["ast"] else 0,
                        ast_projection_dim=EXTRA_CONFIG["ast_projection_dim"],
                        label_embeddings=label_embeddings if spec["semantic"] else None)
    if cfg["init_head_from_frozen"]:
        warm_start_head(head, backbone, logger)
    else:
        logger.info("  Head initialised randomly (new Task B head).")
    model = ExtendedClassifier(encoder, head)
    unfreeze_last_n_layers(model, EXTRA_CONFIG["backbones"][backbone])
    return tokenizer, model


def make_param_groups(model, cfg):
    """Three learning rates: pretrained layers (small), head (as in the original recipe), brand-new AST layer (larger)."""
    ast_params = list(model.head.ast_projection.parameters()) if model.head.ast_projection is not None else []
    ast_ids = {id(p) for p in ast_params}
    groups = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad],
         "lr": cfg["encoder_learning_rate"], "name": "unfrozen encoder layers"},
        {"params": [p for p in model.head.parameters() if id(p) not in ast_ids],
         "lr": cfg["head_learning_rate"], "name": "head"},
    ]
    if ast_params:
        groups.append({"params": ast_params, "lr": EXTRA_CONFIG["new_module_learning_rate"],
                       "name": "AST projection (new)"})
    return groups


# ---------------------------------------------------------------------------
# Loss, prediction, training
# ---------------------------------------------------------------------------
def compute_loss(outputs, labels, spec):
    """Returns (loss to optimise, float of the main loss, float of the pairwise loss)."""
    outputs = outputs.float()
    if spec["task"] == "B":
        loss = F.cross_entropy(outputs, labels.long())                 # softmax over the 4 scores + NLL
        return loss, loss.item(), 0.0
    bce = F.binary_cross_entropy_with_logits(outputs, labels.float())  # the original binary loss
    if spec["pairwise"]:
        settings = EXTRA_CONFIG["pairwise"]
        pair = pairwise_learning.margin_ranking_loss(outputs, settings["margin"])
        return bce + settings["lambda"] * pair, bce.item(), pair.item()    # L_total = L_BCE + lambda * L_pair
    return bce, bce.item(), 0.0


@torch.no_grad()
def predict_extended(model, loader, device, use_amp, task):
    """Raw outputs (A: logits (N,), B: scores (N,4)), labels and the mean validation/test loss."""
    model.eval()
    labels_all, outputs_all, total = [], [], 0.0
    for batch in loader:
        batch = move_to_device(batch, device)
        labels = batch.pop("labels")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(**batch)
        outputs = outputs.float()
        if task == "A":
            total += F.binary_cross_entropy_with_logits(outputs, labels.float(), reduction="sum").item()
        else:
            total += F.cross_entropy(outputs, labels.long(), reduction="sum").item()
        labels_all.append(labels.cpu().numpy())
        outputs_all.append(outputs.cpu().numpy())
    labels_all = np.concatenate(labels_all).astype(int)
    return {"labels": labels_all, "outputs": np.concatenate(outputs_all), "loss": total / max(len(labels_all), 1)}


def _trainable_state(model):
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def train_extended(model, loaders, data, optimizer, scheduler, device, cfg, spec, paths, logger, use_amp):
    """
    Training loop with gradient accumulation, early stopping on the VALIDATION loss (BCE for Task A,
    cross-entropy for Task B - the same criterion for every experiment of a task) and a resume file
    written after every epoch (so a Colab disconnection costs at most one epoch).
    """
    task = spec["task"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    best_val_loss, bad_epochs, history, start_epoch = float("inf"), 0, [], 1
    paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)

    if paths["resume"].exists() and paths["checkpoint"].exists():
        state = torch.load(paths["resume"], map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_val_loss, bad_epochs = state["history"], state["best_val_loss"], state["bad_epochs"]
        start_epoch = state["epoch"] + 1
        logger.info(f"  RESUMING after epoch {state['epoch']} (a resumed run is not bit-identical to an uninterrupted one).")

    accumulation = cfg["grad_accumulation_steps"]
    val_df = data["validation"]
    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        if bad_epochs >= cfg["patience"]:
            break
        start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        main_sum = pair_sum = 0.0
        n_main = n_pair = 0
        for step, batch in enumerate(loaders["train"], start=1):
            batch = move_to_device(batch, device)
            labels = batch.pop("labels")
            if spec["pairwise"] and epoch == start_epoch and step == 1:   # sanity check of the pair layout
                half = labels.shape[0] // 2
                assert labels[:half].sum().item() == 0 and labels[half:].sum().item() == half, "pair batch layout wrong"
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(**batch)
            loss, main_value, pair_value = compute_loss(outputs, labels, spec)
            scaler.scale(loss / accumulation).backward()          # average over the accumulated mini-batches
            if step % accumulation == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                               cfg["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            main_sum += main_value * len(labels)
            n_main += len(labels)
            if spec["pairwise"]:
                pair_sum += pair_value * (len(labels) // 2)
                n_pair += len(labels) // 2

        val = predict_extended(model, loaders["validation"], device, use_amp, task)
        if task == "A":
            val_accuracy = float(np.mean((val["outputs"] >= 0) == val["labels"]))
            val_extra = pairwise_learning.pairwise_accuracy_from_scores(
                val_df["pair_id"], val_df["completion_type"], val["outputs"])
            extra_name = "val_pairwise_accuracy"
        else:
            predicted = val["outputs"].argmax(axis=1)
            val_accuracy = float(np.mean(predicted == val["labels"]))
            val_extra = float(f1_score(val["labels"], predicted, average="macro", zero_division=0))
            extra_name = "val_macro_f1"
        record = {"epoch": epoch, "train_loss": main_sum / n_main,
                  "train_pair_loss": pair_sum / n_pair if n_pair else 0.0,
                  "val_loss": val["loss"], "val_accuracy": val_accuracy, extra_name: val_extra,
                  "seconds": round(time.time() - start, 1)}
        history.append(record)

        improved = val["loss"] < best_val_loss - 1e-4
        if improved:
            best_val_loss, bad_epochs = val["loss"], 0
            save_trainable_state(model, paths["checkpoint"])
        else:
            bad_epochs += 1
        logger.info(f"  epoch {epoch:>3} | train loss {record['train_loss']:.4f}"
                    f"{' | pair loss %.4f' % record['train_pair_loss'] if spec['pairwise'] else ''}"
                    f" | val loss {val['loss']:.4f} | val acc {val_accuracy:.4f} | {extra_name} {val_extra:.4f}"
                    f" | {record['seconds']:.0f}s{'  <- best, checkpoint saved' if improved else ''}")

        temporary = paths["resume"].with_suffix(".tmp")
        torch.save({"epoch": epoch, "model": _trainable_state(model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
                    "best_val_loss": best_val_loss, "bad_epochs": bad_epochs}, temporary)
        os.replace(temporary, paths["resume"])
        if bad_epochs >= cfg["patience"]:
            logger.info(f"  Early stopping: no validation improvement for {cfg['patience']} epochs.")
            break

    load_trainable_state(model, paths["checkpoint"], device)      # back to the BEST epoch (lowest validation loss)
    best = min(history, key=lambda h: h["val_loss"])
    logger.info(f"  Loaded best checkpoint from epoch {best['epoch']} (val loss {best['val_loss']:.4f}).")
    paths["resume"].unlink(missing_ok=True)                       # saves Drive space once training is done
    return history


# ---------------------------------------------------------------------------
# Metrics and saved outputs
# ---------------------------------------------------------------------------
def task_a_metrics(predictions):
    """
    Task A metrics of one prediction table (columns label, score, pred, pair_id, completion_type, [logit]).
    Pairwise accuracy from the PROBABILITIES (comparable with A1, which only saved probabilities) and from the
    raw LOGITS (no ties caused by sigmoid saturation; None if no logits were saved). Ties count 0.5 in both.
    """
    metrics = compute_binary_metrics(predictions["label"], predictions["score"], predictions["pred"])
    metrics["weighted_f1"] = float(f1_score(predictions["label"], predictions["pred"], average="weighted",
                                            zero_division=0))
    metrics["pairwise_accuracy"] = pairwise_accuracy(predictions)
    metrics["pairwise_accuracy_logits"] = (pairwise_learning.pairwise_accuracy_from_scores(
        predictions["pair_id"], predictions["completion_type"], predictions["logit"])
        if "logit" in predictions else None)
    hallucinated = predictions[predictions["completion_type"] == "hallucinated"]
    metrics["recall_by_category"] = {name: float(group["pred"].mean())
                                     for name, group in hallucinated.groupby("hallucination_type")}
    return metrics


def task_b_metrics(labels, preds):
    """
    Accuracy, macro / weighted scores and per-class precision, recall, F1, support. All four classes are always
    reported (in REPORT_CLASS_ORDER), also a class that is never predicted (zero_division=0).
    """
    labels, preds = np.asarray(labels), np.asarray(preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=REPORT_CLASS_IDS, zero_division=0)
    return {"accuracy": float(np.mean(labels == preds)),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "weighted_f1": float(f1_score(labels, preds, labels=REPORT_CLASS_IDS, average="weighted",
                                          zero_division=0)),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                 "f1": float(f1[i]), "support": int(support[i])}
                          for i, name in enumerate(REPORT_CLASS_ORDER)}}


def bootstrap_macro_f1_interval(labels, preds, n_rounds=1000, seed=config.SEED):
    """95% bootstrap interval of the macro-F1 (resampling test examples)."""
    rng = np.random.default_rng(seed)
    labels, preds = np.asarray(labels), np.asarray(preds)
    scores = []
    for _ in range(n_rounds):
        index = rng.integers(0, len(labels), len(labels))
        scores.append(f1_score(labels[index], preds[index], average="macro", zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def _check_order(labels, df, split):
    """The model outputs must be in the same row order as the DataFrame (the loaders are not shuffled)."""
    if len(labels) != len(df) or not np.array_equal(np.asarray(labels), df["label"].to_numpy()):
        raise RuntimeError(f"{split}: predictions are not aligned with the data rows - refusing to save them.")


# ---------------------------------------------------------------------------
# Per-language evaluation and the individual classification reports (TXT + JSON)
# ---------------------------------------------------------------------------
def ast_status_lookup():
    """
    Parse status (ok / parse_errors / parser_unavailable / ...) of every TEST example, indexed by
    (pair_id, completion_type), from a CURRENT AST cache. None if `prepare-ast` has not been run (or the cache
    is outdated) - the reports then show the parse rate as n/a instead of guessing it.
    """
    table = ast_features.load_cached_table(EXTRA_DIRS["features"], "test")
    if table is None:
        return None
    return table.set_index(["pair_id", "completion_type"])["status"]


def _language_order(languages):
    """Dataset languages in the fixed DELULU_LANGUAGES order (only those present); anything unexpected last."""
    present = set(languages)
    known = [language for language in ast_features.DELULU_LANGUAGES if language in present]
    return known + sorted(present - set(known))


def _ast_rates(group, completion_types, ast_status):
    """Share of the group's examples that parsed without error / that produced a (possibly partial) tree."""
    if ast_status is None:
        return {"ast_parse_success_rate": None, "ast_parsed_rate": None}
    keys = pd.MultiIndex.from_arrays([group["pair_id"].astype(str).to_numpy(), np.asarray(completion_types)])
    status = ast_status.reindex(keys)
    if status.isna().any():                      # cache belongs to other examples -> do not report a rate
        return {"ast_parse_success_rate": None, "ast_parsed_rate": None}
    return {"ast_parse_success_rate": float((status == "ok").mean()),
            "ast_parsed_rate": float(status.isin(["ok", "parse_errors"]).mean())}


def per_language_task_a(predictions, ast_status=None):
    """One row per dataset language: sample counts, binary metrics, pairwise accuracy, AST parse rates."""
    rows = []
    for language in _language_order(predictions["language"]):
        group = predictions[predictions["language"] == language]
        metrics = task_a_metrics(group)
        rows.append({"language": language, "n_examples": len(group), "n_pairs": int(group["pair_id"].nunique()),
                     **{m: metrics[m] for m in ["accuracy", "precision", "recall", "f1", "macro_f1",
                                                "weighted_f1", "roc_auc", "pr_auc", "pairwise_accuracy"]},
                     **_ast_rates(group, group["completion_type"], ast_status),
                     "reliable": len(group) >= MIN_LANGUAGE_EXAMPLES})
    return pd.DataFrame(rows)


def per_language_task_b(predictions, ast_status=None):
    """(per-language table, per-language-per-class table) for Task B. Classes in REPORT_CLASS_ORDER."""
    rows, class_rows = [], []
    for language in _language_order(predictions["language"]):
        group = predictions[predictions["language"] == language]
        metrics = task_b_metrics(group["label"], group["pred"])
        rows.append({"language": language, "n_examples": len(group),
                     **{m: metrics[m] for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                "weighted_f1"]},
                     **_ast_rates(group, ["hallucinated"] * len(group), ast_status),
                     "reliable": len(group) >= MIN_LANGUAGE_EXAMPLES})
        for name, scores in metrics["per_class"].items():
            class_rows.append({"language": language, "category": name, **scores,
                               "reliable": scores["support"] >= MIN_CLASS_SUPPORT})
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def _fmt(value):
    return "n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else (
        f"{value:.4f}" if isinstance(value, float) else str(value))


def write_reports(paths, title, predictions, ast_status=None, source=None):
    """
    The individual reports of ONE experiment, always from its held-out TEST predictions (the checkpoint was
    selected on validation before these were made). Writes, flat in EXTRA_outputs/metrics/:
        <stem>_classification_report.txt / .json     sklearn report + macro / weighted averages + extra metrics
        <stem>_per_language.csv / .json               per dataset language (flag `reliable` = enough examples)
        <stem>_per_class.csv, <stem>_per_language_per_class.csv      (Task B only)
    Used by save_task_a_outputs / save_task_b_outputs after training AND by regenerate_reports (no model needed).
    Returns the test metrics.
    """
    task, files = paths["task"], paths["reports"]
    files["txt"].parent.mkdir(parents=True, exist_ok=True)
    labels, preds = predictions["label"].to_numpy(), predictions["pred"].to_numpy()
    per_class_language = None
    if task == "A":
        metrics = task_a_metrics(predictions)
        metrics["f1_ci_low"], metrics["f1_ci_high"] = bootstrap_f1_interval(predictions)
        class_ids, class_names = [0, 1], [config.LABEL_NAMES[0], config.LABEL_NAMES[1]]
        per_language = per_language_task_a(predictions, ast_status)
        summary_keys = ["accuracy", "precision", "recall", "f1", "macro_f1", "weighted_f1", "roc_auc", "pr_auc",
                        "pairwise_accuracy", "pairwise_accuracy_logits", "f1_ci_low", "f1_ci_high"]
        note = "positive class = 1 = hallucinated; threshold 0.5 on the probability"
    else:
        metrics = task_b_metrics(labels, preds)
        metrics["macro_f1_ci_low"], metrics["macro_f1_ci_high"] = bootstrap_macro_f1_interval(labels, preds)
        class_ids, class_names = REPORT_CLASS_IDS, REPORT_CLASS_ORDER
        per_language, per_class_language = per_language_task_b(predictions, ast_status)
        summary_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                        "macro_f1_ci_low", "macro_f1_ci_high"]
        note = "hallucinated completions only; 4 categories in a fixed order"
    report_text = classification_report(labels, preds, labels=class_ids, target_names=class_names,
                                        digits=4, zero_division=0)
    report_dict = classification_report(labels, preds, labels=class_ids, target_names=class_names,
                                        digits=4, zero_division=0, output_dict=True)
    matrix = confusion_matrix(labels, preds, labels=class_ids)
    metrics["confusion_matrix"] = matrix.tolist()
    flagged = per_language.loc[~per_language["reliable"], "language"].tolist()

    # ---- TXT (human readable) ----
    matrix_text = pd.DataFrame(matrix, index=[f"true {n}" for n in class_names],
                               columns=[f"pred {n}" for n in class_names]).to_string()
    lines = [f"{title} | backbone {paths['backbone']} | Task {task} | experiment {paths['exp_id']}",
             f"Held-out TEST split: {len(predictions)} examples ({note})",
             f"Predictions: {source or prediction_file(paths, 'test')}", "", report_text,
             "\n".join(f"{key:<26} {_fmt(metrics.get(key))}" for key in summary_keys), "",
             "Confusion matrix (rows = true, columns = predicted):", matrix_text, "",
             f"Per language (results with fewer than {MIN_LANGUAGE_EXAMPLES} test examples are flagged "
             f"reliable=False and are NOT conclusive):",
             per_language.to_string(index=False, float_format=lambda v: f"{v:.4f}")]
    if flagged:
        lines.append(f"Not conclusive (too few examples): {flagged}")
    if per_class_language is not None:
        lines += ["", f"Per language and class (support < {MIN_CLASS_SUPPORT} -> reliable=False):",
                  per_class_language.to_string(index=False, float_format=lambda v: f"{v:.4f}")]
    files["txt"].write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- JSON (structured) ----
    save_json({"experiment": paths["exp_id"], "title": title, "backbone": paths["backbone"], "task": task,
               "split": "test", "n_examples": len(predictions), "predictions_file": str(source or prediction_file(paths, "test")),
               "class_order": class_names, "metrics": metrics, "classification_report": report_dict,
               "confusion_matrix": {"labels": class_names, "rows_true_columns_predicted": matrix.tolist()},
               "per_language": per_language.to_dict("records"),
               "per_language_per_class": per_class_language.to_dict("records") if per_class_language is not None else None,
               "reliability_thresholds": {"min_language_examples": MIN_LANGUAGE_EXAMPLES,
                                          "min_class_support": MIN_CLASS_SUPPORT},
               "ast_parse_rates": "from the current AST cache" if ast_status is not None else "n/a (run prepare-ast)"},
              files["json"])
    per_language.to_csv(files["per_language_csv"], index=False)
    save_json(per_language.to_dict("records"), files["per_language_json"])
    if per_class_language is not None:
        pd.DataFrame(metrics["per_class"]).T.rename_axis("category").to_csv(files["per_class_csv"])
        per_class_language.to_csv(files["per_language_per_class_csv"], index=False)
    return metrics


def save_task_a_outputs(paths, title, data, outputs, history):
    """
    Task A: predictions CSV (same columns as outputs/metrics/predictions/, plus the raw logit) for validation and
    test, validation metrics, and for the TEST split the individual reports (write_reports), confusion matrix,
    ROC and PR curves. Threshold 0.5 on the probability, exactly as the original experiments.
    """
    figures, run = paths["figures_dir"], paths["run"]
    results = {}
    for split, out in outputs.items():
        df = data[split]
        _check_order(out["labels"], df, split)
        logits = out["outputs"]
        predictions = df[["pair_id", "completion_type", "language", "hallucination_type", "label"]].copy()
        predictions["logit"] = logits                                  # raw score used by the ranking loss
        predictions["score"] = expit(logits)                           # sigmoid -> probability of "hallucinated"
        predictions["pred"] = (predictions["score"] >= 0.5).astype(int)
        predictions.to_csv(prediction_file(paths, split), index=False)

        if split == "test":
            metrics = write_reports(paths, title, predictions, ast_status_lookup())
            viz.plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]),
                                      [config.LABEL_NAMES[0], config.LABEL_NAMES[1]],
                                      f"{title} - test set", figures / f"{run}_confusion_matrix.png")
            fpr, tpr, _ = roc_curve(predictions["label"], predictions["score"])
            precision, recall, _ = precision_recall_curve(predictions["label"], predictions["score"])
            viz.plot_curves([(paths["run"], fpr, tpr, metrics["roc_auc"])], "roc", figures / f"{run}_roc_curve.png")
            viz.plot_curves([(paths["run"], recall, precision, metrics["pr_auc"])], "pr", figures / f"{run}_pr_curve.png")
        else:
            metrics = task_a_metrics(predictions)
        results[split] = metrics
        print(f"  [{run}] {split:<10} " + "  ".join(
            f"{k}={metrics[k]:.4f}" for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                                             "pairwise_accuracy"]))
    return results


def save_task_b_outputs(paths, title, data, by_split, history=None):
    """
    Task B: predictions CSV (true + predicted category and per-class scores) for validation and test, validation
    metrics, and for the TEST split the individual reports (write_reports) and the 4x4 confusion matrix.
    by_split[split] = {"labels": (N,), "preds": (N,), "columns": {extra column name: (N,) values}}.
    """
    figures, run = paths["figures_dir"], paths["run"]
    results = {}
    for split, result in by_split.items():
        df = data[split]
        _check_order(result["labels"], df, split)
        predictions = df[["pair_id", "language", "category", "label"]].copy()
        predictions["pred"] = np.asarray(result["preds"], dtype=int)
        predictions["pred_category"] = [config.CATEGORY_NAMES[i] for i in predictions["pred"]]
        for column, values in result["columns"].items():
            predictions[column] = values
        predictions.to_csv(prediction_file(paths, split), index=False)

        if split == "test":
            metrics = write_reports(paths, title, predictions, ast_status_lookup())
            viz.plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), REPORT_CLASS_ORDER,
                                      f"{title} - test set", figures / f"{run}_confusion_matrix.png")
        else:
            metrics = task_b_metrics(predictions["label"], predictions["pred"])
        results[split] = metrics
        print(f"  [{run}] {split:<10} " + "  ".join(
            f"{k}={metrics[k]:.4f}" for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]))
    return results


def saved_run_matches_spec(exp_id, backbone):
    """The saved run config belongs to THIS experiment definition (same id, backbone and switched-on techniques)."""
    paths = run_paths(exp_id, backbone)
    if not paths["config"].exists():
        return False
    saved, spec = load_json(paths["config"]), EXPERIMENTS[exp_id]
    if saved.get("experiment") != exp_id:
        return False
    if spec.get("zero_shot"):
        return True
    return (saved.get("backbone") == backbone and saved.get("pairwise") == spec["pairwise"]
            and saved.get("ast") == spec["ast"] and saved.get("semantic_labels") == spec["semantic"])


def regenerate_reports(exp_id, backbone, force=False):
    """
    Rebuild the individual reports of one experiment from its SAVED test predictions - no model is loaded and
    nothing is retrained. Existing reports are kept unless force=True. A1 (the original baseline) is read
    read-only from outputs/metrics/predictions/; its reports are written to EXTRA_outputs/metrics/ only.
    Returns a short status string.
    """
    paths = run_paths(exp_id, backbone)
    if not force and paths["reports"]["json"].exists():
        return "report exists"
    if EXPERIMENTS[exp_id].get("existing"):
        name = EXISTING_BASELINE[backbone]
        predictions, status = load_test_predictions(name)
        if predictions is None:
            return status
        source = prediction_path(name, "test")
    else:
        if not is_finished(exp_id, backbone):
            return "Pending"
        if not saved_run_matches_spec(exp_id, backbone):
            return "stale (saved config does not match the experiment - re-run with mode 'evaluate')"
        predictions, source = pd.read_csv(prediction_file(paths, "test")), None
    ensure_extra_dirs()
    title = EXPERIMENTS[exp_id]["title"] + (f" - {BACKBONE_TITLES[backbone]}" if backbone in BACKBONE_TITLES else "")
    write_reports(paths, title, predictions, ast_status_lookup(), source=source)
    return "report written"


def is_finished(exp_id, backbone):
    """True when valid outputs of the CURRENT test split already exist (so the run can be skipped)."""
    paths = run_paths(exp_id, backbone)
    test_file = prediction_file(paths, "test")
    if not paths["metrics"].exists() or not test_file.exists():
        return False
    expected = set(pd.read_csv(config.PROCESSED_DIR / "test.csv", usecols=["benchmark_id"])["benchmark_id"])
    saved = pd.read_csv(test_file, usecols=["pair_id"])["pair_id"]
    n_expected = 2 * len(expected) if paths["task"] == "A" else len(expected)
    return set(saved) == expected and len(saved) == n_expected


# ---------------------------------------------------------------------------
# One experiment, end to end
# ---------------------------------------------------------------------------
def run_experiment(exp_id, backbone, mode="train", force=False):
    """
    mode = "train"    : train (resuming if interrupted), then evaluate. Skipped if valid outputs exist (unless force).
           "evaluate" : load the saved best checkpoint and only evaluate (no training).
           "check"    : build the model and verify the frozen/trainable layers; nothing is trained or saved.
    """
    spec = EXPERIMENTS[exp_id]
    if spec.get("existing") or spec.get("zero_shot"):
        raise ValueError(f"{exp_id} is not a trainable experiment (A1 is read from outputs/, B0 has run_cosine_baseline).")
    if backbone not in EXTRA_CONFIG["backbones"]:
        raise ValueError(f"backbone must be one of {list(EXTRA_CONFIG['backbones'])}")
    ensure_extra_dirs()
    task, paths = spec["task"], run_paths(exp_id, backbone)
    paths["metrics_dir"].mkdir(parents=True, exist_ok=True)
    paths["figures_dir"].mkdir(parents=True, exist_ok=True)
    logger = get_extra_logger(paths["run"])
    if mode == "train" and not force and is_finished(exp_id, backbone):
        logger.info(f"{paths['run']} already finished - skipping (use force=True / --force to retrain).")
        return
    if force and mode == "train":                        # a forced re-run must not resume an old run
        paths["resume"].unlink(missing_ok=True)
        paths["history"].unlink(missing_ok=True)
    logger.info("=" * 70)
    logger.info(f"{spec['title']} | backbone {backbone} | Task {task} | mode {mode}")
    logger.info(f"  pairwise={spec['pairwise']}  AST={spec['ast']}  semantic labels={spec['semantic']}")
    logger.info("=" * 70)

    set_seed()
    device = get_device()
    use_amp = uses_amp(backbone, device)                 # fp16 for CodeBERT, fp32 for CodeT5 (see config.ENCODER_SPECS)
    cfg = training_config(backbone, task)
    n_layers = EXTRA_CONFIG["backbones"][backbone]

    data = load_task_data(task)
    split_report = check_split_integrity(data if task == "A" else load_task_data("A"), data if task == "B" else None)
    logger.info(f"  split check passed: {split_report}")
    ast_matrices = get_task_ast_matrices(task, data, logger) if spec["ast"] else None
    label_embeddings = None
    if spec["semantic"]:
        label_embeddings = semantic_labels.get_label_embeddings(
            config.CATEGORY_NAMES, EXTRA_DIRS["features"] / "label_embeddings.pt", device)

    tokenizer, model = build_extended_model(backbone, spec, cfg, label_embeddings, logger)
    layer_summary = verify_trainable_layers(model, n_layers, logger)     # stops if a wrong layer is trainable
    if mode == "check":
        logger.info("  check mode: nothing trained, nothing saved.")
        return
    model.to(device)

    examples = {split: build_examples(data[split], tokenizer, backbone,
                                      ast_matrices[split] if ast_matrices else None) for split in SPLITS}
    loaders = make_loaders(data, examples, tokenizer, spec, cfg, logger)

    trained_here = False
    if mode == "evaluate" or (not force and paths["history"].exists() and paths["checkpoint"].exists()):
        if not paths["checkpoint"].exists():
            raise FileNotFoundError(f"No checkpoint to evaluate: {paths['checkpoint']}")
        logger.info(f"  Loading the saved best checkpoint: {paths['checkpoint'].name}")
        load_trainable_state(model, paths["checkpoint"], device)
        history = load_json(paths["history"]) if paths["history"].exists() else []
    else:
        from transformers import get_linear_schedule_with_warmup
        optimizer = torch.optim.AdamW(make_param_groups(model, cfg), weight_decay=cfg["weight_decay"])
        steps_per_epoch = math.ceil(len(loaders["train"]) / cfg["grad_accumulation_steps"])
        total_steps = steps_per_epoch * cfg["max_epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_fraction"] * total_steps), total_steps)
        logger.info(f"  {len(loaders['train'])} batches/epoch x accumulation {cfg['grad_accumulation_steps']} | "
                    f"mixed precision: {use_amp} | seed {config.SEED}")
        logger.info("  learning rates: " + ", ".join(f"{g['name']}={g['lr']}" for g in optimizer.param_groups))
        history = train_extended(model, loaders, data, optimizer, scheduler, device, cfg, spec, paths, logger, use_amp)
        save_json(history, paths["history"])
        trained_here = True
    if history:
        viz.plot_loss_curves(history, f"{spec['title']} - {BACKBONE_TITLES[backbone]}",
                             paths["figures_dir"] / f"{paths['run']}_loss_curve.png")

    # ---- evaluation: validation + test, after the best epoch was selected on validation only ----
    outputs = {split: predict_extended(model, loaders[split], device, use_amp, task) for split in ("validation", "test")}
    title = f"{spec['title']} - {BACKBONE_TITLES[backbone]}"
    if task == "A":
        results = save_task_a_outputs(paths, title, data, outputs, history)
    else:
        by_split = {}
        for split, out in outputs.items():
            scores = out["outputs"]
            probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)         # softmax of the 4 scores
            by_split[split] = {"labels": out["labels"], "preds": scores.argmax(axis=1),
                               "columns": {f"prob_{name}": probabilities[:, i]
                                           for i, name in enumerate(config.CATEGORY_NAMES)}}
        results = save_task_b_outputs(paths, title, data, by_split, history)
    trainable, frozen = count_parameters(model)
    results["best_epoch"] = min(history, key=lambda h: h["val_loss"])["epoch"] if history else None
    save_json(results, paths["metrics"])
    save_json({"experiment": exp_id, "title": spec["title"], "backbone": backbone,
               "pretrained_model": config.PRETRAINED_MODELS[backbone], "task": task,
               "unfrozen_last_layers": n_layers, "pairwise": spec["pairwise"], "ast": spec["ast"],
               "semantic_labels": spec["semantic"], "seed": config.SEED, "mixed_precision": use_amp,
               "training": cfg, "pairwise_settings": EXTRA_CONFIG["pairwise"] if spec["pairwise"] else None,
               "ast_dim": ast_features.AST_DIM if spec["ast"] else None,
               "ast_feature_names": ast_features.FEATURE_NAMES if spec["ast"] else None,
               "ast_parse_stats": (pd.read_csv(EXTRA_DIRS["features"] / "ast_parse_stats.csv").to_dict("records")
                                   if spec["ast"] else None),
               "semantic_encoder": semantic_labels.SEMANTIC_ENCODER_NAME if spec["semantic"] else None,
               "trainable_parameters": trainable, "frozen_parameters": frozen,
               "trainable_blocks": layer_summary["trainable_blocks"], "trained_in_this_session": trained_here,
               "initialisation": "public pretrained backbone; head: " + (
                   "Phase-4 frozen head (function-preserving, as the A1 baseline)" if cfg["init_head_from_frozen"]
                   else "random")}, paths["config"])
    logger.info(f"  Saved: {paths['metrics']}")

    del model, loaders, examples                          # release GPU memory before the next experiment
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_cosine_baseline(force=False):
    """
    B0 (optional extra): zero-shot cosine baseline for Task B. No training: a completion is assigned to the
    category whose DESCRIPTION embedding is most similar to the completion's own text embedding.
    Independent of the backbone, so it is stored once under taskB_shared.
    """
    ensure_extra_dirs()
    paths = run_paths("B0", "shared")
    paths["metrics_dir"].mkdir(parents=True, exist_ok=True)
    paths["figures_dir"].mkdir(parents=True, exist_ok=True)
    logger = get_extra_logger(paths["run"])
    if not force and is_finished("B0", "shared"):
        logger.info("B0 already finished - skipping (use force=True / --force to redo).")
        return
    device = get_device()
    data = load_task_data("B")
    embeddings = semantic_labels.get_label_embeddings(config.CATEGORY_NAMES,
                                                      EXTRA_DIRS["features"] / "label_embeddings.pt", device)
    by_split = {}
    for split in ("validation", "test"):
        df = data[split]
        texts = (df["language"] + " code: " + df["completion"]).tolist()      # only inputs available at inference
        preds, similarities = semantic_labels.zero_shot_cosine_predict(texts, embeddings, device)
        by_split[split] = {"labels": df["label"].to_numpy(), "preds": preds,
                           "columns": {f"cosine_{name}": similarities[:, i]
                                       for i, name in enumerate(config.CATEGORY_NAMES)}}
    results = save_task_b_outputs(paths, EXPERIMENTS["B0"]["title"], data, by_split)
    save_json(results, paths["metrics"])
    save_json({"experiment": "B0", "encoder": semantic_labels.SEMANTIC_ENCODER_NAME,
               "descriptions": semantic_labels.CATEGORY_DESCRIPTIONS, "training": "none (zero-shot)"}, paths["config"])
