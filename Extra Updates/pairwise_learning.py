"""
PAIRWISE (RANKING) LEARNING - feature 2 of the extended ablation study (Task A only).

Every Delulu item is a PAIR: a golden and a hallucinated completion for the SAME gap.
The binary task treats the two completions as unrelated examples. Here the model also gets
the information "these two belong together, and the hallucinated one must look worse":

    s_g = hallucination logit of the golden completion       (same encoder, same weights)
    s_h = hallucination logit of the hallucinated completion
    L_pair  = mean over pairs of  max(0, margin + s_g - s_h)  (margin ranking loss)
    L_total = L_BCE + lambda * L_pair

L_BCE is the usual binary cross-entropy over all examples (identical to the baseline).
L_pair is zero as soon as the hallucinated completion scores at least `margin` higher than
its golden partner; otherwise it pushes s_h up and s_g down. It ranks RAW LOGITS, never
thresholded predictions.

Both completions of a pair go through ONE shared encoder in the same forward pass (the
batch simply contains the pair twice: first all golden, then all hallucinated), so there are
no two encoders and no extra pretrained weights.

Leakage rules enforced here
---------------------------
* Pairs are built from `pair_id` (= benchmark_id) only - never by similarity or by chance.
* Pairs are built from the TRAINING split only; validation/test are evaluated as ordinary
  independent examples (pairwise accuracy is only a metric there).
* `check_pairs_disjoint` stops the run if a pair_id occurs in more than one split.
"""

import torch


def build_pairs(binary_df):
    """
    List of (row_index_of_golden, row_index_of_hallucinated) for one split, built from pair_id.
    Raises if a pair is incomplete or duplicated instead of silently making wrong pairs.
    """
    df = binary_df.reset_index(drop=True)
    golden = {pid: i for pid, i in zip(df.loc[df["completion_type"] == "golden", "pair_id"],
                                       df.index[df["completion_type"] == "golden"])}
    hallucinated = {pid: i for pid, i in zip(df.loc[df["completion_type"] == "hallucinated", "pair_id"],
                                             df.index[df["completion_type"] == "hallucinated"])}
    n_golden = int((df["completion_type"] == "golden").sum())
    n_hallucinated = int((df["completion_type"] == "hallucinated").sum())
    if len(golden) != n_golden or len(hallucinated) != n_hallucinated:
        raise ValueError("A pair_id occurs more than once in this split - cannot build unambiguous pairs.")
    if set(golden) != set(hallucinated):
        raise ValueError("Some pair_ids have only a golden OR only a hallucinated completion in this split.")
    return [(int(golden[pid]), int(hallucinated[pid])) for pid in golden]


def check_pairs_disjoint(splits):
    """A pair_id must belong to exactly one split (train / validation / test)."""
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            shared = set(splits[names[i]]["pair_id"]) & set(splits[names[j]]["pair_id"])
            if shared:
                raise RuntimeError(f"{len(shared)} pair_ids occur in both '{names[i]}' and '{names[j]}'.")


def make_pair_collate(base_collate):
    """
    Collate function for a DataLoader whose items are (golden_example, hallucinated_example).
    A batch of B pairs becomes ONE batch of 2B sequences: rows 0..B-1 golden, rows B..2B-1
    hallucinated, so logits[:B] = s_g and logits[B:] = s_h.
    """
    def collate(pairs):
        flat = [golden for golden, _ in pairs] + [hallucinated for _, hallucinated in pairs]
        return base_collate(flat)
    return collate


def margin_ranking_loss(logits, margin):
    """
    logits: (2B,) raw hallucination logits ordered [golden x B, hallucinated x B].
    L_pair = mean(max(0, margin + s_g - s_h)).   (== nn.MarginRankingLoss(margin)(s_h, s_g, +1))
    """
    half = logits.shape[0] // 2
    s_g, s_h = logits[:half], logits[half:]
    return torch.clamp(margin + s_g - s_h, min=0.0).mean()


def pairwise_accuracy_from_scores(pair_ids, completion_types, scores):
    """
    Share of pairs with score(hallucinated) > score(golden).
    Tie rule: an exactly equal score counts as half a win (same rule as src.evaluation.pairwise_accuracy).
    """
    golden, hallucinated = {}, {}
    for pair_id, kind, score in zip(pair_ids, completion_types, scores):
        (golden if kind == "golden" else hallucinated)[pair_id] = float(score)
    common = [p for p in golden if p in hallucinated]
    if not common:
        return float("nan")
    wins = sum(1.0 if hallucinated[p] > golden[p] else 0.5 if hallucinated[p] == golden[p] else 0.0
               for p in common)
    return wins / len(common)
