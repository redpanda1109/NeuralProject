"""
SEMANTIC LABEL ENCODING - feature 1 of the extended ablation study (Task B only).

Idea
----
A normal 4-class classifier ends in nn.Linear(256, 4): the class names are just the
numbers 0..3 and the network knows nothing about what "import" or "parameter" MEAN.
Here every category gets a fixed natural-language DESCRIPTION. The descriptions are turned
into vectors e(k) once (a pretrained text encoder), and the classifier must place the
representation of a completion CLOSE TO THE DESCRIPTION of its true category:

    h(x)  = hidden representation of the completion      (CodeT5 / CodeBERT + MLP, 256-d)
    z(x)  = W h(x)                                       (trainable projection, 256 -> 384)
    s(k)  = scale * cosine(z(x), e(k))                   k = 1..4
    p(k|x)= softmax(s)                                   loss = cross-entropy

Why a trainable projection W? h(x) lives in CodeBERT's / CodeT5's space and e(k) lives in the
space of a different (text) encoder. Cosine similarity between vectors of unrelated encoders
is meaningless, so W is LEARNED to map code representations into the label-embedding space.
The label embeddings e(k) stay FIXED (they are buffers, not parameters), so the model can only
adapt the code side and the meaning of the descriptions is preserved.

`scale` is a learnable temperature (initially 10): cosine values lie in [-1, 1], which would
give an almost flat softmax; multiplying by a scale lets the model become confident
(the same trick as normalised-softmax / CLIP).

The descriptions are FIXED BEFORE TRAINING (below) and contain no information from any split.

Also in this file: a standalone zero-shot "cosine baseline" that classifies a completion by
the cosine similarity between ITS text embedding and the description embeddings, with no
training at all (both embeddings come from the SAME text encoder, so they are comparable).
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# The four descriptions given for the study (keys = project category names).
CATEGORY_DESCRIPTIONS = {
    "undefinedvariable": "References an identifier or variable that has not been defined in the "
                         "available code context.",
    "import": "References a nonexistent or unavailable module, package, or library.",
    "method": "Calls a nonexistent or unavailable method or function.",
    "parameter": "Supplies invalid, unsupported, or nonexistent function arguments.",
}

# A small sentence-embedding model (22M parameters, 384-d). It is only used to embed the four
# descriptions (and, for the zero-shot baseline, the completions); it is never fine-tuned.
SEMANTIC_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@torch.no_grad()
def embed_texts(texts, device, model_name=SEMANTIC_ENCODER_NAME, batch_size=64, max_length=128):
    """Mean-pooled, L2-normalised sentence embeddings -> tensor (len(texts), 384) on the CPU."""
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    pieces = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(list(texts[start:start + batch_size]), padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(device)
        hidden = encoder(**batch).last_hidden_state                     # (batch, tokens, 384)
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)   # ignore padding tokens
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pieces.append(F.normalize(pooled, dim=-1).cpu())
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(pieces)


def get_label_embeddings(category_names, cache_path, device, force=False):
    """
    (4, 384) embeddings of the category descriptions, in the order of `category_names`.
    Computed once and stored in cache_path together with the descriptions and the encoder
    name; reused as long as those are unchanged.
    """
    descriptions = [CATEGORY_DESCRIPTIONS[name] for name in category_names]
    cache_path = Path(cache_path)
    if not force and cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu")
        if (saved["categories"] == list(category_names) and saved["descriptions"] == descriptions
                and saved["encoder"] == SEMANTIC_ENCODER_NAME):
            return saved["embeddings"]
    embeddings = embed_texts(descriptions, device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"categories": list(category_names), "descriptions": descriptions,
                "encoder": SEMANTIC_ENCODER_NAME, "embeddings": embeddings}, cache_path)
    return embeddings


class SemanticLabelScorer(nn.Module):
    """
    Output layer of the semantic model:  features (B, in_features) -> class scores (B, K).
    Replaces nn.Linear(in_features, K) of the ordinary 4-class head.
    """

    def __init__(self, in_features, label_embeddings, init_scale=10.0):
        super().__init__()
        self.projection = nn.Linear(in_features, label_embeddings.shape[1])      # W (trainable)
        # Fixed label embeddings e(k): a buffer is saved/moved with the model but never trained.
        self.register_buffer("label_embeddings", F.normalize(label_embeddings.float(), dim=-1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))        # learnable temperature

    def forward(self, features):
        z = F.normalize(self.projection(features).float(), dim=-1)               # (B, 384), unit length
        # cosine(z, e_k) = z . e_k because both are normalised; plain multiply+sum keeps fp32 under AMP
        cosine = (z.unsqueeze(1) * self.label_embeddings.unsqueeze(0)).sum(dim=-1)   # (B, K)
        return self.log_scale.exp().clamp(max=100.0) * cosine                    # scores s(k); softmax is in the loss


@torch.no_grad()
def zero_shot_cosine_predict(texts, label_embeddings, device):
    """Standalone baseline: predicted class = description whose embedding is most similar. Returns (preds, similarities)."""
    text_embeddings = embed_texts(texts, device)                  # same encoder as the descriptions
    similarities = text_embeddings @ F.normalize(label_embeddings.float(), dim=-1).T    # (N, K) cosine
    return similarities.argmax(dim=1).numpy(), similarities.numpy()
