"""
Precompute CodeBERT embeddings for every CFG node in BigVul.

Reads:  storage/processed/bigvul/nodes.csv  (must have `code` column)
Writes: storage/processed/bigvul/codebert-base_embeddings.pt
        Format: {graph_id(int): Tensor(num_nodes_in_graph, 768)}

Usage:
    cd DDFA
    python scripts/precompute_embeddings.py                    # default: codebert-base
    python scripts/precompute_embeddings.py --model codet5-base  # alternative model
    python scripts/precompute_embeddings.py --device cpu         # no GPU
"""
import argparse
import os
import sys
import gc
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sastvd as svd


# ── Model registry ──────────────────────────────────────────────────
MODEL_MAP = {
    "codebert": "microsoft/codebert-base",
    "codet5":   "Salesforce/codet5-base",
}


def load_model(model_key: str, device: str):
    """Load HuggingFace model + tokenizer, return (tokenizer, model, hidden_dim)."""
    from transformers import AutoTokenizer, AutoModel

    model_name = MODEL_MAP.get(model_key, model_key)
    print(f"  Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device).eval()
    hidden_dim = model.config.hidden_size
    return tokenizer, model, hidden_dim


@torch.no_grad()
def encode_batch(tokenizer, model, texts, max_length, device):
    """Encode a list of strings → (batch, hidden_dim) using [CLS] token."""
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=max_length, return_tensors="pt",
    ).to(device)
    outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].cpu()   # [CLS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="codebert",
                        help="codebert | codet5 | or full HuggingFace name")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=256,
                        help="Max tokens per node code (CFG nodes are short)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    model_key = args.model
    model_short = model_key.split("/")[-1]  # e.g. "codebert-base"

    # ── 1. Load node codes ──────────────────────────────────────────
    nodes_path = svd.processed_dir() / "bigvul" / "nodes.csv"
    if not nodes_path.exists():
        print(f"ERROR: {nodes_path} not found. Run data download first.")
        sys.exit(1)

    print("Loading nodes.csv ...")
    nodes = pd.read_csv(nodes_path, usecols=["graph_id", "node_id", "code"],
                        dtype={"code": str})
    nodes["code"] = nodes["code"].fillna("")
    n_nodes = len(nodes)
    n_graphs = nodes["graph_id"].nunique()
    print(f"  {n_nodes:,} nodes, {n_graphs:,} graphs")

    # ── 2. Deduplicate code strings ─────────────────────────────────
    unique_codes = nodes["code"].unique()
    code_to_idx = {c: i for i, c in enumerate(unique_codes)}
    n_unique = len(unique_codes)
    print(f"  {n_unique:,} unique code strings  (dedup ratio {n_nodes/n_unique:.1f}x)")

    # ── 3. Encode with pretrained model ─────────────────────────────
    tokenizer, model, hidden_dim = load_model(model_key, args.device)
    print(f"  Hidden dim: {hidden_dim}")

    all_embeds = torch.zeros(n_unique, hidden_dim)
    for start in tqdm(range(0, n_unique, args.batch_size), desc="Encoding"):
        end = min(start + args.batch_size, n_unique)
        batch_texts = unique_codes[start:end].tolist()
        all_embeds[start:end] = encode_batch(
            tokenizer, model, batch_texts, args.max_length, args.device)

    # Free GPU memory early
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── 4. Build per-graph tensors ──────────────────────────────────
    print("Grouping into per-graph tensors ...")
    graph_embeddings = {}
    for graph_id, group in tqdm(nodes.groupby("graph_id"), desc="Grouping"):
        indices = [code_to_idx[c] for c in group["code"]]
        graph_embeddings[int(graph_id)] = all_embeds[indices].clone()

    del all_embeds, nodes
    gc.collect()

    # ── 5. Save ─────────────────────────────────────────────────────
    output_path = svd.processed_dir() / "bigvul" / f"{model_short}_embeddings.pt"
    print(f"Saving to {output_path} ...")
    torch.save(graph_embeddings, str(output_path))

    total = sum(v.shape[0] for v in graph_embeddings.values())
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\nDone!")
    print(f"  Graphs:  {len(graph_embeddings):,}")
    print(f"  Nodes:   {total:,}")
    print(f"  Dim:     {hidden_dim}")
    print(f"  File:    {size_mb:.0f} MB")


if __name__ == "__main__":
    main()
