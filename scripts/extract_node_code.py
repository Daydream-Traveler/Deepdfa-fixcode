"""
Extract per-node code snippets from BigVul CFG data.

If nodes.csv (with a `code` column) already exists, just validates and copies it.
Otherwise, reads individual <id>.c.nodes.json files and builds nodes_code.csv.

Output: storage/processed/bigvul/nodes_code.csv
        Columns: graph_id, node_id, code
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sastvd as svd


def from_nodes_csv(output_path: Path):
    """Fast path: nodes.csv already has a `code` column."""
    nodes_path = svd.processed_dir() / "bigvul" / "nodes.csv"
    if not nodes_path.exists():
        return False

    print(f"Reading {nodes_path} ...")
    df = pd.read_csv(nodes_path, usecols=["graph_id", "node_id", "code"],
                     dtype={"code": str})
    df["code"] = df["code"].fillna("")
    df.to_csv(output_path, index=False)
    print(f"  Extracted {len(df):,} nodes from {df['graph_id'].nunique():,} graphs")
    print(f"  Saved to {output_path}")
    return True


def from_json_files(output_path: Path):
    """Slow path: parse individual .nodes.json files."""
    before_dir = svd.processed_dir() / "bigvul" / "before"
    if not before_dir.exists():
        print(f"ERROR: {before_dir} not found")
        sys.exit(1)

    json_files = sorted(before_dir.glob("*.nodes.json"))
    print(f"Found {len(json_files)} .nodes.json files")

    records = []
    for jf in tqdm(json_files, desc="Parsing JSON"):
        graph_id = int(jf.name.split(".")[0])
        with open(jf) as f:
            nodes = json.load(f)
        for node in nodes:
            node_id = node.get("id", -1)
            code = node.get("code", "")
            if code is None:
                code = ""
            records.append({"graph_id": graph_id, "node_id": node_id, "code": code})

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"  Extracted {len(df):,} nodes from {df['graph_id'].nunique():,} graphs")
    print(f"  Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract CFG node code snippets")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = str(svd.processed_dir() / "bigvul" / "nodes_code.csv")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Try fast path first
    if not from_nodes_csv(output_path):
        # Fall back to parsing JSON
        from_json_files(output_path)

    # Quick stats
    df = pd.read_csv(output_path, dtype={"code": str})
    df["code"] = df["code"].fillna("")
    unique = df["code"].nunique()
    empty = (df["code"] == "").sum()
    avg_len = df["code"].str.len().mean()
    print(f"\nStats:")
    print(f"  Unique code strings: {unique:,}")
    print(f"  Empty code strings:  {empty:,}")
    print(f"  Average code length: {avg_len:.1f} chars")


if __name__ == "__main__":
    main()
