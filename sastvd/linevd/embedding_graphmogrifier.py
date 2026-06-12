"""
Load pretrained embeddings into DGL graphs.
Reuses the original graphmogrifier for frequency features,
then adds _PRETRAINED_EMBED node data on top.
"""
import logging

import numpy as np
import sastvd as svd
import torch as th
import tqdm

# Reuse original graphmogrifier for all frequency-feature logic
from sastvd.linevd.graphmogrifier import get_nodes_df, get_graphs_by_id, get_graphs

logger = logging.getLogger(__name__)

ALLFEATS = ["api", "datatype", "literal", "operator"]


def get_graphs_with_embeddings(
    dsname, nodes_df, sample_mode, feat, partition,
    concat_all_absdf, embedding_type, load_features=True,
    pretrained_path=None,
):
    """
    Build graphs with frequency features (original) + pretrained embeddings (new).
    For pretrained-only mode: skip freq features, only load embeddings.
    For hybrid mode: load both.
    """
    # Step 1: Load graphs with features
    if embedding_type == "hybrid":
        # Reuse original get_graphs which handles all freq feature logic correctly
        graphs_by_id, extrafeats_by_id = get_graphs(
            dsname, nodes_df, sample_mode, feat, partition,
            concat_all_absdf, load_features=True,
        )
    else:
        # For pretrained-only: load raw graphs, set vuln labels manually
        all_graphs = get_graphs_by_id(dsname, sample_mode)
        graphs_by_id = {}
        extrafeats_by_id = {}
        for graph_id, group in tqdm.tqdm(
            nodes_df.groupby("graph_id"), f"graphize {partition}"
        ):
            if graph_id not in all_graphs:
                continue
            g = all_graphs[graph_id]
            g.ndata["_VULN"] = th.Tensor(group["vuln"].tolist()).int()
            g.ndata["_LINE_NUMBER"] = th.LongTensor(group["lineNumber"].fillna(0).astype(int).tolist())
            graphs_by_id[graph_id] = g

    # Step 2: Load pretrained embeddings and add to graphs
    if pretrained_path is None:
        pretrained_path = svd.processed_dir() / dsname / "codebert_embeddings.pt"
    logger.info("Loading pretrained embeddings from %s ...", pretrained_path)
    graph_embeds = th.load(pretrained_path, map_location="cpu")
    logger.info("Loaded embeddings for %d graphs", len(graph_embeds))

    partition_graphs_by_id = {}
    was_vuln = []
    for graph_id, g in tqdm.tqdm(graphs_by_id.items(), f"add embeddings {partition}"):
        gid = int(graph_id)
        if gid not in graph_embeds:
            continue
        embed = graph_embeds[gid]
        if embed.shape[0] != g.number_of_nodes():
            logger.warning("graph %d: embed %d != nodes %d, skipping",
                           gid, embed.shape[0], g.number_of_nodes())
            continue
        g.ndata["_PRETRAINED_EMBED"] = embed
        partition_graphs_by_id[gid] = g
        was_vuln.append(g.ndata["_VULN"].max().item())

    logger.info("vuln ratio: %.4f, graphs: %d", np.mean(was_vuln), len(partition_graphs_by_id))
    return partition_graphs_by_id, extrafeats_by_id
