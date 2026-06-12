"""
Dataset for pretrained-embedding experiments.
"""
import logging

import dgl
import sastvd.helpers.dclass as svddc
from sastvd.linevd.embedding_graphmogrifier import (
    get_nodes_df,
    get_graphs_with_embeddings,
)

logger = logging.getLogger(__name__)


class BigVulEmbeddingDataset(svddc.BigVulDataset):
    """BigVul dataset that loads pretrained CodeBERT embeddings as node features."""

    def __init__(
        self,
        label_style="graph",
        gtype="cfg",
        feat="all",
        dsname="bigvul",
        sample_mode=False,
        concat_all_absdf=False,
        load_features=True,
        embedding_type="pretrained",
        pretrained_path=None,
        **kwargs,
    ):
        self.label_style = label_style
        self.graph_type = gtype
        self.feat = feat
        self.embedding_type = embedding_type

        super().__init__(sample_mode=sample_mode, dsname=dsname, **kwargs)

        # For pretrained mode, don't load frequency features
        should_load_freq = embedding_type == "hybrid"
        nodes_df = get_nodes_df(
            dsname, sample_mode, feat, concat_all_absdf,
            load_features=should_load_freq,
        )
        if self.partition != "all":
            nodes_df = nodes_df[nodes_df["graph_id"].isin(self.df.id)]

        # Load graphs with embeddings
        raw_graphs, raw_extra = get_graphs_with_embeddings(
            dsname, nodes_df, sample_mode, feat, self.partition,
            concat_all_absdf, embedding_type, load_features=should_load_freq,
            pretrained_path=pretrained_path,
        )

        # Ensure keys are int for consistent lookup
        self.graphs_by_id = {int(k): v for k, v in raw_graphs.items()}
        self.extrafeats_by_id = {int(k): v for k, v in raw_extra.items()}

        # Filter df to only include graphs that successfully loaded embeddings
        available_ids = set(self.graphs_by_id.keys())
        new_df = self.df[self.df.id.isin(available_ids)].reset_index(drop=True)
        if len(new_df) != len(self.df):
            logger.info("Reducing df len from %d to %d (missing embeddings)", len(self.df), len(new_df))
        self.df = new_df
        self.idx2id = self.get_idx2id()

    def item(self, _id):
        return self.graphs_by_id[int(_id)], self.extrafeats_by_id.get(int(_id), {})

    def __getitem__(self, idx):
        return self.item(self.idx2id[idx])

    def __len__(self):
        return len(self.idx2id)

    def get_indices(self, indices):
        ilist = indices.tolist()
        keep_idx = []
        graphs = []
        for i, idx in enumerate(ilist):
            try:
                graph = self.item(idx)[0]
                graphs.append(graph)
                keep_idx.append(i)
            except KeyError:
                logger.info("missing: index %d=%d", i, idx)
                continue
        return dgl.batch(graphs).to(indices.device), keep_idx
