"""
GGNN model with pretrained code embeddings.
Supports two modes via `embedding_type`:
  - "pretrained" : CodeBERT/CodeT5 vectors only → projection → GGNN
  - "hybrid"     : frequency embeddings ⊕ pretrained projection → GGNN
"""
import torch
from torch import nn
from dgl.nn.pytorch import GatedGraphConv, GlobalAttentionPooling

from code_gnn.models.base_module import BaseModule
from pytorch_lightning.utilities.cli import MODEL_REGISTRY

import logging
logger = logging.getLogger(__name__)

# Same 4 abstract-dataflow sub-keys as the baseline
ALLFEATS = ["api", "datatype", "literal", "operator"]


@MODEL_REGISTRY
class FlowGNNPretrainedModule(BaseModule):
    def __init__(self,
                 feat,
                 input_dim,           # linked from DataModule (freq vocab size or pretrained dim)
                 hidden_dim,          # base hidden dim per sub-key (32)
                 n_steps,
                 num_output_layers,
                 embedding_type="pretrained",   # "pretrained" | "hybrid"
                 pretrained_dim=768,            # CodeBERT/CodeT5 hidden size
                 label_style="graph",
                 concat_all_absdf=True,         # keep True to match baseline 128-dim
                 encoder_mode=False,
                 **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters()

        self.embedding_type = embedding_type
        self.pretrained_dim = pretrained_dim

        # ── Target embedding dimension: match baseline (4 × hidden_dim = 128) ──
        target_dim = hidden_dim * len(ALLFEATS)   # 128 when hidden_dim=32

        # ── Feature extractors ───────────────────────────────────────
        if embedding_type == "pretrained":
            # Single projection: pretrained_dim → target_dim
            self.projection = nn.Sequential(
                nn.Linear(input_dim, target_dim),
                nn.ReLU(),
            )
            embed_dim = target_dim      # 128

        elif embedding_type == "hybrid":
            # Frequency branch: 4 × Embedding(input_dim, hidden_dim) → concat = target_dim
            self.freq_embeddings = nn.ModuleDict({
                k: nn.Embedding(input_dim, hidden_dim) for k in ALLFEATS
            })
            # Pretrained branch: Linear(pretrained_dim, target_dim)
            self.pretrained_projection = nn.Sequential(
                nn.Linear(pretrained_dim, target_dim),
                nn.ReLU(),
            )
            embed_dim = target_dim * 2  # 256  (freq 128 + pretrained 128)

        else:
            raise ValueError(f"Unknown embedding_type: {embedding_type}")

        # ── GGNN ─────────────────────────────────────────────────────
        self.ggnn = GatedGraphConv(
            in_feats=embed_dim,
            out_feats=embed_dim,       # keep same as input for fair comparison
            n_steps=n_steps,
            n_etypes=1,
        )

        # ── Readout ──────────────────────────────────────────────────
        output_in_size = embed_dim * 2  # concat [ggnn_out | input_embed]
        self.out_dim = output_in_size

        if label_style == "graph":
            self.pooling = GlobalAttentionPooling(nn.Linear(output_in_size, 1))

        # ── Output MLP ───────────────────────────────────────────────
        if not encoder_mode:
            layers = []
            for i in range(num_output_layers):
                out_size = 1 if i == num_output_layers - 1 else output_in_size
                layers.append(nn.Linear(output_in_size, out_size))
                if i != num_output_layers - 1:
                    layers.append(nn.ReLU())
            self.output_layer = nn.Sequential(*layers)

    # ── Forward ──────────────────────────────────────────────────────
    def forward(self, graph, extrafeats):
        if self.embedding_type == "pretrained":
            # (N, pretrained_dim) → (N, target_dim)
            feat_embed = self.projection(graph.ndata["_PRETRAINED_EMBED"])

        elif self.embedding_type == "hybrid":
            # Frequency branch
            freq_parts = []
            for k in ALLFEATS:
                idx = graph.ndata[f"_ABS_DATAFLOW_{k}"]
                freq_parts.append(self.freq_embeddings[k](idx))
            freq_embed = torch.cat(freq_parts, dim=1)          # (N, 128)

            # Pretrained branch
            pt_embed = self.pretrained_projection(
                graph.ndata["_PRETRAINED_EMBED"])               # (N, 128)

            feat_embed = torch.cat([freq_embed, pt_embed], dim=1)  # (N, 256)

        # GGNN message passing
        ggnn_out = self.ggnn(graph, feat_embed)

        # Concatenate input embedding with GGNN output
        out = torch.cat([ggnn_out, feat_embed], dim=-1)

        # Graph-level prediction
        if self.hparams.label_style == "graph":
            out = self.pooling(graph, out)

        if self.hparams.encoder_mode:
            return out
        return self.output_layer(out).squeeze(-1)
