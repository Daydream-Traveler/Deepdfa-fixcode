"""
DataModule for pretrained-embedding experiments.
"""
import sastvd.helpers.datasets as svdds
from sastvd.linevd.embedding_dataset import BigVulEmbeddingDataset

import pytorch_lightning as pl
from pytorch_lightning.utilities.cli import DATAMODULE_REGISTRY
from dgl.dataloading import GraphDataLoader

import logging

logger = logging.getLogger(__name__)


@DATAMODULE_REGISTRY
class BigVulEmbeddingDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule with pretrained CodeBERT embeddings."""

    def __init__(
        self,
        feat,
        gtype,
        label_style,
        dsname,
        embedding_type="pretrained",
        pretrained_dim=768,
        pretrained_path=None,
        batch_size=256,
        seed=0,
        sample=-1,
        sample_mode=False,
        split="fixed",
        undersample=None,
        oversample=None,
        train_workers=1,
        val_workers=0,
        test_workers=0,
        concat_all_absdf=True,
        use_weighted_loss=False,
        use_random_weighted_sampler=False,
        train_includes_all=False,
        load_features=True,
    ):
        super().__init__()
        self.save_hyperparameters()

        dataargs = {
            "sample": sample, "sample_mode": sample_mode, "gtype": gtype,
            "feat": feat, "dsname": dsname, "undersample": undersample,
            "oversample": oversample, "split": split, "seed": seed,
            "label_style": label_style, "concat_all_absdf": concat_all_absdf,
            "load_features": load_features, "embedding_type": embedding_type,
            "pretrained_path": pretrained_path,
        }
        self.feat = feat
        self.embedding_type = embedding_type
        self.pretrained_dim = pretrained_dim
        self.sample_mode = sample_mode
        self.dsname = dsname

        logger.info("Data args: %s", dataargs)

        if train_includes_all:
            self.train = BigVulEmbeddingDataset(partition="all", **dataargs)
        else:
            self.train = BigVulEmbeddingDataset(partition="train", **dataargs)
            self.val = BigVulEmbeddingDataset(partition="val", **dataargs)
            self.test = BigVulEmbeddingDataset(partition="test", **dataargs)

        self.batch_size = batch_size
        self.train_workers = train_workers
        self.val_workers = val_workers
        self.test_workers = test_workers
        self.use_weighted_loss = use_weighted_loss
        self.use_random_weighted_sampler = use_random_weighted_sampler

    @property
    def input_dim(self):
        if self.embedding_type == "pretrained":
            return self.pretrained_dim  # 768
        elif self.embedding_type == "hybrid":
            _, limit_all = svdds.parse_limits(self.feat)
            return limit_all + 2  # 1002 (frequency vocab size)
        return self.pretrained_dim

    @property
    def positive_weight(self):
        if self.use_weighted_loss:
            if self.hparams.label_style == "node":
                # Node-level: count vulnerable vs non-vulnerable nodes
                total_pos, total_neg = 0, 0
                for gid in self.train.idx2id.values():
                    g = self.train.graphs_by_id[int(gid)]
                    vuln = g.ndata["_VULN"]
                    total_pos += vuln.sum().item()
                    total_neg += (vuln == 0).sum().item()
                pos_weight = total_neg / max(total_pos, 1)
                logger.info("Node-level positive weight: %.1f  pos_nodes: %d  neg_nodes: %d",
                            pos_weight, int(total_pos), int(total_neg))
                return pos_weight
            else:
                examples = self.train.df.loc[self.train.idx2id.keys()]
                num_positives = examples["vul"].sum()
                num_negatives = len(examples) - num_positives
                return num_negatives / num_positives
        return None

    def train_dataloader(self):
        return GraphDataLoader(
            self.train, shuffle=True,
            batch_size=self.batch_size, num_workers=self.train_workers,
        )

    def val_dataloader(self):
        return GraphDataLoader(
            self.val, batch_size=self.batch_size, num_workers=self.val_workers,
        )

    def test_dataloader(self):
        return GraphDataLoader(
            self.test, batch_size=16, num_workers=self.test_workers,
        )
