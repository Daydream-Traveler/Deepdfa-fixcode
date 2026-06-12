"""
CLI entry point for pretrained-embedding experiments.
Same as main_cli.py but uses FlowGNNPretrainedModule + BigVulEmbeddingDataModule.
"""
import os
import re
import sys
import dgl
import numpy as np
from pytorch_lightning.utilities.cli import LightningCLI
import tqdm

from code_gnn.models.flow_gnn.ggnn_pretrained import FlowGNNPretrainedModule
from code_gnn.my_tb import MyTensorBoardLogger
from sastvd.linevd.embedding_datamodule import BigVulEmbeddingDataModule
import sastvd.helpers.datasets as svdds
from pytorch_lightning.utilities.warnings import PossibleUserWarning
import logging
from datetime import datetime
import warnings
import torch as th
import nni
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.cli import SaveConfigCallback
from silence_tensorflow import silence_tensorflow
silence_tensorflow()
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)
logging.getLogger(nni.__name__).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def setup_transient_log():
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(stream_handler)


class QuitEarlyException(Exception):
    pass


def setup_persistent_log():
    logger.setLevel(logging.DEBUG)
    logging.getLogger().setLevel(logging.DEBUG)
    log_filename = "output_" + datetime.now().strftime("%Y%m%d%H%M%S") + ".log"
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] [%(name)s.%(funcName)s:%(lineno)d]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(file_handler)
    logger.info(" ".join(a if re.search(r"\s", a) is None else '"' + a + '"' for a in sys.argv))
    logger.info("Logging to %s", log_filename)
    return file_handler, log_filename


class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument("--disable-warnings", type=bool, default=True)
        parser.add_argument("--analyze_dataset", type=bool, default=False)
        parser.add_argument("--freeze_graph", type=str, default=None)
        parser.link_arguments("data.feat", "model.feat")
        parser.link_arguments("model.label_style", "data.label_style")
        parser.link_arguments("model.concat_all_absdf", "data.concat_all_absdf")
        parser.link_arguments("data.input_dim", "model.input_dim", apply_on="instantiate")
        parser.link_arguments("data.positive_weight", "model.positive_weight", apply_on="instantiate")
        parser.link_arguments("data.embedding_type", "model.embedding_type")
        parser.link_arguments("data.pretrained_dim", "model.pretrained_dim")

    def before_instantiate_classes(self):
        self.file_handler, self.log_filename = setup_persistent_log()
        global_seed = self.config[f"{self.subcommand}.seed_everything"]
        if global_seed is not None:
            dgl.seed(global_seed)
        if self.config[f"{self.subcommand}.disable_warnings"]:
            warnings.filterwarnings("ignore", category=PossibleUserWarning)
        optimized_params = nni.get_next_parameter()
        if len(optimized_params) > 0:
            for paramname, value in optimized_params.items():
                self.config[f"{self.subcommand}.{paramname}"] = value
        logger.info("Final parameters: %s", self.config)

    def link_log(self):
        if self.trainer.log_dir is not None:
            os.makedirs(self.trainer.log_dir, exist_ok=True)
            dst_filename = os.path.join(self.trainer.log_dir, "output.log")
            if os.path.exists(dst_filename):
                index = 1
                dst_filename = os.path.join(self.trainer.log_dir, f"output_{index}.log")
                while os.path.exists(dst_filename):
                    index += 1
                    dst_filename = os.path.join(self.trainer.log_dir, f"output_{index}.log")
            os.link(self.log_filename, dst_filename)

    def before_fit(self):
        self.link_log()

    def before_validate(self):
        self.link_log()

    def before_test(self):
        self.link_log()

    def after_fit(self):
        self.file_handler.flush()
        os.unlink(self.log_filename)
        for cb in self.trainer.callbacks:
            if isinstance(cb, SaveConfigCallback):
                self.trainer.callbacks.remove(cb)
                break
        model_ckpt_cb = next(c for c in self.trainer.callbacks if isinstance(c, ModelCheckpoint))
        import glob
        ckpts = glob.glob(os.path.join(model_ckpt_cb.dirpath, "performance-*.ckpt"))
        perfs = [float(re.search(r"val_loss=([0-9\.]+)\.ckpt", t).group(1)) for t in ckpts]
        ckpt_path = ckpts[np.argmin(perfs)]
        logger.info("load ckpt:%s", ckpt_path)
        metrics = self.trainer.validate(self.model, self.datamodule, ckpt_path=ckpt_path)
        logger.info("final val result: %s", metrics)
        nni.report_final_result(metrics[0]["val_F1Score"])

    def after_validate(self):
        self.file_handler.flush()
        os.unlink(self.log_filename)

    def after_test(self):
        self.file_handler.flush()
        os.unlink(self.log_filename)


if __name__ == "__main__":
    try:
        setup_transient_log()
        MyLightningCLI(
            FlowGNNPretrainedModule,
            BigVulEmbeddingDataModule,
            parser_kwargs={
                "fit": {"default_config_files": ["configs/config_default.yaml"]},
                "test": {"default_config_files": ["configs/config_default.yaml"]},
            },
            save_config_overwrite=True,
        )
    except QuitEarlyException:
        logger.info("Quitting early")
    except:
        logger.error("Error training model", exc_info=True)
        log_filename = None
        root_logger = logging.getLogger()
        for h in root_logger.handlers:
            if isinstance(h, logging.FileHandler):
                log_filename = h.baseFilename
                break
        logging.shutdown()
        if log_filename is not None:
            import shutil
            shutil.move(log_filename, f"{log_filename}.error")
        raise
