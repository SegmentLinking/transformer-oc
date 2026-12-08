#!/usr/bin/env python3

import argparse
import os
import json

# Must be set before torch initializes CUDA. Masked events vary in size, and
# expandable segments greatly reduce allocator fragmentation for them.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import pytorch_lightning as pl

# Use Tensor Cores on A30 — free ~10-20% speedup on matmuls
torch.set_float32_matmul_precision('medium')

from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor, ModelSummary
from pytorch_lightning.loggers import TensorBoardLogger
from torch_geometric.loader import DataLoader

from constants import FEATURE_NAMES, LOG_FEATURES
from dataset import PCDataset, list_graph_files
from helpers import set_seed, load_config
from normalization import compute_normalization, load_normalization, save_normalization

# Number of training files the feature normalization is computed from, unless normalization_n_files is set
DEFAULT_NORMALIZATION_N_FILES = 20


class ParticleTrackingDataModule(pl.LightningDataModule):
    def __init__(self, config, normalization=None):
        """
        normalization: feature normalization (see normalization.py) to use, e.g. from a checkpoint
        being resumed. None: load it from config['normalization_file'] if set, otherwise compute it
        from config['normalization_n_files'] training files.
        """
        super().__init__()
        self.config = config
        self.save_hyperparameters(config)
        self.normalization = normalization

    def get_normalization(self):
        if self.normalization is not None:
            return self.normalization
        path = self.config.get('normalization_file')
        if path:
            print(f"Loading feature normalization from {path}")
            return load_normalization(path)
        n_files = self.config.get('normalization_n_files', DEFAULT_NORMALIZATION_N_FILES)
        files = list_graph_files(self.config['train_data_dir'])
        print(f"Computing feature normalization from {n_files if n_files is not None else 'all'} of {len(files)} training files")
        return compute_normalization(files, names=FEATURE_NAMES, log_features=LOG_FEATURES, n_files=n_files)

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            self.normalization = self.get_normalization()
            mask_kwargs = {
                "eta_mask_center": self.config["eta_mask_center"],
                "phi_mask_center": self.config["phi_mask_center"],
                "eta_mask_half_width": self.config["eta_mask_half_width"],
                "phi_mask_half_width": self.config["phi_mask_half_width"],
                "eta_mask_margin": self.config.get("eta_mask_margin", 0.0),
                "phi_mask_margin": self.config.get("phi_mask_margin", 0.0),
                "max_t3s": self.config.get("max_t3s_per_patch"),
                "normalization": self.normalization,
            }
            self.train_dataset = PCDataset(
                self.config['train_data_dir'],
                subset=self.config.get('train_subset', None),
                **mask_kwargs,
            )
            # Validation patches are fixed per event, so val_loss (and early stopping) only sees model changes
            self.val_dataset = PCDataset(
                self.config['val_data_dir'],
                subset=self.config.get('val_subset', None),
                center_seed=self.config.get('val_mask_seed', self.config['seed']),
                **mask_kwargs,
            )
            
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            num_workers=self.config['num_workers'],
            pin_memory=True,
            persistent_workers=True if self.config['num_workers'] > 0 else False,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            num_workers=self.config['num_workers'],
            pin_memory=True,
            persistent_workers=True if self.config['num_workers'] > 0 else False,
        )
    
    def get_feature_dims(self):
        """Get feature dimensions from the training dataset."""
        return self.train_dataset.get_feature_dims()


def describe_events(batch):
    """
    Describe the events in a batch as key=value pairs: file name, number of T3s after
    masking, and mask center. With several events, values are comma-separated lists.
    """
    files = ",".join(batch.filename)
    n_t3s = ",".join(str(n) for n in torch.diff(batch.ptr).tolist())
    eta_centers = ",".join(f"{c:.6g}" for c in batch.eta_mask_center.tolist())
    phi_centers = ",".join(f"{c:.6g}" for c in batch.phi_mask_center.tolist())
    centers = f"eta_center={eta_centers} phi_center={phi_centers}"
    return f"file={files} n_t3s={n_t3s} {centers}"


def format_metrics(metrics):
    """Format a dict of metrics as 'name=value name=value'."""
    return " ".join(f"{name}={float(value):.4g}" for name, value in metrics.items())


class PrintProgress(pl.Callback):
    """Print plain progress lines, and save them to train.log in the run's directory."""

    def __init__(self):
        self.log_file = None

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            path = os.path.join(trainer.log_dir, "train.log")
            self.log_file = open(path, "a")

    def teardown(self, trainer, pl_module, stage):
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None

    def write(self, line):
        print(line, flush=True)
        if self.log_file is not None:
            self.log_file.write(line + "\n")
            self.log_file.flush()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        epoch = trainer.current_epoch
        n_batches = trainer.num_training_batches
        events = describe_events(batch)
        metrics = format_metrics(trainer.progress_bar_metrics)
        step = f"epoch={epoch} batch={batch_idx + 1} n_batches={n_batches}"
        self.write(f"stage=train {step} {events} {metrics}")

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch
        metrics = trainer.callback_metrics
        val = {k: v for k, v in metrics.items() if k.startswith("val_")}
        self.write(f"stage=val epoch={epoch} {format_metrics(val)}")


class Trainer:
    def __init__(self, config):
        self.config = config

    def train(self):
        # When resuming, reuse the checkpoint's normalization so the features don't change mid-training
        normalization = None
        if self.config.get('resume'):
            ckpt = torch.load(self.config['resume'], map_location='cpu', weights_only=False)
            normalization = ckpt.get('hyper_parameters', {}).get('normalization')
            del ckpt

        data_module = ParticleTrackingDataModule(self.config, normalization=normalization)
        data_module.setup('fit')
        feature_dims = data_module.get_feature_dims()
        
        model_type = self.config.get('model', 'transformer')
        if model_type == 'transformer':
            from model import TransformerLightningModule
            model = TransformerLightningModule(
                self.config,
                input_dim=feature_dims['node_features_dim'],
                normalization=data_module.normalization,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        if self.config.get('init_from') and not self.config.get('resume'):
            # weights only (no optimizer or epoch): new heads that the file lacks keep their random initialization
            state = torch.load(self.config['init_from'], map_location='cpu', weights_only=True)
            missing, unexpected = model.model.load_state_dict(state, strict=False)
            missing = [k for k in missing if not k.startswith('quality_head.')]
            if missing or unexpected:
                raise ValueError(f"{self.config['init_from']}: missing {missing}, unexpected {unexpected}")
            print(f"Initialized the weights from {self.config['init_from']}")

        if self.config.get('compile', False):
            model.model = torch.compile(model.model, mode='reduce-overhead')
        
        tb_logger = TensorBoardLogger(
            save_dir=self.config['output_dir'],
            name='lightning_logs',
            default_hp_metric=True,
        )
        
        # Also save the normalization next to the checkpoints, for inference (analysis/main.py)
        os.makedirs(tb_logger.log_dir, exist_ok=True)
        normalization_path = os.path.join(tb_logger.log_dir, 'normalization.json')
        save_normalization(data_module.normalization, normalization_path)
        print(f"Feature normalization saved to {normalization_path}")

        debug_mode = self.config.get('debug', False)
        
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(tb_logger.log_dir, 'checkpoints'),
            filename='ckpt-{epoch:03d}-{val_loss:.4f}',
            monitor='train_loss' if debug_mode else 'val_loss',
            mode='min',
            save_top_k=-1 if debug_mode else 3,
            save_last=True,
            every_n_epochs=1 if debug_mode else self.config.get('save_every', 5),
            save_on_train_epoch_end=True,
            verbose=True,
        )
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.config.get('early_stopping_patience', 20),
            mode='min',
            verbose=True,
        )
        
        lr_monitor = LearningRateMonitor(
            logging_interval='step',
            log_momentum=True,
        )
        
        model_summary = ModelSummary(
            max_depth=2,
        )
        
        callbacks = [checkpoint_callback, lr_monitor, model_summary, PrintProgress()]
        if not debug_mode:
            callbacks.append(early_stopping)

        num_gpus = len(self.config.get('gpus', [1])) if isinstance(self.config.get('gpus'), list) else self.config.get('gpus', 1)
        accelerator = 'gpu' if torch.cuda.is_available() and num_gpus > 0 else 'cpu'

        trainer = pl.Trainer(
            max_epochs=self.config['epochs'],
            callbacks=callbacks,
            logger=[tb_logger],
            accelerator=accelerator,
            devices=(self.config.get('gpus', [1]) if isinstance(self.config.get('gpus'), list) else self.config.get('gpus', 1)),
            strategy="auto",
            enable_progress_bar=False,
            check_val_every_n_epoch=self.config.get('check_val_every_n_epoch', 5),
            log_every_n_steps=self.config.get('log_every_n_steps', 50),
            enable_checkpointing=True,
            gradient_clip_val=self.config.get('gradient_clip_val', 1.0),
            gradient_clip_algorithm=self.config.get('gradient_clip_algorithm', 'norm'),
            accumulate_grad_batches=self.config.get('accumulate_grad_batches', 1),
            precision=self.config.get('precision', 32),
        )

        ckpt_path = None
        if self.config.get('resume'):
            ckpt_path = self.config['resume']
            print(f"Resuming training from {ckpt_path}")

        trainer.fit(model, data_module, ckpt_path=ckpt_path)
        
        if trainer.is_global_zero:
            final_model_path = os.path.join(tb_logger.log_dir, 'final_model.ckpt')
            trainer.save_checkpoint(final_model_path)
            print(f"Final model saved to {final_model_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Graph Neural Network for Particle Tracking')
    parser.add_argument('--config', type=str,
                       help='Path to YAML config file')
    parser.add_argument('--resume', type=str,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        raise ValueError("A configuration file must be provided with --config")
    if config.get('gpu_memory_fraction') and torch.cuda.is_available():
        # hard limit on this process's share of each GPU's memory (PyTorch's allocations; the CUDA context adds a few hundred MB)
        for gpu in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(config['gpu_memory_fraction'], gpu)
        print(f"GPU memory limited to {config['gpu_memory_fraction']:.0%} of each visible GPU")
    set_seed(config['seed'])
    # Threads for torch's CPU ops in this process (DataLoader workers use 1 each regardless).
    # Unset: torch's default of one per physical core, which counts against per-user thread limits.
    if config.get('num_cpu_threads'):
        torch.set_num_threads(config['num_cpu_threads'])
        print(f"torch CPU threads: {torch.get_num_threads()}")
    os.makedirs(config['output_dir'], exist_ok=True)
    trainer = Trainer(config)
    trainer.train()

if __name__ == '__main__':
    main()