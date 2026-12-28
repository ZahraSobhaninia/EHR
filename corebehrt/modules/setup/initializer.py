import logging
from typing import List, Optional, Tuple

import torch
from torch.optim import AdamW
from torch.utils.data import Sampler
from transformers import ModernBertConfig


from corebehrt.modules.setup.config import Config, instantiate_class
from corebehrt.modules.model.model import (
    CorebehrtForPretraining,
    CorebehrtForFineTuning,
    CorebehrtForMultiTaskFineTuning,        
)
from corebehrt.modules.setup.loader import ModelLoader
from corebehrt.modules.trainer.utils import get_sampler, get_loss_weight

logger = logging.getLogger(__name__)


class Initializer:
    """Initialize model, optimizer and scheduler."""

    def __init__(self, cfg: Config, checkpoint: dict = None, model_path: str = None):
        self.cfg = cfg
        self.checkpoint = checkpoint
        if checkpoint:
            self.loader = ModelLoader(model_path, cfg.paths.get("checkpoint_epoch"))
        self.device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

    def initialize_pretrain_model(self, train_dataset):
        """Initialize model from checkpoint or from scratch."""
        if self.checkpoint:
            logger.info("Loading model from checkpoint")
            model = self.loader.load_model(
                CorebehrtForPretraining, checkpoint=self.checkpoint
            )
            model.to(self.device)
        else:
            logger.info("Initializing new model")
            vocab_size = len(train_dataset.vocabulary)
            model = CorebehrtForPretraining(
                ModernBertConfig(
                    **self.cfg.model,
                    vocab_size=vocab_size,
                    pad_token_id=0,
                    cls_token_id=1,
                    sep_token_id=2,
                    sparse_prediction=True,
                )
            )
        return model

    def initialize_finetune_model(self, outcomes):
        if self.checkpoint:
            logger.info("Loading model from checkpoint")
            loss_weight = get_loss_weight(self.cfg, outcomes)
            # multi-task or single-task
            if self.cfg.get("mode", "single_task") == "multi_task":
                model_class = CorebehrtForMultiTaskFineTuning
                add_config = {
                    **self.cfg.model,
                    "tasks": self.cfg.get("tasks", []),
                    "pos_weights": self.cfg.get("pos_weights", {}),
                    "task_loss_weights": self.cfg.get("task_loss_weights", {}),
                    "loss_function": self.cfg.trainer_args.get("loss_function", None),
                }
            else:
                model_class = CorebehrtForFineTuning
                add_config = {**self.cfg.model, "pos_weight": loss_weight}
            

            model = self.loader.load_model(
                model_class,
                checkpoint=self.checkpoint,
                add_config=add_config,
            )
            model.to(self.device)
            if self.cfg.get("mode", "single_task") == "multi_task":
                task_correlation = self.cfg.model.get("task_correlation", None)
                if task_correlation is not None and hasattr(model, "cls"):
                    import torch as _torch
                    corr_tensor = _torch.tensor(task_correlation, dtype=_torch.float)
                    model.cls.init_from_correlation(corr_tensor)
                    logger.info("Initialized task relation matrix from correlation")
            return model
        else:
            raise NotImplementedError("Fine-tuning from scratch is not supported.")

    def initialize_optimizer(self, model):
        """Initialize optimizer from checkpoint or from scratch."""
        opt_cfg = dict(self.cfg.optimizer)
        new_params_lr = opt_cfg.pop("new_params_lr", None)
        task_tokens_lr = opt_cfg.pop("task_tokens_lr", None)
        params = self._get_param_groups(model, opt_cfg["lr"], new_params_lr, task_tokens_lr)
        if self.checkpoint:
            logger.info("Loading AdamW optimizer from checkpoint")
            optimizer = AdamW(params, **opt_cfg)
            try:
                self.optimizer_state_dic_to_device(self.checkpoint["optimizer_state_dict"])
                optimizer.load_state_dict(self.checkpoint["optimizer_state_dict"])
                logger.info("Optimizer state loaded from checkpoint")
                self._optimizer_loaded_from_checkpoint = True
            except ValueError:
                # Size mismatch — e.g. switching from MTL to single-task
                logger.warning("Optimizer state dict mismatch — initializing fresh optimizer")
                self._optimizer_loaded_from_checkpoint = False
            return optimizer
        else:
            logger.info("Initializing new AdamW optimizer")
            return AdamW(params, **opt_cfg)

    @staticmethod
    def _get_param_groups(model, lr, new_params_lr=None, task_tokens_lr=None):
        """
        Without new_params_lr and task_tokens_lr: all parameters, one learning rate
        (original behaviour).
        Otherwise up to three parameter groups:
          - pretrained (embeddings, Transformer layers, final_norm): lr
          - task tokens: task_tokens_lr (if not given: new_params_lr, else lr)
          - other new, randomly initialized params (task heads, ...): new_params_lr (if not given: lr)
        """
        if new_params_lr is None and task_tokens_lr is None:
            return model.parameters()
        other_new_lr = new_params_lr if new_params_lr is not None else lr
        tokens_lr = task_tokens_lr if task_tokens_lr is not None else other_new_lr

        pretrained_prefixes = ("embeddings.", "layers.", "final_norm.")
        pretrained, tokens, other_new, other_modules = [], [], [], set()
        for name, p in model.named_parameters():
            if name.startswith(pretrained_prefixes):
                pretrained.append(p)
            elif name == "task_tokens":
                tokens.append(p)
            else:
                other_new.append(p)
                other_modules.add(name.split(".")[0])
        if task_tokens_lr is not None and not tokens:
            logger.warning("[OPTIMIZER] task_tokens_lr is set but the model has no task tokens (use_task_tokens: false)")

        n = lambda ps: sum(p.numel() for p in ps)
        logger.info(
            f"[OPTIMIZER] pretrained params: {n(pretrained)} (lr={lr}) | "
            f"task tokens: {n(tokens)} (lr={tokens_lr}) | "
            f"other new params: {n(other_new)} (lr={other_new_lr}) from {sorted(other_modules)}"
        )
        groups = [
            {"params": pretrained, "lr": lr},
            {"params": tokens, "lr": tokens_lr},
            {"params": other_new, "lr": other_new_lr},
        ]
        return [g for g in groups if g["params"]]

    def initialize_scheduler(self, optimizer):
        """Initialize scheduler from checkpoint or from scratch."""
        if not self.cfg.get("scheduler", None):
            return None
        logger.info("Initializing new scheduler")
        scheduler = instantiate_class(self.cfg.scheduler, **{"optimizer": optimizer})

        if not self.checkpoint:
            return scheduler

        # Skip scheduler state if optimizer wasn't loaded from checkpoint
        # (e.g. MTL -> single-task transition)
        if not getattr(self, "_optimizer_loaded_from_checkpoint", True):
            logger.warning("Skipping scheduler state — fresh start after optimizer mismatch")
            return scheduler
        logger.info("Loading scheduler_state_dict from checkpoint")
        scheduler.load_state_dict(self.checkpoint["scheduler_state_dict"])
        return scheduler

    def initialize_sampler(
        self, outcomes: List[int]
    ) -> Tuple[Optional[Sampler], Config]:
        """Initialize sampler and modify cfg."""
        sampler = get_sampler(self.cfg, outcomes)
        if sampler:
            self.cfg.trainer_args.shuffle = False
        return sampler, self.cfg

    def optimizer_state_dic_to_device(self, optimizer_state_dic):
        """Move optimizer state dict to device."""
        for state in optimizer_state_dic["state"].values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)
