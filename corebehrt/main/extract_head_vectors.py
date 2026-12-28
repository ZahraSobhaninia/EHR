"""
Extract the per-task head vectors of a fine-tuned multi-task model.

For every patient and every task, saves the vector that goes INTO that task's MLP
(for the standard FineTuneHead: the 384-dim output of its GRU + attention pooling),
together with the model's logits and the labels.

Read-only with respect to the model: nothing is trained or changed.

Output (in paths.predictions), one file per split: train.pt, val.pt, heldout.pt, each a dict:
    x       float16 tensor [N, n_tasks, D]   head vectors, tasks in `tasks` order
    logits  float32 tensor [N, n_tasks]      model logits, same order
    labels  uint8   tensor [N, n_tasks]      targets, matched to tasks BY NAME
    pids    int64   tensor [N]
    tasks   list[str]
plus metrics_check.csv: AUROC / AUPRC per task and split, computed from the saved logits,
to compare with the model's known results.
"""

import logging
from os.path import join

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from corebehrt.constants.data import TRAIN_KEY, VAL_KEY
from corebehrt.constants.paths import FOLDS_FILE, PREPARED_ALL_PATIENTS
from corebehrt.functional.setup.args import get_args
from corebehrt.functional.trainer.collate import dynamic_padding
from corebehrt.modules.preparation.dataset import BinaryOutcomeDataset, PatientDataset
from corebehrt.modules.setup.config import load_config
from corebehrt.modules.setup.directory import DirectoryPreparer
from corebehrt.modules.setup.manager import ModelManager

CONFIG_PATH = "./corebehrt/configs/extract_head_vectors.yaml"
logger = logging.getLogger("extract_head_vectors")


def load_model(cfg, fold: int):
    """Load the fine-tuned model of one fold exactly as evaluate_finetune does."""
    manager = ModelManager(cfg, fold)
    checkpoint = manager.load_checkpoint(checkpoints=True)
    model = manager.initialize_finetune_model(checkpoint, [])
    model.eval()
    return model


def register_mlp_input_hooks(model, tasks):
    """Capture the input of each task's MLP (= the head vector x) on every forward pass."""
    if getattr(model, "use_relation", False) or not hasattr(model, "task_heads"):
        raise ValueError("Expected a multi-task model with independent task_heads (use_relation: false).")
    captured, handles = {}, []
    for task in tasks:
        mlp = model.task_heads[task].pool.mlp

        def hook(module, inputs, task=task):
            captured[task] = inputs[0].detach()

        handles.append(mlp.register_forward_pre_hook(hook))
    return captured, handles


@torch.no_grad()
def extract_split(model, patients, tasks, batch_size, device, split_name):
    dataset = BinaryOutcomeDataset(patients)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=dynamic_padding)

    # Labels are matched to tasks BY NAME (the dataset returns them in the data's own key order).
    data_task_order = list(patients[0].outcome.keys())
    missing = [t for t in tasks if t not in data_task_order]
    if missing:
        raise ValueError(f"Tasks not found in the data's outcomes: {missing}")
    label_idx = [data_task_order.index(t) for t in tasks]
    logger.info(f"[{split_name}] data label order: {data_task_order}")
    logger.info(f"[{split_name}] saved task order: {tasks}")

    captured, handles = register_mlp_input_hooks(model, tasks)
    xs, logits_all, labels_all, pids_all = [], [], [], []
    try:
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(batch)
            # model logits follow the model's task order (= cfg.tasks)
            logits = out.logits.float().reshape(out.logits.shape[0], -1)
            x = torch.stack([captured[t] for t in tasks], dim=1)  # [B, n_tasks, D]
            xs.append(x.half().cpu())
            logits_all.append(logits.cpu())
            labels_all.append(batch["target"][:, label_idx].round().to(torch.uint8).cpu())
            pids_all.append(batch["patient_id"].cpu())
            captured.clear()
            if i % 50 == 0:
                logger.info(f"[{split_name}] batch {i + 1}/{len(loader)}")
    finally:
        for h in handles:
            h.remove()

    result = {
        "x": torch.cat(xs),
        "logits": torch.cat(logits_all),
        "labels": torch.cat(labels_all),
        "pids": torch.cat(pids_all),
        "tasks": list(tasks),
    }
    logger.info(
        f"[{split_name}] x {tuple(result['x'].shape)}, logits {tuple(result['logits'].shape)}, "
        f"labels {tuple(result['labels'].shape)}"
    )
    return result


def metrics_rows(result, split_name):
    rows = []
    probs = torch.sigmoid(result["logits"]).numpy()
    labels = result["labels"].numpy()
    for j, task in enumerate(result["tasks"]):
        y = labels[:, j]
        n_pos = int(y.sum())
        auroc = roc_auc_score(y, probs[:, j]) if 0 < n_pos < len(y) else np.nan
        auprc = average_precision_score(y, probs[:, j]) if n_pos > 0 else np.nan
        rows.append(dict(split=split_name, task=task, n=len(y), n_pos=n_pos, roc_auc=auroc, pr_auc=auprc))
        logger.info(f"[{split_name}] {task}: n_pos={n_pos} roc_auc={auroc:.4f} pr_auc={auprc:.4f}")
    return rows


def main_extract(config_path):
    cfg = load_config(config_path)
    DirectoryPreparer(cfg).setup_evaluate()

    # Same settings as evaluate_finetune
    batch_size = cfg.get("batch_size", 128)
    cfg.trainer_args = {"test_batch_size": batch_size, "effective_batch_size": batch_size, "batch_size": batch_size}
    cfg.paths.restart_model = cfg.paths.model
    tasks = list(cfg.get("tasks", []))
    fold = int(cfg.get("fold", 1))
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model = load_model(cfg, fold).to(device)
    logger.info(f"Model loaded from {cfg.paths.model} (fold {fold}); tasks: {tasks}")

    # Train / val patients of this fold, from the fine-tuning data
    all_data = PatientDataset(torch.load(join(cfg.paths.folds_dir, PREPARED_ALL_PATIENTS), weights_only=False))
    folds = torch.load(join(cfg.paths.folds_dir, FOLDS_FILE), weights_only=False)
    fold_dict = folds[fold - 1]
    splits = {
        "train": all_data.filter_by_pids(fold_dict[TRAIN_KEY]).patients,
        "val": all_data.filter_by_pids(fold_dict[VAL_KEY]).patients,
    }
    # Held-out (out-of-time) test set
    heldout = PatientDataset(torch.load(join(cfg.paths.test_data_dir, PREPARED_ALL_PATIENTS), weights_only=False))
    splits["heldout"] = heldout.patients

    rows = []
    for split_name, patients in splits.items():
        logger.info(f"[{split_name}] {len(patients)} patients")
        result = extract_split(model, patients, tasks, batch_size, device, split_name)
        torch.save(result, join(cfg.paths.predictions, f"{split_name}.pt"))
        rows += metrics_rows(result, split_name)
        del result

    pd.DataFrame(rows).to_csv(join(cfg.paths.predictions, "metrics_check.csv"), index=False)
    logger.info("Done")


if __name__ == "__main__":
    args = get_args(CONFIG_PATH)
    main_extract(args.config_path)
