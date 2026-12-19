import json
import os
from os.path import join

import torch
import xgboost as xgb

from corebehrt.azure.util.log import setup_metrics_dir
from corebehrt.constants.data import TRAIN_KEY, VAL_KEY
from corebehrt.main.helper.finetune_cv import log_best_metrics
from corebehrt.modules.preparation.dataset import PatientDataset
from corebehrt.modules.preparation.encode import OneHotEncoder
from corebehrt.modules.setup.config import instantiate_function
###
from corebehrt.constants.data import AGE_AT_CENSORING_TOKEN
###



SAMPLING_KEYS = ("subsample", "colsample_bytree", "colsample_bylevel", "colsample_bynode")


def cv_loop(
    cfg,
    logger,
    model_folder: str,
    data: PatientDataset,
    vocab: dict,
    folds: list,
    test_data: PatientDataset,
) -> None:
    """Loop over predefined splits"""
    for fold, fold_dict in enumerate(folds):
        fold += 1  # 1-indexed
        train_pids = fold_dict[TRAIN_KEY]
        val_pids = fold_dict[VAL_KEY]
        logger.info(f"Training fold {fold}/{len(folds)}")

        train_data = data.filter_by_pids(train_pids)
        val_data = data.filter_by_pids(val_pids)

        with setup_metrics_dir(f"Fold {fold}"):
            xgboost_fold(
                cfg, logger, model_folder, train_data, val_data, fold, test_data, vocab
            )


def build_params(cfg, logger) -> dict:
    """Copy model params from the config and set the random seed."""
    params = dict(cfg.model)

    # Priority: top-level cfg.seed > cfg.model.seed > 0
    seed = cfg.get("seed", None)
    if seed is None:
        seed = params.get("seed", params.get("random_state", 0))
    params.pop("random_state", None)  # xgb.train uses "seed"
    params["seed"] = int(seed)

    sampling_on = any(float(params.get(k, 1.0)) < 1.0 for k in SAMPLING_KEYS)
    if not sampling_on:
        logger.warning(
            "subsample and colsample_* are all 1.0: training is deterministic, "
            "so changing the seed will NOT change the model."
        )
    logger.info(f"XGBoost params: {params}")
    return params


def xgboost_fold(
    cfg,
    logger,
    model_folder: str,
    train_data: PatientDataset,
    val_data: PatientDataset,
    fold: int,
    test_data: PatientDataset = None,
    vocab: dict = None,
) -> None:
    """Train XGBoost model on one fold using Booster."""

    fold_folder = join(model_folder, f"fold_{fold}")
    os.makedirs(fold_folder, exist_ok=True)

    logger.info("Saving pids")
    torch.save(train_data.get_pids(), join(fold_folder, "train_pids.pt"))
    torch.save(val_data.get_pids(), join(fold_folder, "val_pids.pt"))
    if test_data and len(test_data) > 0:
        torch.save(test_data.get_pids(), join(fold_folder, "test_pids.pt"))

    logger.info("Initializing datasets")
    encoder = OneHotEncoder(vocabulary=vocab)


    #####
    # توکن‌هایی که در آزمایش حذف ویژگی کنار گذاشته می‌شوند.
    excluded_tokens = set(cfg.get("ablation_excluded_tokens", []))

    if excluded_tokens:
        unknown_tokens = excluded_tokens - set(encoder.encoding_vocab)
        if unknown_tokens:
            raise ValueError(f"Unknown ablation tokens: {sorted(unknown_tokens)}")

        if AGE_AT_CENSORING_TOKEN in excluded_tokens:
            raise ValueError("The encoder requires the age column to remain last.")

        kept_tokens = [
            token
            for token, _ in sorted(encoder.encoding_vocab.items(), key=lambda item: item[1])
            if token not in excluded_tokens
        ]
        reduced_vocab = {token: idx for idx, token in enumerate(kept_tokens)}

        encoder = OneHotEncoder(vocabulary=vocab, encoding_vocab=reduced_vocab)
        logger.info("Ablation excluded tokens: %s", sorted(excluded_tokens))

    ######

    train_patients = train_data.patients
    val_patients = val_data.patients
    test_patients = test_data.patients if test_data and len(test_data) > 0 else None
    encoding_vocab = encoder.encoding_vocab
    torch.save(encoding_vocab, join(fold_folder, "encoding_vocab.pt"))

    X_train, y_train = encoder.to_xgboost(train_patients)
    X_val, y_val = encoder.to_xgboost(val_patients)
    if test_patients:
        X_test, y_test = encoder.to_xgboost(test_patients)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    if test_patients:
        dtest = xgb.DMatrix(X_test, label=y_test)

    params = build_params(cfg, logger)

    logger.info(f"Starting XGBoost training for fold {fold} (seed={params['seed']})...")
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        evals=[(dtrain, "train"), (dval, "val")],  # early stopping uses the LAST one (val)
        **cfg.trainer_args,
    )
    best_iteration = getattr(model, "best_iteration", None)
    logger.info(f"Best iteration: {best_iteration}")

    # Predict
    train_preds = model.predict(dtrain)
    val_preds = model.predict(dval)
    if test_patients:
        test_preds = model.predict(dtest)

    if hasattr(cfg, "metrics") and cfg.metrics:
        metrics = {k: instantiate_function(v) for k, v in cfg.metrics.items()}

        train_metrics = {
            f"train_{name}": func(y_train, train_preds) for name, func in metrics.items()
        }
        log_best_metrics(0.0, train_metrics, "train")
        logger.info(f"Train metrics: {train_metrics}")

        val_metrics = {
            f"val_{name}": func(y_val, val_preds) for name, func in metrics.items()
        }
        log_best_metrics(0.0, val_metrics, "val")
        logger.info(f"Val metrics: {val_metrics}")

        if test_patients is not None:
            test_metrics = {
                f"test_{name}": func(y_test, test_preds) for name, func in metrics.items()
            }
            log_best_metrics(0.0, test_metrics, "test")
            logger.info(f"Test metrics: {test_metrics}")

    # Save model and the exact params used
    model.save_model(join(fold_folder, "xgboost_model.json"))
    with open(join(fold_folder, "params.json"), "w") as f:
        json.dump({**params, "best_iteration": best_iteration}, f, indent=2, default=str)
    logger.info(f"Model saved to {join(fold_folder, 'xgboost_model.json')}")