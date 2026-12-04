import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, open_dict
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset


def stratified_folds(cfg: DictConfig, labels: torch.Tensor):
    labels = labels.numpy()
    classes, counts = np.unique(labels, return_counts=True)
    if not np.array_equal(classes, [0, 1]) or counts.min() < 5:
        raise ValueError("Five-fold classification requires labels 0 and 1 with at least five subjects per class.")
    if not 0 < cfg.datasz.percentage <= 1:
        raise ValueError("The training fraction must be in (0, 1].")

    rows = np.arange(len(labels))
    validation_size = round(cfg.dataset.val_set * len(labels))
    outer_split = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    for fold, (train_validation, test) in enumerate(outer_split.split(rows, labels)):
        fold_seed = cfg.seed + fold
        validation_split = StratifiedShuffleSplit(
            n_splits=1, test_size=validation_size, random_state=fold_seed)
        train_local, validation_local = next(
            validation_split.split(train_validation, labels[train_validation]))
        train = train_validation[train_local]
        validation = train_validation[validation_local]

        if cfg.datasz.percentage < 1:
            subset = StratifiedShuffleSplit(
                n_splits=1, train_size=cfg.datasz.percentage, random_state=fold_seed)
            kept, _ = next(subset.split(train, labels[train]))
            train = train[kept]

        if any(np.unique(labels[indices]).size != 2 for indices in (train, validation, test)):
            raise ValueError("Each training, validation, and test split needs both classes.")
        yield train, validation, test


def fold_dataloaders(cfg: DictConfig, data, indices):
    time_series, dynamic_corr, static_corr, labels = data
    training_signals = time_series[indices[0]]
    mean = training_signals.mean()
    std = training_signals.std(correction=0).clamp_min(torch.finfo(time_series.dtype).eps)
    labels = F.one_hot(labels.long(), num_classes=2)
    batch_sizes = (cfg.dataset.batch_size, cfg.dataset.val_batch_size, cfg.dataset.test_batch_size)
    loaders = []

    for split, (rows, batch_size) in enumerate(zip(indices, batch_sizes)):
        signals = (time_series[rows] - mean) / std
        features = (static_corr[rows], labels[rows])
        if cfg.model.get("train", cfg.training.name) != "FBNetTrain":
            features = (dynamic_corr[rows], *features)
        dataset = TensorDataset(signals, *features)
        loaders.append(DataLoader(
            dataset, batch_size=batch_size, shuffle=split == 0,
            drop_last=split == 0 and cfg.dataset.drop_last))

    if len(loaders[0]) == 0:
        raise ValueError("No training batches. Reduce the training batch size or disable drop_last.")
    with open_dict(cfg):
        cfg.steps_per_epoch = len(loaders[0])
        cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs
    return loaders
