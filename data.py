import os
from collections import namedtuple
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

ROOT = os.environ.get('MMH_DATA_ROOT', str(Path(__file__).resolve().parent / 'Data'))
dataset_tuple = namedtuple('dataset_tuple',
    ['I_tr', 'T_tr', 'L_tr', 'I_db', 'T_db', 'L_db', 'I_te', 'T_te', 'L_te'])
FILENAMES = {'flickr': 'mir_clip_all.mat', 'nuswide': 'nus_clip_all.mat',
             'coco': 'coco_clip_all.mat'}
paths = {name: str(Path(ROOT) / filename) for name, filename in FILENAMES.items()}


def training_label_summary(labels, seed=2025, max_pairs_samples=1024):
    counts = labels.sum(0)
    indices = np.random.default_rng(seed).choice(len(labels), min(len(labels), max_pairs_samples), replace=False)
    sample = labels[indices]
    pairs = sample @ sample.T > 0
    offdiag = ~np.eye(len(sample), dtype=bool)
    return {'samples': len(labels), 'label_density': float(labels.mean()),
            'labels_per_sample': float(labels.sum(1).mean()),
            'class_count_min': float(counts.min()), 'class_count_max': float(counts.max()),
            'missing_positive_classes': int((counts == 0).sum()),
            'all_zero_label_fraction': float((labels.sum(1) == 0).mean()),
            'sampled_positive_pair_fraction': float(pairs[offdiag].mean()) if offdiag.any() else 0.0,
            'pair_stat_sample_size': len(sample)}


def validate_data(dset):

    for split in ('tr', 'db', 'te'):
        image, text, label = (getattr(dset, f'{key}_{split}') for key in ('I', 'T', 'L'))
        if any(x.ndim != 2 for x in (image, text, label)):
            raise ValueError(f'{split}: features/labels must be 2-D matrices')
        if not (len(image) == len(text) == len(label) > 0):
            raise ValueError(f'{split}: empty or unpaired image/text/label matrices')
        if not all(np.isfinite(x).all() for x in (image, text, label)):
            raise ValueError(f'{split}: NaN/Inf in data')
        if not np.isin(label, [0, 1]).all():
            raise ValueError(f'{split}: labels must be complete binary multi-hot vectors')
    for key in ('I', 'T', 'L'):
        if len({getattr(dset, f'{key}_{s}').shape[1] for s in ('tr', 'db', 'te')}) != 1:
            raise ValueError(f'{key}: inconsistent dimensions across splits')
    return dset


def load_data(DATANAME, data_root=None, data_path=None):
    if DATANAME not in FILENAMES:
        raise ValueError(f'Unknown dataset {DATANAME!r}; choose {tuple(FILENAMES)}')
    filename = Path(data_path or (Path(data_root) / FILENAMES[DATANAME]
                                if data_root is not None else paths[DATANAME]))
    if not filename.is_file():
        raise FileNotFoundError(f'{filename}; set --data_root or --data_path')
    if h5py.is_hdf5(filename):
        with h5py.File(filename, 'r') as handle:
            arrays = {key: np.asarray(handle[key][:].T, dtype=np.float32)
                      for key in dataset_tuple._fields}
    else:
        handle = sio.loadmat(filename)
        arrays = {key: np.asarray(handle[key], dtype=np.float32)
                  for key in dataset_tuple._fields}
    return validate_data(dataset_tuple(**arrays))


class my_dataset(Dataset):
    def __init__(self, img_feature, txt_feature, label, **kwargs):
        self.img_feature = torch.as_tensor(np.ascontiguousarray(img_feature), dtype=torch.float32)
        self.txt_feature = torch.as_tensor(np.ascontiguousarray(txt_feature), dtype=torch.float32)
        self.label = torch.as_tensor(np.ascontiguousarray(label), dtype=torch.float32)
        self.length = len(self.img_feature)
        if not (self.length == len(self.txt_feature) == len(self.label)):
            raise ValueError('Unpaired dataset')
        self.B_tr = kwargs.get('B_tr')
        self.training = self.B_tr is not None

    def __getitem__(self, item):
        values = (item, self.img_feature[item], self.txt_feature[item], self.label[item])
        return values + (self.B_tr[item],) if self.training else values

    def __len__(self):
        return self.length
