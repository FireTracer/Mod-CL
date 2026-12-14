import numpy as np
import torch
import os
import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU
    torch.cuda.manual_seed_all(seed)  # All GPU
    os.environ['PYTHONHASHSEED'] = str(seed)  #
    torch.backends.cudnn.deterministic = True  # 
    torch.backends.cudnn.benchmark = False  # True

def mkdir(path):
    os.makedirs(path, exist_ok=True)


DATASET_MAP = {
    "data1": {
        "name": "RML201610a",
        "path": "data/RML2016.10a_dict.pkl",
    },
    "data2": {
        "name": "RML201610b",
        "path": "data/RML2016.10b.dat",
    },
}

CLASS_NAMES = [
    "8PSK", "AM-DSB", "BPSK", "CPFSK", "GFSK",
    "PAM4", "QAM16", "QAM64", "QPSK", "WBFM",
]
for config in DATASET_MAP.values():
    config.update(class_names=CLASS_NAMES, num_classes=len(CLASS_NAMES))
