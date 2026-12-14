import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import _pickle as cPickle

def to_onehot(yy, num_classes=None):
    yy = np.asarray(yy, dtype=np.int64)
    if num_classes is None:
        num_classes = int(np.max(yy)) + 1
    yy1 = np.zeros([len(yy), num_classes], dtype=np.float32)
    yy1[np.arange(len(yy)), yy] = 1.0
    return yy1

def split_groupwise_631(lbl, mods, snrs, split_seed=42):
    """
    Group-wise split by (mod, snr): 6:3:1
    lbl: list of (mod, snr) for each sample, length = N
    returns: train_idx, test_idx, val_idx (all shuffled)
    """
    rng = np.random.default_rng(split_seed)

    group_dict = {}
    for i, (m, s) in enumerate(lbl):
        group_dict.setdefault((m, s), []).append(i)

    train_idx, test_idx, val_idx = [], [], []
    for m in mods:
        for s in snrs:
            g = group_dict.get((m, s), [])
            if len(g) == 0:
                continue

            g = np.asarray(g, dtype=np.int64)
            g = rng.permutation(g)

            n = len(g)
            n_train = int(0.6 * n)
            n_test = int(0.3 * n)
            n_val = n - n_train - n_test  # remainder

            train_idx.append(g[:n_train])
            test_idx.append(g[n_train:n_train + n_test])
            val_idx.append(g[n_train + n_test:])

    train_idx = np.concatenate(train_idx) if len(train_idx) else np.array([], dtype=np.int64)
    test_idx  = np.concatenate(test_idx)  if len(test_idx)  else np.array([], dtype=np.int64)
    val_idx   = np.concatenate(val_idx)   if len(val_idx)   else np.array([], dtype=np.int64)

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    rng.shuffle(val_idx)

    if len(np.intersect1d(train_idx, test_idx)) != 0:
        raise RuntimeError("Split error: train/test overlap detected.")
    if len(np.intersect1d(train_idx, val_idx)) != 0:
        raise RuntimeError("Split error: train/val overlap detected.")
    if len(np.intersect1d(test_idx, val_idx)) != 0:
        raise RuntimeError("Split error: test/val overlap detected.")

    return train_idx.tolist(), test_idx.tolist(), val_idx.tolist()

class Loader(nn.Module):
    """
    RML2016.10a / RML2016.10b loader with:
      1) 6:3:1 split, group-wise by (mod, snr)
      2) optional few-shot: up to K per (mod, snr) from TRAIN split
      3) split/few-shot randomness controlled ONLY by internal seeds (not affected by external seeds)
    """
    def __init__(
        self,
        dataset_name=None,
        path="data/RML2016.10a_dict.pkl",
        shot=None,
        batchsize=128,
        num_workers=0,
        split_seed=42,     # controls dataset split ONLY
        fewshot_seed=42,   # controls few-shot sampling ONLY
    ):
        super().__init__()

        self.path = path
        self.shot = int(shot) if shot is not None else None
        self.batchsize = int(batchsize)
        self.num_workers = int(num_workers)
        self.split_seed = int(split_seed)
        self.fewshot_seed = int(fewshot_seed)

        X, lbl, mods, snrs = self.load_data()
        self.snrs = snrs
        self.mods = mods

        train_idx, test_idx, val_idx = split_groupwise_631(
            lbl=lbl, mods=mods, snrs=snrs, split_seed=self.split_seed
        )

        X_train = X[train_idx]
        X_test  = X[test_idx]
        X_val   = X[val_idx]

        y_train_int = list(map(lambda i: mods.index(lbl[i][0]), train_idx))
        y_test_int  = list(map(lambda i: mods.index(lbl[i][0]), test_idx))
        y_val_int   = list(map(lambda i: mods.index(lbl[i][0]), val_idx))

        Y_train = to_onehot(y_train_int, num_classes=len(mods))
        Y_test  = to_onehot(y_test_int,  num_classes=len(mods))
        Y_val   = to_onehot(y_val_int,   num_classes=len(mods))

        SNR_train = list(map(lambda i: snrs.index(lbl[i][1]), train_idx))
        SNR_test  = list(map(lambda i: snrs.index(lbl[i][1]), test_idx))
        SNR_val   = list(map(lambda i: snrs.index(lbl[i][1]), val_idx))

        self.train_loader_all = self.create_dataloader(X_train, Y_train, SNR_train,
                                                       batch_size=self.batchsize,
                                                       shuffle=True)
        self.test_loader_all  = self.create_dataloader(X_test,  Y_test,  SNR_test,
                                                       batch_size=self.batchsize,
                                                       shuffle=False)
        self.val_loader_all   = self.create_dataloader(X_val,   Y_val,   SNR_val,
                                                       batch_size=self.batchsize,
                                                       shuffle=False)

        self.few_shot_train_loader = None
        if self.shot is not None:
            print("Sampling few-shot data...")
            sampled_indices_rel = self.sample_few_shot_data(
                train_idx=train_idx, lbl=lbl, mods=mods, snrs=snrs,
                samples_per_class=self.shot, seed=self.fewshot_seed
            )
            self.few_shot_train_loader = self.create_few_shot_dataloader(
                X_train, Y_train, SNR_train, sampled_indices_rel,
                batch_size=256
            )

        self.train_idx = train_idx
        self.test_idx = test_idx
        self.val_idx = val_idx

    def load_data(self):
        """
        Loads RML2016 dict pickle (.pkl or .dat) with keys (mod, snr) -> array (N,2,128)
        Returns:
          X: (N_total,2,128)
          lbl: list of (mod,snr) for each sample (length N_total)
          mods, snrs: sorted unique lists
        """
        with open(self.path, 'rb') as f:
            Xd = cPickle.load(f, encoding='iso-8859-1')

        snrs, mods = map(lambda j: sorted(list(set(map(lambda x: x[j], Xd.keys())))), [1, 0])
        
        if 'AM-SSB' in mods: mods.remove('AM-SSB')
        
        X_list = []
        lbl = []
        for mod in mods:
            for snr in snrs:
                arr = Xd[(mod, snr)]
                X_list.append(arr)
                lbl.extend([(mod, snr)] * arr.shape[0])

        X = np.vstack(X_list)  # (N_total,2,128)
        return X, lbl, mods, snrs

    def create_dataloader(self, X, Y, SNR, batch_size=64, shuffle=False):
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(Y, dtype=torch.float32),
            torch.tensor(SNR, dtype=torch.long),
        )
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )
        return loader

    def sample_few_shot_data(self, train_idx, lbl, mods, snrs, samples_per_class=10, seed=42):
        """
        Few-shot sampling on TRAIN split:
          for each (mod,snr) group within TRAIN, sample up to K samples (min(K, available)).
        Returns RELATIVE indices (0..len(train_idx)-1) into X_train.
        Uses local rng -> not affected by external random seeds.
        """
        rng = np.random.default_rng(seed)

        train_lbl = [lbl[i] for i in train_idx]

        index_dict = {}
        for rel_i, (mod, snr) in enumerate(train_lbl):
            index_dict.setdefault((mod, snr), []).append(rel_i)

        sampled_rel = []
        for mod in mods:
            for snr in snrs:
                key = (mod, snr)
                if key in index_dict and len(index_dict[key]) > 0:
                    available = np.asarray(index_dict[key], dtype=np.int64)
                    n_samples = min(samples_per_class, len(available))
                    chosen = rng.choice(available, size=n_samples, replace=False)
                    sampled_rel.extend(chosen.tolist())
                    print(f"Class {mod} at SNR {snr}: sampled {n_samples} samples")

        print(f"Total sampled data: {len(sampled_rel)}")
        return sampled_rel

    def create_few_shot_dataloader(self, X_train, Y_train, SNR_train, sampled_indices_rel, batch_size=32):
        """
        few-shot loader returns (X, Y, SNR) for convenience/consistency.
        """
        sampled_indices_rel = np.asarray(sampled_indices_rel, dtype=np.int64)

        X_sampled = X_train[sampled_indices_rel]
        Y_sampled = Y_train[sampled_indices_rel]
        S_sampled = np.asarray(SNR_train, dtype=np.int64)[sampled_indices_rel]

        few_shot_dataset = TensorDataset(
            torch.tensor(X_sampled, dtype=torch.float32),
            torch.tensor(Y_sampled, dtype=torch.float32),
            torch.tensor(S_sampled, dtype=torch.long),
        )

        few_shot_loader = DataLoader(
            dataset=few_shot_dataset,
            batch_size=min(batch_size, len(X_sampled)) if len(X_sampled) > 0 else batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )
        return few_shot_loader
