#!/usr/bin/env python3
"""Rebuild the Apnea-ECG window dataset with per-window record labels.

Produces:
  data/processed/Xw.npy      float32 (N, 6000) raw ECG windows
  data/processed/yw.npy      int64  (N,)  labels (1=apnea)
  data/processed/rw.npy      object (N,)  record ids  (kept as json index list)
  data/processed/meta.json   counts per record, split assignment
  data/processed/features.npy  classical ML features (HRV + spectro + spo2-less stats)
"""
import os, json
import numpy as np
import wfdb

RAW = 'data/raw/apnea-ecg'
OUT = 'data/processed'
FS = 100
WIN = 6000  # 60 s @ 100 Hz

RECORDS = ['a01','a02','a03','a04','a05','a06','a07','a08','a09','a10','a11']
SPLIT = {
    'train': ['a01','a02','a03','a04','a05','a06','a07','a08'],
    'val':   ['a09'],
    'test':  ['a10','a11'],
}

def build():
    Xs, ys, rs, splits = [], [], [], []
    for rec in RECORDS:
        sig = wfdb.rdrecord(os.path.join(RAW, rec)).p_signal[:, 0].astype(np.float32)
        ann = wfdb.rdann(os.path.join(RAW, rec), 'apn')
        # .apn has one symbol per minute; symbol index i covers minute starting at sample i*6000
        symbols = ann.symbol
        n_min = len(symbols)
        n_win = min(n_min, len(sig) // WIN)
        cnt_ap = 0
        for i in range(n_win):
            w = sig[i*WIN:(i+1)*WIN]
            if np.isnan(w).any() or np.std(w) < 1e-6:
                continue
            Xs.append(w)
            ys.append(1 if symbols[i] == 'A' else 0)
            rs.append(rec)
            cnt_ap += ys[-1]
        split = 'train' if rec in SPLIT['train'] else ('val' if rec in SPLIT['val'] else 'test')
        splits.append({'record': rec, 'split': split, 'windows': n_win, 'apnea': int(cnt_ap)})
        print(f'{rec}: {n_win} windows, {cnt_ap} apnea -> {split}')
    X = np.stack(Xs).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    np.save(os.path.join(OUT, 'Xw.npy'), X)
    np.save(os.path.join(OUT, 'yw.npy'), y)
    with open(os.path.join(OUT, 'rw.json'), 'w') as f:
        json.dump(rs, f)
    with open(os.path.join(OUT, 'meta.json'), 'w') as f:
        json.dump({'records': splits, 'split_map': SPLIT, 'total': int(len(y)),
                   'apnea': int(y.sum()), 'normal': int((y == 0).sum())}, f, indent=2)
    print(f'TOTAL: {len(y)} windows | apnea {y.sum()} | normal {(y==0).sum()}')
    # disjointness check
    tr = set(SPLIT['train']); va = set(SPLIT['val']); te = set(SPLIT['test'])
    assert not (tr & va) and not (tr & te) and not (va & te)
    print('[OK] patient-wise split disjoint')

if __name__ == '__main__':
    build()
