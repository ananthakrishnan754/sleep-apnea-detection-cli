#!/usr/bin/env python3
"""Patient-wise 5-fold cross-validation comparison.

More defensible protocol for a small patient count: every patient becomes a
test patient exactly once; report mean +/- std over folds.
Models: rf (classical), cnnbilstm_attn (temporal deep), fusion (proposed).
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.compare_algorithms import (hrv_features, normalize_window, ECGDS, FusionDS,
                                      run_epoch, CNNBiLSTM)
from models.fusion_model import SleepApneaFusion

SEED = 42
EPOCHS = 8
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = 'reports/comparison'
WOUT = 'weights/algos'

def train_rf_fold(Ftr, ytr):
    clf = RandomForestClassifier(400, random_state=SEED, n_jobs=-1)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
    clf.fit((Ftr - mu) / sd, ytr)
    return clf, mu, sd

def train_deep_fold(model, tr, va, name):
    model.to(DEVICE)
    yl = tr.y
    w = torch.tensor([(yl == 0).mean(), (yl == 1).mean()]).float().to(DEVICE)
    ce = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    tr_loader = DataLoader(tr, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    va_loader = DataLoader(va, batch_size=64, num_workers=4, pin_memory=True)
    best_auc, best_state = -1, None
    for ep in range(EPOCHS):
        run_epoch(model, tr_loader, opt, ce)
        _, _, vp = run_epoch(model, va_loader)
        try: auc = roc_auc_score(va.y, vp)
        except Exception: auc = 0.5
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.to(DEVICE)
    torch.save(model.state_dict(), f'{WOUT}/{name}_fold{fold}.pth')
    return model

def main():
    X = np.load('data/processed/Xw.npy'); y = np.load('data/processed/yw.npy')
    with open('data/processed/rw.json') as f: recs = json.load(f)
    pids = sorted(set(recs))
    F = np.stack([hrv_features(X[i]) for i in range(len(y))])
    F = (F - F.mean(0)) / (F.std(0) + 1e-8)

    folds_hist = {m: [] for m in ['rf', 'cnnbilstm_attn', 'fusion']}
    for k, test_pid in enumerate(pids):
        fold = k + 1
        va_pid = pids[(k + 1) % len(pids)]
        te_idx = np.array([i for i, r in enumerate(recs) if r == test_pid])
        va_idx = np.array([i for i, r in enumerate(recs) if r == va_pid])
        tr_idx = np.array([i for i, r in enumerate(recs) if r not in (test_pid, va_pid)])
        yte = y[te_idx]
        if len(set(yte)) < 2:
            print(f'fold {fold} ({test_pid}) single-class test, skip'); continue
        print(f'\n=== fold {fold}/11 test={test_pid} val={va_pid} ===')

        # RF
        clf, mu, sd = train_rf_fold(F[tr_idx], y[tr_idx])
        p = clf.predict_proba((F[te_idx] - mu) / sd)[:, 1]
        m = dict(auc=roc_auc_score(yte, p), acc=accuracy_score(yte, (p >= .5).astype(int)),
                 f1=f1_score(yte, (p >= .5).astype(int), zero_division=0))
        folds_hist['rf'].append(m); print(f"  rf auc {m['auc']:.4f}")

        # CNN-BiLSTM-Attn
        t0 = time.time()
        m2 = train_deep_fold(CNNBiLSTM(attn=True), ECGDS(X, y, tr_idx), ECGDS(X, y, va_idx), 'cnnbilstm_attn')
        _, _, p2 = run_epoch(m2, DataLoader(ECGDS(X, y, te_idx), batch_size=64, num_workers=4))
        m = dict(auc=roc_auc_score(yte, p2), acc=accuracy_score(yte, (p2 >= .5).astype(int)),
                 f1=f1_score(yte, (p2 >= .5).astype(int), zero_division=0))
        folds_hist['cnnbilstm_attn'].append(m); print(f"  attn auc {m['auc']:.4f} ({time.time()-t0:.0f}s)")

        # Fusion
        t0 = time.time()
        fm = SleepApneaFusion(use_spo2=False).to(DEVICE)
        yl = y[tr_idx]
        w = torch.tensor([(yl == 0).mean(), (yl == 1).mean()]).float().to(DEVICE)
        ce = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(fm.parameters(), lr=1e-4, weight_decay=1e-4)
        tr_loader = DataLoader(FusionDS(X, y, tr_idx), batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
        va_loader = DataLoader(FusionDS(X, y, va_idx), batch_size=32, num_workers=4, pin_memory=True)
        best_auc, best_state = -1, None
        for ep in range(EPOCHS):
            fm.train()
            for spec, rr, yb in tr_loader:
                out = fm(spec=spec.to(DEVICE), rr=rr.to(DEVICE))
                loss = ce(out, yb.to(DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
            fm.eval(); ps, ys = [], []
            with torch.no_grad():
                for spec, rr, yb in va_loader:
                    o = fm(spec=spec.to(DEVICE), rr=rr.to(DEVICE))
                    ps += torch.softmax(o, 1)[:, 1].cpu().tolist(); ys += yb.tolist()
            auc = roc_auc_score(ys, ps) if len(set(ys)) > 1 else 0.5
            if auc > best_auc:
                best_auc, best_state = auc, {kk: v.cpu().clone() for kk, v in fm.state_dict().items()}
        fm.load_state_dict(best_state); fm.to(DEVICE); fm.eval()
        ps, ys = [], []
        with torch.no_grad():
            for spec, rr, yb in DataLoader(FusionDS(X, y, te_idx), batch_size=32, num_workers=4):
                o = fm(spec=spec.to(DEVICE), rr=rr.to(DEVICE))
                ps += torch.softmax(o, 1)[:, 1].cpu().tolist(); ys += yb.tolist()
        m = dict(auc=roc_auc_score(ys, ps), acc=accuracy_score(ys, (np.array(ps) >= .5).astype(int)),
                 f1=f1_score(ys, (np.array(ps) >= .5).astype(int), zero_division=0))
        folds_hist['fusion'].append(m); print(f"  fusion auc {m['auc']:.4f} ({time.time()-t0:.0f}s)")

        # save last fold fusion weights as deployment candidate
        torch.save(fm.state_dict(), 'weights/fusion_best.pth')

    print('\n=== SUMMARY (mean +/- std over folds) ===')
    summary = {}
    for nm, lst in folds_hist.items():
        aucs = [d['auc'] for d in lst]
        summary[nm] = {'n_folds': len(lst), 'auc_mean': float(np.mean(aucs)), 'auc_std': float(np.std(aucs)),
                       'acc_mean': float(np.mean([d['acc'] for d in lst])),
                       'f1_mean': float(np.mean([d['f1'] for d in lst])),
                       'per_fold': lst}
        print(f"{nm}: AUC {summary[nm]['auc_mean']:.4f} +/- {summary[nm]['auc_std']:.4f} (n={len(lst)})")
    with open(f'{OUT}/kfold_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print('[OK] reports/comparison/kfold_summary.json')

if __name__ == '__main__':
    main()
