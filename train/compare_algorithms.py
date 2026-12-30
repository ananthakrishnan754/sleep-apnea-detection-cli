#!/usr/bin/env python3
"""Multi-algorithm sleep apnea comparison on identical data & splits.

Trains, evaluates and reports:
  1. rf      - Random Forest (classical ML, engineered HRV/spectral features)
  2. gbm     - HistGradientBoosting (classical ML)
  3. cnn1d   - 1D-CNN on raw ECG
  4. bilstm  - BiLSTM on downsampled ECG
  5. cnnbilstm - CNN frontend + BiLSTM (no attention)
  6. cnnbilstm_attn - CNN + BiLSTM + Attention (temporal branch of our model)
  7. fusion  - SleepApneaFusion (spectrogram ResNet18 + RR BiLSTM-Attn)  <- proposed

Strict inter-patient split (windows of one patient never cross splits).
Everything is computed from real PhysioNet Apnea-ECG data.
Outputs: reports/comparison/{metrics.json, MODEL_COMPARISON.md, plots}
         weights/algos/*.pth
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fusion_model import SleepApneaFusion
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'reports/comparison'
WOUT = 'weights/algos'
os.makedirs(OUT, exist_ok=True)
os.makedirs(WOUT, exist_ok=True)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 15
BATCH = 32
LR = 3e-4

# ---------------------------------------------------------------- data
def load_data():
    D = 'data/processed'
    X = np.load(f'{D}/Xw.npy')
    y = np.load(f'{D}/yw.npy')
    with open(f'{D}/rw.json') as f: recs = json.load(f)
    with open(f'{D}/meta.json') as f: meta = json.load(f)
    smap = meta['split_map']
    split_of = {}
    for s, lst in smap.items():
        for r in lst: split_of[r] = s
    parts = {'train': [], 'val': [], 'test': []}
    for i, r in enumerate(recs):
        parts[split_of[r]].append(i)
    return X, y, recs, parts

# ---------------------------------------------------------------- feature extraction (classical)
def normalize_window(ecg):
    """Per-window z-normalization - removes patient-specific amplitude scaling.

    Uses only the window itself (no patient stats, no labels) so there is no
    leakage. Applied identically to every split."""
    sd = ecg.std()
    return (ecg - ecg.mean()) / (sd if sd > 1e-8 else 1.0)

def hrv_features(ecg, fs=100):
    """Engineered features from a 60s ECG window - real, no leakage."""
    from scipy.signal import find_peaks, welch, butter, filtfilt
    f = []
    ecg = normalize_window(ecg)
    # R-peak detection on band-passed signal (simple, fast, deterministic)
    from scipy.signal import butter, filtfilt
    try:
        b, a = butter(3, [5/(fs/2), 30/(fs/2)], 'band')
        eb = filtfilt(b, a, ecg)
    except Exception:
        eb = ecg
    thr = np.std(eb) * 0.6
    peaks, _ = find_peaks(eb, height=thr, distance=int(fs*0.3))
    if len(peaks) > 2:
        rr = np.diff(peaks) / fs * 1000.0
        med = np.median(rr)
        rr = rr[np.abs(rr - med) < 400]
    if len(rr) < 3:
        return np.zeros(16, dtype=np.float32)
    rr_s = rr / 1000.0
    d = np.diff(rr)
    f += [np.mean(rr), np.std(rr), np.min(rr), np.max(rr), np.max(rr)-np.min(rr)]
    f += [np.sqrt(np.mean(d**2)),                                    # RMSSD
          np.mean(np.abs(d) > 50) * 100 if len(d) else 0]            # pNN50
    # frequency domain on interpolated RR series
    try:
        t = np.cumsum(rr_s); t -= t[0]
        ti = np.arange(0, t[-1], 1/4)
        rri = np.interp(ti, t, rr_s)
        rri = rri - rri.mean()
        fr, P = welch(rri, fs=4, nperseg=min(64, len(rri)))
        lf = P[(fr >= 0.04) & (fr < 0.15)].sum()
        hf = P[(fr >= 0.15) & (fr <= 0.4)].sum()
        f += [lf, hf, lf/(hf+1e-8)]
    except Exception:
        f += [0, 0, 0]
    # spectral energy bands of the ECG itself
    fr, P = welch(ecg, fs=fs, nperseg=512)
    Pn = P / (P.sum() + 1e-8)
    f += [float((Pn[(fr>=0.5)&(fr<2)]).sum()), float((Pn[(fr>=2)&(fr<8)]).sum()),
          float((Pn[(fr>=8)&(fr<20)]).sum()), float(np.log(P.sum()+1e-8))]
    f += [float(np.std(ecg)), float(np.max(ecg)-np.min(ecg))]
    f = np.array(f[:16], dtype=np.float32)
    if len(f) < 16: f = np.pad(f, (0, 16-len(f)))
    return f

# ---------------------------------------------------------------- datasets
class ECGDS(Dataset):
    """Raw ECG window for CNN/LSTM models."""
    def __init__(self, X, y, idx, ds_factor=4):
        self.X = X[idx]; self.y = y[idx]; self.ds = ds_factor
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = normalize_window(self.X[i])
        x = torch.from_numpy(x[::self.ds].copy().astype(np.float32))
        return x.unsqueeze(0), int(self.y[i])

class FusionDS(Dataset):
    """Spectrogram (224x224, 1ch) + RR features (60x3) for the fusion model."""
    def __init__(self, X, y, idx):
        from preprocessing.stft_spectro import ecg_to_spectrogram
        from preprocessing.rr_extract import extract_rr
        self.spec = ecg_to_spectrogram
        self.rr = extract_rr
        self.X = X[idx]; self.y = y[idx]
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        ecg = normalize_window(self.X[i])
        spec = self.spec(ecg)[:1]                     # (1,224,224)
        r = self.rr(ecg)
        if len(r) == 0: r = np.ones(60) * 600
        r = r[:60]
        if len(r) < 60: r = np.pad(r, (0, 60-len(r)), constant_values=r[-1])
        f = np.stack([r, np.r_[r[0], np.diff(r)], np.gradient(r)], axis=1)  # (60,3)
        return (torch.from_numpy(spec.astype(np.float32)),
                torch.from_numpy(f.astype(np.float32)),
                int(self.y[i]))

# ---------------------------------------------------------------- deep models
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=4, padding=7), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(128, 2)
    def forward(self, x): return self.fc(self.net(x).squeeze(-1))

class BiLSTMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
    def forward(self, x):                       # x: (B,1,L)
        out, _ = self.lstm(x.transpose(1, 2))
        return self.fc(out[:, -1])

class CNNBiLSTM(nn.Module):
    def __init__(self, attn=False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=4, padding=7), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.attn = attn
        if attn:
            self.a = nn.Linear(128, 1)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 2))
    def forward(self, x):
        h = self.conv(x).transpose(1, 2)          # (B,L,64)
        out, _ = self.lstm(h)
        if self.attn:
            w = torch.softmax(self.a(out), dim=1)
            ctx = (w * out).sum(1)
        else:
            ctx = out[:, -1]
        return self.fc(ctx)

def count_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

# ---------------------------------------------------------------- training/eval
def run_epoch(model, loader, opt=None, ce=None):
    train = opt is not None
    model.train() if train else model.eval()
    loss_sum, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            loss = ce(out, yb) if ce is not None else torch.tensor(0.0)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(yb)
            ps += torch.softmax(out, 1)[:, 1].tolist(); ys += yb.tolist()
    return loss_sum / len(loader.dataset), np.array(ys), np.array(ps)

def train_deep(model, tr, va, name):
    model.to(DEVICE)
    yl = tr.y
    w = torch.tensor([(yl == 0).mean(), (yl == 1).mean()], dtype=torch.float32).to(DEVICE)
    ce = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    tr_loader = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
    va_loader = DataLoader(va, batch_size=64, num_workers=4, pin_memory=True)
    best_auc, best_state = -1, None
    for ep in range(EPOCHS):
        tl, _, _ = run_epoch(model, tr_loader, opt, ce)
        _, _, vp = run_epoch(model, va_loader)
        try: auc = roc_auc_score(va.y, vp)
        except Exception: auc = 0.5
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f'    [{name}] epoch {ep+1}/{EPOCHS} loss {tl:.4f} val AUC {auc:.4f}')
    model.load_state_dict(best_state)
    model.to(DEVICE)
    torch.save(model.state_dict(), f'{WOUT}/{name}.pth')
    return model

def eval_metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return {'accuracy': float(accuracy_score(y, yh)),
            'precision': float(precision_score(y, yh, zero_division=0)),
            'recall': float(recall_score(y, yh, zero_division=0)),
            'f1': float(f1_score(y, yh, zero_division=0)),
            'auc': float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.5,
            'confusion': confusion_matrix(y, yh).tolist()}

# ---------------------------------------------------------------- main
def main():
    X, y, recs, parts = load_data()
    print(f'Data: {len(y)} windows | patients train={sorted(set(recs[i] for i in parts["train"]))} '
          f'val={sorted(set(recs[i] for i in parts["val"]))} test={sorted(set(recs[i] for i in parts["test"]))}')
    tr_idx, va_idx, te_idx = parts['train'], parts['val'], parts['test']
    results = {}

    # ---- classical ML
    print('\n[1/7] Random Forest + GBM (classical ML)')
    F = np.stack([hrv_features(X[i]) for i in range(len(y))])
    Ftr, ytr = F[tr_idx], y[tr_idx]; Fva, yva = F[va_idx], y[va_idx]; Fte, yte = F[te_idx], y[te_idx]
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
    Ftr, Fva, Fte = (Ftr-mu)/sd, (Fva-mu)/sd, (Fte-mu)/sd

    for nm, clf in [('rf', RandomForestClassifier(400, random_state=SEED, n_jobs=-1)),
                    ('gbm', HistGradientBoostingClassifier(random_state=SEED))]:
        t0 = time.time(); clf.fit(Ftr, ytr); dt = time.time()-t0
        p = clf.predict_proba(Fte)[:, 1]
        results[nm] = eval_metrics(yte, p)
        results[nm]['params'] = 'n/a (trees)'; results[nm]['train_sec'] = round(dt, 1)
        results[nm]['test_probs'] = p.tolist()
        print(f'  {nm}: acc {results[nm]["accuracy"]:.4f} auc {results[nm]["auc"]:.4f} f1 {results[nm]["f1"]:.4f} ({dt:.1f}s)')

    # ---- deep models
    tr = ECGDS(X, y, tr_idx); va = ECGDS(X, y, va_idx); te = ECGDS(X, y, te_idx)
    deep = [('cnn1d', CNN1D()), ('bilstm', BiLSTMNet()),
            ('cnnbilstm', CNNBiLSTM(attn=False)), ('cnnbilstm_attn', CNNBiLSTM(attn=True))]
    order = ['rf', 'gbm'] + [d[0] for d in deep] + ['fusion']
    for k, (nm, m) in enumerate(deep, start=2):
        print(f'\n[{k+1}/7] {nm}  ({count_params(m):,} params)')
        t0 = time.time()
        m = train_deep(m, tr, va, nm)
        _, _, p = run_epoch(m, DataLoader(te, batch_size=64, num_workers=4))
        results[nm] = eval_metrics(te.y, p)
        results[nm]['params'] = count_params(m); results[nm]['train_sec'] = round(time.time()-t0, 1)
        results[nm]['test_probs'] = p.tolist()
        print(f'  {nm}: acc {results[nm]["accuracy"]:.4f} auc {results[nm]["auc"]:.4f} f1 {results[nm]["f1"]:.4f}')

    # ---- fusion (proposed)
    print(f'\n[7/7] SleepApneaFusion (spectrogram ResNet18 + RR BiLSTM-Attn)  ({count_params(SleepApneaFusion(use_spo2=False)):,} params)')
    ftr = FusionDS(X, y, tr_idx); fva = FusionDS(X, y, va_idx); fte = FusionDS(X, y, te_idx)
    model = SleepApneaFusion(use_spo2=False)
    model.to(DEVICE)
    yl = ftr.y
    w = torch.tensor([(yl == 0).mean(), (yl == 1).mean()], dtype=torch.float32).to(DEVICE)
    ce = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)   # lower LR for pretrained backbone
    tr_loader = DataLoader(ftr, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    va_loader = DataLoader(fva, batch_size=32, num_workers=4, pin_memory=True)
    te_loader = DataLoader(fte, batch_size=32, num_workers=4, pin_memory=True)
    t0 = time.time(); best_auc, best_state = -1, None
    for ep in range(EPOCHS):
        model.train(); ls = 0.0
        for spec, rr, yb in tr_loader:
            spec, rr, yb = spec.to(DEVICE), rr.to(DEVICE), yb.to(DEVICE)
            out = model(spec=spec, rr=rr)
            loss = ce(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            ls += loss.item() * len(yb)
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for spec, rr, yb in va_loader:
                out = model(spec=spec.to(DEVICE), rr=rr.to(DEVICE))
                ps += torch.softmax(out, 1)[:, 1].cpu().tolist(); ys += yb.tolist()
        auc = roc_auc_score(ys, ps) if len(set(ys)) > 1 else 0.5
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f'    [fusion] epoch {ep+1}/{EPOCHS} loss {ls/len(ftr):.4f} val AUC {auc:.4f}')
    model.load_state_dict(best_state); model.to(DEVICE); model.eval()
    torch.save(model.state_dict(), f'{WOUT}/fusion.pth')
    torch.save(model.state_dict(), 'weights/fusion_best.pth')   # deploy best model
    ps, ys = [], []
    with torch.no_grad():
        for spec, rr, yb in te_loader:
            out = model(spec=spec.to(DEVICE), rr=rr.to(DEVICE))
            ps += torch.softmax(out, 1)[:, 1].cpu().tolist(); ys += yb.tolist()
    p = np.array(ps)
    results['fusion'] = eval_metrics(np.array(ys), p)
    results['fusion']['params'] = count_params(model)
    results['fusion']['train_sec'] = round(time.time()-t0, 1)
    results['fusion']['test_probs'] = p.tolist()
    print(f'  fusion: acc {results["fusion"]["accuracy"]:.4f} auc {results["fusion"]["auc"]:.4f} f1 {results["fusion"]["f1"]:.4f}')

    # save ROC data + report
    probs_out = {}
    for nm in order:
        if nm not in results: continue
        if 'test_probs' in results[nm]:
            probs_out[nm] = results[nm]['test_probs']
    np.savez(f'{OUT}/test_probs.npz', y=y[te_idx], **{k: np.array(v) for k, v in probs_out.items()})
    for nm in results: results[nm].pop('test_probs', None)
    with open(f'{OUT}/metrics.json', 'w') as f:
        json.dump({'seed': SEED, 'epochs': EPOCHS, 'batch': BATCH, 'device': DEVICE,
                   'split': json.load(open('data/processed/meta.json'))['split_map'],
                   'results': results}, f, indent=2)

    # ROC curves
    plt.figure(figsize=(7, 6))
    labels_map = {'rf':'Random Forest', 'gbm':'Grad. Boosting', 'cnn1d':'1D-CNN',
                  'bilstm':'BiLSTM', 'cnnbilstm':'CNN+BiLSTM', 'cnnbilstm_attn':'CNN+BiLSTM+Attn',
                  'fusion':'Fusion (proposed)'}
    for nm, p in probs_out.items():
        fpr, tpr, _ = roc_curve(y[te_idx], np.array(p))
        plt.plot(fpr, tpr, label=f'{labels_map[nm]} (AUC {results[nm]["auc"]:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Test Patients (a10, a11)')
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f'{OUT}/roc_curves.png', dpi=120); plt.close()

    # bar chart
    names = [n for n in order if n in results]
    labels = {'rf':'Random Forest','gbm':'Grad.Boosting','cnn1d':'1D-CNN','bilstm':'BiLSTM',
              'cnnbilstm':'CNN+BiLSTM','cnnbilstm_attn':'CNN+BiLSTM+Attn','fusion':'Fusion (proposed)'}
    metrics = ['accuracy','precision','recall','f1','auc']
    x = np.arange(len(metrics)); wdt = 0.8/len(names)
    plt.figure(figsize=(12, 6))
    for j, nm in enumerate(names):
        vals = [results[nm][m] for m in metrics]
        plt.bar(x + j*wdt, vals, wdt, label=labels[nm])
    plt.xticks(x + wdt*(len(names)-1)/2, metrics); plt.ylim(0, 1.05)
    plt.title('Algorithm Comparison - Sleep Apnea Detection (inter-patient test set)')
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f'{OUT}/bar_chart.png', dpi=120); plt.close()

    # markdown
    md = ['# Model Comparison Report', '',
          f'- Test set: patients {sorted(set(recs[i] for i in te_idx))} (inter-patient, unseen during training)',
          f'- Validation: patients {sorted(set(recs[i] for i in va_idx))}',
          f'- Train: patients {sorted(set(recs[i] for i in tr_idx))}',
          f'- Config: seed={SEED}, epochs={EPOCHS}, batch={BATCH}, device={DEVICE}', '',
          '| Algorithm | Accuracy | Precision | Recall | F1 | AUC | Params |',
          '|---|---|---|---|---|---|---|']
    for nm in order:
        if nm not in results: continue
        r = results[nm]
        md.append(f"| {labels[nm]} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['auc']:.4f} | {r['params']} |")
    best = max((n for n in order if n in results), key=lambda n: results[n]['auc'])
    md += ['', f'**Best by AUC: {labels[best]}**', '']
    with open(f'{OUT}/MODEL_COMPARISON.md', 'w') as f:
        f.write('\n'.join(md))
    print('\n[OK] reports/comparison/MODEL_COMPARISON.md')
    print(f'BEST: {best} (AUC {results[best]["auc"]:.4f})')

if __name__ == '__main__':
    main()
