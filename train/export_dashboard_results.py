#!/usr/bin/env python3
"""Convert reports/comparison/metrics.json -> dashboard/app/comparison/results.json"""
import json

with open('reports/comparison/metrics.json') as f:
    m = json.load(f)

LABELS = [
    ('rf', 'Random Forest', False),
    ('gbm', 'Gradient Boosting', False),
    ('cnn1d', '1D-CNN', False),
    ('bilstm', 'BiLSTM', False),
    ('cnnbilstm', 'CNN + BiLSTM', False),
    ('cnnbilstm_attn', 'CNN + BiLSTM + Attention', False),
    ('fusion', 'Spectrogram Fusion (ResNet18 + BiLSTM-Attn)', True),
]

out = {'meta': {'seed': m['seed'], 'epochs': m['epochs'], 'device': m['device'],
                'split': m['split']},
       'results': []}
for k, name, prop in LABELS:
    r = m['results'][k]
    out['results'].append({
        'id': k, 'name': name, 'proposed': prop,
        'accuracy': round(r['accuracy'], 4), 'precision': round(r['precision'], 4),
        'recall': round(r['recall'], 4), 'f1': round(r['f1'], 4), 'auc': round(r['auc'], 4),
        'params': r['params'] if isinstance(r['params'], str) else f"{r['params']:,}",
        'confusion': r['confusion'],
    })

with open('/home/ananthakrishnan/sleep-apnea-dashboard/app/comparison/results.json', 'w') as f:
    json.dump(out, f, indent=2)
print('[OK] dashboard results.json written')
best = max(out['results'], key=lambda r: r['auc'])
print('best by AUC:', best['name'], best['auc'])
