#!/usr/bin/env python3
"""Record-level evaluation: aggregate the model over all 60s windows of a patient
and report the screening verdict (AHI proxy), the way real sleep studies work.

Usage:
    python cli/eval_record.py --record a10        # record from data/raw/apnea-ecg
    python cli/eval_record.py --input file.npy    # single window prediction
"""
import argparse, os, sys, json
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fusion_model import SleepApneaFusion
from preprocessing.stft_spectro import ecg_to_spectrogram
from preprocessing.rr_extract import extract_rr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--record', help='record id present in data/raw/apnea-ecg (e.g. a10)')
    ap.add_argument('--input', help='single ECG window file (.npy/.txt/.json)')
    ap.add_argument('--model', default='weights/fusion_best.pth')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SleepApneaFusion(use_spo2=False)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device).eval()
    print('='*64)
    print('SLEEP APNEA DETECTION - RECORD-LEVEL SCREENING')
    print(f'model: {args.model} (Fusion: Spectrogram ResNet18 + RR BiLSTM-Attention)')
    print('='*64)

    if args.record:
        import wfdb
        RAW = 'data/raw/apnea-ecg'
        sig = wfdb.rdrecord(os.path.join(RAW, args.record)).p_signal[:, 0].astype(np.float32)
        print(f'Patient record: {args.record} ({len(sig)/100/3600:.1f} h of ECG)')
        ann = None
        try:
            ann = wfdb.rdann(os.path.join(RAW, args.record), 'apn')
        except Exception:
            pass
        n = min(len(ann.symbol) if ann else len(sig)//6000, len(sig)//6000)
        probs = []
        with torch.no_grad():
            for i in range(n):
                w = sig[i*6000:(i+1)*6000]
                sd = w.std()
                if np.isnan(w).any() or sd < 1e-6:
                    continue
                w = (w - w.mean()) / sd
                spec = torch.from_numpy(ecg_to_spectrogram(w)[:1].astype(np.float32)).unsqueeze(0).to(device)
                r = extract_rr(w)
                if len(r) == 0: r = np.ones(60)*600
                r = r[:60]
                if len(r) < 60: r = np.pad(r, (0, 60-len(r)), constant_values=r[-1])
                f = np.stack([r, np.r_[r[0], np.diff(r)], np.gradient(r)], axis=1)
                rr = torch.from_numpy(f.reshape(1,60,3).astype(np.float32)).to(device)
                out = model(spec=spec, rr=rr)
                probs.append(float(torch.softmax(out,1)[0,1]))
        probs = np.array(probs)
        ahi_pred = float((probs >= 0.5).mean()*60)
        ahi_mean = float(probs.mean()*60)
        verdict = 'APNEA SCREENED POSITIVE' if max(ahi_pred, ahi_mean) >= 5 else 'NO SIGNIFICANT APNEA'
        print(f'Windows analyzed: {len(probs)} (60 s each)')
        print(f'Model apnea-burden estimate: {ahi_pred:.1f} events/h (threshold method)')
        print(f'Mean-confidence AHI proxy:   {ahi_mean:.1f} events/h (soft method)')
        if ann is not None:
            truth = [1 if s=='A' else 0 for s in ann.symbol[:n]]
            ahi_true = float(np.mean(truth[:len(probs)]==1)*60) if False else float(np.mean([1 if s=='A' else 0 for s in ann.symbol[:len(probs)]])*60)
            print(f'Expert-annotated AHI:        {ahi_true:.1f} events/h (ground truth)')
            print(f'Absolute estimate error:     {abs(ahi_true-ahi_pred):.1f} events/h')
        print('-'*64)
        print(f'SCREENING VERDICT: {verdict}')
        print('(positive if estimated AHI >= 5 events/h, the clinical screening cutoff)')
        print('='*64)
        result = {'record': args.record, 'n_windows': len(probs),
                  'ahi_pred_threshold': ahi_pred, 'ahi_pred_meanconf': ahi_mean,
                  'verdict': verdict}
        if ann is not None:
            result['ahi_true'] = ahi_true
        with open('prediction_result.json','w') as fo:
            json.dump(result, fo, indent=2)
        print('Result saved to prediction_result.json')
        return

    # single-window fallback
    from cli.predict_file import main as pf
    sys.argv = [sys.argv[0], '--input', args.input, '--model', args.model]
    pf()

if __name__ == '__main__':
    main()
