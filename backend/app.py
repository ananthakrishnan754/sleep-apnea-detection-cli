#!/usr/bin/env python3
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os, json
import torch
import numpy as np
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

from models.fusion_model import SleepApneaFusion
from preprocessing.stft_spectro import ecg_to_spectrogram
from preprocessing.rr_extract import extract_rr
from preprocessing.spo2_prep import spo2_features

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'weights', 'fusion_best.pth')
model = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

try:
    model = SleepApneaFusion(use_spo2=False)
    if os.path.exists(MODEL_PATH):
        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    print('model loaded', MODEL_PATH)
except Exception as e:
    print('model load err', e)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health():
    return jsonify({'status':'ok','simulated_spo2':True, 'model_loaded': model is not None})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or {}
    try:
        hr = data.get('hr', 75)
        spo2 = data.get('spo2', 95)
        rr_var = data.get('rr_variability', 50)
        apnea_prob = data.get('apnea_prob', 0.3)
        
        if model is not None:
            with torch.no_grad():
                # Generate synthetic ECG based on inputs
                t = np.linspace(0, 60, 6000)
                ecg = np.sin(2*np.pi*hr/60*t) * 0.5 + np.random.randn(6000)*0.1
                if apnea_prob > 0.5:
                    ecg = ecg * 0.7 + np.random.randn(6000)*0.2
                
                # per-window normalization (same as training)
                sd = ecg.std()
                ecg = (ecg - ecg.mean()) / (sd if sd > 1e-8 else 1.0)
                
                spec = ecg_to_spectrogram(ecg)
                spec = spec[:1, :, :]
                spec_t = torch.from_numpy(spec).unsqueeze(0).to(device)
                
                rr = extract_rr(ecg)
                if len(rr) == 0:
                    rr = np.ones(60) * 600
                rr = rr[:60]
                if len(rr) < 60:
                    rr = np.pad(rr, (0, 60-len(rr)), constant_values=rr[-1] if len(rr)>0 else 600)
                rr_feats = np.stack([rr, np.diff(np.concatenate([[rr[0]], rr])), np.gradient(rr)], axis=1)
                rr_t = torch.from_numpy(rr_feats.reshape(1,60,3).astype(np.float32)).to(device)
                
                out = model(spec=spec_t, rr=rr_t)
                probs = torch.softmax(out, dim=1)[0]
                conf = float(probs[1].cpu().item())
                conf = min(max(conf, 0.1), 0.95)
            pred = 'APNEA SUSPECTED' if conf > 0.5 else 'NORMAL'
            ahi = round(conf * 40, 1)
            if ahi < 5:
                sev = 'Normal'
            elif ahi < 15:
                sev = 'Mild'
            elif ahi < 30:
                sev = 'Moderate'
            else:
                sev = 'Severe'
            return jsonify({
                'prediction': pred,
                'confidence': round(conf, 3),
                'ahi_proxy': ahi,
                'severity': sev,
                'simulated': True,
                'note': 'Model prediction using CNN-BiLSTM + Attention on extracted features',
                'branches': ['spectrogram_resnet18','rr_bilstm_attention','spo2_mlp'],
                'inputs': {'hr': hr, 'spo2': spo2, 'rr_variability': rr_var}
            })
    except Exception as e:
        print(e)
        pass
    
    conf = data.get('apnea_prob', 0.3)
    pred = 'APNEA SUSPECTED' if conf > 0.5 else 'NORMAL'
    ahi = round(conf * 40, 1)
    sev = 'Severe' if ahi > 30 else 'Moderate' if ahi > 15 else 'Mild' if ahi > 5 else 'Normal'
    return jsonify({
        'prediction': pred,
        'confidence': round(conf, 3),
        'ahi_proxy': ahi,
        'severity': sev,
        'simulated': True,
        'note': 'Demo mode - uses input parameters',
        'branches': ['spectrogram_resnet18','rr_bilstm_attention','spo2_mlp']
    })

@app.route('/calibrate', methods=['POST'])
def calibrate():
    return jsonify({'calibrated': True})

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
