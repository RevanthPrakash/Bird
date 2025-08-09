import os
import argparse
import librosa
import numpy as np
from PIL import Image
from utils import (highpass_filter, pcen_filter, spectral_gate,
                   compute_snr, load_audio)
from tqdm import tqdm

def save_mel_spectrogram(y, sr, out_path, n_mels=128, fmax=16000, hop_length=512):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=fmax, hop_length=hop_length)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-6)
    S_img = (255 * S_norm).astype('uint8')
    im = Image.fromarray(S_img).convert("L").resize((224, 224)).convert("RGB")
    im.save(out_path)

def process_file(path, out_dir, split_duration=5.0, sr=44100, snr_threshold=0.55):
    y, _sr = load_audio(path, sr=sr)
    sr = _sr
    total_dur = librosa.get_duration(y=y, sr=sr)
    n_splits = max(1, int(np.floor(total_dur / split_duration)))
    base = os.path.splitext(os.path.basename(path))[0]
    for i in range(n_splits):
        start = int(i * split_duration * sr)
        end = int(min(len(y), (i+1) * split_duration * sr))
        chunk = y[start:end]
        if len(chunk) < int(0.5 * sr):
            continue
        y_hp = highpass_filter(chunk, sr, cutoff=300.0)
        try:
            y_pcen = pcen_filter(y_hp, sr)
        except Exception:
            y_pcen = y_hp
        try:
            y_spec = spectral_gate(y_pcen, sr)
        except Exception:
            y_spec = y_pcen
        snr = compute_snr(y_spec)
        if snr < (snr_threshold * 30):
            continue
        out_name = f"{base}_part{i}.png"
        out_path = os.path.join(out_dir, out_name)
        save_mel_spectrogram(y_spec, sr, out_path)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def walk_and_process(input_dir, output_dir, split_duration=5.0):
    for root, dirs, files in os.walk(input_dir):
        for d in dirs:
            ensure_dir(os.path.join(output_dir, d))
        for f in files:
            if not f.lower().endswith('.wav'):
                continue
            label = os.path.basename(root)
            out_label_dir = os.path.join(output_dir, label)
            ensure_dir(out_label_dir)
            in_file = os.path.join(root, f)
            try:
                process_file(in_file, out_label_dir, split_duration=split_duration)
            except Exception as e:
                print(f"Failed processing {in_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="raw audio folder (class subfolders)")
    parser.add_argument("--output_dir", required=True, help="save spectrograms (class subfolders)")
    parser.add_argument("--split_duration", type=float, default=5.0)
    args = parser.parse_args()
    walk_and_process(args.input_dir, args.output_dir, split_duration=args.split_duration)
