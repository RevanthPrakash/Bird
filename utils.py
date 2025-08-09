import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, lfilter

def compute_snr(signal, noise_est=None):
    eps = 1e-10
    sig_power = np.mean(signal**2) + eps
    if noise_est is None:
        abs_signal = np.abs(signal)
        noise_est = np.median(abs_signal) * 0.5
    noise_power = np.mean((np.ones_like(signal) * noise_est)**2) + eps
    snr = 10 * np.log10(sig_power / noise_power)
    return snr

def butter_highpass(cutoff, sr, order=5):
    nyq = 0.5 * sr
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return b, a

def highpass_filter(data, sr, cutoff=300.0, order=5):
    b, a = butter_highpass(cutoff, sr, order=order)
    y = lfilter(b, a, data)
    return y

def add_gaussian_noise(y, var=0.01):
    noise = np.random.normal(0, np.sqrt(var), y.shape)
    return y + noise

def pcen_filter(y, sr, hop_length=512):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=hop_length)
    S += 1e-6
    M = S / (np.mean(S, axis=1, keepdims=True) + 1e-6)
    S_pcen = np.log1p(M)
    return librosa.feature.inverse.mel_to_audio(np.exp(S_pcen) - 1, sr=sr, hop_length=hop_length)

def spectral_gate(y, sr, threshold_db=-30, n_fft=2048, hop_length=512):
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magn = np.abs(S)
    frames_for_noise = int((0.5 * sr) / hop_length)
    frames_for_noise = max(1, frames_for_noise)
    noise_profile = np.mean(magn[:, :frames_for_noise], axis=1, keepdims=True)
    mask_gain = magn >= (noise_profile * (10 ** (threshold_db / 20.0)))
    S_clean = S * mask_gain
    y_clean = librosa.istft(S_clean, hop_length=hop_length)
    return y_clean

def load_audio(path, sr=44100):
    y, sr_file = sf.read(path)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr_file != sr:
        y = librosa.resample(y, orig_sr=sr_file, target_sr=sr)
        sr_file = sr
    return y, sr_file
