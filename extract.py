"""
Zide, 7/10 - 14/10

This code is made to extract audio features from a file.
For each feature, the mean over time and std over time is put into the final vector.

sources : 
https://www.youtube.com/watch?v=vbhlEMcb7RQ (nice video about audio processing in python)
https://gist.github.com/stevemclaugh/80f192130852353ad53e6d8b6b275983 (MFCCs extraction tutorial)
https://www.youtube.com/watch?v=j6NTatoi928&list=PL-wATfeyAMNqIee7cH3q1bh4QJFAaeNv0&index=23 (about spectral centroid and bandwidth extraction)
https://librosa.org/doc/0.11.0/feature.html (Librosa documentation)
"""


import librosa
import numpy as np

# Extracts the first n_mfcc coefficients from the audio file filename, n_mfcc is set to 13 by default (for now?)
def extract_mfcc(filename, n_mfcc=13):
    y, sr = librosa.load(filename, sr=16000)
   
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    # Means and stds over time (axis = 1)
    return np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1), np.mean(mfcc_delta, axis=1), np.std(mfcc_delta, axis=1), np.mean(mfcc_delta2, axis=1), np.std(mfcc_delta2, axis=1)])

# Extracts temporal features (Loudness, Zero-crossing rate) from filename
def extract_temporal(filename):
    y = librosa.load(filename, sr=16000)[0]

    # RMS value which represents the volume
    rms = librosa.feature.rms(y=y)
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)

    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)

    return np.array([rms_mean, rms_std, zcr_mean, zcr_std])

# Extracts spectral features (Pitches, and all spectral features that librosa can compute) from filename
def extract_spectral(filename):
    y, sr = librosa.load(filename, sr=16000)

    # Pitches/frequencies using piptrack
    pitches = librosa.piptrack(y=y, sr=sr)[0] 
    # Remove null pitches
    pitches = pitches[pitches>0]
    if len(pitches) > 0:  # Avoid error if complete silence
        pitch_mean = np.mean(pitches)
        pitch_std = np.std(pitches)
    else:
        pitch_mean, pitch_std = 0, 0

    # Other librosa spectral features (centroid, bandwidth, rolloff, flatness, contrast)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    spec_flatness = librosa.feature.spectral_flatness(y=y)
    spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    # Again, means and stds over time
    scentroid_mean = np.mean(spec_centroid, axis=1)
    scentroid_std = np.std(spec_centroid, axis=1)
    sbw_mean = np.mean(spec_bw, axis=1)
    sbw_std = np.std(spec_bw, axis=1)
    sr_mean = np.mean(spec_rolloff, axis=1)
    sr_std = np.std(spec_rolloff, axis=1)
    sf_mean = np.mean(spec_flatness, axis=1)
    sf_std = np.std(spec_flatness, axis=1)
    sc_mean = np.mean(spec_contrast, axis=1)
    sc_std = np.std(spec_contrast, axis=1)

    return np.concatenate((np.array([pitch_mean,pitch_std]),scentroid_mean,scentroid_std,sbw_mean,sbw_std,sr_mean,sr_std,sf_mean,sf_std,sc_mean,sc_std))

# Last version: changed by dumping all code in this function, to avoid redundant librosa.load() calls
# Returns a numpy array/vector containing audio features of an audio "filename", for AI usage.
# Features extracted : MFCCs, volume, zero_crossing_rate, pitch, and other spectral features.
def extract_all(filename):
    y, sr = librosa.load(filename, sr=16000)
   
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    # Means and stds over time (axis = 1)
    mfcc_features = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1), np.mean(mfcc_delta, axis=1), np.std(mfcc_delta, axis=1), np.mean(mfcc_delta2, axis=1), np.std(mfcc_delta2, axis=1)])

    y = librosa.load(filename, sr=16000)[0]

    # RMS value which represents the volume
    rms = librosa.feature.rms(y=y)
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)

    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)

    temporal_features = np.array([rms_mean, rms_std, zcr_mean, zcr_std])
    
    # Pitches/frequencies using piptrack
    pitches = librosa.piptrack(y=y, sr=sr)[0] 
    # Remove null pitches
    pitches = pitches[pitches>0]
    if len(pitches) > 0:  # Avoid error if complete silence
        pitch_mean = np.mean(pitches)
        pitch_std = np.std(pitches)
    else:
        pitch_mean, pitch_std = 0, 0

    # Other librosa spectral features (centroid, bandwidth, rolloff, flatness, contrast)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    spec_flatness = librosa.feature.spectral_flatness(y=y)
    spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    # Again, means and stds over time
    scentroid_mean = np.mean(spec_centroid, axis=1)
    scentroid_std = np.std(spec_centroid, axis=1)
    sbw_mean = np.mean(spec_bw, axis=1)
    sbw_std = np.std(spec_bw, axis=1)
    sr_mean = np.mean(spec_rolloff, axis=1)
    sr_std = np.std(spec_rolloff, axis=1)
    sf_mean = np.mean(spec_flatness, axis=1)
    sf_std = np.std(spec_flatness, axis=1)
    sc_mean = np.mean(spec_contrast, axis=1)
    sc_std = np.std(spec_contrast, axis=1)

    spectral_features = np.concatenate((np.array([pitch_mean,pitch_std]),scentroid_mean,scentroid_std,sbw_mean,sbw_std,sr_mean,sr_std,sf_mean,sf_std,sc_mean,sc_std))

    return np.concatenate((mfcc_features, temporal_features, spectral_features))

