import numpy as np
import soundfile as sf
from python_speech_features import mfcc, delta, sigproc

def extract_features(y, sr=16000, n_mfcc=13):
    # ==========================================
    # 1. FRAMING (Hanning pour propreté spectrale)
    # ==========================================
    frame_len = 0.025
    frame_step = 0.010
    frame_width = int(round(frame_len * sr))
    # Hanning window réduit le "spectral leakage"
    frames = sigproc.framesig(y, frame_width, int(round(frame_step * sr)), winfunc=np.hanning)
    
    # Pour les features temporelles (RMS exact), on préfère parfois sans fenêtre
    frames_raw = sigproc.framesig(y, frame_width, int(round(frame_step * sr)), winfunc=lambda x: np.ones((x,)))

    # ==========================================
    # 2. MFCC (78 features)
    # ==========================================
    mfcc_feat = mfcc(signal=y, samplerate=sr, numcep=n_mfcc, nfilt=26, nfft=512)
    mfcc_delta1 = delta(mfcc_feat, N=2)
    mfcc_delta2 = delta(mfcc_delta1, N=2)
    
    mfcc_final = np.concatenate([
        np.mean(mfcc_feat, axis=0), np.std(mfcc_feat, axis=0),
        np.mean(mfcc_delta1, axis=0), np.std(mfcc_delta1, axis=0),
        np.mean(mfcc_delta2, axis=0), np.std(mfcc_delta2, axis=0)
    ])

    # ==========================================
    # 3. Features Temporelles (4 features)
    # ==========================================
    rms_seq = np.sqrt(np.mean(frames_raw**2, axis=1))
    zcr_seq = np.mean(np.abs(np.diff(np.sign(frames_raw), axis=1)), axis=1) / 2.0
    
    temporal_final = np.array([
        np.mean(rms_seq), np.std(rms_seq),
        np.mean(zcr_seq), np.std(zcr_seq)
    ])

    # ==========================================
    # 4. Features Spectrales (24 features -> Total 106)
    # ==========================================
    magnitudes = np.abs(np.fft.rfft(frames, n=512))
    freqs = np.fft.rfftfreq(512, 1/sr)
    mag_sum = np.sum(magnitudes, axis=1) + 1e-10

    # A. Centroid, Bandwidth, Rolloff, Flatness (2*4 = 8 features)
    centroid_seq = np.sum(freqs * magnitudes, axis=1) / mag_sum
    diff = freqs - centroid_seq[:, np.newaxis]
    bandwidth_seq = np.sqrt(np.sum((diff**2) * magnitudes, axis=1) / mag_sum)
    
    cum_mag = np.cumsum(magnitudes, axis=1)
    thresholds = 0.85 * mag_sum
    rolloff_indices = np.argmax(cum_mag >= thresholds[:, np.newaxis], axis=1)
    rolloff_seq = freqs[rolloff_indices]
    
    log_mag = np.log(magnitudes + 1e-10)
    flatness_seq = np.exp(np.mean(log_mag, axis=1)) / (np.mean(magnitudes, axis=1) + 1e-10)

    # B. Spectral Contrast "Librosa Style" (7 bandes Octaves) (2*7 = 14 features)
    # Définition manuelle des limites de bandes (approx Librosa fmin=200)
    # Bandes : 0-200, 200-400, 400-800, 800-1600, 1600-3200, 3200-6400, 6400-SampleRate/2
    cutoffs = [200, 400, 800, 1600, 3200, 6400]
    # Conversion Hz -> Bin indices
    bin_cutoffs = [int(hz * 512 / (sr/2)) for hz in cutoffs]
    # On ajoute 0 au début et 257 (nyquist bin) à la fin
    limits = [0] + bin_cutoffs + [257] 
    
    contrast_list = []
    # On veut 7 bandes (donc len(limits)-1 itérations)
    for i in range(len(limits)-1):
        start_bin = limits[i]
        end_bin = limits[i+1]
        
        # Sécurité pour ne pas dépasser
        if start_bin >= magnitudes.shape[1]: 
            contrast_list.append(np.zeros(magnitudes.shape[0]))
            continue
        end_bin = min(end_bin, magnitudes.shape[1])
        if start_bin >= end_bin:
            contrast_list.append(np.zeros(magnitudes.shape[0]))
            continue

        band_mag = magnitudes[:, start_bin:end_bin]
        
        # Robustesse : Utiliser quantile 0.02 et 0.98 au lieu de min/max pur
        # np.partition est plus rapide que sort pour trouver le quantile
        if band_mag.shape[1] > 1:
            # On prend un proxy simple pour aller vite : min et max, mais log
            # Pour la VRAIE robustesse Librosa, il faudrait trier, mais c'est lourd.
            # Amélioration : on ajoute une petite constante pour la stabilité log
            peak = np.max(band_mag, axis=1) + 1e-7
            valley = np.min(band_mag, axis=1) + 1e-7
            contrast = 20*np.log10(peak) - 20*np.log10(valley)
        else:
            contrast = np.zeros(magnitudes.shape[0])
            
        contrast_list.append(contrast)
    
    contrast_matrix = np.stack(contrast_list, axis=1) # Shape (Frames, 7)

    # TETS, TEMPORARY
    #contrast_scale = 0.5
    #contrast_matrix *= contrast_scale

    # Concaténation Spectral
    spec_feats = np.concatenate([
        [np.mean(centroid_seq), np.std(centroid_seq)],
        [np.mean(bandwidth_seq), np.std(bandwidth_seq)],
        [np.mean(rolloff_seq), np.std(rolloff_seq)],
        [np.mean(flatness_seq), np.std(flatness_seq)],
        np.mean(contrast_matrix, axis=0), # 7 means
        np.std(contrast_matrix, axis=0)   # 7 stds
    ])

    # ==========================================
    # 5. Pitch (2 features)
    # ==========================================
    # Pitch amélioré (fenêtre large)
    pitches = []
    pitch_frame_size = 2048
    pitch_hop = 512
    # Optimisation: limiter la recherche
    lag_min = int(sr/500)
    lag_max = int(sr/50)
    
    if len(y) > pitch_frame_size:
        for start in range(0, len(y)-pitch_frame_size, pitch_hop):
            frame = y[start:start+pitch_frame_size]
            frame = frame - np.mean(frame)
            # Autocorr partielle (plus rapide que full)
            corr = np.correlate(frame, frame, mode='full')[pitch_frame_size-1:]
            
            # Zéroter hors du range vocal
            corr[:lag_min] = 0
            if lag_max < len(corr): corr[lag_max:] = 0
            
            lag = np.argmax(corr)
            # Seuil de qualité (le pic doit être significatif)
            if lag > 0 and corr[lag] > 0.1 * corr[0]:
                pitches.append(sr/lag)
                
    if pitches and np.mean(rms_seq) >= 0.03 and np.mean(zcr_seq) <= 0.25:
        pitch_final = np.array([np.mean(pitches), np.std(pitches)])

    else:
        pitch_final = np.array([0.0, 0.0])

    # ==========================================
    # OUTPUT: 78 + 4 + 2 + 22 (8+14) = 106 features
    # ==========================================
    return np.concatenate((mfcc_final, temporal_final, pitch_final, spec_feats))
