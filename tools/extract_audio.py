import numpy as np
import soundfile as sf
from python_speech_features import mfcc, delta, sigproc

def extract_features(y, sr=16000, n_mfcc=13):
    """
    Extracts 106 audio features from signal:
    78 MFCC + 4 temporal + 2 pitch + 22 spectral = 106 total
    """
    
    # Framing with Hanning window to reduce spectral leakage
    frame_len = 0.025
    frame_step = 0.010
    frame_width = int(round(frame_len * sr))
    frames = sigproc.framesig(y, frame_width, int(round(frame_step * sr)), winfunc=np.hanning)
    
    # Raw frames without windowing for temporal features (better for RMS)
    frames_raw = sigproc.framesig(y, frame_width, int(round(frame_step * sr)), winfunc=lambda x: np.ones((x,)))

    # MFCC features (78 total: 13 coeff * 3 derivatives * 2 stats)
    mfcc_feat = mfcc(signal=y, samplerate=sr, numcep=n_mfcc, nfilt=26, nfft=512)
    mfcc_delta1 = delta(mfcc_feat, N=2)
    mfcc_delta2 = delta(mfcc_delta1, N=2)
    
    mfcc_final = np.concatenate([
        np.mean(mfcc_feat, axis=0), np.std(mfcc_feat, axis=0),
        np.mean(mfcc_delta1, axis=0), np.std(mfcc_delta1, axis=0),
        np.mean(mfcc_delta2, axis=0), np.std(mfcc_delta2, axis=0)
    ])

    # Temporal features (4 total: RMS and ZCR with mean/std)
    rms_seq = np.sqrt(np.mean(frames_raw**2, axis=1))
    zcr_seq = np.mean(np.abs(np.diff(np.sign(frames_raw), axis=1)), axis=1) / 2.0
    
    temporal_final = np.array([
        np.mean(rms_seq), np.std(rms_seq),
        np.mean(zcr_seq), np.std(zcr_seq)
    ])

    # Spectral features (22 total)
    magnitudes = np.abs(np.fft.rfft(frames, n=512))
    freqs = np.fft.rfftfreq(512, 1/sr)
    mag_sum = np.sum(magnitudes, axis=1) + 1e-10

    # Centroid, Bandwidth, Rolloff, Flatness (8 features: 4 * 2 stats)
    centroid_seq = np.sum(freqs * magnitudes, axis=1) / mag_sum
    diff = freqs - centroid_seq[:, np.newaxis]
    bandwidth_seq = np.sqrt(np.sum((diff**2) * magnitudes, axis=1) / mag_sum)
    
    cum_mag = np.cumsum(magnitudes, axis=1)
    thresholds = 0.85 * mag_sum
    rolloff_indices = np.argmax(cum_mag >= thresholds[:, np.newaxis], axis=1)
    rolloff_seq = freqs[rolloff_indices]
    
    log_mag = np.log(magnitudes + 1e-10)
    flatness_seq = np.exp(np.mean(log_mag, axis=1)) / (np.mean(magnitudes, axis=1) + 1e-10)

    # Spectral Contrast across 7 octave bands (14 features: 7 * 2 stats)
    # Bands: 0-200, 200-400, 400-800, 800-1600, 1600-3200, 3200-6400, 6400-Nyquist
    cutoffs = [200, 400, 800, 1600, 3200, 6400]
    bin_cutoffs = [int(hz * 512 / (sr/2)) for hz in cutoffs]
    limits = [0] + bin_cutoffs + [257]
    
    contrast_list = []
    for i in range(len(limits)-1):
        start_bin = limits[i]
        end_bin = limits[i+1]
        
        if start_bin >= magnitudes.shape[1]: 
            contrast_list.append(np.zeros(magnitudes.shape[0]))
            continue
        end_bin = min(end_bin, magnitudes.shape[1])
        if start_bin >= end_bin:
            contrast_list.append(np.zeros(magnitudes.shape[0]))
            continue

        band_mag = magnitudes[:, start_bin:end_bin]
        
        if band_mag.shape[1] > 1:
            peak = np.max(band_mag, axis=1) + 1e-7
            valley = np.min(band_mag, axis=1) + 1e-7
            contrast = 20*np.log10(peak) - 20*np.log10(valley)
        else:
            contrast = np.zeros(magnitudes.shape[0])
            
        contrast_list.append(contrast)
    
    contrast_matrix = np.stack(contrast_list, axis=1)

    # Combine all spectral features
    spec_feats = np.concatenate([
        [np.mean(centroid_seq), np.std(centroid_seq)],
        [np.mean(bandwidth_seq), np.std(bandwidth_seq)],
        [np.mean(rolloff_seq), np.std(rolloff_seq)],
        [np.mean(flatness_seq), np.std(flatness_seq)],
        np.mean(contrast_matrix, axis=0),
        np.std(contrast_matrix, axis=0)
    ])

    # Pitch estimation using autocorrelation (2 features: mean/std)
    pitches = []
    pitch_frame_size = 2048
    pitch_hop = 512
    # Limit search to vocal range (50-500 Hz)
    lag_min = int(sr/500)
    lag_max = int(sr/50)
    
    if len(y) > pitch_frame_size:
        for start in range(0, len(y)-pitch_frame_size, pitch_hop):
            frame = y[start:start+pitch_frame_size]
            frame = frame - np.mean(frame)
            corr = np.correlate(frame, frame, mode='full')[pitch_frame_size-1:]
            
            # Zero out non-vocal range
            corr[:lag_min] = 0
            if lag_max < len(corr): 
                corr[lag_max:] = 0
            
            lag = np.argmax(corr)
            # Quality threshold (peak must be significant)
            if lag > 0 and corr[lag] > 0.1 * corr[0]:
                pitches.append(sr/lag)
                
    # Only use pitch if signal has voice-like characteristics
    if pitches and np.mean(rms_seq) >= 0.03 and np.mean(zcr_seq) <= 0.25:
        pitch_final = np.array([np.mean(pitches), np.std(pitches)])
    else:
        pitch_final = np.array([0.0, 0.0])

    return np.concatenate((mfcc_final, temporal_final, pitch_final, spec_feats))