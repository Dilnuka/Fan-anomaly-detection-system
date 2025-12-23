"""
Audio Feature Extraction Module for Fan Anomaly Detection

This module extracts acoustic features from audio files to create
feature vectors suitable for machine learning models.

Features extracted:
- MFCCs (Mel-Frequency Cepstral Coefficients)
- Spectral Centroid
- Spectral Bandwidth
- Zero-Crossing Rate
- RMS Energy
"""

import numpy as np
import librosa
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_audio(file_path, target_sr=16000):
    """
    Load audio file and preprocess it for feature extraction.
    
    Args:
        file_path (str): Path to audio file
        target_sr (int): Target sample rate (default: 16000 Hz)
    
    Returns:
        tuple: (audio_data, sample_rate)
    """
    try:
        # Load audio file (librosa automatically converts to mono)
        audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
        
        # Validate audio duration (minimum 5 seconds recommended)
        duration = librosa.get_duration(y=audio, sr=sr)
        if duration < 5.0:
            print(f"[WARNING] Audio duration is {duration:.2f}s (recommended: >=5s)")
        
        return audio, sr
    
    except Exception as e:
        raise ValueError(f"Error loading audio file: {str(e)}")


def extract_mfcc_features(audio, sr, n_mfcc=18):
    """
    Extract MFCC features (mean and standard deviation).
    
    Args:
        audio (np.array): Audio time series
        sr (int): Sample rate
        n_mfcc (int): Number of MFCCs to extract (default: 18)
    
    Returns:
        np.array: MFCC features (mean + std)
    """
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    
    # Calculate mean and standard deviation across time
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)
    
    # Concatenate mean and std
    mfcc_features = np.concatenate([mfcc_mean, mfcc_std])
    
    return mfcc_features


def extract_spectral_features(audio, sr):
    """
    Extract spectral features (centroid and bandwidth).
    
    Args:
        audio (np.array): Audio time series
        sr (int): Sample rate
    
    Returns:
        np.array: Spectral features [centroid_mean, centroid_std, bandwidth_mean, bandwidth_std]
    """
    # Spectral centroid
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    centroid_mean = np.mean(spectral_centroid)
    centroid_std = np.std(spectral_centroid)
    
    # Spectral bandwidth
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    bandwidth_mean = np.mean(spectral_bandwidth)
    bandwidth_std = np.std(spectral_bandwidth)
    
    return np.array([centroid_mean, centroid_std, bandwidth_mean, bandwidth_std])


def extract_temporal_features(audio, sr):
    """
    Extract temporal features (zero-crossing rate and RMS energy).
    
    Args:
        audio (np.array): Audio time series
        sr (int): Sample rate
    
    Returns:
        np.array: Temporal features [zcr_mean, zcr_std, rms_mean, rms_std]
    """
    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)
    
    # RMS energy
    rms = librosa.feature.rms(y=audio)[0]
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)
    
    return np.array([zcr_mean, zcr_std, rms_mean, rms_std])


def extract_audio_features(audio, sr, n_mfcc=18):
    """
    Extract all audio features from audio signal.
    
    Args:
        audio (np.array): Audio time series
        sr (int): Sample rate
        n_mfcc (int): Number of MFCCs to extract (default: 18)
    
    Returns:
        np.array: Complete feature vector
    """
    # Extract all feature groups
    mfcc_features = extract_mfcc_features(audio, sr, n_mfcc)
    spectral_features = extract_spectral_features(audio, sr)
    temporal_features = extract_temporal_features(audio, sr)
    
    # Concatenate all features
    feature_vector = np.concatenate([
        mfcc_features,
        spectral_features,
        temporal_features
    ])
    
    return feature_vector


def get_feature_vector(file_path, target_sr=16000, n_mfcc=18):
    """
    Main function to extract feature vector from audio file.
    
    Args:
        file_path (str): Path to audio file
        target_sr (int): Target sample rate
        n_mfcc (int): Number of MFCCs to extract (default: 18)
    
    Returns:
        tuple: (feature_vector, feature_info)
    """
    # Load and preprocess audio
    audio, sr = load_and_preprocess_audio(file_path, target_sr)
    
    # Extract features
    features = extract_audio_features(audio, sr, n_mfcc)
    
    # Create feature info dictionary
    feature_info = {
        'total_features': len(features),
        'mfcc_features': n_mfcc * 2,  # mean + std
        'spectral_features': 4,
        'temporal_features': 4,
        'sample_rate': sr,
        'duration': librosa.get_duration(y=audio, sr=sr)
    }
    
    return features, feature_info


def get_feature_names(n_mfcc=18):
    """
    Get descriptive names for all features.
    
    Args:
        n_mfcc (int): Number of MFCCs (default: 18)
    
    Returns:
        list: Feature names
    """
    feature_names = []
    
    # MFCC names
    for i in range(n_mfcc):
        feature_names.append(f'mfcc_{i+1}_mean')
    for i in range(n_mfcc):
        feature_names.append(f'mfcc_{i+1}_std')
    
    # Spectral feature names
    feature_names.extend([
        'spectral_centroid_mean',
        'spectral_centroid_std',
        'spectral_bandwidth_mean',
        'spectral_bandwidth_std'
    ])
    
    # Temporal feature names
    feature_names.extend([
        'zero_crossing_rate_mean',
        'zero_crossing_rate_std',
        'rms_energy_mean',
        'rms_energy_std'
    ])
    
    return feature_names


if __name__ == "__main__":
    # Test the feature extraction
    import sys
    
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        print(f"[INFO] Extracting features from: {test_file}")
        
        try:
            features, info = get_feature_vector(test_file)
            print(f"\n[OK] Feature extraction successful!")
            print(f"[INFO] Feature Info:")
            for key, value in info.items():
                print(f"   {key}: {value}")
            print(f"\n[INFO] Feature Vector Shape: {features.shape}")
            print(f"[INFO] Feature Vector (first 10): {features[:10]}")
        except Exception as e:
            print(f"[ERROR] {str(e)}")
    else:
        print("Usage: python extract_features.py <audio_file_path>")
