"""Test script to verify feature extraction produces 44 features"""
from extract_features import get_feature_vector
import numpy as np
import tempfile
import soundfile as sf

# Generate random audio (5 seconds at 16kHz)
y = np.random.randn(16000 * 5)

# Save to temporary file
with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
    temp_path = f.name
    sf.write(temp_path, y, 16000)

# Extract features
features, info = get_feature_vector(temp_path)

print(f'Feature vector shape: {features.shape}')
print(f'Expected: 44')
print(f'Match: {features.shape[0] == 44}')
print(f'\nFeature info: {info}')

# Clean up
import os
os.unlink(temp_path)

if features.shape[0] == 44:
    print('\n[SUCCESS] Feature extraction produces correct number of features!')
else:
    print(f'\n[ERROR] Expected 44 features but got {features.shape[0]}')
