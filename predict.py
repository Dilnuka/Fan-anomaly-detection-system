"""
Prediction Module for Fan Anomaly Detection

This module loads the pre-trained Random Forest model and performs
anomaly detection on audio feature vectors.
"""

import numpy as np
import joblib
import os
from pathlib import Path


class FanAnomalyDetector:
    """
    Fan Anomaly Detection Model Wrapper
    """
    
    def __init__(self, model_dir='model'):
        """
        Initialize the detector by loading the pre-trained model.
        
        Args:
            model_dir (str): Directory containing model files
        """
        self.model_dir = Path(model_dir)
        self.model = None
        self.config = None
        self.load_model()
    
    def load_model(self):
        """
        Load the pre-trained Random Forest model and configuration.
        """
        try:
            # Load the Random Forest model
            model_path = self.model_dir / 'fan_random_forest.pkl'
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            self.model = joblib.load(model_path)
            print(f"[OK] Model loaded successfully from {model_path}")
            
            # Load model configuration
            config_path = self.model_dir / 'fan_model_config.pkl'
            if config_path.exists():
                self.config = joblib.load(config_path)
                print(f"[OK] Configuration loaded from {config_path}")
            else:
                print(f"[WARNING] Configuration file not found at {config_path}")
                self.config = {}
        
        except Exception as e:
            raise RuntimeError(f"Error loading model: {str(e)}")
    
    def predict(self, feature_vector, threshold=0.5):
        """
        Predict whether the audio represents normal or anomalous operation.
        
        Args:
            feature_vector (np.array): Extracted audio features
            threshold (float): Decision threshold (default: 0.5)
        
        Returns:
            dict: Prediction results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Ensure feature vector is 2D array
        if len(feature_vector.shape) == 1:
            feature_vector = feature_vector.reshape(1, -1)
        
        # Get prediction probabilities
        # Assuming class 0 = Normal, class 1 = Anomaly
        probabilities = self.model.predict_proba(feature_vector)[0]
        
        # Get anomaly probability (probability of class 1)
        anomaly_probability = probabilities[1] if len(probabilities) > 1 else probabilities[0]
        
        # Make binary prediction based on threshold
        is_anomaly = anomaly_probability >= threshold
        prediction_label = "Anomaly" if is_anomaly else "Normal"
        
        # Calculate confidence (distance from threshold)
        confidence = abs(anomaly_probability - threshold)
        
        # Prepare result dictionary
        result = {
            'prediction': prediction_label,
            'is_anomaly': is_anomaly,
            'anomaly_probability': float(anomaly_probability),
            'normal_probability': float(probabilities[0]) if len(probabilities) > 1 else float(1 - anomaly_probability),
            'confidence': float(confidence),
            'threshold': threshold,
            'probabilities': {
                'normal': float(probabilities[0]) if len(probabilities) > 1 else float(1 - anomaly_probability),
                'anomaly': float(anomaly_probability)
            }
        }
        
        return result
    
    def get_feature_importance(self, feature_names=None, top_n=10):
        """
        Get feature importance from the Random Forest model.
        
        Args:
            feature_names (list): Names of features
            top_n (int): Number of top features to return
        
        Returns:
            list: Top N important features with their importance scores
        """
        if self.model is None or not hasattr(self.model, 'feature_importances_'):
            return []
        
        importances = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        # Create list of (feature_name, importance) tuples
        feature_importance_list = list(zip(feature_names, importances))
        
        # Sort by importance (descending)
        feature_importance_list.sort(key=lambda x: x[1], reverse=True)
        
        # Return top N
        return feature_importance_list[:top_n]
    
    def get_model_info(self):
        """
        Get information about the loaded model.
        
        Returns:
            dict: Model information
        """
        if self.model is None:
            return {}
        
        info = {
            'model_type': type(self.model).__name__,
            'n_features': self.model.n_features_in_ if hasattr(self.model, 'n_features_in_') else 'Unknown',
            'n_estimators': self.model.n_estimators if hasattr(self.model, 'n_estimators') else 'N/A',
            'config': self.config
        }
        
        return info


def predict_from_audio_file(audio_file_path, threshold=0.5, model_dir='model'):
    """
    End-to-end prediction from audio file.
    
    Args:
        audio_file_path (str): Path to audio file
        threshold (float): Decision threshold
        model_dir (str): Directory containing model files
    
    Returns:
        dict: Prediction results with feature info
    """
    from extract_features import get_feature_vector, get_feature_names
    
    # Extract features
    print(f"[INFO] Extracting features from: {audio_file_path}")
    features, feature_info = get_feature_vector(audio_file_path)
    
    # Initialize detector
    detector = FanAnomalyDetector(model_dir=model_dir)
    
    # Make prediction
    print(f"[INFO] Running anomaly detection...")
    result = detector.predict(features, threshold=threshold)
    
    # Add feature info to result
    result['feature_info'] = feature_info
    
    # Get feature importance
    feature_names = get_feature_names()
    top_features = detector.get_feature_importance(feature_names, top_n=10)
    result['top_features'] = top_features
    
    return result


def print_prediction_result(result):
    """
    Pretty print prediction results.
    
    Args:
        result (dict): Prediction result dictionary
    """
    print("\n" + "="*60)
    print("FAN ANOMALY DETECTION RESULTS")
    print("="*60)
    
    # Prediction
    prediction = result['prediction']
    status = "[ANOMALY]" if result['is_anomaly'] else "[NORMAL]"
    print(f"\n{status} PREDICTION: {prediction}")
    
    # Probabilities
    print(f"\nPROBABILITIES:")
    print(f"   Normal:  {result['normal_probability']:.2%}")
    print(f"   Anomaly: {result['anomaly_probability']:.2%}")
    
    # Confidence
    print(f"\nCONFIDENCE: {result['confidence']:.2%}")
    print(f"   Threshold: {result['threshold']:.2%}")
    
    # Feature info
    if 'feature_info' in result:
        print(f"\nFEATURE INFO:")
        for key, value in result['feature_info'].items():
            print(f"   {key}: {value}")
    
    # Top features
    if 'top_features' in result and result['top_features']:
        print(f"\nTOP 5 IMPORTANT FEATURES:")
        for i, (feature_name, importance) in enumerate(result['top_features'][:5], 1):
            print(f"   {i}. {feature_name}: {importance:.4f}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
        
        try:
            result = predict_from_audio_file(audio_file, threshold=threshold)
            print_prediction_result(result)
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
    else:
        print("Usage: python predict.py <audio_file_path> [threshold]")
        print("Example: python predict.py test_audio.wav 0.5")
