"""
Fan Anomaly Detection - Streamlit Web Application

A modern, interactive web interface for detecting anomalies in fan sounds
using machine learning and audio signal processing.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path
import tempfile
import os

# Import our modules
from extract_features import get_feature_vector, get_feature_names
from predict import FanAnomalyDetector

# Page configuration
st.set_page_config(
    page_title="Fan Anomaly Detection",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern, premium design
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #6366f1;
        --secondary-color: #8b5cf6;
        --success-color: #10b981;
        --danger-color: #ef4444;
        --dark-bg: #1e293b;
        --card-bg: #334155;
    }
    
    /* Header styling */
    .main-header {
        margin-bottom: 2rem;
    }
    
    .main-header img {
        width: 100%;
        border-radius: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Result cards */
    .result-card {
        padding: 2rem;
        border-radius: 1rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease;
    }
    
    .result-card:hover {
        transform: translateY(-5px);
    }
    
    .normal-result {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
    }
    
    .anomaly-result {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
    }
    
    .result-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .result-subtitle {
        font-size: 1.2rem;
        opacity: 0.9;
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(99, 102, 241, 0.1);
        border-left: 4px solid #6366f1;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    
    /* Upload section */
    .upload-section {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
        padding: 2rem;
        border-radius: 1rem;
        border: 2px dashed #6366f1;
        margin: 1rem 0;
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 0.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(99, 102, 241, 0.3);
    }
</style>
""", unsafe_allow_html=True)


def create_waveform_plot(audio, sr):
    """Create a waveform visualization."""
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Create time array
    time = np.linspace(0, len(audio) / sr, len(audio))
    
    # Plot waveform
    ax.plot(time, audio, color='#6366f1', linewidth=0.5, alpha=0.8)
    ax.fill_between(time, audio, alpha=0.3, color='#6366f1')
    
    ax.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Amplitude', fontsize=12, fontweight='bold')
    ax.set_title('Audio Waveform', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_facecolor('#f8fafc')
    fig.patch.set_facecolor('white')
    
    plt.tight_layout()
    return fig


def create_spectrogram_plot(audio, sr):
    """Create a spectrogram visualization."""
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Compute spectrogram
    D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
    
    # Plot spectrogram
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', ax=ax, cmap='viridis')
    
    ax.set_title('Spectrogram', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency (Hz)', fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = fig.colorbar(img, ax=ax, format='%+2.0f dB')
    cbar.set_label('Amplitude (dB)', fontsize=10, fontweight='bold')
    
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig


def create_feature_importance_plot(top_features):
    """Create a feature importance bar chart."""
    if not top_features:
        return None
    
    features, importances = zip(*top_features[:10])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create horizontal bar chart
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
    bars = ax.barh(range(len(features)), importances, color=colors)
    
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_title('Top 10 Feature Importance', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax.set_facecolor('#f8fafc')
    fig.patch.set_facecolor('white')
    
    # Add value labels
    for i, (bar, importance) in enumerate(zip(bars, importances)):
        ax.text(importance, i, f' {importance:.4f}', 
                va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig


def main():
    # Header
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.image("Gemini_Generated_Image_6rigva6rigva6rig.png", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Threshold slider
        threshold = st.slider(
            "Detection Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Adjust the sensitivity of anomaly detection. Lower values = more sensitive"
        )
        
        st.markdown("---")
        
        # Model info
        st.header("📊 Model Information")
        try:
            detector = FanAnomalyDetector()
            model_info = detector.get_model_info()
            
            st.metric("Model Type", model_info.get('model_type', 'Unknown'))
            st.metric("Features", model_info.get('n_features', 'Unknown'))
            st.metric("Estimators", model_info.get('n_estimators', 'N/A'))
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
        
        st.markdown("---")
        
        # Info section
        st.header("ℹ️ About")
        st.markdown("""
        This system uses **machine learning** to detect abnormal sounds in industrial fans.
        
        **Supported Formats:**
        - WAV
        - MP3
        
        **Requirements:**
        - Mono audio
        - 16 kHz sample rate
        - ≥5 seconds duration
        """)
    
    # Main content
    st.header("📤 Upload Audio File")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an audio file (WAV or MP3)",
        type=['wav', 'mp3'],
        help="Upload a recording of fan operation for analysis"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        try:
            # Display file info
            st.success(f"✅ File uploaded: **{uploaded_file.name}**")
            
            # Audio playback
            st.subheader("🔊 Audio Playback")
            st.audio(uploaded_file, format=f'audio/{Path(uploaded_file.name).suffix[1:]}')
            
            # Load audio for visualization
            st.subheader("📊 Audio Visualization")
            with st.spinner("Loading audio..."):
                audio, sr = librosa.load(tmp_file_path, sr=16000, mono=True)
                duration = librosa.get_duration(y=audio, sr=sr)
            
            # Display audio info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Duration", f"{duration:.2f}s")
            with col2:
                st.metric("Sample Rate", f"{sr} Hz")
            with col3:
                st.metric("Samples", f"{len(audio):,}")
            
            # Visualizations
            tab1, tab2 = st.tabs(["📈 Waveform", "🌈 Spectrogram"])
            
            with tab1:
                with st.spinner("Generating waveform..."):
                    waveform_fig = create_waveform_plot(audio, sr)
                    st.pyplot(waveform_fig)
                    plt.close()
            
            with tab2:
                with st.spinner("Generating spectrogram..."):
                    spectrogram_fig = create_spectrogram_plot(audio, sr)
                    st.pyplot(spectrogram_fig)
                    plt.close()
            
            # Feature extraction and prediction
            st.header("🤖 Anomaly Detection")
            
            if st.button("🔍 Analyze Audio", type="primary"):
                with st.spinner("Extracting audio features..."):
                    # Extract features
                    features, feature_info = get_feature_vector(tmp_file_path)
                    
                    # Progress bar
                    progress_bar = st.progress(0)
                    for i in range(100):
                        progress_bar.progress(i + 1)
                    
                    st.success("✅ Feature extraction complete!")
                
                # Show feature info
                with st.expander("📋 Feature Details"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Features", feature_info['total_features'])
                    with col2:
                        st.metric("MFCC Features", feature_info['mfcc_features'])
                    with col3:
                        st.metric("Other Features", feature_info['spectral_features'] + feature_info['temporal_features'])
                
                # Make prediction
                with st.spinner("Running anomaly detection..."):
                    detector = FanAnomalyDetector()
                    result = detector.predict(features, threshold=threshold)
                    
                    # Get feature importance
                    feature_names = get_feature_names()
                    top_features = detector.get_feature_importance(feature_names, top_n=10)
                
                # Display results
                st.markdown("---")
                st.subheader("🎯 Detection Results")
                
                # Main result card
                if result['is_anomaly']:
                    st.markdown(f"""
                    <div class="result-card anomaly-result">
                        <div class="result-title">⚠️ ANOMALY DETECTED</div>
                        <div class="result-subtitle">The fan may require maintenance or inspection</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card normal-result">
                        <div class="result-title">✅ NORMAL OPERATION</div>
                        <div class="result-subtitle">The fan is operating within normal parameters</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Detailed metrics
                st.subheader("📊 Detailed Analysis")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Anomaly Probability",
                        f"{result['anomaly_probability']:.1%}",
                        delta=f"{result['anomaly_probability'] - threshold:.1%}",
                        delta_color="inverse"
                    )
                
                with col2:
                    st.metric(
                        "Normal Probability",
                        f"{result['normal_probability']:.1%}"
                    )
                
                with col3:
                    st.metric(
                        "Confidence",
                        f"{result['confidence']:.1%}"
                    )
                
                # Probability gauge
                st.subheader("📈 Probability Distribution")
                prob_data = {
                    'Category': ['Normal', 'Anomaly'],
                    'Probability': [result['normal_probability'], result['anomaly_probability']]
                }
                
                fig, ax = plt.subplots(figsize=(10, 2))
                colors = ['#10b981', '#ef4444']
                ax.barh(['Prediction'], [result['normal_probability']], color=colors[0], label='Normal')
                ax.barh(['Prediction'], [result['anomaly_probability']], 
                       left=[result['normal_probability']], color=colors[1], label='Anomaly')
                
                # Add threshold line
                ax.axvline(x=threshold, color='white', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.0%})')
                
                ax.set_xlim(0, 1)
                ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
                ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=10)
                ax.set_facecolor('#f8fafc')
                fig.patch.set_facecolor('white')
                
                # Add percentage labels
                ax.text(result['normal_probability']/2, 0, f"{result['normal_probability']:.1%}", 
                       ha='center', va='center', fontweight='bold', fontsize=12, color='white')
                ax.text(result['normal_probability'] + result['anomaly_probability']/2, 0, 
                       f"{result['anomaly_probability']:.1%}", 
                       ha='center', va='center', fontweight='bold', fontsize=12, color='white')
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Feature importance
                st.subheader("🔝 Feature Importance")
                if top_features:
                    importance_fig = create_feature_importance_plot(top_features)
                    if importance_fig:
                        st.pyplot(importance_fig)
                        plt.close()
                    
                    with st.expander("📋 View All Top Features"):
                        for i, (feature_name, importance) in enumerate(top_features, 1):
                            st.text(f"{i:2d}. {feature_name:30s} {importance:.6f}")
                
                # Recommendations
                st.subheader("💡 Recommendations")
                if result['is_anomaly']:
                    st.warning("""
                    **Recommended Actions:**
                    - 🔧 Schedule maintenance inspection
                    - 📊 Monitor fan performance closely
                    - 🔍 Check for unusual vibrations or noise
                    - 📝 Log this detection for trend analysis
                    - ⚠️ Consider temporary shutdown if probability is very high
                    """)
                else:
                    st.info("""
                    **Status:**
                    - ✅ Fan is operating normally
                    - 📅 Continue regular monitoring schedule
                    - 📊 No immediate action required
                    """)
        
        except Exception as e:
            st.error(f"❌ Error processing audio: {str(e)}")
            import traceback
            with st.expander("🐛 Error Details"):
                st.code(traceback.format_exc())
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)
    
    else:
        # Instructions when no file is uploaded
        st.info("""
        👆 **Get Started:**
        1. Upload an audio file (WAV or MP3) of fan operation
        2. Listen to the audio and view visualizations
        3. Click "Analyze Audio" to detect anomalies
        4. Review the results and recommendations
        """)
        
        # Sample features
        st.markdown("---")
        st.subheader("✨ Key Features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🎵 Audio Analysis**
            - MFCC extraction
            - Spectral analysis
            - Temporal features
            """)
        
        with col2:
            st.markdown("""
            **🤖 ML Detection**
            - Random Forest model
            - ~93% ROC-AUC
            - Adjustable threshold
            """)
        
        with col3:
            st.markdown("""
            **📊 Visualizations**
            - Waveform plots
            - Spectrograms
            - Feature importance
            """)


if __name__ == "__main__":
    main()
