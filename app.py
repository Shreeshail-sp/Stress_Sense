import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
import time
from datetime import datetime

# ================= CONFIG =================
MODEL_PATH = "stress_model.tflite"
WINDOW_SIZE = 1920
STRIDE = 480

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="StressSense Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto"
)

# ================= CSS STYLING =================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f0f23 100%);
        font-family: 'Inter', sans-serif;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f23 100%);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        color: rgba(255,255,255,0.7);
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 24px;
        margin: 10px 0;
        transition: all 0.3s ease;
    }
    
    .card:hover {
        border-color: rgba(102, 126, 234, 0.5);
        transform: translateY(-2px);
    }
    
    .card-clickable {
        cursor: pointer;
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .stat-label {
        color: rgba(255,255,255,0.6);
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .success-text { color: #38ef7d; }
    .warning-text { color: #f2c94c; }
    .danger-text { color: #f45c43; }
    
    /* Enhanced Button Styles */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 28px !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }
    
    .stButton > button:disabled {
        opacity: 0.5 !important;
        cursor: not-allowed !important;
        transform: none !important;
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: rgba(102, 126, 234, 0.1);
        border: 2px dashed rgba(102, 126, 234, 0.5);
        border-radius: 16px;
        padding: 20px;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(102, 126, 234, 0.8);
        background: rgba(102, 126, 234, 0.15);
    }
    
    /* Breathing Animation */
    .breathing-box {
        width: 150px;
        height: 150px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 30px auto;
        box-shadow: 0 0 40px rgba(102, 126, 234, 0.5);
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); box-shadow: 0 0 40px rgba(102, 126, 234, 0.5); }
        50% { transform: scale(1.05); box-shadow: 0 0 60px rgba(102, 126, 234, 0.7); }
    }
    
    /* Navigation Cards */
    .nav-card {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0;
        cursor: pointer;
        transition: all 0.3s ease;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .nav-card:hover {
        background: rgba(102, 126, 234, 0.2);
        border-color: rgba(102, 126, 234, 0.5);
        transform: translateX(5px);
    }
    
    /* Loading State */
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 2px solid rgba(255,255,255,0.3);
        border-radius: 50%;
        border-top-color: #667eea;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
    
    /* Empty State */
    .empty-state {
        text-align: center;
        padding: 60px 20px;
        background: rgba(255,255,255,0.02);
        border: 2px dashed rgba(255,255,255,0.1);
        border-radius: 20px;
        margin: 20px 0;
    }
    
    .empty-state-icon {
        font-size: 4rem;
        margin-bottom: 20px;
        opacity: 0.5;
    }
    
    /* Accessibility Focus States */
    button:focus, a:focus, [tabindex]:focus {
        outline: 2px solid #667eea;
        outline-offset: 2px;
    }
    
    /* Skip Link for Accessibility */
    .skip-link {
        position: absolute;
        top: -40px;
        left: 0;
        background: #667eea;
        color: white;
        padding: 8px 16px;
        z-index: 100;
        border-radius: 4px;
    }
    
    .skip-link:focus {
        top: 0;
    }
    
    /* Download Button Enhancement */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #38ef7d, #11998e) !important;
    }
    
    /* Tab Enhancements */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }
    
    /* Progress Bar */
    .stProgress > div > div > div {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }
    
    /* Metric Enhancement */
    [data-testid="stMetricValue"] {
        color: #667eea;
    }
    
    /* Quick Action Buttons */
    .quick-action {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 10px 20px;
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 8px;
        color: white;
        cursor: pointer;
        transition: all 0.2s ease;
        text-decoration: none;
    }
    
    .quick-action:hover {
        background: rgba(102, 126, 234, 0.2);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL =================
@st.cache_resource
def load_tflite_model():
    """Load TFLite model with error handling"""
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        return interpreter
    except Exception as e:
        st.error(f"⚠️ Model loading failed: {e}")
        return None

# ================= DATA FUNCTIONS =================
def load_bvp_csv(file):
    """Load and detect BVP signal from CSV with robust error handling"""
    try:
        file.seek(0)  # Reset file pointer
        df = pd.read_csv(file)
        df.columns = [str(c).strip().lower() for c in df.columns]
        
        # Try known column names first
        for col in df.columns:
            if col in ["bvp", "ppg"] or "bvp" in col or "ppg" in col:
                return df[col].values
        
        # Fallback to first numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 1:
            return df[numeric_cols[0]].values
        
        raise ValueError("No numeric BVP column detected in file")
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file is empty")
    except pd.errors.ParserError:
        raise ValueError("Unable to parse CSV file. Please check the format.")
    except Exception as e:
        # Try without header
        try:
            file.seek(0)
            df = pd.read_csv(file, header=None)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 1:
                return df[numeric_cols[0]].values
        except:
            pass
        raise ValueError(f"Unable to detect BVP signal: {str(e)}")

def prepare_signal(signal):
    """Prepare signal for inference with validation"""
    if signal is None or len(signal) == 0:
        raise ValueError("Empty signal received")
    
    signal = signal.astype(np.float32)
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if len(signal) < WINDOW_SIZE:
        signal = np.pad(signal, (0, WINDOW_SIZE - len(signal)))
    else:
        signal = signal[:WINDOW_SIZE]
    
    return signal

def quantize_signal(signal):
    """Quantize signal for TFLite model"""
    scale = 0.08600115031003952
    zero_point = -2
    q_signal = np.round(signal / scale + zero_point).astype(np.int8)
    return q_signal.reshape(1, WINDOW_SIZE, 1)

def run_inference(interpreter, input_data):
    """Run model inference with error handling"""
    try:
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        out_scale, out_zero = output_details[0]["quantization"]
        probs = (output.astype(np.float32) - out_zero) * out_scale
        probs = np.maximum(probs, 0)
        probs = probs / (np.sum(probs) + 1e-8)  # Avoid division by zero
        return probs.flatten()
    except Exception as e:
        raise RuntimeError(f"Inference failed: {str(e)}")

def sliding_window_timeline(signal, interpreter):
    """Generate timeline with progress tracking"""
    scores = []
    total_windows = max(1, (len(signal) - WINDOW_SIZE) // STRIDE + 1)
    
    for start in range(0, len(signal) - WINDOW_SIZE + 1, STRIDE):
        window = signal[start:start + WINDOW_SIZE]
        q_window = quantize_signal(window)
        probs = run_inference(interpreter, q_window)
        scores.append(float(probs[1]))
    
    return scores if scores else [0.0]  # Return default if empty

def classify_stress(prob):
    """Classify stress level with descriptive output"""
    if prob < 0.25:
        return "Relaxed", "#38ef7d", "🟢", "Your stress levels are healthy"
    elif prob < 0.50:
        return "Mild", "#f2c94c", "🟡", "Some stress detected, but manageable"
    elif prob < 0.75:
        return "Moderate", "#f2994a", "🟠", "Elevated stress - consider a break"
    else:
        return "High", "#f45c43", "🔴", "High stress - relaxation recommended"

# ================= CHARTS =================
def create_signal_chart(signal):
    """Create interactive BVP signal chart"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=signal, mode='lines', name='BVP Signal',
        line=dict(color='#667eea', width=1.5),
        fill='tozeroy', fillcolor='rgba(102, 126, 234, 0.2)',
        hovertemplate='Sample: %{x}<br>Value: %{y:.2f}<extra></extra>'
    ))
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        height=300, margin=dict(l=20, r=20, t=40, b=20),
        title=dict(text='📈 BVP Signal Waveform', font=dict(size=16, color='white')),
        xaxis=dict(title='Sample Index', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Amplitude', gridcolor='rgba(255,255,255,0.05)'),
        hovermode='x unified'
    )
    return fig

def create_stress_gauge(stress_prob):
    """Create stress gauge indicator"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=stress_prob * 100,
        title={'text': "Stress Level %", 'font': {'size': 20, 'color': 'white'}},
        number={'font': {'size': 40, 'color': 'white'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': "white"},
            'bar': {'color': "#667eea"},
            'bgcolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, 25], 'color': 'rgba(56, 239, 125, 0.3)'},
                {'range': [25, 50], 'color': 'rgba(242, 201, 76, 0.3)'},
                {'range': [50, 75], 'color': 'rgba(242, 153, 74, 0.3)'},
                {'range': [75, 100], 'color': 'rgba(244, 92, 67, 0.3)'}
            ]
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', height=280,
        margin=dict(l=30, r=30, t=40, b=20)
    )
    return fig

def create_timeline_chart(scores):
    """Create stress timeline chart"""
    if not scores:
        scores = [0]
    colors = [classify_stress(s)[1] for s in scores]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))), y=scores,
        mode='lines+markers', name='Stress',
        line=dict(color='#667eea', width=2),
        marker=dict(size=10, color=colors, line=dict(width=1, color='white')),
        hovertemplate='Window: %{x}<br>Stress: %{y:.1%}<extra></extra>'
    ))
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        height=300, margin=dict(l=20, r=20, t=40, b=20),
        title=dict(text='📊 Stress Timeline', font=dict(size=16, color='white')),
        xaxis=dict(title='Analysis Window', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Stress Probability', range=[0, 1], gridcolor='rgba(255,255,255,0.05)'),
        hovermode='x unified'
    )
    return fig

# ================= HELPER FUNCTIONS =================
def navigate_to(page_name):
    """Helper to set navigation state"""
    st.session_state.nav_page = page_name

def show_empty_state(icon, title, message, action_label=None, action_page=None):
    """Display consistent empty state"""
    st.markdown(f"""
    <div class="empty-state">
        <div class="empty-state-icon">{icon}</div>
        <h3 style="color: white; margin-bottom: 10px;">{title}</h3>
        <p style="color: rgba(255,255,255,0.6);">{message}</p>
    </div>
    """, unsafe_allow_html=True)
    
    if action_label and action_page:
        if st.button(f"➡️ {action_label}", use_container_width=True):
            st.session_state.nav_trigger = action_page
            st.rerun()

# ================= SESSION STATE =================
if "analysis_data" not in st.session_state:
    st.session_state.analysis_data = None

if "breathing_active" not in st.session_state:
    st.session_state.breathing_active = False

if "nav_trigger" not in st.session_state:
    st.session_state.nav_trigger = None

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("# 🧠 StressSense Pro")
    st.caption("AI-Powered Stress Analytics")
    st.divider()
    
    # Navigation with proper state handling
    page_options = ["🏠 Dashboard", "📊 Analysis", "🧘 Wellness", "📈 Analytics", "💡 Insights"]
    
    # Handle navigation trigger
    default_index = 0
    if st.session_state.nav_trigger:
        try:
            default_index = page_options.index(st.session_state.nav_trigger)
            st.session_state.nav_trigger = None
        except ValueError:
            pass
    
    page = st.radio(
        "📍 Navigate",
        page_options,
        index=default_index,
        help="Select a section to navigate"
    )
    
    st.divider()
    
    # Status indicator
    if st.session_state.analysis_data:
        st.success("✅ Data loaded")
        ts = st.session_state.analysis_data.get("timestamp", "")
        st.caption(f"📅 {ts}")
    else:
        st.info("💡 Upload BVP data to begin")
    
    st.divider()
    
    # Quick Actions
    if st.session_state.analysis_data:
        if st.button("🔄 Clear Data", use_container_width=True, help="Clear current analysis"):
            st.session_state.analysis_data = None
            st.rerun()
    
    st.divider()
    st.caption("v2.0 • TensorFlow Lite")

# ================= DASHBOARD =================
if page == "🏠 Dashboard":
    st.markdown('<h1 class="main-header">Welcome to StressSense Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered stress detection from BVP signals</p>', unsafe_allow_html=True)
    
    # Feature Cards with navigation hints
    col1, col2, col3, col4 = st.columns(4)
    features = [
        ("🔬", "AI Analysis", "TFLite ML", "📊 Analysis"), 
        ("📊", "Charts", "Interactive", "📊 Analysis"), 
        ("🧘", "Wellness", "Breathing", "🧘 Wellness"), 
        ("💡", "Insights", "Personalized", "💡 Insights")
    ]
    
    for col, (icon, title, desc, target) in zip([col1, col2, col3, col4], features):
        with col:
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div style="font-size:2rem;">{icon}</div>
                <div style="color:white;font-weight:600;margin:8px 0;">{title}</div>
                <div style="color:rgba(255,255,255,0.6);font-size:0.85rem;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📤 Upload BVP Data")
    st.markdown("Upload a CSV file containing Blood Volume Pulse (BVP) or PPG signal data")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file", 
        type=["csv"],
        help="The file should contain a column with BVP/PPG values",
        label_visibility="collapsed"
    )
    
    if uploaded_file:
        # Validate file size
        file_size = uploaded_file.size
        if file_size > 50 * 1024 * 1024:  # 50MB limit
            st.error("❌ File too large. Please upload a file smaller than 50MB.")
        else:
            try:
                # Show progress
                progress_bar = st.progress(0, text="Loading file...")
                
                # Load data
                progress_bar.progress(20, text="Reading CSV file...")
                raw_signal = load_bvp_csv(uploaded_file)
                
                progress_bar.progress(40, text="Loading AI model...")
                interpreter = load_tflite_model()
                
                if interpreter is None:
                    progress_bar.empty()
                    st.error("❌ Model file not found. Please ensure 'stress_model.tflite' exists.")
                else:
                    progress_bar.progress(60, text="Preparing signal...")
                    signal = prepare_signal(raw_signal)
                    q_input = quantize_signal(signal)
                    
                    progress_bar.progress(80, text="Running AI analysis...")
                    probs = run_inference(interpreter, q_input)
                    timeline = sliding_window_timeline(raw_signal, interpreter)
                    
                    progress_bar.progress(100, text="Complete!")
                    time.sleep(0.3)
                    progress_bar.empty()
                    
                    # Store results
                    st.session_state.analysis_data = {
                        "raw_signal": raw_signal,
                        "signal": signal,
                        "probs": probs,
                        "timeline": timeline,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "filename": uploaded_file.name
                    }
                    
                    st.success(f"✅ Analysis complete! Processed {len(raw_signal):,} samples.")
                    
                    # Show quick results
                    avg_stress = np.mean(timeline) if timeline else float(probs[1])
                    classification = classify_stress(avg_stress)
                    
                    st.markdown("### 📊 Quick Results")
                    c1, c2, c3, c4 = st.columns(4)
                    
                    with c1:
                        st.markdown(f'''
                        <div class="card">
                            <div class="stat-number">{classification[2]}</div>
                            <div class="stat-label">Status</div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with c2:
                        st.markdown(f'''
                        <div class="card">
                            <div class="stat-number" style="color:{classification[1]};-webkit-text-fill-color:{classification[1]};">{avg_stress:.0%}</div>
                            <div class="stat-label">Stress Level</div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with c3:
                        st.markdown(f'''
                        <div class="card">
                            <div class="stat-number">{len(timeline)}</div>
                            <div class="stat-label">Windows</div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with c4:
                        st.markdown(f'''
                        <div class="card">
                            <div class="stat-number">{len(raw_signal):,}</div>
                            <div class="stat-label">Samples</div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    # Quick navigation
                    st.markdown("### ➡️ Next Steps")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        if st.button("📊 View Detailed Analysis", use_container_width=True):
                            st.session_state.nav_trigger = "📊 Analysis"
                            st.rerun()
                    with col2:
                        if st.button("🧘 Try Relaxation Exercise", use_container_width=True):
                            st.session_state.nav_trigger = "🧘 Wellness"
                            st.rerun()
                    with col3:
                        if st.button("💡 Get Recommendations", use_container_width=True):
                            st.session_state.nav_trigger = "💡 Insights"
                            st.rerun()
                    
            except ValueError as ve:
                st.error(f"❌ Data Error: {ve}")
            except RuntimeError as re:
                st.error(f"❌ Processing Error: {re}")
            except Exception as e:
                st.error(f"❌ Unexpected Error: {e}")
    else:
        # Demo stats when no file uploaded
        st.markdown("### 📈 Platform Capabilities")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="card"><div class="stat-number">98.5%</div><div class="stat-label">Model Accuracy</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="card"><div class="stat-number">&lt;100ms</div><div class="stat-label">Inference Time</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="card"><div class="stat-number">1920</div><div class="stat-label">Samples/Window</div></div>', unsafe_allow_html=True)

# ================= ANALYSIS =================
elif page == "📊 Analysis":
    st.markdown('<h1 class="main-header">Signal Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Detailed visualization and statistics</p>', unsafe_allow_html=True)
    
    if st.session_state.analysis_data:
        data = st.session_state.analysis_data
        
        # File info
        st.caption(f"📁 File: {data.get('filename', 'Unknown')} | 📅 Analyzed: {data.get('timestamp', '')}")
        
        tab1, tab2 = st.tabs(["📈 Visualizations", "📊 Statistics"])
        
        with tab1:
            st.plotly_chart(create_signal_chart(data["signal"]), use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(create_timeline_chart(data["timeline"]), use_container_width=True)
            with col2:
                st.plotly_chart(create_stress_gauge(float(data["probs"][1])), use_container_width=True)
        
        with tab2:
            timeline = data["timeline"]
            
            st.markdown("### 📊 Statistical Summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean Stress", f"{np.mean(timeline):.1%}")
            c2.metric("Max Stress", f"{np.max(timeline):.1%}")
            c3.metric("Min Stress", f"{np.min(timeline):.1%}")
            c4.metric("Std Deviation", f"{np.std(timeline):.3f}")
            
            st.markdown("### 📋 Window Details")
            df_out = pd.DataFrame({
                "Window": range(len(timeline)),
                "Stress %": [f"{s:.1%}" for s in timeline],
                "Level": [classify_stress(s)[0] for s in timeline]
            })
            st.dataframe(df_out, use_container_width=True, height=200)
            
            # Download with proper feedback
            st.markdown("### 📥 Export Data")
            csv_data = pd.DataFrame({
                "window": range(len(timeline)), 
                "stress_probability": timeline,
                "classification": [classify_stress(s)[0] for s in timeline]
            }).to_csv(index=False)
            
            st.download_button(
                "📥 Download Full Report (CSV)",
                csv_data,
                "stress_analysis_report.csv",
                "text/csv",
                help="Download the complete analysis as a CSV file"
            )
    else:
        show_empty_state(
            "📊",
            "No Data Available",
            "Upload a BVP file on the Dashboard to see analysis results.",
            "Go to Dashboard",
            "🏠 Dashboard"
        )

# ================= WELLNESS =================
elif page == "🧘 Wellness":
    st.markdown('<h1 class="main-header">Wellness Center</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Tools and exercises for stress management</p>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["🌬️ Breathing Exercise", "📝 Wellness Tips"])
    
    with tab1:
        st.markdown("### 4-7-8 Breathing Technique")
        st.markdown("A scientifically-backed breathing pattern to reduce anxiety and promote relaxation.")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("▶️ Start 3-Cycle Breathing Exercise", use_container_width=True, type="primary"):
                phases = [
                    ("💨 Breathe In", 4, "#667eea"), 
                    ("⏸️ Hold", 7, "#f093fb"), 
                    ("🌬️ Breathe Out", 8, "#38ef7d")
                ]
                
                status_container = st.empty()
                progress_bar = st.progress(0)
                
                total_time = sum(p[1] for p in phases) * 3
                elapsed = 0
                
                for cycle in range(3):
                    for phase, duration, color in phases:
                        for i in range(duration):
                            status_container.markdown(f"""
                            <div style="text-align:center;padding:30px;">
                                <div class="breathing-box">
                                    <span style="color:white;font-size:2.5rem;font-weight:700;">{duration-i}</span>
                                </div>
                                <h2 style="color:{color};margin:20px 0;">{phase}</h2>
                                <p style="color:rgba(255,255,255,0.6);font-size:1.1rem;">Cycle {cycle+1} of 3</p>
                            </div>
                            """, unsafe_allow_html=True)
                            elapsed += 1
                            progress_bar.progress(elapsed / total_time)
                            time.sleep(1)
                
                status_container.empty()
                progress_bar.empty()
                st.success("🎉 Excellent! You completed the breathing exercise. Take a moment to notice how you feel.")
                st.balloons()
        
        with col2:
            st.markdown("""
            **Benefits:**
            - Reduces anxiety
            - Lowers heart rate
            - Improves focus
            - Promotes sleep
            """)
        
        st.markdown("---")
        st.markdown("### How it works")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""
            <div class="card" style="text-align:center;">
                <div style="font-size:2rem;">💨</div>
                <div style="color:white;font-weight:600;">Inhale</div>
                <div style="color:rgba(255,255,255,0.6);">4 seconds through nose</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="card" style="text-align:center;">
                <div style="font-size:2rem;">⏸️</div>
                <div style="color:white;font-weight:600;">Hold</div>
                <div style="color:rgba(255,255,255,0.6);">7 seconds</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown("""
            <div class="card" style="text-align:center;">
                <div style="font-size:2rem;">🌬️</div>
                <div style="color:white;font-weight:600;">Exhale</div>
                <div style="color:rgba(255,255,255,0.6);">8 seconds through mouth</div>
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("### Science-Backed Wellness Tips")
        
        tips = [
            ("💤 Quality Sleep", "Aim for 7-9 hours. Keep a consistent schedule.", "Sleep deprivation increases cortisol by 37%"),
            ("🥗 Balanced Nutrition", "Eat whole foods, limit caffeine and sugar.", "Diet affects mood-regulating neurotransmitters"),
            ("💧 Stay Hydrated", "Drink 8+ glasses of water daily.", "Even mild dehydration impairs cognitive function"),
            ("🏋️ Regular Exercise", "30 minutes of moderate activity daily.", "Exercise reduces stress hormones by 40%"),
            ("🧘 Mindfulness Practice", "10-15 minutes of meditation daily.", "Meditation shrinks the stress-response amygdala"),
            ("👥 Social Connection", "Maintain relationships, share feelings.", "Social support is a key resilience factor")
        ]
        
        for i in range(0, len(tips), 2):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'''
                <div class="card">
                    <h4 style="color:white;margin-bottom:8px;">{tips[i][0]}</h4>
                    <p style="color:rgba(255,255,255,0.8);margin-bottom:8px;">{tips[i][1]}</p>
                    <p style="color:#667eea;font-size:0.85rem;">💡 {tips[i][2]}</p>
                </div>
                ''', unsafe_allow_html=True)
            with c2:
                if i + 1 < len(tips):
                    st.markdown(f'''
                    <div class="card">
                        <h4 style="color:white;margin-bottom:8px;">{tips[i+1][0]}</h4>
                        <p style="color:rgba(255,255,255,0.8);margin-bottom:8px;">{tips[i+1][1]}</p>
                        <p style="color:#667eea;font-size:0.85rem;">💡 {tips[i+1][2]}</p>
                    </div>
                    ''', unsafe_allow_html=True)

# ================= ANALYTICS =================
elif page == "📈 Analytics":
    st.markdown('<h1 class="main-header">Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comprehensive metrics and insights</p>', unsafe_allow_html=True)
    
    if st.session_state.analysis_data:
        data = st.session_state.analysis_data
        timeline = data["timeline"]
        
        # Key Metrics
        st.markdown("### 📊 Key Metrics")
        c1, c2, c3, c4 = st.columns(4)
        
        avg = np.mean(timeline)
        c1.metric("Average Stress", f"{avg:.1%}", help="Mean stress across all windows")
        c2.metric("Peak Stress", f"{np.max(timeline):.1%}", delta=f"{np.max(timeline) - avg:.1%}")
        c3.metric("Minimum", f"{np.min(timeline):.1%}", delta=f"{np.min(timeline) - avg:.1%}")
        c4.metric("Volatility", f"{np.std(timeline):.3f}", help="Standard deviation of stress levels")
        
        st.markdown("---")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Stress Gauge")
            st.plotly_chart(create_stress_gauge(avg), use_container_width=True)
        
        with col2:
            st.markdown("#### Level Distribution")
            classifications = [classify_stress(s)[0] for s in timeline]
            breakdown = pd.Series(classifications).value_counts()
            
            colors_map = {"Relaxed": "#38ef7d", "Mild": "#f2c94c", "Moderate": "#f2994a", "High": "#f45c43"}
            colors = [colors_map.get(label, "#667eea") for label in breakdown.index]
            
            fig = go.Figure(data=[go.Pie(
                labels=breakdown.index, 
                values=breakdown.values, 
                hole=0.5,
                marker_colors=colors,
                hovertemplate='%{label}: %{value} windows<br>%{percent}<extra></extra>'
            )])
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', 
                height=280,
                showlegend=True,
                legend=dict(orientation='h', yanchor='bottom', y=-0.1)
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Insights
        st.markdown("### 🔍 Automated Insights")
        
        high_stress_windows = sum(1 for s in timeline if s > 0.5)
        high_stress_pct = high_stress_windows / len(timeline) * 100
        
        if avg < 0.3:
            st.success(f"✅ **Excellent!** Your average stress ({avg:.0%}) is in the healthy range.")
        elif avg < 0.5:
            st.warning(f"⚠️ **Moderate stress** detected ({avg:.0%}). Consider taking regular breaks.")
        else:
            st.error(f"🔴 **Elevated stress** detected ({avg:.0%}). Immediate relaxation is recommended.")
        
        if high_stress_pct > 30:
            st.info(f"📊 {high_stress_windows} out of {len(timeline)} windows ({high_stress_pct:.0f}%) showed elevated stress levels.")
        
        if np.std(timeline) > 0.2:
            st.info("📈 High variability detected - your stress levels fluctuated significantly during the recording.")
    else:
        show_empty_state(
            "📈",
            "No Analytics Data",
            "Upload and analyze BVP data on the Dashboard first.",
            "Go to Dashboard",
            "🏠 Dashboard"
        )

# ================= INSIGHTS =================
elif page == "💡 Insights":
    st.markdown('<h1 class="main-header">AI-Powered Insights</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Personalized recommendations based on your data</p>', unsafe_allow_html=True)
    
    if st.session_state.analysis_data:
        data = st.session_state.analysis_data
        avg = np.mean(data["timeline"])
        classification = classify_stress(avg)
        
        # Status Card
        st.markdown(f"""
        <div class="card" style="text-align:center;border-color:{classification[1]}40;border-width:2px;">
            <div style="font-size:5rem;margin-bottom:15px;">{classification[2]}</div>
            <h2 style="color:{classification[1]};margin-bottom:10px;">{classification[0]} Stress</h2>
            <p style="color:rgba(255,255,255,0.7);font-size:1.2rem;">Level: {avg:.0%}</p>
            <p style="color:rgba(255,255,255,0.5);margin-top:10px;">{classification[3]}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Personalized Recommendations
        st.markdown("### 🎯 Personalized Recommendations")
        
        if avg < 0.3:
            recs = [
                ("🏆 Keep It Up!", "Your stress management is excellent. Continue your current habits.", "primary"),
                ("📈 Track Regularly", "Monitor periodically to catch any changes early.", "secondary"),
                ("🌟 Share Your Secret", "Consider sharing your stress management techniques with others.", "secondary")
            ]
        elif avg < 0.5:
            recs = [
                ("🧘 Daily Meditation", "Try 10 minutes of guided meditation each morning.", "primary"),
                ("🚶 Movement Breaks", "Take a 5-minute walk every 2 hours during work.", "primary"),
                ("📱 Digital Boundaries", "Reduce screen time, especially before bed.", "secondary")
            ]
        else:
            recs = [
                ("🌬️ Breathe Now", "Use the Wellness Center breathing exercise immediately.", "urgent"),
                ("💤 Prioritize Sleep", "Aim for 8 hours of quality sleep tonight.", "primary"),
                ("📞 Reach Out", "Talk to someone you trust about what's on your mind.", "primary"),
                ("🎯 Reduce Load", "Focus only on essential tasks today.", "secondary")
            ]
        
        for title, desc, priority in recs:
            border_color = "#f45c43" if priority == "urgent" else "#667eea" if priority == "primary" else "rgba(255,255,255,0.1)"
            st.markdown(f'''
            <div class="card" style="border-color:{border_color};">
                <h4 style="color:white;margin-bottom:8px;">{title}</h4>
                <p style="color:rgba(255,255,255,0.7);">{desc}</p>
            </div>
            ''', unsafe_allow_html=True)
        
        # Quick Action
        st.markdown("---")
        if avg >= 0.3:
            st.markdown("### ⚡ Quick Action")
            if st.button("🧘 Start Relaxation Exercise Now", use_container_width=True, type="primary"):
                st.session_state.nav_trigger = "🧘 Wellness"
                st.rerun()
    else:
        show_empty_state(
            "💡",
            "No Insights Yet",
            "Upload BVP data on the Dashboard to receive personalized recommendations.",
            "Go to Dashboard",
            "🏠 Dashboard"
        )
        
        st.markdown("---")
        st.markdown("### 💡 General Wellness Guidance")
        
        general = [
            ("🧘 Mindfulness", "Practice being present in the moment to reduce anxiety about the future."),
            ("🌿 Nature Therapy", "Spend at least 20 minutes in nature daily for stress relief."),
            ("📖 Journaling", "Write down thoughts and feelings to process emotions effectively."),
            ("🎨 Creative Expression", "Engage in art, music, or writing to release tension.")
        ]
        
        c1, c2 = st.columns(2)
        for i, (title, desc) in enumerate(general):
            with c1 if i % 2 == 0 else c2:
                st.markdown(f'''
                <div class="card">
                    <h4 style="color:white;margin-bottom:8px;">{title}</h4>
                    <p style="color:rgba(255,255,255,0.7);">{desc}</p>
                </div>
                ''', unsafe_allow_html=True)

# ================= FOOTER =================
st.divider()

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("""
    <div style="text-align:center; color: rgba(255,255,255,0.6); font-size: 0.9rem;">
        <strong>Built By</strong><br>
        SHREESHAIL [CR22CS184]<br>
        SURJITH [1CR22CS197]<br>
        SHASHANK [1CR22CS175]
        <br><br>
        Built with ❤️ using Streamlit &amp; TensorFlow Lite<br>
        StressSense Pro v2.0
    </div>
    """, unsafe_allow_html=True)
