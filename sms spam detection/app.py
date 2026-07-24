"""
app.py — Streamlit Web Application for SMS Spam Detection

A beautiful, interactive web interface for:
    - Real-time SMS spam prediction
    - Model performance dashboard
    - EDA visualizations
    - Batch message analysis

Usage:
    streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from preprocess import clean_text, extract_features

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="SMS Shield — Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS for Premium Styling
# ============================================================
st.markdown("""
<style>
    /* Main background & font */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a1a3e 100%);
    }

    /* Header styling */
    .main-title {
        font-size: 3rem;
        font-weight: 900;
        text-align: center;
        margin-bottom: 0.3rem;
        background: linear-gradient(135deg, #6C5CE7, #00D2FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }

    .sub-title {
        text-align: center;
        color: #9898b8;
        font-size: 1.15rem;
        margin-bottom: 2rem;
    }

    /* Card styling */
    .result-card {
        padding: 2rem;
        border-radius: 16px;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.06);
    }

    .spam-card {
        background: rgba(255, 107, 107, 0.08);
        border-color: rgba(255, 107, 107, 0.3);
    }

    .safe-card {
        background: rgba(67, 233, 123, 0.08);
        border-color: rgba(67, 233, 123, 0.3);
    }

    .result-label {
        font-size: 2rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    .spam-label { color: #FF6B6B; }
    .safe-label { color: #43E97B; }

    .confidence-text {
        text-align: center;
        font-size: 1.1rem;
        color: #9898b8;
    }

    .metric-box {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C5CE7, #00D2FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        color: #9898b8;
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }

    /* Feature badges */
    .feature-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 2px;
    }

    .badge-warn {
        background: rgba(255, 107, 107, 0.15);
        color: #FF6B6B;
        border: 1px solid rgba(255, 107, 107, 0.3);
    }

    .badge-ok {
        background: rgba(67, 233, 123, 0.15);
        color: #43E97B;
        border: 1px solid rgba(67, 233, 123, 0.3);
    }

    /* Divider */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(108, 92, 231, 0.3), rgba(0, 210, 255, 0.3), transparent);
        margin: 2rem 0;
        border: none;
    }

    /* Sidebar styling */
    .sidebar-header {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 1rem;
        background: linear-gradient(135deg, #6C5CE7, #00D2FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Styl textarea */
    .stTextArea textarea {
        background: rgba(255,255,255,0.03) !important;
        border-color: rgba(255,255,255,0.1) !important;
        color: #e8e8f0 !important;
        border-radius: 12px !important;
        font-size: 1rem !important;
    }

    .stTextArea textarea:focus {
        border-color: #6C5CE7 !important;
        box-shadow: 0 0 0 3px rgba(108, 92, 231, 0.15) !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Load Model & Vectorizer
# ============================================================
MODEL_DIR = 'models'
STATIC_DIR = 'static'


@st.cache_resource
def load_model():
    """Load the trained model and TF-IDF vectorizer."""
    model_path = os.path.join(MODEL_DIR, 'spam_classifier.joblib')
    tfidf_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib')

    if not os.path.exists(model_path) or not os.path.exists(tfidf_path):
        return None, None

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    return model, tfidf


@st.cache_data
def load_model_info():
    """Load model performance info."""
    info_path = os.path.join(MODEL_DIR, 'model_info.txt')
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            lines = f.readlines()
        info = {}
        for line in lines:
            key, val = line.strip().split(': ')
            info[key] = val
        return info
    return None


@st.cache_data
def load_results():
    """Load model comparison results."""
    results_path = os.path.join(STATIC_DIR, 'model_results.csv')
    if os.path.exists(results_path):
        return pd.read_csv(results_path, index_col=0)
    return None


def predict_spam(message, model, tfidf):
    """Predict whether a message is spam or ham."""
    cleaned = clean_text(message)
    features = tfidf.transform([cleaned])

    prediction = model.predict(features)[0]

    # Get probability/confidence
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(features)[0]
        confidence = proba[1] if prediction == 1 else proba[0]
        spam_probability = proba[1]
    elif hasattr(model, 'decision_function'):
        decision = model.decision_function(features)[0]
        # Sigmoid approximation for confidence
        spam_probability = 1 / (1 + np.exp(-decision))
        confidence = spam_probability if prediction == 1 else (1 - spam_probability)
    else:
        spam_probability = float(prediction)
        confidence = 1.0

    return {
        'prediction': 'SPAM' if prediction == 1 else 'SAFE',
        'is_spam': bool(prediction == 1),
        'confidence': float(confidence),
        'spam_probability': float(spam_probability),
        'cleaned_text': cleaned,
        'features': extract_features(message)
    }


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown('<div class="sidebar-header">🛡️ SMS Shield</div>', unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🔍 Spam Detector", "📊 Model Dashboard", "📈 EDA Visualizations", "📋 Batch Analysis"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Model info in sidebar
    model_info = load_model_info()
    if model_info:
        st.markdown("**Active Model**")
        st.caption(model_info.get('Model', 'Unknown'))
        st.markdown(f"**Accuracy:** `{model_info.get('Accuracy', 'N/A')}`")
        st.markdown(f"**F1 Score:** `{model_info.get('F1 Score', 'N/A')}`")

    st.markdown("---")
    st.markdown(
        """
        <div style="color: #5a5a7a; font-size: 0.8rem; text-align: center;">
            Built with ❤️ for AIML Course<br>
            Using Scikit-learn & Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )

# Load model
model, tfidf = load_model()

# ============================================================
# Page: Spam Detector
# ============================================================
if page == "🔍 Spam Detector":
    st.markdown('<h1 class="main-title">🛡️ SMS Shield</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Intelligent SMS Spam Detection powered by Machine Learning</p>',
                unsafe_allow_html=True)
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    if model is None or tfidf is None:
        st.error("⚠️ **Model not found!** Please train the model first by running:")
        st.code("python model.py", language="bash")
        st.info("This will train the ML models and save them to the `models/` directory.")
        st.stop()

    # Sample messages
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📩 Try Spam Sample", use_container_width=True):
            samples = [
                "CONGRATULATIONS! You've won $1,000,000 in our lottery! Claim NOW: bit.ly/claim",
                "URGENT: Your bank account has been COMPROMISED! Click here to verify: tinyurl.com/verify",
                "FREE iPhone 15! You've been selected! Reply YES to claim your prize immediately!!!",
                "Act NOW! Make $5000/week from home! No experience needed! GUARANTEED! Call 1-900-555-0199",
            ]
            st.session_state['sms_input'] = samples[np.random.randint(len(samples))]

    with col2:
        if st.button("✉️ Try Safe Sample", use_container_width=True):
            samples = [
                "Hey! Are we still meeting for dinner at 7? Let me know if you need anything.",
                "Your appointment with Dr. Smith is confirmed for tomorrow at 2:30 PM.",
                "Happy birthday! 🎂 Hope you have an amazing day! Let's catch up this weekend.",
                "Just wanted to let you know I'll be 10 minutes late to the meeting. Traffic is bad.",
            ]
            st.session_state['sms_input'] = samples[np.random.randint(len(samples))]

    # Input area
    message = st.text_area(
        "📱 Enter SMS Message",
        value=st.session_state.get('sms_input', ''),
        height=120,
        placeholder="Type or paste an SMS message here to check if it's spam...",
        max_chars=500
    )

    st.caption(f"Characters: {len(message)} / 500")

    # Analyze button
    if st.button("🔍 Analyze Message", type="primary", use_container_width=True):
        if not message.strip():
            st.warning("Please enter a message to analyze.")
        else:
            with st.spinner("Analyzing message..."):
                result = predict_spam(message, model, tfidf)

            # Display result
            if result['is_spam']:
                card_class = "spam-card"
                label_class = "spam-label"
                icon = "🚨"
                label_text = "SPAM DETECTED"
            else:
                card_class = "safe-card"
                label_class = "safe-label"
                icon = "✅"
                label_text = "MESSAGE IS SAFE"

            st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-label {label_class}">{icon} {label_text}</div>
                <div class="confidence-text">
                    Confidence: <strong>{result['confidence']:.1%}</strong> |
                    Spam Probability: <strong>{result['spam_probability']:.1%}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence bar
            st.progress(result['spam_probability'],
                        text=f"Spam Probability: {result['spam_probability']:.1%}")

            # Message features
            st.markdown("### 📋 Message Analysis")
            feats = result['features']
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">{feats['msg_length']}</div>
                    <div class="metric-label">Characters</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">{feats['word_count']}</div>
                    <div class="metric-label">Words</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">{feats['uppercase_count']}</div>
                    <div class="metric-label">Uppercase Chars</div>
                </div>
                """, unsafe_allow_html=True)

            with col4:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-value">{feats['special_char_count']}</div>
                    <div class="metric-label">Special Chars</div>
                </div>
                """, unsafe_allow_html=True)

            # Feature indicators
            st.markdown("### 🔎 Indicators")
            indicators = []
            if feats['has_url']:
                indicators.append(('⚠️ Contains URL', 'warn'))
            if feats['uppercase_ratio'] > 0.3:
                indicators.append(('⚠️ High uppercase ratio', 'warn'))
            if feats['exclamation_count'] >= 3:
                indicators.append((f'⚠️ Excessive exclamation marks ({feats["exclamation_count"]})', 'warn'))
            if feats['currency_count'] > 0:
                indicators.append(('⚠️ Contains currency symbols', 'warn'))
            if feats['has_phone']:
                indicators.append(('⚠️ Contains phone number', 'warn'))
            if not indicators:
                indicators.append(('✅ No suspicious patterns detected', 'ok'))

            badges_html = ' '.join(
                f'<span class="feature-badge badge-{badge_type}">{text}</span>'
                for text, badge_type in indicators
            )
            st.markdown(badges_html, unsafe_allow_html=True)

            # Preprocessed text
            with st.expander("🔧 Preprocessed Text"):
                st.code(result['cleaned_text'])

# ============================================================
# Page: Model Dashboard
# ============================================================
elif page == "📊 Model Dashboard":
    st.markdown('<h1 class="main-title">📊 Model Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Performance metrics and model comparison</p>',
                unsafe_allow_html=True)
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # Model results table
    results_df = load_results()
    if results_df is not None:
        st.markdown("### 🏆 Model Comparison")
        st.dataframe(
            results_df.style.highlight_max(axis=0, color='rgba(67, 233, 123, 0.3)')
                .format("{:.4f}"),
            use_container_width=True
        )

        # Best model highlight
        best_model = results_df['f1_score'].idxmax()
        best_f1 = results_df.loc[best_model, 'f1_score']
        st.success(f"🏆 **Best Model:** {best_model} (F1 Score: {best_f1:.4f})")

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # Model comparison chart
    comparison_path = os.path.join(STATIC_DIR, 'model_comparison.png')
    if os.path.exists(comparison_path):
        st.markdown("### 📊 Performance Comparison")
        st.image(comparison_path, use_container_width=True)

    # Confusion matrices
    cm_path = os.path.join(STATIC_DIR, 'confusion_matrices.png')
    if os.path.exists(cm_path):
        st.markdown("### 🎯 Confusion Matrices")
        st.image(cm_path, use_container_width=True)

    # ROC curves
    roc_path = os.path.join(STATIC_DIR, 'roc_curves.png')
    if os.path.exists(roc_path):
        st.markdown("### 📈 ROC Curves")
        st.image(roc_path, use_container_width=True)

    if results_df is None:
        st.warning("⚠️ No model results found. Please train the models first:")
        st.code("python model.py", language="bash")

# ============================================================
# Page: EDA Visualizations
# ============================================================
elif page == "📈 EDA Visualizations":
    st.markdown('<h1 class="main-title">📈 Exploratory Data Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Visual insights into the SMS Spam Collection dataset</p>',
                unsafe_allow_html=True)
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    plots = [
        ("📊 Class Distribution", "class_distribution.png",
         "Distribution of Ham vs Spam messages in the dataset. The dataset is imbalanced with ~87% ham and ~13% spam messages."),
        ("📏 Message Length Distribution", "message_length.png",
         "Comparison of message lengths (characters and words) between ham and spam messages. Spam messages tend to be longer."),
        ("☁️ Word Clouds", "wordclouds.png",
         "Most frequent words in ham and spam messages. Spam messages frequently contain words like 'free', 'call', 'win', 'prize'."),
        ("📝 Top Words", "top_words.png",
         "Top 15 most frequent words in ham and spam messages after preprocessing."),
    ]

    found_any = False
    for title, filename, description in plots:
        filepath = os.path.join(STATIC_DIR, filename)
        if os.path.exists(filepath):
            found_any = True
            st.markdown(f"### {title}")
            st.caption(description)
            st.image(filepath, use_container_width=True)
            st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    if not found_any:
        st.warning("⚠️ No EDA visualizations found. Please train the models first:")
        st.code("python model.py", language="bash")
        st.info("Training the model also generates all EDA plots automatically.")

# ============================================================
# Page: Batch Analysis
# ============================================================
elif page == "📋 Batch Analysis":
    st.markdown('<h1 class="main-title">📋 Batch Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Analyze multiple SMS messages at once</p>',
                unsafe_allow_html=True)
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    if model is None or tfidf is None:
        st.error("⚠️ **Model not found!** Please train the model first:")
        st.code("python model.py", language="bash")
        st.stop()

    st.markdown("### Enter Multiple Messages")
    st.caption("Enter one message per line:")

    batch_input = st.text_area(
        "Messages",
        height=200,
        placeholder="Enter one SMS message per line...\nExample:\nYou won a free iPhone! Click here!\nHey, are you coming to the party tonight?",
        label_visibility="collapsed"
    )

    if st.button("🔍 Analyze All Messages", type="primary", use_container_width=True):
        messages = [m.strip() for m in batch_input.strip().split('\n') if m.strip()]

        if not messages:
            st.warning("Please enter at least one message.")
        else:
            with st.spinner(f"Analyzing {len(messages)} messages..."):
                results = []
                for msg in messages:
                    result = predict_spam(msg, model, tfidf)
                    results.append({
                        'Message': msg[:80] + ('...' if len(msg) > 80 else ''),
                        'Prediction': result['prediction'],
                        'Confidence': f"{result['confidence']:.1%}",
                        'Spam Probability': f"{result['spam_probability']:.1%}"
                    })

                results_df = pd.DataFrame(results)

            # Summary
            spam_count = sum(1 for r in results if r['Prediction'] == 'SPAM')
            safe_count = len(results) - spam_count

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Messages", len(results))
            with col2:
                st.metric("🚨 Spam", spam_count)
            with col3:
                st.metric("✅ Safe", safe_count)

            st.markdown("### Results")

            # Color-code the results
            def highlight_prediction(val):
                if val == 'SPAM':
                    return 'background-color: rgba(255, 107, 107, 0.2); color: #FF6B6B; font-weight: bold'
                return 'background-color: rgba(67, 233, 123, 0.2); color: #43E97B; font-weight: bold'

            styled_df = results_df.style.applymap(
                highlight_prediction, subset=['Prediction']
            )
            st.dataframe(styled_df, use_container_width=True)

            # Download results
            csv = results_df.to_csv(index=False)
            st.download_button(
                "📥 Download Results as CSV",
                csv,
                "spam_analysis_results.csv",
                "text/csv",
                use_container_width=True
            )
