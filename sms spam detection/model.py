"""
model.py — Model Training & Evaluation Pipeline for SMS Spam Detection

This script performs the complete ML pipeline:
    1. Load and explore the SMS Spam Collection dataset
    2. Preprocess text data
    3. Exploratory Data Analysis (EDA) with visualizations
    4. Feature extraction using TF-IDF
    5. Train multiple classifiers (Naive Bayes, Logistic Regression, SVM, Random Forest)
    6. Evaluate models with Accuracy, Precision, Recall, F1-Score
    7. Generate Confusion Matrix and ROC Curve plots
    8. Save the best model and vectorizer for deployment

Usage:
    python model.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV
import joblib

from preprocess import clean_text, extract_features

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
DATA_PATH = os.path.join('data', 'spam.csv')
MODEL_DIR = 'models'
STATIC_DIR = 'static'
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Create output directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Set plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('viridis')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12


# ============================================================
# Step 1: Load Dataset
# ============================================================
def load_data():
    """Load and prepare the SMS Spam Collection dataset."""
    print("\n" + "=" * 60)
    print("[1] STEP 1: LOADING DATASET")
    print("=" * 60)

    # Try different encodings and formats
    try:
        df = pd.read_csv(DATA_PATH, encoding='latin-1')
    except FileNotFoundError:
        print(f"\n[ERROR] Dataset not found at '{DATA_PATH}'")
        print("   Please download the SMS Spam Collection dataset:")
        print("   1. Go to: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
        print("   2. Download 'spam.csv'")
        print(f"   3. Place it in the '{os.path.dirname(DATA_PATH)}/' folder")
        print("\n   Or run: python download_data.py")
        raise SystemExit(1)

    # Handle different column naming conventions
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']].copy()
        df.columns = ['label', 'message']
    elif 'label' in df.columns and 'message' in df.columns:
        df = df[['label', 'message']].copy()
    elif 'Category' in df.columns and 'Message' in df.columns:
        df = df[['Category', 'Message']].copy()
        df.columns = ['label', 'message']
    else:
        # Take first two columns
        df = df.iloc[:, :2].copy()
        df.columns = ['label', 'message']

    # Clean labels
    df['label'] = df['label'].str.strip().str.lower()
    df = df.dropna(subset=['message'])
    df = df[df['label'].isin(['ham', 'spam'])]

    # Encode labels: ham=0, spam=1
    df['label_encoded'] = df['label'].map({'ham': 0, 'spam': 1})

    print(f"\n[OK] Dataset loaded successfully!")
    print(f"   Total messages : {len(df):,}")
    print(f"   Ham (legit)    : {(df['label'] == 'ham').sum():,} ({(df['label'] == 'ham').mean():.1%})")
    print(f"   Spam           : {(df['label'] == 'spam').sum():,} ({(df['label'] == 'spam').mean():.1%})")
    print(f"   Columns        : {list(df.columns)}")

    return df


# ============================================================
# Step 2: Exploratory Data Analysis (EDA)
# ============================================================
def perform_eda(df):
    """Generate EDA visualizations and save them to static/."""
    print("\n" + "=" * 60)
    print("[2] STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # --- 2a. Class Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    counts = df['label'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor='white', linewidth=1.5)
    axes[0].set_title('SMS Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Category')
    axes[0].set_ylabel('Count')
    for bar, count in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                     f'{count:,}', ha='center', fontweight='bold', fontsize=12)

    # Pie chart
    axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90, explode=(0, 0.05),
                shadow=True, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[1].set_title('Spam vs Ham Ratio', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'class_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: class_distribution.png")

    # --- 2b. Message Length Distribution ---
    df['msg_length'] = df['message'].apply(len)
    df['word_count'] = df['message'].apply(lambda x: len(x.split()))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Character length
    axes[0].hist(df[df['label'] == 'ham']['msg_length'], bins=50, alpha=0.7,
                 label='Ham', color='#2ecc71', edgecolor='white')
    axes[0].hist(df[df['label'] == 'spam']['msg_length'], bins=50, alpha=0.7,
                 label='Spam', color='#e74c3c', edgecolor='white')
    axes[0].set_title('Message Length Distribution (Characters)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Number of Characters')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()

    # Word count
    axes[1].hist(df[df['label'] == 'ham']['word_count'], bins=50, alpha=0.7,
                 label='Ham', color='#2ecc71', edgecolor='white')
    axes[1].hist(df[df['label'] == 'spam']['word_count'], bins=50, alpha=0.7,
                 label='Spam', color='#e74c3c', edgecolor='white')
    axes[1].set_title('Message Length Distribution (Words)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Number of Words')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'message_length.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: message_length.png")

    # --- 2c. Word Clouds ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Ham word cloud
    ham_text = ' '.join(df[df['label'] == 'ham']['message'])
    wc_ham = WordCloud(width=800, height=400, background_color='white',
                       colormap='Greens', max_words=100).generate(ham_text)
    axes[0].imshow(wc_ham, interpolation='bilinear')
    axes[0].set_title('Ham Messages - Most Common Words', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Spam word cloud
    spam_text = ' '.join(df[df['label'] == 'spam']['message'])
    wc_spam = WordCloud(width=800, height=400, background_color='white',
                        colormap='Reds', max_words=100).generate(spam_text)
    axes[1].imshow(wc_spam, interpolation='bilinear')
    axes[1].set_title('Spam Messages - Most Common Words', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'wordclouds.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: wordclouds.png")

    # --- 2d. Top words bar chart ---
    from collections import Counter

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, label in enumerate(['ham', 'spam']):
        all_words = ' '.join(df[df['label'] == label]['message'].apply(clean_text)).split()
        common = Counter(all_words).most_common(15)
        words, freqs = zip(*common) if common else ([], [])
        color = '#2ecc71' if label == 'ham' else '#e74c3c'
        axes[idx].barh(list(reversed(words)), list(reversed(freqs)), color=color, edgecolor='white')
        axes[idx].set_title(f'Top 15 Words in {label.upper()} Messages',
                            fontsize=14, fontweight='bold')
        axes[idx].set_xlabel('Frequency')

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'top_words.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: top_words.png")

    # Print summary statistics
    print(f"\n   Summary Statistics:")
    print(f"   {'Metric':<25} {'Ham':>10} {'Spam':>10}")
    print(f"   {'-'*45}")
    for label in ['ham', 'spam']:
        subset = df[df['label'] == label]
        print(f"   {'Avg characters':<25} {subset['msg_length'].mean():>10.1f} ", end='')
        if label == 'ham':
            print(f" {df[df['label']=='spam']['msg_length'].mean():>10.1f}")
            break
    print(f"   {'Avg words':<25} "
          f"{df[df['label']=='ham']['word_count'].mean():>10.1f} "
          f"{df[df['label']=='spam']['word_count'].mean():>10.1f}")
    print(f"   {'Max characters':<25} "
          f"{df[df['label']=='ham']['msg_length'].max():>10} "
          f"{df[df['label']=='spam']['msg_length'].max():>10}")

    return df


# ============================================================
# Step 3: Text Preprocessing
# ============================================================
def preprocess_data(df):
    """Apply text preprocessing to all messages."""
    print("\n" + "=" * 60)
    print("[3] STEP 3: TEXT PREPROCESSING")
    print("=" * 60)

    df['cleaned_message'] = df['message'].apply(clean_text)

    # Show examples
    print("\n   Sample preprocessing results:")
    for i in range(min(3, len(df))):
        print(f"\n   Original : {df.iloc[i]['message'][:80]}...")
        print(f"   Cleaned  : {df.iloc[i]['cleaned_message'][:80]}...")

    # Remove empty cleaned messages
    empty_count = (df['cleaned_message'] == '').sum()
    if empty_count > 0:
        print(f"\n   [WARN] Removed {empty_count} empty messages after cleaning")
        df = df[df['cleaned_message'] != ''].reset_index(drop=True)

    print(f"\n   [OK] Preprocessing complete. {len(df):,} messages ready.")
    return df


# ============================================================
# Step 4: Feature Extraction (TF-IDF)
# ============================================================
def extract_tfidf_features(df):
    """Extract TF-IDF features and split data into train/test sets."""
    print("\n" + "=" * 60)
    print("[4] STEP 4: FEATURE EXTRACTION (TF-IDF)")
    print("=" * 60)

    X = df['cleaned_message']
    y = df['label_encoded']

    # Split FIRST, then fit TF-IDF on training data only (prevent data leakage)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=5000,      # Top 5000 terms
        ngram_range=(1, 2),     # Unigrams + Bigrams
        min_df=2,               # Ignore very rare terms
        max_df=0.95,            # Ignore very common terms
        sublinear_tf=True       # Apply sublinear TF scaling
    )

    X_train = tfidf.fit_transform(X_train_text)
    X_test = tfidf.transform(X_test_text)

    print(f"\n   Training set : {X_train.shape[0]:,} samples")
    print(f"   Test set     : {X_test.shape[0]:,} samples")
    print(f"   TF-IDF features : {X_train.shape[1]:,}")
    print(f"   Vocabulary size  : {len(tfidf.vocabulary_):,}")

    # Save the vectorizer
    joblib.dump(tfidf, os.path.join(MODEL_DIR, 'tfidf_vectorizer.joblib'))
    print(f"\n   [OK] TF-IDF vectorizer saved to models/tfidf_vectorizer.joblib")

    return X_train, X_test, y_train, y_test, tfidf


# ============================================================
# Step 5: Model Training & Evaluation
# ============================================================
def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train multiple classifiers and compare their performance."""
    print("\n" + "=" * 60)
    print("[5] STEP 5: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # Define models
    models = {
        'Multinomial Naive Bayes': MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, C=1.0),
        'Support Vector Machine': LinearSVC(random_state=RANDOM_STATE, max_iter=2000, C=1.0),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"\n   Training: {name}...")

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'y_pred': y_pred
        }
        trained_models[name] = model

        print(f"   [OK] {name}")
        print(f"      Accuracy  : {acc:.4f}")
        print(f"      Precision : {prec:.4f}")
        print(f"      Recall    : {rec:.4f}")
        print(f"      F1 Score  : {f1:.4f}")

    return results, trained_models


# ============================================================
# Step 6: Visualization
# ============================================================
def visualize_results(results, y_test, trained_models, X_test):
    """Generate evaluation visualizations."""
    print("\n" + "=" * 60)
    print("[6] STEP 6: GENERATING VISUALIZATIONS")
    print("=" * 60)

    model_names = list(results.keys())

    # --- 6a. Model Comparison Bar Chart ---
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(model_names))
    width = 0.2
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [results[name][metric] for name in model_names]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([n.replace(' ', '\n') for n in model_names], fontsize=10)
    ax.legend(loc='lower right')
    ax.set_ylim(0.85, 1.02)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: model_comparison.png")

    # --- 6b. Confusion Matrices ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for idx, name in enumerate(model_names):
        cm = confusion_matrix(y_test, results[name]['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'],
                    cbar_kws={'shrink': 0.8})
        axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: confusion_matrices.png")

    # --- 6c. ROC Curves ---
    fig, ax = plt.subplots(figsize=(10, 8))
    colors_roc = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    for idx, (name, model) in enumerate(trained_models.items()):
        # Get probability scores
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_proba = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors_roc[idx], lw=2,
                label=f'{name} (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - Model Comparison', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved: roc_curves.png")


# ============================================================
# Step 7: Save Best Model
# ============================================================
def save_best_model(results, trained_models):
    """Select and save the best performing model."""
    print("\n" + "=" * 60)
    print("[7] STEP 7: SAVING BEST MODEL")
    print("=" * 60)

    # Select model with highest F1 score
    best_name = max(results, key=lambda x: results[x]['f1_score'])
    best_model = trained_models[best_name]
    best_metrics = results[best_name]

    print(f"\n   >> Best Model: {best_name}")
    print(f"      Accuracy  : {best_metrics['accuracy']:.4f}")
    print(f"      Precision : {best_metrics['precision']:.4f}")
    print(f"      Recall    : {best_metrics['recall']:.4f}")
    print(f"      F1 Score  : {best_metrics['f1_score']:.4f}")

    # For SVM, wrap in CalibratedClassifierCV is not needed since we already trained it
    model_path = os.path.join(MODEL_DIR, 'spam_classifier.joblib')
    joblib.dump(best_model, model_path)
    print(f"\n   [OK] Model saved to: {model_path}")

    # Save model name for reference
    with open(os.path.join(MODEL_DIR, 'model_info.txt'), 'w') as f:
        f.write(f"Model: {best_name}\n")
        f.write(f"Accuracy: {best_metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {best_metrics['precision']:.4f}\n")
        f.write(f"Recall: {best_metrics['recall']:.4f}\n")
        f.write(f"F1 Score: {best_metrics['f1_score']:.4f}\n")

    # Also save all results for comparison
    results_df = pd.DataFrame({
        name: {k: v for k, v in metrics.items() if k != 'y_pred'}
        for name, metrics in results.items()
    }).T
    results_df.to_csv(os.path.join(STATIC_DIR, 'model_results.csv'))
    print(f"   [OK] Results saved to: static/model_results.csv")

    return best_name, best_model


# ============================================================
# Main Execution
# ============================================================
def main():
    """Run the complete SMS Spam Detection ML pipeline."""
    print("\n" + "=" * 60)
    print("   SMS SPAM DETECTION -- ML TRAINING PIPELINE")
    print("=" * 60)

    # Step 1: Load data
    df = load_data()

    # Step 2: EDA
    df = perform_eda(df)

    # Step 3: Preprocess
    df = preprocess_data(df)

    # Step 4: Feature extraction
    X_train, X_test, y_train, y_test, tfidf = extract_tfidf_features(df)

    # Step 5: Train & evaluate models
    results, trained_models = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Step 6: Visualizations
    visualize_results(results, y_test, trained_models, X_test)

    # Step 7: Save best model
    best_name, best_model = save_best_model(results, trained_models)

    print("\n" + "=" * 60)
    print("[OK] PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"\n   Best model: {best_name}")
    print(f"   Saved to  : models/spam_classifier.joblib")
    print(f"   Vectorizer: models/tfidf_vectorizer.joblib")
    print(f"   Plots     : static/")
    print(f"\n   Next step : Run 'streamlit run app.py' to launch the web app!")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()
