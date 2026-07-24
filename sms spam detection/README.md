# SMS Spam Detection 

A complete machine learning project for detecting SMS spam messages using Natural Language Processing (NLP) and multiple classification algorithms.

## Features

- **Dataset**: UCI SMS Spam Collection (5,574 messages)
- **Multiple ML Models**: Naive Bayes, Logistic Regression, SVM, Random Forest
- **NLP Pipeline**: Text cleaning, tokenization, stopword removal, stemming, TF-IDF vectorization
- **Evaluation**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC Curve
- **Web Interface**: Interactive Streamlit app for real-time spam prediction
- **EDA**: Comprehensive data exploration with visualizations

## Project Structure

```
sms spam detection/
│
├── app.py                  # Streamlit web application
├── model.py                # Model training & evaluation pipeline
├── preprocess.py           # Text preprocessing utilities
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── data/
│   └── spam.csv            # UCI SMS Spam Collection dataset
│
├── models/
│   └── (saved models & vectorizer — auto-generated)
│
└── static/
    └── (generated plots — auto-generated)
```

## Setup & Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data (run once)
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# 3. Train the models
python model.py

# 4. Launch the web app
streamlit run app.py
```

## Technologies Used

- Python 3.8+
- Scikit-learn (ML models, TF-IDF, evaluation)
- Pandas & NumPy (data manipulation)
- NLTK (text preprocessing)
- Matplotlib & Seaborn (visualizations)
- WordCloud (text visualization)
- Streamlit (web interface)
- Joblib (model serialization)
