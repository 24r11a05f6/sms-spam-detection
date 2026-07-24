# 🛡️ SMS Spam Detection using Machine Learning

A Machine Learning and Natural Language Processing (NLP) based web application that classifies SMS messages as **Spam** or **Ham (Legitimate)**. The project compares multiple machine learning algorithms, performs text preprocessing, generates insightful visualizations, and provides an interactive Streamlit web interface for real-time predictions.

---

## 🚀 Features

- 📱 Real-time SMS Spam Detection
- 🤖 Multiple Machine Learning Models
  - Multinomial Naive Bayes
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
- 🧹 Advanced Text Preprocessing
  - Lowercase conversion
  - URL removal
  - Stopword removal
  - Stemming
  - TF-IDF Vectorization
- 📊 Exploratory Data Analysis (EDA)
- 📈 Model Performance Comparison
- 🎯 Confusion Matrix
- 📉 ROC Curve Analysis
- ☁️ Word Cloud Visualization
- 📋 Batch Message Analysis
- 🌐 Interactive Streamlit Web Application

---

# 📂 Project Structure

```
sms-spam-detection/
│
├── app.py
├── model.py
├── preprocess.py
├── download_data.py
├── requirements.txt
├── README.md
│
├── data/
│   └── spam.csv
│
├── models/
│   ├── spam_classifier.joblib
│   ├── tfidf_vectorizer.joblib
│   └── model_info.txt
│
├── static/
│   ├── class_distribution.png
│   ├── confusion_matrices.png
│   ├── message_length.png
│   ├── model_comparison.png
│   ├── roc_curves.png
│   ├── top_words.png
│   ├── wordclouds.png
│   └── model_results.csv
```

---

# 🛠️ Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- NLTK
- Matplotlib
- Seaborn
- WordCloud
- Streamlit
- Joblib

---

# ⚙️ Machine Learning Workflow

```
SMS Message
      │
      ▼
Text Preprocessing
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Machine Learning Models
      │
      ▼
Prediction
      │
      ▼
Spam / Ham
```

---

# 📊 Models Used

| Model | Purpose |
|--------|---------|
| Multinomial Naive Bayes | Text Classification |
| Logistic Regression | Binary Classification |
| Support Vector Machine | High Accuracy Classification |
| Random Forest | Ensemble Learning |

---

# 📈 Visualizations

The project automatically generates:

- SMS Class Distribution
- Spam vs Ham Ratio
- Message Length Distribution
- Top Frequent Words
- Word Clouds
- Confusion Matrices
- ROC Curves
- Model Performance Comparison

---

# 💻 Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/sms-spam-detection.git
```

Go to the project folder

```bash
cd sms-spam-detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Train the Model

```bash
python model.py
```

This command will:

- Load the dataset
- Clean and preprocess SMS messages
- Extract TF-IDF features
- Train multiple ML models
- Compare model performance
- Save the best model
- Generate visualizations

---

# 🚀 Run the Application

```bash
python -m streamlit run app.py
```

Open your browser and visit:

```
http://localhost:8501
```

---

# 📌 Future Improvements

- Deep Learning (LSTM/Bi-LSTM)
- BERT-based Spam Detection
- Email Spam Classification
- Multilingual Support
- REST API using FastAPI
- Docker Deployment
- Cloud Deployment (Streamlit Community Cloud / Render)

---

# 🎯 Applications

- SMS Spam Filtering
- Mobile Security
- Banking Fraud Detection
- Telecom Industry
- Marketing Message Classification

---

# 📚 Dataset

**SMS Spam Collection Dataset**

Source: UCI Machine Learning Repository

---

# 👨‍💻 Author

**Shanmukha Sai**
