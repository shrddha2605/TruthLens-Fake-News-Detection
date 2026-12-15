 🔎 TruthLens – AI-Powered Fake News Detection System

TruthLens is an AI-powered Fake News Detection System developed using Python, Natural Language Processing (NLP), and Machine Learning. It analyzes news article text and predicts whether the content resembles Fake News or Real News based on patterns learned from its training dataset.

 🚀 Live Demo

https://truthlens-fake-news-detection.streamlit.app/

 ✨ Features

- Fake and Real News Classification
- Machine Learning-Based Prediction
- Prediction Confidence Score
- Class Probability Visualization
- Prediction History
- Model Performance Analytics
- Confusion Matrix Visualization
- Interactive Streamlit Dashboard

🛠️ Technologies Used

- Python
- Pandas
- NLTK
- TF-IDF Vectorization
- Scikit-learn
- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)
- Streamlit
- SQLite

 🧠 Machine Learning Algorithms

Three machine learning algorithms were implemented and compared:

| Algorithm | Accuracy |
|---|---:|
| Linear SVM | 99.65% |
| Logistic Regression | 99.17% |
| Multinomial Naive Bayes | 95.27% |

 ⚙️ Project Workflow

1. Dataset Collection
2. Text Preprocessing using NLTK
3. Feature Extraction using TF-IDF
4. Machine Learning Model Training
5. Model Evaluation and Comparison
6. Fake and Real News Prediction
7. Prediction History Storage using SQLite

 📂 Project Structure

```text
TruthLens/
│
├── models/
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── results/
│   ├── confusion_matrix.png
│   └── model_comparison.csv
│
├── app.py
├── database.py
├── preprocess.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

 ▶️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/shrddha2605/TruthLens-Fake-News-Detection.git
```

2. Navigate to the project folder:

```bash
cd TruthLens-Fake-News-Detection
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

 ⚠️ Disclaimer

TruthLens is an educational project designed to demonstrate Natural Language Processing and Machine Learning techniques for news text classification. Its predictions reflect patterns learned from the training dataset and do not independently verify the factual accuracy of news articles.

 👩‍💻 Developer

**Shrddha Somnath Kokare**

B.Tech – Computer Science and Business Systems

