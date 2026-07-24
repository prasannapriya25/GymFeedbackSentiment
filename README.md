# 💪 Gym Feedback Sentiment Analyzer

An AI-powered **Sentiment Analysis** web application that analyzes gym member feedback and classifies it as **Positive**, **Negative**, or **Neutral** using **Natural Language Processing (NLP)** and **Machine Learning**.

---

## 📌 Project Overview

The Gym Feedback Sentiment Analyzer helps gym owners understand customer satisfaction by automatically analyzing user reviews. The application uses **TF-IDF Vectorization** and a **Logistic Regression** model to predict the sentiment of gym feedback.

---

## 🚀 Features

* 📝 Enter gym feedback
* 🤖 Predict Positive, Negative, or Neutral sentiment
* 📊 Display confidence score
* ⚡ Real-time prediction
* 🎨 Simple and user-friendly Streamlit interface

---

## 🛠️ Technologies Used

* Python
* Streamlit
* Pandas
* Scikit-learn
* NLTK
* TF-IDF Vectorizer
* Logistic Regression
* Pickle

---

## 📂 Project Structure

```text
GymFeedbackSentiment/
│
├── app.py
├── train_model.py
├── gym_reviews.csv
├── sentiment_model.pkl
├── vectorizer.pkl
├── requirements.txt
└── README.md
```

---

## 📊 Machine Learning Workflow

1. Load the gym review dataset
2. Clean and preprocess the review text
3. Convert text into numerical features using TF-IDF
4. Train a Logistic Regression model
5. Save the trained model and vectorizer
6. Predict the sentiment of new reviews

---

## ▶️ Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/GymFeedbackSentiment.git
```

### Move into the Project Folder

```bash
cd GymFeedbackSentiment
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python train_model.py
```

### Run the Application

```bash
streamlit run app.py
```

---

## 💬 Example Reviews

| Review                                  | Prediction  |
| --------------------------------------- | ----------- |
| The trainers are friendly and helpful.  | 😊 Positive |
| The gym is okay and average.            | 😐 Neutral  |
| Equipment is broken and staff are rude. | 😞 Negative |

---

## 📈 Future Enhancements

* Upload CSV files for batch sentiment analysis
* Interactive charts and dashboards
* Word Cloud visualization
* Multi-language sentiment analysis
* Voice feedback support
* Deep Learning models (LSTM/BERT)

---

## 🎯 Learning Outcomes

* Natural Language Processing (NLP)
* Text Preprocessing
* TF-IDF Feature Extraction
* Sentiment Classification
* Logistic Regression
* Machine Learning Model Deployment
* Streamlit Web Application Development

---

## 👩‍💻 Author

**Prasanna Priya Ravi**

If you found this project useful, consider giving it a ⭐ on GitHub.
