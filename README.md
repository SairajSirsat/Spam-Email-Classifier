# 📧 Spam Email Classification using Machine Learning

This project classifies emails as **Spam** or **Ham** (not spam) using **Machine Learning**. It leverages **TF-IDF** feature extraction and a **Logistic Regression** model to detect spam emails with high accuracy.

---

## 📌 Problem Statement
Email spam detection is one of the most common and important applications of text classification. Spam messages can lead to security risks, phishing, and unwanted clutter. This project builds a simple but effective ML-based spam classifier.

---

## 📂 Dataset
- Dataset: `spam_ham_dataset.csv`
- Labels:
  - `1` → Spam  
  - `0` → Ham (not spam)  

---

## ⚙️ Methodology
1. **Data Preprocessing**
   - Handle missing values
   - Encode labels (`spam → 1`, `ham → 0`)
2. **Feature Extraction**
   - TF-IDF Vectorizer (stopword removal, lowercase normalization)
3. **Model Training**
   - Logistic Regression
4. **Evaluation**
   - Accuracy measured on training and test data
5. **User Input Prediction**
   - Accepts a text input and predicts whether it is spam or ham

---

## 📊 Results
- Logistic Regression achieved strong performance on test data.  
- *(Update this section with your actual accuracy, e.g., 96% accuracy on test set).*

---

## 🚀 Usage
Clone the repo:
```bash
git clone https://github.com/your-username/spam-email-classification.git
cd spam-email-classification
