import numpy as np
import pandas as pd

train_df = pd.read_csv("G:/NLP_P/Twitter_Project_NLP/data/twitter_training.csv")
validation_df = pd.read_csv("G:/NLP_P/Twitter_Project_NLP/data/twitter_validation.csv")

print(train_df.shape)
print(validation_df.shape)

train_df.head()

train_df.columns = ["id", "entity", "sentiment", "text"]
validation_df.columns = ["id", "entity", "sentiment", "text"]

train_df.head()

print(train_df.isnull().shape)

print(train_df["sentiment"].value_counts())

train_df["text_length"] = train_df["text"].apply(lambda x:len(str(x)))
print(train_df["text_length"].describe())

print(train_df.head())
print(train_df.columns)

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
stop_words = set(stopwords.words('english'))
nltk.download("wordnet")
nltk.download("omw-1.4")

stopwords = set (stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower() 
    # Make text into lowercase
    text = re.sub(r"\s+|www\s", " ", text)
    # Remove links
    text = re.sub(r"@\w+", " ", text)
    # Remove names
    text = re.sub(r"#", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ".join([word for word in text.split() if word not in stop_words])

    text = " ".join([lemmatizer.lemmatize(word)
                    for word in text.split()])
    return text

train_df["clean_text"] = train_df["text"].apply(clean_text)
print(train_df[["text", "clean_text"]].head())

import matplotlib.pyplot as plt

train_df["clean_length"] = train_df["clean_text"].apply(len)

plt.hist(train_df["clean_length"], bins=50)
plt.title("Clean Text Length Distribution")
plt.xlabel("Length")
plt.ylabel("Frequency")
plt.show()

# train_df["sentiment"].value_counts().plot(kind="bar")
# plt.title("Sentiment Distribution")
# plt.show()

from collections import Counter

words = " ".join(train_df["clean_text"]).split()
counter = Counter(words)

print(counter.most_common(25))


from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer (
    max_features = 5000,
    ngram_range = (1,2)
)
X = tfidf.fit_transform(train_df["clean_text"])
Y = train_df["sentiment"]
print("TFIDF shape: ", X.shape)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size= 0.2, random_state= 42)

model = LogisticRegression(max_iter= 1000)
model.fit(X_train, Y_train)

Y_prediction = model.predict(X_test)
print("Accuracy:" ,accuracy_score(Y_test, Y_prediction))

#Naive Bayas
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Model creating
nb_model = MultinomialNB()

# Train the model
nb_model.fit(X_train, Y_train)

# Prediction of model
nb_pred = nb_model.predict(X_test)


print("Naive Bayes Accuracy:", accuracy_score(Y_test, nb_pred))
print("\nClassification Report:\n", classification_report(Y_test, nb_pred))


from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("----- Logistic Regression -----")
lr_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, lr_pred))
print(classification_report(Y_test, lr_pred))
print(confusion_matrix(Y_test, lr_pred))

print("\n----- Naive Bayes -----")
nb_pred = nb_model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, nb_pred))
print(classification_report(Y_test, nb_pred))
print(confusion_matrix(Y_test, nb_pred))

import joblib
joblib.dump(model, "../model/sentiment_model.pkl")
joblib.dump(tfidf, "../model/tfidf_vectorizer.pkl")
print("\nModel and vectorizer saved successfully!")




import joblib

joblib.dump(model, "../model/sentiment_model.pkl")
joblib.dump(tfidf, "../model/tfidf_vectorizer.pkl")
print("Model saved successfully!")

import joblib

joblib.dump(model, "../model/sentiment_model.pkl")
joblib.dump(tfidf, "../model/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")







