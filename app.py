import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample data (same as before)
data = {
    'message': [
        'Win money now', 'Hello friend how are you',
        'Free offer just for you', 'Let’s meet tomorrow',
        'Claim your prize now', 'Good morning'
    ],
    'label': ['spam', 'normal', 'spam', 'normal', 'spam', 'normal']
}

df = pd.DataFrame(data)

# Vectorizer + Model
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['message'])
y = df['label']

model = MultinomialNB()
model.fit(X, y)

# UI
st.title("Spam Classifier")

msg = st.text_input("Enter message")

if st.button("Predict"):
    vec = vectorizer.transform([msg])
    result = model.predict(vec)
    st.write(result[0])