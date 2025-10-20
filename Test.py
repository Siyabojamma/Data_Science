
# Simple text classification pipeline using scikit-learn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

def load_sample(path=None):
    # placeholder: load your CSV from data.gov and map categories
    data = {'text': ['I have a problem with my credit report', 'Debt collectors keep calling me', 'I need a consumer loan', 'Mortgage payment issue'],
            'label': [0,1,2,3]}
    return pd.DataFrame(data)

df = load_sample()
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.25, random_state=42, stratify=df['label'])
pipe = Pipeline([('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2))), ('clf', LogisticRegression(max_iter=200))])
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print(classification_report(y_test, pred))
joblib.dump(pipe, 'consumer_complaint_model.joblib')
print('Model saved as consumer_complaint_model.joblib')
