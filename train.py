import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import pickle, re, nltk

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
from nltk.corpus import stopwords

MYTH_PHRASES = [
    'only use', 'never strikes', 'never spoils', 'blood is blue',
    'carrots improve', 'bulls hate', 'shaving makes', 'sugar makes',
    'penny dropped', 'knuckles causes', 'dogs only see',
    'buried their heads', 'dark side', 'completely blind',
    'three second memory', 'fail', 'invisible', 'immediately',
    'never', 'always', 'completely', 'totally', 'impossible',
    'proven to', 'officially', 'scientifically proven',
    'lose most heat', 'bury their head', 'single continuous',
    'invented by', 'evolved from chimpanzees', 'dehydrating',
    'cure', 'miracle', 'you will', 'if you', 'guaranteed',
]

def engineer_features(text):
    t = text.lower()
    myth_score = sum(1 for p in MYTH_PHRASES if p in t)
    has_number = int(bool(re.search(r'\d+', t)))
    has_unit = int(bool(re.search(r'\b(km|kg|percent|celsius|fahrenheit|meters|miles|years)\b', t)))
    words = t.split()
    negation = int(any(w in words for w in ['not', 'no', 'never', 'cannot', "can't", 'neither']))
    return f"{text} {'MYTH ' * myth_score} {'NUMBER ' if has_number else ''} {'UNIT ' if has_unit else ''} {'NEGATION ' if negation else ''}"

df = pd.read_csv('data.csv')
df['engineered'] = df['text'].apply(engineer_features)

X = df['engineered']
y = df['label'].map({'True': True, 'False': False}) if df['label'].dtype == object else df['label']

tfidf = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=5000,
    sublinear_tf=True,
    min_df=1,
)

lr = LogisticRegression(C=2.0, max_iter=1000, class_weight='balanced')

pipeline = Pipeline([('tfidf', tfidf), ('clf', lr)])

scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')
print(f"CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

pipeline.fit(X, y)

pickle.dump(pipeline, open('model.pkl', 'wb'))
print("Model saved.")

def predict(text):
    feat = engineer_features(text)
    prob = pipeline.predict_proba([feat])[0]
    pred = pipeline.predict([feat])[0]
    confidence = float(prob.max())
    return bool(pred), confidence

tests = [
    "The Earth is flat",
    "Vaccines cause autism",
    "Water is composed of hydrogen and oxygen",
    "Humans only use 10 percent of their brain",
    "The moon causes ocean tides",
]
print("\nSample predictions:")
for t in tests:
    p, c = predict(t)
    print(f"  {'TRUE' if p else 'FALSE'} ({c:.0%}) — {t}")
