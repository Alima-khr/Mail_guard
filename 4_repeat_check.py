"""Repeats the experiments with 5 different random splits to check that the result is stable."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from text_cleaning import clean_text

human = pd.read_csv("data/human_emails.csv")
ai = pd.read_csv("data/ai_emails.csv")
human["clean"] = human["text"].apply(clean_text)
ai["clean"] = ai["text"].apply(clean_text)

rows = []
for seed in range(5):
    human_train, human_test = train_test_split(
        human, test_size=0.2, stratify=human["label"], random_state=seed)
    ai_train, ai_test = train_test_split(
        ai, test_size=0.5, stratify=ai["label"], random_state=seed)
    for amount in [0, 2000]:
        train = pd.concat([human_train, ai_train[:amount]])
        model = make_pipeline(
            TfidfVectorizer(stop_words="english", min_df=3, max_features=20000),
            LogisticRegression(max_iter=1000))
        model.fit(train["clean"], train["label"])
        rows.append({
            "AI emails added": amount,
            "human recall": recall_score(human_test["label"], model.predict(human_test["clean"])),
            "AI recall": recall_score(ai_test["label"], model.predict(ai_test["clean"])),
        })

result = pd.DataFrame(rows).groupby("AI emails added").agg(["mean", "std"])
print(result.round(3))
