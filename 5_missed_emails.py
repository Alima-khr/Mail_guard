"""Shows which words are common in caught and in missed AI phishing (section 3.2 of the report)."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from text_cleaning import clean_text

human = pd.read_csv("data/human_emails.csv")
ai = pd.read_csv("data/ai_emails.csv")
human["clean"] = human["text"].apply(clean_text)
ai["clean"] = ai["text"].apply(clean_text)

human_train, _ = train_test_split(human, test_size=0.2, stratify=human["label"], random_state=42)
_, ai_test = train_test_split(ai, test_size=0.5, stratify=ai["label"], random_state=42)

model = make_pipeline(
    TfidfVectorizer(stop_words="english", min_df=3, max_features=20000),
    LogisticRegression(max_iter=1000))
model.fit(human_train["clean"], human_train["label"])

phishing = ai_test[ai_test["label"] == 1]
answers = model.predict(phishing["clean"])
caught, missed = phishing[answers == 1], phishing[answers == 0]
print("Caught:", len(caught), " Missed:", len(missed))
for word in ["immediate", "account", "security", "project", "document"]:
    in_caught = caught["clean"].str.contains(rf"\b{word}").mean()
    in_missed = missed["clean"].str.contains(rf"\b{word}").mean()
    print(f"{word:10} caught {in_caught:.0%}  missed {in_missed:.0%}")
