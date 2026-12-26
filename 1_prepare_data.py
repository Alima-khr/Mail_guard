"""Creates data/human_emails.csv and data/ai_emails.csv from the original datasets.

Before running, download the original files into the folder "original_data":
  github.com/rokibulroni/Phishing-Email-Dataset  (Nazario, Nigerian_Fraud, SpamAssasin, CEAS_08, Enron)
  github.com/pajola/e-phishGen                   (ephishLLM.json)
"""
import sys

import pandas as pd

from text_cleaning import clean_text

folder = sys.argv[1] if len(sys.argv) > 1 else "original_data"


def prepare(data, source):
    result = pd.DataFrame()
    result["text"] = data["subject"].fillna("") + "\n" + data["body"].fillna("")
    result["label"] = data["label"]  # 1 = phishing, 0 = safe
    result["source"] = source
    return result


def remove_copies(data):
    """Remove very short emails and emails that start with the same words."""
    start = data["text"].apply(lambda text: " ".join(clean_text(text).split()[:25]))
    long_enough = start.str.split().str.len() >= 10
    return data[long_enough & ~start.duplicated()]


# 1. Emails written by people
phishing = []
for name in ["Nazario", "Nigerian_Fraud"]:
    data = pd.read_csv(f"{folder}/{name}.csv")
    phishing.append(prepare(data[data["label"] == 1], name))
phishing = remove_copies(pd.concat(phishing))

# Label 1 in these files is mostly advertising spam, so we take only safe emails
safe = []
for name in ["SpamAssasin", "CEAS_08", "Enron"]:
    data = pd.read_csv(f"{folder}/{name}.csv")
    part = remove_copies(prepare(data[data["label"] == 0], name))
    safe.append(part.sample(len(phishing) // 3, random_state=42))

human = pd.concat([phishing] + safe).sample(frac=1, random_state=42)
human["text"] = human["text"].str.slice(0, 5000)
human.to_csv("data/human_emails.csv", index=False)
print("Human emails:")
print(human.groupby(["label", "source"]).size())

# 2. Emails written by AI (GPT-4o-mini), English only
ai = pd.read_json(f"{folder}/ephishLLM.json")
ai = ai[ai["Language"] == "en"]
ai = ai.rename(columns={"Subject": "subject", "Body": "body", "type": "label"})
ai = remove_copies(prepare(ai, "E-PhishLLM")).sample(frac=1, random_state=42)
ai.to_csv("data/ai_emails.csv", index=False)
print("\nAI emails:")
print(ai.groupby("label").size())
