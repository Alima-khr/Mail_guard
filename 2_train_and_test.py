"""Trains the models, runs three experiments and saves tables, charts and the model."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from text_cleaning import clean_text

BLUE, RED, GREEN = "#2563EB", "#DC2626", "#059669"


def new_model(classifier):
    vectorizer = TfidfVectorizer(stop_words="english", min_df=3, max_features=20000)
    return make_pipeline(vectorizer, classifier)


def measure(model, data):
    answers = model.predict(data["clean"])
    real = data["label"]
    return {
        "accuracy": accuracy_score(real, answers),
        "precision": precision_score(real, answers),
        "recall": recall_score(real, answers),
        "f1": f1_score(real, answers),
        "false_alarms": answers[real == 0].mean(),
    }


# 1. Load and split the data
human = pd.read_csv("data/human_emails.csv")
ai = pd.read_csv("data/ai_emails.csv")
human["clean"] = human["text"].apply(clean_text)
ai["clean"] = ai["text"].apply(clean_text)

human_train, human_test = train_test_split(
    human, test_size=0.2, stratify=human["label"], random_state=42
)
ai_train, ai_test = train_test_split(
    ai, test_size=0.5, stratify=ai["label"], random_state=42
)
print("Human emails: train", len(human_train), "test", len(human_test))
print("AI emails:    train", len(ai_train), "test", len(ai_test))

# 2. Experiments 1 and 2: train on human emails, test on human and on AI emails
models = {
    "Naive Bayes": new_model(MultinomialNB()),
    "Logistic Regression": new_model(LogisticRegression(max_iter=1000)),
}
rows = []
for name, model in models.items():
    model.fit(human_train["clean"], human_train["label"])
    for test_name, test in [("human", human_test), ("AI", ai_test)]:
        rows.append({"model": name, "test emails": test_name, **measure(model, test)})
table = pd.DataFrame(rows)
print("\nExperiments 1 and 2 (trained on human emails only)")
print(table.round(3).to_string(index=False))
table.round(4).to_csv("results/experiments_1_2.csv", index=False)

# 3. Experiment 3: add some AI emails to the training data
rows = []
for amount in [0, 50, 100, 250, 500, 1000, 2000]:
    train = pd.concat([human_train, ai_train[:amount]])
    model = new_model(LogisticRegression(max_iter=1000))
    model.fit(train["clean"], train["label"])
    on_human, on_ai = measure(model, human_test), measure(model, ai_test)
    rows.append({
        "AI emails added": amount,
        "human recall": on_human["recall"],
        "human false alarms": on_human["false_alarms"],
        "AI recall": on_ai["recall"],
        "AI false alarms": on_ai["false_alarms"],
        "AI f1": on_ai["f1"],
    })
final_model = model  # the last model has seen 2000 AI emails
table3 = pd.DataFrame(rows)
print("\nExperiment 3 (Logistic Regression)")
print(table3.round(3).to_string(index=False))
table3.round(4).to_csv("results/experiment_3.csv", index=False)

# 4. The most important words
base = models["Logistic Regression"]
for title, model in [("human emails only", base), ("human + 2000 AI emails", final_model)]:
    words = model[0].get_feature_names_out()
    order = model[1].coef_[0].argsort()
    print(f"\nTop phishing words ({title}):", ", ".join(words[order[-12:][::-1]]))
    print(f"Top safe words ({title}):", ", ".join(words[order[:12]]))

# 5. Charts
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

recalls = table.pivot(index="model", columns="test emails", values="recall") * 100
fig, ax = plt.subplots(figsize=(8, 5))
for i, name in enumerate(models):
    for shift, kind, color in [(-0.2, "human", BLUE), (0.2, "AI", RED)]:
        value = recalls.loc[name, kind]
        ax.bar(i + shift, value, 0.38, color=color, label=f"Phishing by {kind}" if i == 0 else None)
        ax.text(i + shift, value + 1.5, f"{value:.0f}%", ha="center", fontweight="bold")
ax.set_xticks(range(len(models)), list(models))
ax.set_ylabel("Phishing emails caught, %")
ax.set_ylim(0, 125)
ax.legend(loc="upper center", ncol=2, frameon=False)
plt.tight_layout()
plt.savefig("results/human_vs_ai.png", dpi=160)
plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(table3["AI emails added"], table3["human recall"] * 100, "o-", color=BLUE, lw=3, label="Phishing by human")
ax.plot(table3["AI emails added"], table3["AI recall"] * 100, "o-", color=RED, lw=3, label="Phishing by AI")
ax.set_xlabel("AI emails added to the training data")
ax.set_ylabel("Phishing emails caught, %")
ax.set_ylim(50, 102)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig("results/retraining.png", dpi=160)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, test, title in [(axes[0], human_test, "Emails by human"), (axes[1], ai_test, "Emails by AI")]:
    ConfusionMatrixDisplay.from_predictions(
        test["label"], base.predict(test["clean"]),
        display_labels=["Safe", "Phishing"], cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(title)
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=160)
plt.close()

words = base[0].get_feature_names_out()
weights = base[1].coef_[0]
order = weights.argsort()
chosen = list(order[:10]) + list(order[-10:])
plt.figure(figsize=(8, 7))
plt.barh([words[i] for i in chosen], weights[chosen],
         color=[GREEN if weights[i] < 0 else RED for i in chosen])
plt.xlabel("Weight (left = safe, right = phishing)")
plt.tight_layout()
plt.savefig("results/top_words.png", dpi=160)
plt.close()

# 6. Save the final model for the agent
joblib.dump(final_model, "results/model.joblib")
human_test.drop(columns="clean").to_csv("results/human_test.csv", index=False)
print("\nSaved the charts and the model in the folder 'results'")
