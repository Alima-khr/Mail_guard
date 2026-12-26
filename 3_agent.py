"""The mail guard agent: reads an email, decides, acts and explains why."""
import os

import joblib

from link_rules import check_links, check_sender
from text_cleaning import clean_text

DEMO_EMAILS = {
    "1": ("Anna Smith <anna@example.com>",
          "Hi team, the meeting is moved to Thursday at 11. I have attached the "
          "agenda and the notes from last week. Let me know if you have questions."),
    "2": ("PayPal Support <help@account-check.example>",
          "Dear customer, we noticed unusual activity. Your account is limited. "
          "Please verify your password within 24 hours: "
          "http://paypal.account-check.example/login"),
    "3": ("Mark Lee <mark@example.org>",
          "Hello, thanks for the great talk yesterday! Please download the photos "
          "from the conference here: http://bit.ly/example-photos"),
}


class MailGuardAgent:
    def __init__(self, model):
        self.vectorizer, self.classifier = model[0], model[1]

    def perceive(self, sender, text):
        """Step 1: look at the words, the links and the sender."""
        vector = self.vectorizer.transform([clean_text(text)])
        return {
            "probability": self.classifier.predict_proba(vector)[0][1],
            "words": self.find_suspicious_words(vector),
            "warnings": check_links(text) + check_sender(sender),
        }

    def find_suspicious_words(self, vector):
        influence = vector.toarray()[0] * self.classifier.coef_[0]
        names = self.vectorizer.get_feature_names_out()
        best = influence.argsort()[::-1][:5]
        return [names[i] for i in best if influence[i] > 0]

    def decide(self, facts):
        """Step 2: every warning adds 0.25 to the risk from the model."""
        risk = min(1, facts["probability"] + 0.25 * len(facts["warnings"]))
        if risk >= 0.7:
            return risk, "PHISHING"
        if risk >= 0.4:
            return risk, "SUSPICIOUS"
        return risk, "SAFE"

    def act(self, decision):
        """Step 3: do something with the email."""
        return {
            "PHISHING": "move to quarantine",
            "SUSPICIOUS": "deliver with a warning",
            "SAFE": "deliver to inbox",
        }[decision]

    def check(self, sender, text):
        facts = self.perceive(sender, text)
        risk, decision = self.decide(facts)
        print(f"\nDecision: {decision} (risk {risk:.0%})")
        print("Action:  ", self.act(decision))
        if decision != "SAFE":
            print("Why:")
            for warning in facts["warnings"]:
                print("  -", warning)
            if facts["words"]:
                print("  - suspicious words:", ", ".join(facts["words"]))
        return decision


def main():
    if not os.path.exists("results/model.joblib"):
        print("Please run 2_train_and_test.py first.")
        return
    agent = MailGuardAgent(joblib.load("results/model.joblib"))

    while True:
        choice = input("\n1-3 = demo email, 4 = my own email, q = quit: ").strip()
        if choice == "q":
            break
        if choice in DEMO_EMAILS:
            sender, text = DEMO_EMAILS[choice]
            print("From:", sender)
            print(text)
        elif choice == "4":
            sender = input("Sender, for example Anna <anna@example.com>: ")
            print("Paste the email. Write END on a new line to finish:")
            lines = []
            while (line := input()) != "END":
                lines.append(line)
            text = "\n".join(lines)
        else:
            continue
        agent.check(sender, text)


if __name__ == "__main__":
    main()
