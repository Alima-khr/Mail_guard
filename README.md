# Mail Guard

An agent that finds phishing emails, chooses an action and explains its decision.

## Open the app

**Open using this link: https://alima-khr.github.io/Mail_guard/app/**

1. Open the link. Nothing needs to be installed.
2. Copy one email from [Demo_emails.txt](app/Demo_emails.txt), from the word "From" to the end, or use your own English email.
3. Paste it into the Email box. The app shows Safe, Suspicious or Phishing, the risk and the reasons.
4. Press Clear before the next email.

## About the project

**Research question:** can a detector that learned only from phishing written by people catch phishing written by AI?

**Answer:** only partly. It caught 96.5% of phishing by humans but 62.9% of phishing by AI. After 2,000 AI emails were added to the training data, it caught 93.5%.

![How the agent works](results/agent_diagram.png)

## Results

| Training data (Logistic Regression) | Phishing by humans caught | Phishing by AI caught |
|---|---|---|
| Emails by humans only | 96.5% | 62.9% |
| + 2,000 AI emails | 96.8% | 93.5% |

![Recall after adding AI emails](results/retraining.png)

## How to run

**1. Install the libraries**

```
pip install -r requirements.txt
```

**2. Train the model and start the agent**

```
python 2_train_and_test.py
python 3_agent.py
```

Training takes about 20 seconds. The web app below works without these steps.

### Web app

The `app` folder has the same agent as a web page. Paste a whole email: the app finds the sender itself and shows the answer at once.

Online: https://alima-khr.github.io/Mail_guard/app/

To run it on your own computer:

```
cd app
python -m http.server
```

Then open http://localhost:8000 in a browser. The model was trained in Python, and the page uses its weights.

## Files

| File | What it does |
|---|---|
| `text_cleaning.py` | cleans the text of an email |
| `1_prepare_data.py` | builds the data files from the original datasets (optional, the result is in `data`) |
| `2_train_and_test.py` | trains the models, runs three experiments, saves charts |
| `link_rules.py` | rules for links and senders |
| `3_agent.py` | the agent in the terminal |
| `4_repeat_check.py` | repeats the experiments with 5 random splits |
| `5_missed_emails.py` | compares the words in caught and missed AI phishing |
| `app/` | the web app |

## Limitations

- All AI emails come from one model, GPT-4o-mini.
- The human emails are old, and safe and phishing emails come from different collections, so the score of about 97% is probably too optimistic.
- Most emails in the datasets lost their links, so the link rules were not tested enough.
- It works only with English text and is not connected to a real mailbox.

## Data

- **Emails by humans** (`data/human_emails.csv`): Nazario, Nigerian Fraud, SpamAssassin, CEAS 2008 and Enron, from [Phishing-Email-Dataset](https://github.com/rokibulroni/Phishing-Email-Dataset), CC BY-SA 4.0. Emails were selected, cleaned of copies and shortened.
- **Emails by AI** (`data/ai_emails.csv`): E-PhishLLM from [e-phishGen](https://github.com/pajola/e-phishGen) (Pajola et al., 2025), CC BY 4.0. Only English emails, without copies.

## Author

Alima Omarova, Khazar University, 2026
