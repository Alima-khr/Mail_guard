# Mail Guard

An agent that finds phishing emails, chooses an action and explains its decision.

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

**2. Get the emails written by humans.** They are messages of real people, so they are not stored in this repository. Create a folder `original_data` and put these files in it:

- `Nazario.csv`, `Nigerian_Fraud.csv`, `SpamAssasin.csv`, `CEAS_08.csv`, `Enron.csv` from [Phishing-Email-Dataset](https://github.com/rokibulroni/Phishing-Email-Dataset)
- `ephishLLM.json` from [e-phishGen](https://github.com/pajola/e-phishGen)

Then run:

```
python 1_prepare_data.py
```

**3. Train the model and start the agent**

```
python 2_train_and_test.py
python 3_agent.py
```

Training takes about 20 seconds. The web app below works without steps 1-3.

### Web app

The `app` folder has the same agent as a web page. Paste a whole email: the app finds the sender itself and shows the answer at once.

```
cd app
python -m http.server
```

Then open http://localhost:8000 in a browser. The model was trained in Python, and the page uses its weights.

## Files

| File | What it does |
|---|---|
| `text_cleaning.py` | cleans the text of an email |
| `1_prepare_data.py` | builds the data files from the original datasets |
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

- **Emails by humans** (not included): Nazario, Nigerian Fraud, SpamAssassin, CEAS 2008 and Enron, from [Phishing-Email-Dataset](https://github.com/rokibulroni/Phishing-Email-Dataset), CC BY-SA 4.0. The script selects emails, removes copies and shortens long ones.
- **Emails by AI** (`data/ai_emails.csv`): E-PhishLLM from [e-phishGen](https://github.com/pajola/e-phishGen) (Pajola et al., 2025), CC BY 4.0. Only English emails, without copies.

## Author

Alima Omarova, Khazar University, 2026
