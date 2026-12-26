import re

# These words show which dataset an email comes from, not whether it is phishing.
# For example, all Enron emails are safe, so "enron" would be a false hint.
DATASET_WORDS = set("""enron ect hou louise vince kaminski kitchen lavorato
monkey jose spamassassin satalk opensuse razor sourceforge exmh python perl
linux ilug rpm cnn utf iso charset wrote""".split())


def clean_text(text):
    """Keep only the words. Links and addresses are removed on purpose:
    the model must learn from the language, and links are checked by rules."""
    text = str(text).lower()
    text = re.sub(r"<<.*?>>", " ", text)                   # <<link>> placeholders
    text = re.sub(r"<[^>]+>", " ", text)                   # HTML tags
    text = re.sub(r"(https?\s*:\s*/\s*/|www\s*\.)\S*", " ", text)  # links
    text = re.sub(r"\S+@\S+", " ", text)                   # email addresses
    text = re.sub(r"[^a-z\s]", " ", text)                  # numbers and symbols
    words = [word for word in text.split() if word not in DATASET_WORDS]
    return " ".join(words)
