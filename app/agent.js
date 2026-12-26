// The Mail Guard agent in JavaScript. It follows the Python files
// text_cleaning.py, link_rules.py and 3_agent.py step by step.
// The weights in model.json come from the model trained in Python.

const SHORT_LINKS = ["bit.ly", "tinyurl.com", "goo.gl", "is.gd", "ow.ly", "t.co", "cutt.ly"];
const BRANDS = {
  paypal: "paypal.com", amazon: "amazon.com", microsoft: "microsoft.com",
  apple: "apple.com", google: "google.com", netflix: "netflix.com",
  ebay: "ebay.com", facebook: "facebook.com",
};

function cleanText(text, skipWords) {
  return text.toLowerCase()
    .replace(/<<.*?>>/g, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/(https?\s*:\s*\/\s*\/|www\s*\.)\S*/g, " ")
    .replace(/\S+@\S+/g, " ")
    .replace(/[^a-z\s]/g, " ")
    .split(/\s+/)
    .filter((word) => word && !skipWords.has(word));
}

function prepareModel(raw) {
  const index = new Map(raw.w.split(" ").map((word, i) => [word, i]));
  return { index, idf: raw.i, weights: raw.c, bias: raw.b };
}

// TF-IDF + Logistic Regression
function readWords(words, model) {
  const counts = new Map();
  for (const word of words) {
    if (word.length > 1 && model.index.has(word)) counts.set(word, (counts.get(word) || 0) + 1);
  }
  let length = 0;
  const values = [];
  for (const [word, count] of counts) {
    const i = model.index.get(word);
    const value = count * model.idf[i];
    length += value * value;
    values.push([word, value, model.weights[i]]);
  }
  length = Math.sqrt(length) || 1;
  const influence = values.map(([word, value, weight]) => [word, (value / length) * weight]);
  const sum = influence.reduce((total, item) => total + item[1], model.bias);
  const suspicious = influence.filter((item) => item[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 5);
  return { probability: 1 / (1 + Math.exp(-sum)), words: suspicious.map((item) => item[0]) };
}

function belongsTo(host, domain) {
  return host === domain || host.endsWith("." + domain);
}

function checkLinks(text) {
  const warnings = [];
  for (const link of text.match(/https?:\/\/[^\s<>"')\]]+/g) || []) {
    const place = link.replace(/^https?:\/\//, "").split(/[/?#]/)[0];
    const host = place.split("@").pop().split(":")[0].toLowerCase();
    if (/^\d+\.\d+\.\d+\.\d+$/.test(host)) warnings.push(`link uses numbers instead of a name: ${host}`);
    if (SHORT_LINKS.some((short) => belongsTo(host, short))) warnings.push(`short link hides the real address: ${host}`);
    if (place.includes("@")) warnings.push("link has @ inside, the real address is after it");
    if (host.startsWith("xn--") || host.includes(".xn--")) warnings.push(`link uses look-alike letters: ${host}`);
    for (const [brand, domain] of Object.entries(BRANDS)) {
      if (host.includes(brand) && !belongsTo(host, domain)) warnings.push(`link pretends to be ${brand}: ${host}`);
    }
  }
  return [...new Set(warnings)];
}

function checkSender(sender) {
  const match = sender.match(/(.*)<[^@]*@([^>]+)>/);
  if (!match) return [];
  const name = match[1].toLowerCase();
  const host = match[2].toLowerCase().trim();
  return Object.entries(BRANDS)
    .filter(([brand, domain]) => name.includes(brand) && !belongsTo(host, domain))
    .map(([brand]) => `sender says ${brand}, but the address is ${host}`);
}

function checkEmail(sender, text, models) {
  const words = cleanText(text, models.skip);
  const now = readWords(words, models.now);
  const before = readWords(words, models.before);
  const warnings = [...checkLinks(text), ...checkSender(sender)];
  const risk = Math.min(1, now.probability + 0.25 * warnings.length);
  const decision = risk >= 0.7 ? "PHISHING" : risk >= 0.4 ? "SUSPICIOUS" : "SAFE";
  return { decision, risk, warnings, words: now.words, now: now.probability, before: before.probability };
}

if (typeof module !== "undefined") module.exports = { prepareModel, checkEmail };
