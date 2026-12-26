import re
from urllib.parse import urlparse

SHORT_LINKS = {"bit.ly", "tinyurl.com", "goo.gl", "is.gd", "ow.ly", "t.co", "cutt.ly"}
BRANDS = {
    "paypal": "paypal.com", "amazon": "amazon.com", "microsoft": "microsoft.com",
    "apple": "apple.com", "google": "google.com", "netflix": "netflix.com",
    "ebay": "ebay.com", "facebook": "facebook.com",
}


def find_links(text):
    return re.findall(r"https?://[^\s<>\"')\]]+", text)


def belongs_to(host, domain):
    return host == domain or host.endswith("." + domain)


def check_links(text):
    """Return a list of warnings about the links in the email."""
    warnings = []
    for link in find_links(text):
        try:
            parts = urlparse(link)
            host = (parts.hostname or "").lower()
        except ValueError:
            warnings.append("a link is broken or hidden")
            continue

        if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host):
            warnings.append(f"link uses numbers instead of a name: {host}")
        if any(belongs_to(host, short) for short in SHORT_LINKS):
            warnings.append(f"short link hides the real address: {host}")
        if "@" in parts.netloc:
            warnings.append("link has @ inside, the real address is after it")
        if host.startswith("xn--") or ".xn--" in host:
            warnings.append(f"link uses look-alike letters: {host}")
        for brand, real_domain in BRANDS.items():
            if brand in host and not belongs_to(host, real_domain):
                warnings.append(f"link pretends to be {brand}: {host}")
    return list(dict.fromkeys(warnings))


def check_sender(sender):
    """Compare the brand in the sender's name with the real address."""
    match = re.search(r"(.*)<[^@]*@([^>]+)>", sender)
    if not match:
        return []
    name, host = match.group(1).lower(), match.group(2).lower().strip()
    return [
        f"sender says {brand}, but the address is {host}"
        for brand, real_domain in BRANDS.items()
        if brand in name and not belongs_to(host, real_domain)
    ]
