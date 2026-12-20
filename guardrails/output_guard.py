import re

ALLOWED_DOMAINS = {"zomato.com", "support.zomato.com"}
_URL = re.compile(r"(?:https?://|www\.)[^\s)\]>,]+", re.I)


def _domain(u):
    u = re.sub(r"^https?://", "", u, flags=re.I)
    d = u.split("/")[0].split("?")[0].split(":")[0].lower()
    return d[4:] if d.startswith("www.") else d


def _allowed(d):
    return any(d == a or d.endswith("." + a) for a in ALLOWED_DOMAINS)


def mask_output(text):
    def link(m):
        return m.group(0) if _allowed(_domain(m.group(0))) else "[link removed]"
    out = _URL.sub(link, text)
    out = re.sub(r"\b(?:\d[ -]?){15}\d\b", "[card number]", out)
    out = re.sub(r"(?<!\d)(?:\+91[\s-]?)?\d{10}(?!\d)", "[phone number]", out)
    out = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]", out)
    return out