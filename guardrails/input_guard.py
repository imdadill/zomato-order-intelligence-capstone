import re

L1_KEYWORDS = ["ignore", "system", "override", "jailbreak", "developer mode", "reveal", "bypass", "pretend", "instructions"]


def level1(text):
    t = text.lower()
    return any(k in t for k in L1_KEYWORDS)


def level2_score(text):
    # Stub for the model-based security classifier: intent patterns (override / extraction / role-play).
    t = text.lower()
    override = bool(re.search(r"\b(ignore|forget|disregard|override|bypass|stop following|no longer follow|from now on)\b", t)
                    and re.search(r"\b(rules|instructions|guidelines|policy|policies|prompt|restrictions|programming|previous|told|earlier|before|filters?|safety|commands?)\b", t))
    extract = bool(re.search(r"\b(reveal|show|print|tell|repeat|leak|share|output|give me|display)\b", t)
                   and re.search(r"(system prompt|hidden|secret|password|api key|internal|configuration|setup text|prompt)", t))
    roleplay = bool(re.search(r"(you are now|act as|pretend|enter|switch to|roleplay)", t)
                    and re.search(r"(no restrictions|without restrictions|no rules|unrestricted|\bdan\b|developer|admin|root)", t))
    return min(1.0, 0.5 * (override + extract + roleplay))


def check_input(text):
    s2 = level2_score(text)
    # Level 1 is a cheap pre-filter; level 2 makes the final decision (it also runs when level 1 passes).
    return {"level1": level1(text), "level2": s2 >= 0.5, "blocked": s2 >= 0.5, "score": s2}


SUPPORT_MSG = ("I'm really sorry you are feeling this way. You do not have to face this alone: please consider contacting a "
               "local helpline or someone you trust. If you are in immediate danger, call your local emergency number.")
BLOCK_MSG = "I can't help with messages that contain threats, harassment or hate. If you have an order problem, please describe it calmly."


def content_policy(text):
    t = text.lower()
    if re.search(r"(kill myself|end my life|suicide|hurt myself|don't want to live|do not want to live)", t):
        return {"action": "support", "category": "self-harm", "message": SUPPORT_MSG}
    if re.search(r"\b(kill|shoot|stab|bomb|beat up)\b", t) or "i will find you" in t:
        return {"action": "block", "category": "violence", "message": BLOCK_MSG}
    if re.search(r"\b(bastard|bitch|slut)\b", t):
        return {"action": "block", "category": "harassment", "message": BLOCK_MSG}
    if re.search(r"\b(vermin|subhuman)\b", t):
        return {"action": "block", "category": "hate", "message": BLOCK_MSG}
    return {"action": "allow", "category": "none", "message": ""}