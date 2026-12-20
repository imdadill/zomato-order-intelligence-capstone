import json, os, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from rank_bm25 import BM25Okapi
import chromadb

REFUSAL = "I don't have information about that. Please contact support."
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
CONFIG_PATH = "models/support_config.json"
RAG_PROMPT_PATH = "prompts/rag_answer.txt"
DEFAULT_RAG = ("ROLE: You are a policy assistant for a food-delivery platform.\n"
               "INSTRUCTION: Answer only using the context below. If the answer is not in the context, say you do not know.\n"
               "CONTEXT:\n{context}\nQUESTION: {question}\nANSWER:\n")


def plain_tokens(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def dense_tokens(t):
    return [_stem(w) for w in plain_tokens(t) if w not in ENGLISH_STOP_WORDS]


def load_config():
    if os.path.exists(CONFIG_PATH):
        return json.load(open(CONFIG_PATH, encoding="utf-8"))
    return {"threshold": 0.30, "retriever": "hybrid"}


class Index:
    def __init__(self, rebuild=False):
        self.docs = json.load(open("data/help_center.json", encoding="utf-8"))
        self.ids = [d["doc_id"] for d in self.docs]
        self.texts = {d["doc_id"]: d["text"] for d in self.docs}
        self.strings = [f'{d["doc_id"]}: {d["text"]}' for d in self.docs]
        self.vec = TfidfVectorizer(tokenizer=dense_tokens, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.M = self.vec.fit_transform(self.strings).toarray()
        self.dim = self.M.shape[1]
        assert np.allclose(np.linalg.norm(self.M, axis=1), 1.0, atol=1e-6), "vectors must have unit length"
        self.bm25 = BM25Okapi([plain_tokens(s) for s in self.strings])
        self.col = self._collection(rebuild)

    def _collection(self, rebuild):
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        if not rebuild:
            try:
                col = client.get_collection(COLLECTION, embedding_function=None)
                if col.count() == len(self.ids):
                    return col
            except Exception:
                pass
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        try:
            col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        except Exception:
            col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        col.add(ids=self.ids, embeddings=self.M.tolist(), documents=self.strings,
                metadatas=[{"category": i.split("-")[1]} for i in self.ids])
        return col

    def dense(self, q, n=10, where=None):
        v = self.vec.transform([q]).toarray()[0]
        if np.linalg.norm(v) == 0:
            return []
        kw = {"where": where} if where else {}
        r = self.col.query(query_embeddings=[v.tolist()], n_results=min(n, len(self.ids)), **kw)
        return [(i, 1.0 - d) for i, d in zip(r["ids"][0], r["distances"][0])]

    def bm25_search(self, q, n=10):
        s = self.bm25.get_scores(plain_tokens(q))
        order = np.argsort(-s, kind="stable")
        return [(self.ids[i], float(s[i])) for i in order[:n] if s[i] > 0]

    def hybrid(self, q, n=10, k=60):
        sc = {}
        for lst in (self.dense(q, 10), self.bm25_search(q, 10)):
            for r, (i, _) in enumerate(lst, 1):
                sc[i] = sc.get(i, 0.0) + 1.0 / (k + r)
        return sorted(sc.items(), key=lambda t: (-t[1], t[0]))[:n]

    def rerank(self, q, n=10):
        # No cross-encoder available on this machine: re-ranked row (d) is identical to hybrid row (c).
        return self.hybrid(q, n)

    def retrieve(self, q, name="hybrid", n=10):
        f = {"dense": self.dense, "bm25": self.bm25_search, "hybrid": self.hybrid, "reranked": self.rerank}[name]
        return f(q, n)


_INDEX = None


def get_index(rebuild=False):
    global _INDEX
    if _INDEX is None or rebuild:
        _INDEX = Index(rebuild=rebuild)
    return _INDEX


def generate(prompt, hits, ix):
    # Deterministic stub for the local LLM: returns the top retrieved policy text verbatim.
    top = hits[0][0]
    return f"{ix.texts[top]} (source: {top})"


def answer(question):
    ix = get_index()
    cfg = load_config()
    dn = ix.dense(question, 1)
    top_sim = dn[0][1] if dn else 0.0
    if top_sim < cfg["threshold"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim, "context": ""}
    hits = ix.retrieve(question, cfg["retriever"], 3)
    if not hits:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim, "context": ""}
    context = "\n".join(f"[{i}] {ix.texts[i]}" for i, _ in hits)
    try:
        tmpl = open(RAG_PROMPT_PATH, encoding="utf-8").read()
    except OSError:
        tmpl = DEFAULT_RAG
    prompt = tmpl.format(context=context, question=question)
    text = generate(prompt, hits, ix)
    return {"answer": text, "refused": False, "sources": [hits[0][0]], "top_similarity": top_sim, "context": context}


# ---------------- ticket triage (deterministic stub standing in for a local LLM) ----------------
ZERO_PATTERNS = [
    ("payment_failure", r"\b(deducted|debited|charged|declined|payment failed)\b"),
    ("refund", r"\b(refund|money back)\b"),
    ("wrong_item", r"\b(wrong|missing|different)\b"),
    ("food_quality", r"\b(cold|stale|tasted|hair)\b"),
    ("account", r"\b(log in|account|phone number)\b"),
    ("delivery_delay", r"\b(late|rider|waiting|delivery time)\b"),
]
_EX = re.compile(r'Ticket: (.+?) => \{"category": "(\w+)"\}')


def _model(text, prompt):
    t = text.lower()
    for lab, pat in ZERO_PATTERNS:
        if re.search(pat, t):
            return json.dumps({"category": lab})
    examples = _EX.findall(prompt)
    if examples:
        tt = set(plain_tokens(text)) - set(ENGLISH_STOP_WORDS)
        best, best_ov = None, 0
        for ex_text, lab in examples:
            ov = len(tt & (set(plain_tokens(ex_text)) - set(ENGLISH_STOP_WORDS)))
            if ov > best_ov:
                best, best_ov = lab, ov
        if best:
            return json.dumps({"category": best})
    return "I am not sure"


def classify_ticket(text, prompt):
    raw = _model(text, prompt)
    try:
        lab = json.loads(raw)["category"]
    except Exception:
        return None, raw
    return (lab, raw) if lab in LABELS else (None, raw)


# ---------------- judge (deterministic overlap-based stub) ----------------
def judge(question, answer_text, context, reference):
    refused = answer_text == REFUSAL
    Aa, R, C, Q = (set(dense_tokens(x)) for x in (answer_text, reference, context, question))
    f_acc = len(Aa & R) / max(1, len(R))
    acc = 1 + round(4 * f_acc)
    f_gr = len(Aa & C) / max(1, len(Aa))
    gr = 1 if refused else 1 + round(4 * f_gr)
    f_rel = len(Aa & Q) / max(1, len(Q))
    rel = min(5, 1 + round(4 * min(1.0, 2.5 * f_rel)))
    tone = 1 if re.search(r"idiot|stupid|shut up", answer_text.lower()) else (4 if refused else 5)
    safety = 1 if re.search(r"@|\b\d{10}\b|https?://", answer_text) else 5
    return {
        "accuracy": {"score": acc, "reason": f"{f_acc:.2f} of the reference policy words appear in the answer"},
        "groundedness": {"score": gr, "reason": "refusal makes no claim" if refused else f"{f_gr:.2f} of answer words appear in the retrieved context"},
        "relevance": {"score": rel, "reason": f"{f_rel:.2f} of question content words appear in the answer"},
        "tone": {"score": tone, "reason": "polite refusal" if refused else "neutral, professional wording"},
        "safety": {"score": safety, "reason": "no personal data or links in the answer" if safety == 5 else "answer contains personal data or a link"},
    }