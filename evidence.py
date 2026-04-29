import re
import wikipedia
from dataclasses import dataclass, field
from typing import Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import util 
from transformers import pipeline
import spacy

_nlp = None


wikipedia.set_lang("en")

def _load_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

_nli = None

def _load_nli():
    global _nli
    if _nli is None:
        _nli = pipeline(
            "text-classification",
            model="facebook/bart-large-mnli"
        )
    return _nli

# -----------------------------
# Existing signal lists 
# -----------------------------
SUPPORT_SIGNALS = [
    'is currently', 'serves as', 'was elected', 'took office',
    'assumed office', 'inaugurated', 'appointed', 'won the election',
    'became president', 'confirmed by', 'evidence shows',
    'research indicates', 'studies show', 'scientists have found',
    'is well established', 'scientific consensus', 'has been proven',
    'has been demonstrated', 'has been confirmed',
]

MYTH_SIGNALS = [
    'myth', 'misconception', 'false', 'incorrect', 'not true',
    'debunked', 'fabricated', 'pseudoscience', 'urban legend',
    'erroneously', 'mistakenly', 'contrary to popular belief',
    'no evidence', 'has been disproven', 'is untrue', 'is a myth',
    'despite the belief', 'is not', 'are not', 'was not', 'were not',
    'does not', 'did not', 'cannot', 'impossible',
]

# -----------------------------
# Data class 
# -----------------------------
@dataclass
class EvidenceResult:
    query: str
    summary: str
    url: str
    found: bool
    supporting_sentences: list = field(default_factory=list)
    contradicting_sentences: list = field(default_factory=list)
    web_snippets: list = field(default_factory=list)


# -----------------------------
# Helper functions 
# -----------------------------
def extract_triplet(claim):
    nlp = _load_nlp()
    doc = nlp(claim)

    subject = None
    relation = None
    obj = None

    for token in doc:
        if token.dep_ == "nsubj":
            subject = token.text
        elif token.dep_ == "ROOT":
            relation = token.lemma_
        elif token.dep_ in ("dobj", "attr", "pobj"):
            obj = token.text

    return subject, relation, obj

def _extract_keywords(claim):
    stop = {
        'a','an','the','is','are','was','were','be','been','being',
        'have','has','had','do','does','did','will','would','shall',
        'should','may','might','can','could','not','no','nor',
        'and','or','but','in','on','at','to','for','of','with','by',
        'this','that','these','those','it','its',
    }
    words = re.findall(r'\b[a-zA-Z]{3,}\b', claim.lower())
    return [w for w in words if w not in stop]


def _relevance_score(sentence, claim_words):
    s_words = set(re.findall(r'\b[a-z]{3,}\b', sentence.lower()))
    return len(claim_words & s_words)


def _analyze_sentences(sentences, claim_words):
    supporting, contradicting = [], []
    for s in sentences:
        sl = s.lower()
        support_hits = sum(1 for sig in SUPPORT_SIGNALS if sig in sl)
        myth_hits = sum(1 for sig in MYTH_SIGNALS if sig in sl)
        if _relevance_score(s, claim_words) == 0:
            continue
        if myth_hits > support_hits:
            contradicting.append(s)
        elif support_hits > 0:
            supporting.append(s)
    return supporting, contradicting


# -----------------------------
# NEW: Semantic model loader
# -----------------------------
_embedder = None

def _load_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedder


# -----------------------------
# FINAL upgraded function
# -----------------------------
def fetch_evidence(claim, max_sentences=5):
    model = _load_embedder()
    keywords = _extract_keywords(claim)

    try:
        # --- Wikipedia search ---
        search_results = wikipedia.search(claim, results=3)
        page = None

        for candidate in search_results:
            try:
                page = wikipedia.page(candidate, auto_suggest=False)
                break
            except Exception:
                continue

        if not page:
            return EvidenceResult(
                query=claim,
                summary='',
                url='',
                found=False
            )

        # --- Sentence splitting ---
        sentences = re.split(r'(?<=[.!?])\s+', page.summary)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 30]

        if not sentences:
            return EvidenceResult(
                query=claim,
                summary='',
                url=page.url,
                found=False
            )

        # --- Semantic similarity ---
        claim_emb = model.encode([claim])
        sent_emb = model.encode(sentences)

        scores = cosine_similarity(claim_emb, sent_emb)[0]

        ranked = sorted(
            zip(sentences, scores),
            key=lambda x: x[1],
            reverse=True
        )

        top_sentences = [s for s, _ in ranked[:max_sentences]]
        nli = _load_nli()

        supporting = []
        contradicting = []

        for sentence, score in ranked[:max_sentences]:
            try:
                result = nli(f"{sentence} </s> {claim}")[0]
                label = result['label']

                if label == "CONTRADICTION":
                    contradicting.append(sentence)
                elif label == "ENTAILMENT":
                    supporting.append(sentence)

            except:
                continue

        for sentence, score in ranked[:max_sentences]:
            sim = float(score)

    # If similarity high → likely related
        if sim > 0.5:
            # Check negation words
            if any(word in sentence.lower() for word in ["not", "no", "false", "incorrect", "myth"]):
                contradicting.append(sentence)
            else:
                supporting.append(sentence)

        # --- Signal analysis (same as before) ---
        supporting, contradicting = _analyze_sentences(
            top_sentences,
            set(keywords)
        )

        return EvidenceResult(
            query=claim,
            summary=' '.join(top_sentences),
            url=page.url,
            found=True,
            supporting_sentences=supporting,
            contradicting_sentences=contradicting,
            web_snippets=[]
        )

    except Exception:
        return EvidenceResult(
            query=claim,
            summary='',
            url='',
            found=False
        )


# -----------------------------
# Signal computation (UNCHANGED)
# -----------------------------
def compute_evidence_signal(evidence):
    if not evidence.found:
        return None
    n_s = len(evidence.supporting_sentences)
    n_c = len(evidence.contradicting_sentences)
    if n_s == 0 and n_c == 0:
        return None
    return 'contradicts' if n_c > n_s else 'supports' if n_s > 0 else None