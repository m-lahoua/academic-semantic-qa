"""Query-time preprocessing: the same steps as the Week 3 notebook, for one piece of text.

    from src.preprocess import preprocess
    out = preprocess("Quelle est la différence entre bagging et boosting ?")
    out["text_clean"]   # light cleaning: use for BERT / sentence encoders
    out["text_lemma"]   # lemmas without stop words: use for TF-IDF, BM25, Word2Vec
    out["text_stem"]    # stems (only needed if you use the stem column)
"""
import re
from functools import lru_cache

# ---- same cleaning as the corpus (Week 3, clean_text with drop_repeats=False) ----
def clean_text(t):
    t = re.sub(r"-\n(?=\w)", "", t)
    t = t.replace(" ", " ")
    t = re.sub(r"[•●▪◦‣]", " ", t)
    t = re.sub(r"[\x00-\x08\x0b-\x1f-]", " ", t)
    lines = [l.strip() for l in t.split("\n")]
    lines = [l for l in lines if l and not re.fullmatch(r"(page\s*)?\d{1,3}(\s*/\s*\d{1,3})?", l, flags=re.I)]
    t = " ".join(lines)
    t = re.sub(r"https?://\S+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---- language: only French and English models exist, anything else falls back to French ----
def detect_lang(text):
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
    try:
        lang = detect(text)
    except Exception:
        return "fr"
    return lang if lang in ("fr", "en") else "fr"


# ---- same normalization as the corpus (Week 3): spaCy tokens, lemmas, Snowball stems ----
LEMMA_FIX = {"datum": "data"}      # spaCy (en) turns "data" into "datum"
_MODELS = {"fr": "fr_core_news_sm", "en": "en_core_web_sm"}

@lru_cache(maxsize=None)
def _nlp(lang):
    import spacy
    return spacy.load(_MODELS[lang], disable=["parser", "ner"])

@lru_cache(maxsize=None)
def _stemmer(lang):
    from nltk.stem.snowball import SnowballStemmer
    return SnowballStemmer("french" if lang == "fr" else "english")

def normalize(text, lang):
    toks, lems, stems = [], [], []
    for t in _nlp(lang)(text):
        if not t.is_alpha or t.is_stop or len(t) < 2:
            continue
        low = t.text.lower()
        lem = t.lemma_.lower()
        toks.append(low)
        lems.append(LEMMA_FIX.get(lem, lem))
        stems.append(_stemmer(lang).stem(low))
    return " ".join(toks), " ".join(lems), " ".join(stems)


def preprocess(text, lang=None):
    """Returns text_clean, lang, text_tokens, text_lemma, text_stem for a user query.
    Raises ValueError if the query is empty after cleaning."""
    clean = clean_text(text or "")
    if not clean:
        raise ValueError("empty query")
    lang = lang if lang in ("fr", "en") else detect_lang(clean)
    tokens, lemma, stem = normalize(clean, lang)
    return {"text_clean": clean, "lang": lang, "text_tokens": tokens, "text_lemma": lemma, "text_stem": stem}


if __name__ == "__main__":
    for q in ["Quelle est la différence entre bagging et boosting ?", "What is a data warehouse?"]:
        print(preprocess(q))