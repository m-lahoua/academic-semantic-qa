"""Search engine of the app: question -> ranked passages + short answer.

    from src.search import SearchEngine
    engine = SearchEngine()                      # loads everything once (about 20-30 s)
    out = engine.search("Qu'est-ce que le HDFS ?", k=5, semester="S7", lang="fr")
    out["answer"], out["results"]
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
MAX_QUERY_CHARS = 300
SEMESTERS = [f"S{i}" for i in range(1, 9)]
LANGS = ["fr", "en"]
N_READ = 3          # the reader looks at the top 3 passages


class SearchEngine:
    def __init__(self):
        cfg_all = json.load(open(ROOT / "data/models/best_config.json", encoding="utf-8"))
        cfg = cfg_all["config"]
        assert cfg["type"] == "dense", "the app expects a sentence-encoder retriever (E5-base)"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # passages and their saved embeddings (row i of both = passage_id i)
        self.corpus = pd.read_csv(ROOT / "data/processed/corpus_passages.csv")
        self.corpus["text_clean"] = self.corpus["text_clean"].fillna("").astype(str)
        assert (self.corpus["passage_id"].to_numpy() == np.arange(len(self.corpus))).all()
        self.emb = np.load(ROOT / "data/features" / cfg["embeddings"]).astype(np.float32)
        assert len(self.emb) == len(self.corpus), "embeddings and corpus do not match"

        # retriever (E5-base)
        self.query_prefix = cfg["query_prefix"]
        self.encoder = SentenceTransformer(cfg["model"], device=self.device)
        self.encoder.max_seq_length = cfg["max_len"]
        if self.device == "cuda":
            self.encoder.half()

        # reader (extractive question answering)
        self.qa_tok = AutoTokenizer.from_pretrained(cfg_all["qa_model"])
        self.qa_model = AutoModelForQuestionAnswering.from_pretrained(cfg_all["qa_model"]).to(self.device).eval()
        if self.device == "cuda":
            self.qa_model.half()

    # ------------------------------------------------------------------ input checks
    @staticmethod
    def check(query, k, semester, lang):
        """Returns the cleaned query, or raises ValueError with a message the user can read."""
        if not isinstance(query, str):
            raise ValueError("The question must be text.")
        query = clean_text(query)
        if not query:
            raise ValueError("The question is empty.")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"The question is too long (maximum {MAX_QUERY_CHARS} characters).")
        if not re.search(r"[^\W\d_]{2,}", query):
            raise ValueError("The question must contain words.")
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 20:
            raise ValueError("k must be a whole number between 1 and 20.")
        if semester not in (None, "") and semester not in SEMESTERS:
            raise ValueError("Semester must be one of " + ", ".join(SEMESTERS) + ".")
        if lang not in (None, "") and lang not in LANGS:
            raise ValueError("Language must be 'fr' or 'en'.")
        return query

    # ------------------------------------------------------------------ reader
    @torch.no_grad()
    def read(self, question, context, max_answer_tokens=120, n_best=20):
        """Best answer span of one passage: returns (text, score)."""
        enc = self.qa_tok(question, context, truncation="only_second", max_length=512, stride=128,
                          return_overflowing_tokens=True, return_offsets_mapping=True,
                          padding=True, return_tensors="pt")
        offsets = enc["offset_mapping"].tolist()
        out = self.qa_model(input_ids=enc["input_ids"].to(self.device),
                            attention_mask=enc["attention_mask"].to(self.device))
        best_ans, best_score = "", -1e9
        for i in range(len(offsets)):
            seq = enc.sequence_ids(i)
            ctx = [j for j, s in enumerate(seq) if s == 1]
            if not ctx:
                continue
            sl = out.start_logits[i].float().cpu().numpy()
            el = out.end_logits[i].float().cpu().numpy()
            starts = sorted(ctx, key=lambda j: -sl[j])[:n_best]
            ends = sorted(ctx, key=lambda j: -el[j])[:n_best]
            for s in starts:
                for e in ends:
                    if e < s or e - s + 1 > max_answer_tokens:
                        continue
                    sc = float(sl[s] + el[e])
                    if sc > best_score:
                        best_score, best_ans = sc, context[offsets[i][s][0]:offsets[i][e][1]]
        return best_ans.strip(), best_score

    # ------------------------------------------------------------------ search
    def search(self, query, k=5, semester=None, lang=None):
        query = self.check(query, k, semester, lang)

        qv = self.encoder.encode([self.query_prefix + query], normalize_embeddings=True)[0].astype(np.float32)
        scores = self.emb @ qv
        keep = np.ones(len(scores), dtype=bool)                       # optional filters
        if semester:
            keep &= (self.corpus["semester"] == semester).to_numpy()
        if lang:
            keep &= (self.corpus["model_lang"] == lang).to_numpy()
        if not keep.any():
            return {"query": query, "answer": None, "answer_rank": None, "results": []}
        scores = np.where(keep, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        top = [int(i) for i in top if np.isfinite(scores[i])]

        results = []
        for rank, i in enumerate(top, start=1):
            row = self.corpus.iloc[i]
            results.append({"rank": rank, "passage_id": i, "score": round(float(scores[i]), 4),
                            "file_name": str(row["file_name"]), "semester": str(row["semester"]),
                            "subject": str(row["subject"]), "lang": str(row["model_lang"]),
                            "text": row["text_clean"]})

        # short answer: best span among the top 3 passages
        answer, answer_rank, best = None, None, -1e9
        for r in results[:N_READ]:
            text, sc = self.read(query, r["text"])
            if text and sc > best:
                answer, answer_rank, best = text, r["rank"], sc
        return {"query": query, "answer": answer, "answer_rank": answer_rank, "results": results}