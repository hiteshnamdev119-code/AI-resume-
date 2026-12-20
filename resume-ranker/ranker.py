"""Ranking engine: semantic similarity + skill match + experience match.

Uses Sentence-Transformers embeddings when available; falls back to
TF-IDF cosine similarity otherwise, so the project always runs.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills import extract_skills, experience_years

_model = None
_model_failed = False


def _get_model():
    global _model, _model_failed
    if _model is None and not _model_failed:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _model_failed = True
    return _model


def semantic_scores(jd, texts, method="auto"):
    """Return (scores list, method name actually used)."""
    if method in ("auto", "embeddings"):
        model = _get_model()
        if model is not None:
            from sentence_transformers import util
            jd_emb = model.encode(jd, convert_to_tensor=True)
            embs = model.encode(texts, convert_to_tensor=True)
            sims = util.cos_sim(jd_emb, embs)[0].tolist()
            return [max(0.0, s) for s in sims], "Sentence-Transformers"
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform([jd] + texts)
    sims = cosine_similarity(mat[0:1], mat[1:])[0]
    return [float(s) for s in sims], "TF-IDF"


def rank(jd, resumes, skills, weights=(0.5, 0.3, 0.2), method="auto"):
    """resumes: dict {filename: text}. Returns (list of result dicts, method used)."""
    w_sem, w_skill, w_exp = weights
    total = (w_sem + w_skill + w_exp) or 1.0
    w_sem, w_skill, w_exp = w_sem / total, w_skill / total, w_exp / total

    jd_skills = set(extract_skills(jd, skills))
    jd_exp = experience_years(jd)

    names = list(resumes.keys())
    texts = [resumes[n] for n in names]
    sems, used = semantic_scores(jd, texts, method)

    results = []
    for name, text, sem in zip(names, texts, sems):
        r_skills = set(extract_skills(text, skills))
        matched = jd_skills & r_skills
        missing = jd_skills - r_skills
        skill_score = len(matched) / len(jd_skills) if jd_skills else 0.0
        exp = experience_years(text)
        exp_score = min(exp / jd_exp, 1.0) if jd_exp else 1.0

        final = w_sem * sem + w_skill * skill_score + w_exp * exp_score
        results.append({
            "Resume": name,
            "Score (%)": round(final * 100, 2),
            "Semantic (%)": round(sem * 100, 1),
            "Skill Match (%)": round(skill_score * 100, 1),
            "Experience (yrs)": exp,
            "Matched Skills": ", ".join(sorted(matched)),
            "Missing Skills": ", ".join(sorted(missing)),
            "Why this rank": _explain(skill_score, sem, exp, jd_exp, missing),
        })
    results.sort(key=lambda r: r["Score (%)"], reverse=True)
    return results, used


def _explain(skill_score, sem, exp, jd_exp, missing):
    parts = []
    parts.append("strong skill match" if skill_score >= 0.7 else
                 "partial skill match" if skill_score >= 0.4 else "weak skill match")
    parts.append("high content relevance" if sem >= 0.5 else
                 "moderate content relevance" if sem >= 0.25 else "low content relevance")
    if jd_exp:
        parts.append("meets experience requirement" if exp >= jd_exp
                     else f"{exp:g} yrs vs {jd_exp:g} required")
    if missing and skill_score < 0.7:
        parts.append("missing: " + ", ".join(sorted(missing)[:3]))
    return "; ".join(parts)
