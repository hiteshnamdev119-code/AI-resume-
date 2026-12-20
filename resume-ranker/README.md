# AI Resume Ranker for Recruiters
Minor project - B.Tech AIML, LNCT Bhopal

Ranks multiple resumes (PDF/DOCX/TXT) against a job description using:
**Score = 0.5 x semantic similarity + 0.3 x skill match + 0.2 x experience match** (weights adjustable in the UI).

## Run
```
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py           # web UI at http://localhost:8501
python evaluate.py             # command-line demo on sample data
```
If `sentence-transformers` is not installed (or cannot download the model), the app automatically falls back to TF-IDF.

## Files
| File | Purpose |
|---|---|
| app.py | Streamlit UI (upload, weights, ranking table, chart, CSV export) |
| extractor.py | PDF/DOCX/TXT text extraction, cleaning, anonymization |
| skills.py | Skill list matching, experience-years extraction |
| ranker.py | Scoring engine + "Why this rank" explanation |
| evaluate.py | CLI test on sample data |
| skills_list.txt | Editable skills dictionary |
| data/ | 6 sample resumes, 2 job descriptions |

## Features
- Multi-resume upload, ranked table, bar chart, CSV download
- Matched / missing skills per candidate
- Explanation for each rank
- Bias-free mode (removes email, phone, links, gender words)
- TF-IDF vs embeddings comparison for your report
