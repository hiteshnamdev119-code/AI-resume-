"""AI Resume Ranker for Recruiters - Streamlit UI.  Run: streamlit run app.py"""
import pandas as pd
import streamlit as st

from extractor import extract_text, anonymize
from skills import load_skills
from ranker import rank

st.set_page_config(page_title="AI Resume Ranker", page_icon="📄", layout="wide")
st.title("📄 AI Resume Ranker for Recruiters")
st.caption("Upload resumes, paste a job description, get a ranked shortlist with explanations.")

with st.sidebar:
    st.header("Settings")
    st.subheader("Score weights")
    w_sem = st.slider("Semantic similarity", 0.0, 1.0, 0.5, 0.05)
    w_skill = st.slider("Skill match", 0.0, 1.0, 0.3, 0.05)
    w_exp = st.slider("Experience match", 0.0, 1.0, 0.2, 0.05)
    method = st.radio("Similarity method", ["auto", "embeddings", "tfidf"],
                      help="auto = embeddings if available, else TF-IDF")
    blind = st.checkbox("Bias-free screening (hide contact/gender details)", value=True)
    top_n = st.number_input("Show top N", 1, 100, 10)

col1, col2 = st.columns([1, 1])
with col1:
    jd = st.text_area("Job Description", height=260,
                      placeholder="Paste the job description here...")
with col2:
    files = st.file_uploader("Upload Resumes (PDF / DOCX / TXT)",
                             type=["pdf", "docx", "txt"], accept_multiple_files=True)

if st.button("Rank Resumes", type="primary"):
    if not jd.strip() or not files:
        st.warning("Please provide a job description and at least one resume.")
    else:
        with st.spinner("Analyzing resumes..."):
            resumes = {}
            for f in files:
                try:
                    t = extract_text(f)
                    resumes[f.name] = anonymize(t) if blind else t
                except Exception as e:
                    st.error(f"Could not read {f.name}: {e}")
            results, used = rank(jd, resumes, load_skills(),
                                 (w_sem, w_skill, w_exp), method)

        df = pd.DataFrame(results).head(int(top_n))
        df.index = range(1, len(df) + 1)
        df.index.name = "Rank"

        st.success(f"Ranked {len(results)} resumes using {used}.")
        best = df.iloc[0]
        st.metric("Top candidate", best["Resume"], f"{best['Score (%)']}%")
        st.dataframe(df, use_container_width=True)
        st.subheader("Score comparison")
        st.bar_chart(df.set_index("Resume")["Score (%)"])
        st.download_button("Download ranking (CSV)", df.to_csv().encode("utf-8"),
                           "ranking.csv", "text/csv")
