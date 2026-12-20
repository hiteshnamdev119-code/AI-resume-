"""Command-line demo/evaluation on the sample data.  Run: python evaluate.py"""
import glob, os
from extractor import extract_text
from skills import load_skills
from ranker import rank

base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
skills = load_skills()
resumes = {os.path.basename(p): extract_text(p) for p in sorted(glob.glob(f"{base}/resumes/*.txt"))}

for jd_path in sorted(glob.glob(f"{base}/job_descriptions/*.txt")):
    jd = extract_text(jd_path)
    print("\n=== Job:", os.path.basename(jd_path), "===")
    for method in ("tfidf", "auto"):
        results, used = rank(jd, resumes, skills, method=method)
        print(f"\n[{used}]")
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['Resume']:<28} {r['Score (%)']:>6}%  skills {r['Skill Match (%)']}%")
