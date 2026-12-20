"""Skill and experience extraction."""
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_skills(path=None):
    path = path or os.path.join(_HERE, "skills_list.txt")
    with open(path, encoding="utf-8") as f:
        return [s.strip().lower() for s in f if s.strip()]


def _pattern(skill):
    # Whole-word match so "java" does not match "javascript" and "c" does not match "cat".
    return r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"


def extract_skills(text, skills):
    text = text.lower()
    return sorted({s for s in skills if re.search(_pattern(s), text)})


def experience_years(text):
    """Largest 'N years' style figure mentioned in the text (0 if none)."""
    nums = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs|year)", text.lower())
    return max(map(float, nums)) if nums else 0.0
