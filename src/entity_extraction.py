import re
import spacy
from collections import Counter
from .config import SKILLS_SEED

_nlp = None
def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

def extract_years_experience(text: str):
    pattern = r"(\d+)[+\- ]*year"
    matches = re.findall(pattern, text.lower())
    years = [int(m) for m in matches if m.isdigit()]
    return max(years) if years else None

def normalize_token(tok: str):
    return tok.lower().strip()

def extract_skills(text: str, extra_vocab=None):
    nlp = _get_nlp()
    doc = nlp(text)
    vocab = set(SKILLS_SEED)
    if extra_vocab:
        vocab |= {normalize_token(x) for x in extra_vocab if isinstance(x, str)}
    tokens = [normalize_token(t.text) for t in doc if not t.is_stop and t.is_alpha]
    chunks = [normalize_token(c.text) for c in doc.noun_chunks]
    candidates = tokens + chunks
    found = []
    for cand in candidates:
        for skill in vocab:
            if skill in cand or cand == skill:
                found.append(skill)
    cnt = Counter(found)
    skills_sorted = [k for k,_ in cnt.most_common()]
    return skills_sorted[:30]  

def extract_entities_summary(text: str, jd_text: str = ""):
    years = extract_years_experience(text)
    jd_skills = extract_skills(jd_text) if jd_text else []
    resume_skills = extract_skills(text, extra_vocab=jd_skills)
    matched_skills = sorted(set(resume_skills) & set(jd_skills), key=lambda x: resume_skills.index(x)) if jd_text else []
    return {
        "years_experience": years,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "matched_skills": matched_skills
    }

def highlight_matched_skills(text: str, skills):
    out = text
    for s in sorted(skills, key=len, reverse=True):
        if not s or s.strip() == "":
            continue
        pattern = re.compile(rf"\\b{re.escape(s)}\\b", flags=re.IGNORECASE)
        out = pattern.sub(lambda m: f"**{m.group(0)}**", out)
    return out
