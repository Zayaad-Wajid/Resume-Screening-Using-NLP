import re
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import numpy as np
import os

from .utils_io import text_hash, ensure_dir
from .config import MODEL_NAME, RESUME_TEXT_COL, JOB_DESC_COL, EMBED_DIR

_model_singleton = None

def get_model():
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = SentenceTransformer(MODEL_NAME)
    return _model_singleton

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\u0000-\u001F]", " ", text)
    return text.strip()

def load_datasets(resume_csv, job_csv, job_sample_size=100, random_state=42):
    resumes_df = pd.read_csv(resume_csv)
    jobs_df = pd.read_csv(job_csv)

    jobs_df = jobs_df.sample(
        n=min(job_sample_size, len(jobs_df)), 
        random_state=random_state
    )

    resumes_df["cleaned_text"] = resumes_df[RESUME_TEXT_COL].astype(str).map(clean_text)
    jobs_df["cleaned_desc"] = jobs_df[JOB_DESC_COL].astype(str).map(clean_text)

    return resumes_df, jobs_df

def _embed_and_cache(texts, prefix):
    ensure_dir(EMBED_DIR)
    out_dir = os.path.join(EMBED_DIR, prefix)
    ensure_dir(out_dir)

    model = get_model()
    vectors = []
    for t in tqdm(texts, desc=f"Embedding {prefix}"):
        h = text_hash(t)
        npy_path = os.path.join(out_dir, f"{h}.npy")
        if os.path.exists(npy_path):
            vec = np.load(npy_path)
        else:
            vec = model.encode([t])[0]
            np.save(npy_path, vec)
        vectors.append(vec)
    return np.vstack(vectors)

def get_resume_embeddings(resumes_df):
    texts = resumes_df["cleaned_text"].tolist()
    return _embed_and_cache(texts, prefix="resumes")

def get_job_embeddings(jobs_df):
    texts = jobs_df["cleaned_desc"].tolist()
    return _embed_and_cache(texts, prefix="jobs")
