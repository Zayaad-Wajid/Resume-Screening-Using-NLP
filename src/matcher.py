import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def rank_resumes_for_job(job_vec, resume_matrix, resumes_df, top_k=5):
    sims = cosine_similarity(job_vec.reshape(1, -1), resume_matrix)[0]
    order = np.argsort(sims)[::-1]
    top_idx = order[:top_k]
    ranked = resumes_df.iloc[top_idx].copy()
    ranked["match_score"] = (sims[top_idx] * 100).round(2)
    ranked["_sim"] = sims[top_idx]
    return ranked, sims

def rank_jobs_for_resume(resume_vec, job_matrix, jobs_df, top_k=5):
    sims = cosine_similarity(resume_vec.reshape(1, -1), job_matrix)[0]
    order = np.argsort(sims)[::-1]
    top_idx = order[:top_k]
    ranked = jobs_df.iloc[top_idx].copy()
    ranked["match_score"] = (sims[top_idx] * 100).round(2)
    ranked["_sim"] = sims[top_idx]
    return ranked, sims
