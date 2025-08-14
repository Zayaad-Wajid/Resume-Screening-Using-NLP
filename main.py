import argparse
import os
import pandas as pd

from src.preprocess import load_datasets, get_resume_embeddings, get_job_embeddings
from src.matcher import rank_resumes_for_job
from src.entity_extraction import extract_entities_summary

from src.config import OUTPUT_DIR

def main(args):
    resumes_df, jobs_df = load_datasets(
        resume_csv=args.resume_csv,
        job_csv=args.job_csv,
        job_sample_size=args.job_sample_size,
        random_state=42
    )
    # Compute embeddings
    resume_matrix = get_resume_embeddings(resumes_df)
    job_matrix = get_job_embeddings(jobs_df)

    rows = []
    for j_idx, job_row in jobs_df.reset_index(drop=True).iterrows():
        ranked, _ = rank_resumes_for_job(job_matrix[j_idx], resume_matrix, resumes_df, top_k=args.top_k)
        jd_text = job_row["cleaned_desc"]
        for r_i, r in ranked.reset_index().iterrows():
            ents = extract_entities_summary(r["cleaned_text"], jd_text)
            rows.append({
                "job_index": j_idx,
                "job_snippet": jd_text[:200],
                "resume_index": int(r["index"]) if "index" in r else int(r.name),
                "match_score": float(r["match_score"]),
                "matched_skills": ", ".join(ents["matched_skills"]) if ents["matched_skills"] else "",
                "years_experience": ents["years_experience"] if ents["years_experience"] is not None else ""
            })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_csv = os.path.join(OUTPUT_DIR, "matches.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved ranked results to {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume_csv", required=True)
    parser.add_argument("--job_csv", required=True)
    parser.add_argument("--job_sample_size", type=int, default=100)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    main(args)
