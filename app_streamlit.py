import streamlit as st
import pandas as pd
import numpy as np
import pdfplumber
import docx
from io import StringIO

from src.preprocess import load_datasets, get_resume_embeddings, get_job_embeddings, clean_text, get_model
from src.matcher import rank_resumes_for_job, rank_jobs_for_resume
from src.entity_extraction import extract_entities_summary, highlight_matched_skills
from src.config import RESUME_TEXT_COL, JOB_DESC_COL

st.set_page_config(page_title="Resume Screening NLP", layout="wide")
st.title("📄🔍 Resume Screening using NLP")


@st.cache_data
def read_csv_safe(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        return pd.DataFrame()

def read_file(file):
    if file.name.lower().endswith(".pdf"):
        text_parts = []
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                text_parts.append(t)
        return " ".join(text_parts)
    elif file.name.lower().endswith(".docx"):
        doc = docx.Document(file)
        return " ".join([p.text for p in doc.paragraphs])
    else:
        return StringIO(file.getvalue().decode("utf-8", errors="ignore")).read()

with st.sidebar:
    st.header("Settings")
    resume_csv = st.text_input("Resume CSV path", "data/Resume_Dataset.csv")
    job_csv = st.text_input("Job CSV path", "data/job_Dataset.csv")
    job_sample_size = st.number_input("Job sample size", min_value=1, max_value=2000, value=100, step=1)
    top_k = st.number_input("Top K results", min_value=1, max_value=50, value=5, step=1)
    mode = st.radio("Mode", ["Upload Resume vs. Pasted JD", "Upload Resume vs. Sampled Jobs"])


if mode == "Upload Resume vs. Pasted JD":
    uploaded_file = st.file_uploader("Upload Resume (.pdf/.docx/.txt)", type=["pdf","docx","txt"])
    jd_text = st.text_area("Paste Job Description", height=180)
    if st.button("Compute Match"):
        if not uploaded_file or not jd_text.strip():
            st.warning("Please upload a resume and paste a job description.")
        else:
            resume_text = clean_text(read_file(uploaded_file))
            jd_clean = clean_text(jd_text)
            model = get_model()
            r_vec = model.encode([resume_text])[0]
            j_vec = model.encode([jd_clean])[0]
            score = float((np.dot(r_vec, j_vec) / (np.linalg.norm(r_vec)*np.linalg.norm(j_vec))) * 100)
            ents = extract_entities_summary(resume_text, jd_clean)
            st.subheader(f"Match Score: {score:.2f}%")
            if ents["matched_skills"]:
                st.write("**Matched skills:** ", ", ".join(ents["matched_skills"]))
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Resume (highlighted):**")
                st.write(highlight_matched_skills(resume_text, ents["matched_skills"]) if ents["matched_skills"] else resume_text)
            with col2:
                st.markdown("**Entities:**")
                st.json(ents)

else:
    uploaded_file = st.file_uploader("Upload Resume (.pdf/.docx/.txt)", type=["pdf","docx","txt"])
    if st.button("Load & Sample Jobs"):
        if not uploaded_file:
            st.warning("Please upload a resume file first.")
        else:
            st.session_state["resume_text"] = clean_text(read_file(uploaded_file))
            st.session_state["resumes_df"], st.session_state["jobs_df"] = load_datasets(
                resume_csv=resume_csv,
                job_csv=job_csv,
                job_sample_size=int(job_sample_size)
            )
            st.success(f"Loaded {len(st.session_state['jobs_df'])} sampled jobs.")

    if "jobs_df" in st.session_state and "resume_text" in st.session_state:
        jobs_df = st.session_state["jobs_df"]
        resume_text = st.session_state["resume_text"]
        st.dataframe(jobs_df[[JOB_DESC_COL, "cleaned_desc"]].head(10))

        if st.button("Rank Jobs for My Resume"):
            model = get_model()
            r_vec = model.encode([resume_text])[0]
            job_matrix = get_job_embeddings(jobs_df)
            ranked_jobs, _ = rank_jobs_for_resume(r_vec, job_matrix, jobs_df, top_k=int(top_k))
            st.subheader("Top Matching Jobs")

            for i, row in ranked_jobs.reset_index(drop=True).iterrows():
                ents = extract_entities_summary(resume_text, row["cleaned_desc"])
                st.markdown(f"### {i+1}. Match Score: {row['match_score']:.2f}%")
                if ents["matched_skills"]:
                    st.write("**Matched skills:** ", ", ".join(ents["matched_skills"]))
                with st.expander("Job Description (cleaned)"):
                    st.write(row["cleaned_desc"][:2000])
                with st.expander("Entities & Justification"):
                    st.json(ents)
