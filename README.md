# Resume Screening using NLP (VS Code Project)

This project screens and ranks resumes against job descriptions using **Sentence-Transformers** embeddings and **cosine similarity**. It also extracts basic entities (skills & experience) and provides a **Streamlit** front-end for uploading resumes and viewing matches.

## Features
- Load **Resume Dataset + Job Dataset** (CSV).
- Preprocess text and generate **embeddings** (Sentence-Transformers).
- **Match** resumes to job descriptions via **cosine similarity**.
- **Rank** and present top resumes with brief justifications (matched skills).
- **Named entity extraction** (skills & experience) using a hybrid of spaCy + keyword heuristics.
- **Front-end**: Streamlit app to upload a resume (.pdf, .docx, .txt) and compute a match against a pasted job description or against sampled jobs from your dataset.
- Handles **large job dataset** by **sampling** a subset for embedding.
- Dataset links:
    **Job Dataset:** https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset
    **Resume Dataset:** https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset
## Project Structure
```
resume_screening_nlp/
├── data/
│   ├── Resume_Dataset.csv
│   ├── job_Dataset.csv
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── matcher.py
│   ├── entity_extraction.py
│   ├── utils_io.py
│   └── __init__.py
├── app_streamlit.py          # Streamlit front-end
├── main.py                   # CLI pipeline
├── requirements.txt
└── README.md
```
