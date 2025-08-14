# Model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RESUME_TEXT_COL = "Resume"
JOB_DESC_COL = "Job Description"

EMBED_DIR = "data/embeddings"

OUTPUT_DIR = "data/outputs"

SKILLS_SEED = [
    "python", "java", "c++", "c#", "javascript", "typescript", "ruby", "php",
    "sql", "nosql", "mongodb", "postgresql", "mysql", "oracle",
    "html", "css", "react", "angular", "vue", "node.js", "express",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "matplotlib", "data analysis",
    "machine learning", "deep learning", "nlp", "computer vision",
    "data engineering", "aws", "azure", "cloud computing", "docker", "kubernetes",
    "shell scripting", "penetration testing", "network security", "firewalls",
    "intrusion detection", "threat hunting", "encryption",
    "siem", "soar", "endpoint protection", "adobe photoshop", "illustrator", "figma", "canva",
    "ui/ux design", "graphic design", "video editing",
    "after effects", "3d modeling", "blender", "seo", "sem", "social media marketing", "google analytics",
    "email marketing", "content creation", "copywriting",
    "digital marketing", "crm", "hubspot", "salesforce", "financial analysis", "accounting", "bookkeeping",
    "budgeting", "forecasting", "risk management",
    "tax preparation", "business analysis", "erp", "sap", "project management", "leadership", "teamwork",
    "communication", "problem solving", "critical thinking",
    "time management"
]
