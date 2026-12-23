import os
import re
import fitz  # PyMuPDF
import tiktoken

os.makedirs("resumes", exist_ok=True)
enc = tiktoken.get_encoding("cl100k_base")

sample_docs = {
    "resume_01.pdf": (
        "Page 1 of 1\n"
        "Arjun Sundaram\n"
        "Backend Python Developer | Chennai, India\n"
        "Experience: 4 years of experience building REST APIs with Python, FastAPI, PostgreSQL, and Docker.\n"
        "Education: B.Tech in Information Technology, Anna University (2022)\n"
        "Strengths: Clean API design, database indexing, unit testing.\n"
        "Gaps: Limited exposure to frontend React development."
    ),
    "resume_02.pdf": (
        "CONFIDENTIAL RESUME\n"
        "Deepika Venkatesh\n"
        "Data Analyst | Bengaluru, India\n"
        "Experience: 3 years of experience analyzing sales data using SQL, Python, Pandas, Excel, and PowerBI.\n"
        "Education: B.Sc in Mathematics, Loyola College (2023)\n"
        "Strengths: Executive dashboarding, cohort analysis, stakeholder reporting.\n"
        "Gaps: No production machine learning deployment experience."
    ),
    "resume_03.pdf": (
        "Page 1\n"
        "Karthikeyan R\n"
        "Junior Software Engineer | Vellore, India\n"
        "Experience: 1 year of experience working with Python, Flask, Git, and Linux.\n"
        "Education: B.E in Computer Science Engineering, VIT Vellore (2025)\n"
        "Strengths: Quick learner, strong debugging and problem-solving skills.\n"
        "Gaps: Lacks cloud infrastructure and Kubernetes experience."
    ),
    "resume_04.pdf": (
        "Lakshmi Narayanan\n"
        "Machine Learning Engineer | Hyderabad, India\n"
        "Experience: 6 years of experience developing NLP models using Python, PyTorch, Transformers, SQL, and AWS.\n"
        "Education: M.Tech in Data Science, IIT Hyderabad (2020)\n"
        "Strengths: End-to-end model training, text classification, cloud deployment.\n"
        "Gaps: Limited experience with Java enterprise microservices."
    ),
    "resume_05.txt": (
        "Praveen Kumar\n"
        "Business Intelligence Analyst | Coimbatore, India\n"
        "Experience: 5 years of experience in SQL, Tableau, PowerBI, and Excel.\n"
        "Education: MBA in Business Analytics, PSG Institute (2021)\n"
        "Strengths: Financial forecasting, KPI automation, client presentations.\n"
        "Gaps: Needs hands-on Python scripting for ETL workflows."
    ),
    "resume_06.txt": (
        "Sneha Rajagopal\n"
        "Full Stack Python Developer | Chennai, India\n"
        "Experience: 5 years of experience in Python, Django, FastAPI, React, and AWS.\n"
        "Education: B.Tech in Computer Science, SRM University (2021)\n"
        "Strengths: End-to-end product delivery, microservices, CI/CD pipelines.\n"
        "Gaps: No big-data Spark or Hadoop experience."
    ),
    "resume_07.txt": (
        "Vigneshwaran M\n"
        "Data Engineer | Pune, India\n"
        "Experience: 2 years of experience building data pipelines with Python, SQL, Apache Airflow, and Snowflake.\n"
        "Education: B.E in Electronics and Communication, CEG Chennai (2024)\n"
        "Strengths: Reliable ETL scheduling, data warehouse modeling.\n"
        "Gaps: Limited statistical modeling and deep learning experience."
    ),
    "resume_08.txt": (
        "Harini Subramanian\n"
        "Graduate Software Trainee | Madurai, India\n"
        "Experience: 0 years of experience with academic projects in Python, HTML, CSS, and SQL.\n"
        "Education: B.Sc in Computer Science, Lady Doak College (2026)\n"
        "Strengths: Strong Python fundamentals, clear technical documentation.\n"
        "Gaps: No prior full-time industry or cloud deployment experience."
    ),
}

for filename, body in sample_docs.items():
    path = os.path.join("resumes", filename)
    if filename.endswith(".pdf"):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 72), body)
        doc.save(path)
        doc.close()
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)

blank_pdf = fitz.open()
blank_pdf.new_page()
blank_pdf.save(os.path.join("resumes", "scanned.pdf"))
blank_pdf.close()

def clean_text(raw):
    text = re.sub(r"Page \d+( of \d+)?|CONFIDENTIAL RESUME", "", raw, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def read_resume(path):
    if path.lower().endswith(".pdf"):
        doc = fitz.open(path)
        raw = "\n".join(page.get_text() for page in doc)
        doc.close()
    else:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

    cleaned = clean_text(raw)
    if not cleaned:
        raise ValueError("Error - no text found (scanned file)")
    return cleaned

if __name__ == "__main__":
    for fname in sorted(os.listdir("resumes")):
        fpath = os.path.join("resumes", fname)
        try:
            content = read_resume(fpath)
            token_count = len(enc.encode(content))
            print(f"{fname}: {len(content)} characters, {token_count} tokens")
        except ValueError as err:
            print(f"{fname}: {err}")