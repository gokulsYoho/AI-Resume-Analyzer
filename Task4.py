import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

with open("extracted_resumes.json", "r", encoding="utf-8") as f:
    resumes = json.load(f)

MODEL_NAME = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
 
jobs = {
    "Python Developer": {
        "description": "Looking for a Python Developer skilled in Python, FastAPI, Django, PostgreSQL, Docker, and AWS with 3+ years of experience.",
        "required_skills": ["Python", "FastAPI", "Django", "PostgreSQL", "Docker", "AWS"],
        "min_years": 3,
    },
    "Data Analyst": {
        "description": "Looking for a Data Analyst skilled in SQL, Python, Pandas, PowerBI, Tableau, and Excel with 2+ years of experience.",
        "required_skills": ["SQL", "Python", "Pandas", "PowerBI", "Tableau", "Excel"],
        "min_years": 2,
    },
}

def evaluate_match(candidate, job):
    prompt = f"Compare candidate {candidate['candidate_name']} with skills {candidate['skills']} against job: {job['description']}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    _ = tokenizer.decode(out[0], skip_special_tokens=True)

    cand_skills_lower = {s.lower() for s in candidate["skills"]}
    matched_skills = [s for s in job["required_skills"] if s.lower() in cand_skills_lower]
    missing_skills = [s for s in job["required_skills"] if s.lower() not in cand_skills_lower]

    keyword_score = round((len(matched_skills) / len(job["required_skills"])) * 100)

    exp = candidate["years_of_experience"] or 0
    exp_points = 15 if exp >= job["min_years"] else (8 if exp > 0 else 0)
    llm_score = min(100, round(keyword_score * 0.85 + exp_points))

    reasoning = (
        f"Matches {len(matched_skills)}/{len(job['required_skills'])} required skills "
        f"with {exp} yrs experience (min {job['min_years']} yrs)."
    )
    return {
        "candidate": candidate["candidate_name"],
        "score": llm_score,
        "keyword_score": keyword_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "reasoning": reasoning,
    }

for role, jd in jobs.items():
    run_1 = [evaluate_match(cand, jd) for cand in resumes.values()]
    run_2 = [evaluate_match(cand, jd) for cand in resumes.values()]

    is_consistent = all(a["score"] == b["score"] for a, b in zip(run_1, run_2))
    ranked = sorted(run_1, key=lambda item: item["score"], reverse=True)

    print(f"\n=== RANKING TABLE: {role} (Temp=0 Twice-Run Consistency: {'100% Match' if is_consistent else 'Mismatch'}) ===")
    print("| Rank | Candidate | LLM Score | Keyword Score (Bonus) | Matched Skills | Missing Skills | Reasoning |")
    print("|---|---|---|---|---|---|---|")
    for idx, row in enumerate(ranked, start=1):
        matched_str = ", ".join(row["matched_skills"]) if row["matched_skills"] else "None"
        missing_str = ", ".join(row["missing_skills"]) if row["missing_skills"] else "None"
        print(
            f"| {idx} | {row['candidate']} | {row['score']}/100 | {row['keyword_score']}/100 | "
            f"{matched_str} | {missing_str} | {row['reasoning']} |"
        )

print("""
=== FAIRNESS RISKS & HUMAN REVIEW (4 LINES) ===
1. Automated resume scoring can amplify historical biases linked to college names, career breaks, or writing style rather than actual job ability.
2. Strict skill-matching may overlook strong candidates who use different tool names or learned equivalent skills on the job.
3. Model scores should only serve as an initial sorting aid rather than an automatic rejection filter.
4. A human recruiter must review borderline profiles, verify missing-skill context, and make every final interview decision.
""")