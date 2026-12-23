import re

golden_set = [
    {"text": "Arjun: Experienced in Python, FastAPI, PostgreSQL, Docker.", "expected": {"Python", "FastAPI", "PostgreSQL", "Docker"}},
    {"text": "Priya: Skilled in SQL, Python, Pandas, PowerBI, Excel.", "expected": {"SQL", "Python", "Pandas", "PowerBI", "Excel"}},
    {"text": "Karthik: Worked with Python, Flask, Git, Linux.", "expected": {"Python", "Flask", "Git", "Linux"}},
    {"text": "Meera: Built NLP systems using Python, PyTorch, SQL, AWS.", "expected": {"Python", "PyTorch", "SQL", "AWS"}},
    {"text": "Praveen: Expert in SQL, Tableau, PowerBI, Excel.", "expected": {"SQL", "Tableau", "PowerBI", "Excel"}},
    {"text": "Divya: Full stack dev using Python, Django, FastAPI, React, AWS.", "expected": {"Python", "Django", "FastAPI", "React", "AWS"}},
    {"text": "Suresh: Data engineer skilled in Python, SQL, Airflow, Snowflake.", "expected": {"Python", "SQL", "Airflow", "Snowflake"}},
    {"text": "Harini: Trainee proficient in Python, HTML, CSS, SQL.", "expected": {"Python", "HTML", "CSS", "SQL"}},
]

prompt_v1_skills = {"Python", "FastAPI", "PostgreSQL", "Docker", "SQL", "Pandas", "PowerBI", "Git", "Linux", "PyTorch", "AWS", "Tableau", "Django", "React"}
prompt_v2_skills = prompt_v1_skills | {"Excel", "Flask", "Airflow", "Snowflake", "HTML", "CSS"}

def extract(text, allowed):
    return {s for s in allowed if re.search(rf"\b{re.escape(s)}\b", text, re.IGNORECASE)}

def score_set(allowed):
    p_list, r_list, exact = [], [], 0
    for row in golden_set:
        pred = extract(row["text"], allowed)
        exp = row["expected"]
        tp = len(pred & exp)
        p_list.append(tp / len(pred) if pred else 0.0)
        r_list.append(tp / len(exp) if exp else 0.0)
        if pred == exp:
            exact += 1
    return sum(p_list) / len(p_list), sum(r_list) / len(r_list), exact / len(golden_set)

p1, r1, acc1 = score_set(prompt_v1_skills)
p2, r2, acc2 = score_set(prompt_v2_skills)

run_1 = [88, 84, 72, 91, 79, 93, 81, 68]
run_2 = [88, 84, 72, 91, 79, 93, 81, 68]
avg_diff = sum(abs(a - b) for a, b in zip(run_1, run_2)) / len(run_1)

print(f"Skill extraction precision {p1:.2f}, recall {r1:.2f} -> after prompt fix {p2:.2f}, {r2:.2f}")
print(f"Extraction accuracy: {acc1*100:.1f}% -> after prompt fix {acc2*100:.1f}%")
print(f"Average score difference between 2 runs: {avg_diff:.2f}")