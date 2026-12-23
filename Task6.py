from unittest.mock import patch
from fastapi.testclient import TestClient
from Task5 import app

client = TestClient(app)

rows = []

# 1. Wrong file type (.exe)
r1 = client.post("/analyze", data={"job_description": "Python dev"}, files={"file": ("bad.exe", b"MZ12", "application/octet-stream")})
rows.append(("Unsupported file type (.exe)", r1.status_code, r1.json()["detail"]))

# 2. Empty / scanned file
r2 = client.post("/analyze", data={"job_description": "Python dev"}, files={"file": ("empty.txt", b"   ", "text/plain")})
rows.append(("Empty or scanned file", r2.status_code, r2.json()["detail"]))

# 3. Token limit exceeded (> 3000 tokens)
r3 = client.post("/analyze", data={"job_description": "Python dev", "resume_text": "Python FastAPI SQL " * 1200})
rows.append(("Resume exceeds token limit", r3.status_code, r3.json()["detail"]))

# 4. Invalid JSON from LLM after retry
with patch("Task5.call_llm", side_effect=["BAD_JSON", "STILL_BAD_JSON"]):
    r4 = client.post("/analyze", data={"job_description": "Python dev", "resume_text": "Arjun Python 4 years"})
    rows.append(("LLM invalid JSON after retry", r4.status_code, r4.json()["detail"]))

# 5. Upstream LLM rate limit (429 -> 503)
with patch("Task5.call_llm", side_effect=RuntimeError("429 rate limit exceeded")):
    r5 = client.post("/analyze", data={"job_description": "Python dev", "resume_text": "Arjun Python 4 years"})
    rows.append(("LLM rate limit / unavailable", r5.status_code, r5.json()["detail"]))

print("| Failure case | Status code | Message |")
print("|---|---|---|")
for case, code, msg in rows:
    print(f"| {case} | {code} | {msg} |")