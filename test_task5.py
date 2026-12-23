import json
from unittest.mock import patch
from fastapi.testclient import TestClient
from Task5 import app

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
  
@patch("Task5.call_llm")
def test_analyze_success(mock_llm):
    mock_llm.return_value = json.dumps({
        "candidate_name": "Arjun S",
        "skills": ["Python", "FastAPI", "SQL"],
        "years_of_experience": 4,
        "score": 88,
        "matched_skills": ["Python", "FastAPI"],
        "missing_skills": ["Docker"],
        "reasoning": "Strong Python and FastAPI skills.",
    })
    res = client.post(
        "/analyze",
        data={"job_description": "Python FastAPI Docker developer"},
        files={"file": ("resume.txt", b"Arjun S 4 years Python FastAPI SQL", "text/plain")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["candidate_name"] == "Arjun S"
    assert body["score"] == 88
    assert "token_usage" in body
    assert "estimated_cost_usd" in body

@patch("Task5.call_llm")
def test_invalid_json_then_retry_success(mock_llm):
    valid_json = json.dumps({
        "candidate_name": "Priya K",
        "skills": ["SQL", "Pandas"],
        "years_of_experience": 3,
        "score": 85,
        "matched_skills": ["SQL", "Pandas"],
        "missing_skills": [],
        "reasoning": "Matches required analyst skills.",
    })
    mock_llm.side_effect = ["INVALID_JSON{{{", valid_json]

    res = client.post(
        "/analyze",
        data={"job_description": "SQL Pandas analyst", "resume_text": "Priya K 3 years SQL Pandas"},
    )
    assert res.status_code == 200
    assert res.json()["candidate_name"] == "Priya K"
    assert mock_llm.call_count == 2

def test_empty_file_error():
    res = client.post(
        "/analyze",
        data={"job_description": "Python developer"},
        files={"file": ("empty.txt", b"   ", "text/plain")},
    )
    assert res.status_code == 422

def test_wrong_file_type_error():
    res = client.post(
        "/analyze",
        data={"job_description": "Python developer"},
        files={"file": ("bad.exe", b"MZ1234", "application/octet-stream")},
    )
    assert res.status_code == 400

def test_token_limit_413():
    long_resume = "Python FastAPI SQL Docker AWS " * 1000
    res = client.post(
        "/analyze",
        data={"job_description": "Python developer", "resume_text": long_resume},
    )
    assert res.status_code == 413