import json
from typing import List
import tiktoken
from pydantic import BaseModel, Field, ValidationError

enc = tiktoken.get_encoding("cl100k_base")

class ResumeData(BaseModel):
    candidate_name: str = Field(..., min_length=1)
    skills: List[str] = Field(..., min_length=1)
    years_of_experience: int = Field(..., ge=0, le=50)

def validate_with_retries(label, attempt_payloads):
    print(f"\n=== Testing: {label} ===")
    last_error = ""
    for attempt in range(1, 4):
        payload = attempt_payloads[min(attempt - 1, len(attempt_payloads) - 1)]
        feedback_prompt = f"Previous error: {last_error}\nOutput JSON: {payload}" if last_error else payload
        tokens_used = len(enc.encode(feedback_prompt))

        try:
            valid_data = ResumeData.model_validate_json(payload)
            print(f"Attempt {attempt}: success (tokens used: {tokens_used})")
            return {"status": "success", "data": valid_data.model_dump()}
        except ValidationError as exc:
            err = exc.errors()[0]
            field_name = err["loc"][0] if err["loc"] else "json"
            last_error = f"{field_name}: {err['msg']}"
            print(f"Attempt {attempt}: validation error ({last_error}) [tokens used: {tokens_used}]")

    failure_obj = {
        "status": "failure",
        "resume": label,
        "attempts": 3,
        "error": last_error,
    }
    print("Returned failure object:", json.dumps(failure_obj))
    return failure_obj

messy_resume_attempts = [
    '{"candidate_name": "Ramesh Kumar", "skills": ["Python", "SQL"], "years_of_experience": 72}',
    '{"candidate_name": "Ramesh Kumar", "skills": ["Python", "SQL"], "years_of_experience": 7}',
]
validate_with_retries("Messy Resume (messy_resume.pdf)", messy_resume_attempts)

empty_resume_attempts = [
    '{"candidate_name": "", "skills": [], "years_of_experience": -1}',
    '{"candidate_name": "", "skills": [], "years_of_experience": -1}',
    '{"candidate_name": "", "skills": [], "years_of_experience": -1}',
]
validate_with_retries("Empty Resume (scanned_empty.pdf)", empty_resume_attempts)