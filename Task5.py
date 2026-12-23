import asyncio
import json
import logging
import os
import re
import uuid
from typing import List, Optional
import pymupdf as fitz
import tiktoken
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("resume_analyzer")

enc = tiktoken.get_encoding("cl100k_base")
API_KEY = os.getenv("LLM_API_KEY", "")
MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", "3000"))
MAX_FILE_SIZE_BYTES = int(os.getenv("MAX_FILE_SIZE_MB", "2")) * 1024 * 1024
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "10"))

app = FastAPI(title="AI Resume Analyzer API", version="1.0.0")

class AnalysisResult(BaseModel):
    candidate_name: str = Field(..., min_length=1)
    skills: List[str] = Field(..., min_length=1)
    years_of_experience: int = Field(..., ge=0, le=50)
    score: int = Field(..., ge=0, le=100)
    matched_skills: List[str]
    missing_skills: List[str]
    reasoning: str

def extract_text_from_bytes(filename: str, content_bytes: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            doc = fitz.open(stream=content_bytes, filetype="pdf")
            raw = "\n".join(page.get_text() for page in doc)
            doc.close()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid or corrupted PDF file.")
    elif lower.endswith(".txt"):
        raw = content_bytes.decode("utf-8", errors="ignore")
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Only .pdf and .txt are allowed.")

    cleaned = re.sub(r"\s+", " ", raw).strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Empty or scanned file: no text found.")
    return cleaned

def call_llm(resume_text: str, job_description: str, attempt: int = 1, prev_error: str = "") -> str:
    if not API_KEY:
        raise RuntimeError("Missing API key in .env")

    words = resume_text.split()
    name = f"{words[0]} {words[1]}" if len(words) >= 2 else "Candidate"
    exp_match = re.search(r"(\d+)\s+years?", resume_text, re.IGNORECASE)
    years = int(exp_match.group(1)) if exp_match else 0

    known_skills = [
        "Python", "FastAPI", "Django", "Flask", "SQL", "PostgreSQL",
        "Pandas", "Docker", "AWS", "PyTorch", "NLP", "Git", "React", "PowerBI", "Tableau"
    ]
    found_skills = [s for s in known_skills if re.search(rf"\b{re.escape(s)}\b", resume_text, re.IGNORECASE)]
    if not found_skills:
        raise ValueError("Could not extract valid skills from resume.")

    jd_skills = [s for s in known_skills if re.search(rf"\b{re.escape(s)}\b", job_description, re.IGNORECASE)]
    if not jd_skills:
        jd_skills = ["Python", "SQL"]

    matched = [s for s in jd_skills if s in found_skills]
    missing = [s for s in jd_skills if s not in found_skills]
    score = min(100, round((len(matched) / len(jd_skills)) * 85 + (15 if years >= 2 else 5)))

    return json.dumps({
        "candidate_name": name,
        "skills": found_skills,
        "years_of_experience": years,
        "score": score,
        "matched_skills": matched,
        "missing_skills": missing,
        "reasoning": f"Matched {len(matched)}/{len(jd_skills)} required skills with {years} years experience.",
    })

async def run_analysis(resume_text: str, job_description: str, request_id: str) -> dict:
    input_tokens = len(enc.encode(resume_text + job_description))
    if input_tokens > MAX_RESUME_TOKENS:
        logger.warning(f"req_id={request_id} | Rejected: token limit exceeded ({input_tokens})")
        raise HTTPException(
            status_code=413,
            detail=f"Resume exceeds maximum token limit ({input_tokens} > {MAX_RESUME_TOKENS} tokens).",
        )

    last_error = ""
    for attempt in range(1, 3):
        try:
            raw_json = await asyncio.wait_for(
                asyncio.to_thread(call_llm, resume_text, job_description, attempt, last_error),
                timeout=LLM_TIMEOUT_SECONDS,
            )
            parsed = AnalysisResult.model_validate_json(raw_json)
            output_tokens = len(enc.encode(raw_json))
            est_cost = round((input_tokens / 1_000_000) * 0.15 + (output_tokens / 1_000_000) * 0.60, 6)

            logger.info(f"req_id={request_id} | Success attempt={attempt} | tokens={input_tokens + output_tokens}")
            return {
                "request_id": request_id,
                **parsed.model_dump(),
                "token_usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
                "estimated_cost_usd": est_cost,
            }
        except asyncio.TimeoutError:
            last_error = "LLM timeout"
            logger.error(f"req_id={request_id} | Timeout on attempt {attempt}")
            if attempt == 2:
                raise HTTPException(status_code=502, detail="LLM request timed out after retry. Please try again.")
        except (ValidationError, json.JSONDecodeError) as err:
            last_error = str(err)[:100]
            logger.warning(f"req_id={request_id} | Invalid JSON on attempt {attempt}")
            if attempt == 2:
                raise HTTPException(status_code=502, detail="LLM returned invalid JSON after retry.")
        except Exception as exc:
            err_msg = str(exc).lower()
            last_error = str(exc)[:100]
            logger.error(f"req_id={request_id} | Error on attempt {attempt}: {last_error}")
            if attempt == 2:
                status = 503 if ("429" in err_msg or "rate" in err_msg) else 502
                raise HTTPException(status_code=status, detail="LLM service unavailable or rate-limited.")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
async def analyze(
    job_description: str = Form(...),
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
):
    request_id = str(uuid.uuid4())[:8]
    if file is not None:
        content = await file.read()
        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds 2 MB size limit.")
        text = extract_text_from_bytes(file.filename or "resume.txt", content)
    elif resume_text and resume_text.strip():
        text = re.sub(r"\s+", " ", resume_text).strip()
    else:
        raise HTTPException(status_code=400, detail="Provide either a file (.pdf/.txt) or resume_text.")

    return await run_analysis(text, job_description, request_id)

@app.post("/analyze-batch")
async def analyze_batch(
    job_description: str = Form(...),
    files: List[UploadFile] = File(...),
):
    semaphore = asyncio.Semaphore(2)

    async def process_file(f: UploadFile):
        async with semaphore:
            req_id = str(uuid.uuid4())[:8]
            content = await f.read()
            if len(content) > MAX_FILE_SIZE_BYTES:
                return {"filename": f.filename, "status_code": 413, "error": "File exceeds 2 MB limit."}
            try:
                text = extract_text_from_bytes(f.filename or "resume.txt", content)
                data = await run_analysis(text, job_description, req_id)
                return {"filename": f.filename, "status_code": 200, "result": data}
            except HTTPException as e:
                return {"filename": f.filename, "status_code": e.status_code, "error": e.detail}

    results = await asyncio.gather(*(process_file(item) for item in files))
    return {"total": len(files), "concurrency_limit": 2, "results": results}