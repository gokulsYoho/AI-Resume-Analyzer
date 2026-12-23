​# AI Resume Analyzer
​
## Purpose
A FastAPI service that parses `.pdf` and `.txt` resumes, extracts structured candidate data using an LLM with Pydantic validation and retries, scores candidate fit against a job description, and logs token usage and estimated cost.
​
## Architecture
- **Ingestion & Validation:** Extracts text with PyMuPDF, validates file type/size, and enforces token limits.
- **LLM Extraction & Scoring:** Loads `LLM_API_KEY` from `.env`, applies request timeouts and automatic retries on invalid JSON, and validates outputs against a strict Pydantic schema.
- **Evaluation & Testing:** Automated `pytest` suite with mocked LLM calls plus golden-set precision/recall benchmarking.
​
## Setup & Run Steps
1. Install dependencies:
   ```bash
   pip install fastapi uvicorn python-multipart pymupdf tiktoken pydantic python-dotenv pytest pytest-cov
   ```
2. Configure environment variables locally in `.env` (see `.env.example` for required keys: `LLM_API_KEY`, `MAX_RESUME_TOKENS`, `MAX_FILE_SIZE_MB`, `LLM_TIMEOUT_SECONDS`).
3. Start the API server:
   ```bash
   uvicorn Task5:app --reload
   ```
4. Open Swagger UI at `http://127.0.0` or run tests with `pytest -v --cov=Task5`.
​
## Example `curl`
```bash
curl -X GET http://127.0.0
​
curl -X POST http://127.0.0 \
  -F "job_description=Looking for a Python FastAPI and SQL developer" \
  -F "resume_text=Arjun S has 4 years of experience in Python, FastAPI, and SQL."
```
​
## Limitations & Fairness Note
- **Limitations:** Scanned image-only PDFs without selectable text cannot be parsed without OCR, and strict keyword checks may miss equivalent tools.
- **Fairness Note:** Automated LLM scores can reflect historical biases in training data and must only assist human recruiters—a human must review borderline candidates and make all final hiring decisions.
​
## Demo Q&A
- **Can it be wrong?** Yes—unusual resume layouts or non-standard skill phrasing can reduce accuracy, so schema validation and human review are required.
- **How do you stop bias?** Score strictly against explicit job skills at `temperature=0`, track golden-set precision/recall, and keep a human in the loop.