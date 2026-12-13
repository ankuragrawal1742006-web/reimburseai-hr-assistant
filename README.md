# ReimburseAI

ReimburseAI is a RAG-powered HR assistant for the fictional TechNova organization. It retrieves cited policy passages and selected employee records to answer with the right employee context, while saving profiles, dated records, and conversations in SQLite. The included rules and employee examples are demonstration data, not a real employer policy or employee record.

## Requirements

- Python 3.11 or later
- Node.js 20 or later and npm
- A Google Gemini API key to generate answers and run live evaluations

The app deliberately does not invent an answer when Gemini is unconfigured. You can inspect the sample policy, index PDFs, and use the dashboards before setting a key; chat/evaluation requests return an actionable configuration error.

The example model IDs are `gemini-3.5-flash-lite` for baseline/simple requests and `gemini-3.8-flash` for complex optimized requests. Check the [current Gemini model catalog](https://ai.google.dev/gemini-api/docs/models) before deployment. The example standard-tier rates reflect the published December 2026 rates; Gemini 3.8 Flash rates are scheduled to change on 1 January 2027, so update the environment values then using [Google's current pricing](https://ai.google.dev/gemini-api/docs/pricing).

## Run locally

From the repository root, open two terminals.

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item ..\.env.example ..\.env
# Edit ..\.env and set GEMINI_API_KEY, then:
uvicorn main:app --reload --port 8000
```

The API docs are at [http://localhost:8000/docs](http://localhost:8000/docs), and health is at [http://localhost:8000/health](http://localhost:8000/health).

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). If the backend is hosted elsewhere, set `VITE_API_URL` before starting Vite, for example `$env:VITE_API_URL='https://your-api.example'`.

## Run access-control checks

From the `backend/` directory, run `python -m unittest discover -s tests -v`. The tests use a temporary SQLite database and a stubbed model response, so they do not call Gemini or change the live demo data.

## Using the app

1. Sign in with the local demo accounts:
   - Admin: `admin@technova.demo` / `TechNova!2026`
   - Aarav Mehta: `aarav.mehta@example.com` / `AaravDemo!2026` — 12 annual leave days remain
   - Maya Rao: `maya.rao@example.com` / `MayaDemo!2026` — 5 annual leave days remain
   - Rohan Shah: `rohan.shah@example.com` / `RohanDemo!2026` — 1 annual leave day remains
2. Employees see only their own profile, records, and conversations. Administrators can view all employees and manage their profiles, records, and account passwords.
3. Open **HR Assistant** and choose **Baseline** or **Optimized**. Employees are automatically tied to their own record. Administrators can select an employee or ask a general policy question.
4. Responses use RAG over uploaded policies and the selected employee's saved records, with citations showing source document, page/record, section, and relevance. Employee-specific answers bypass the shared semantic cache.
5. Use **Employee Records** to create or edit profiles and save dated leave, reimbursement, benefits, training, performance, or other HR records. Creating an employee also creates their login; give them their email and initial password.
6. Conversation turns, the selected employee, and execution records are persisted locally. Employee conversations are private to that login; administrators can review all conversations.
7. In **Policy Management**, upload a PDF (maximum 15 MB), re-index, or remove it. Duplicate content is detected by content hash. Removing/re-indexing a policy clears the semantic answer cache.
8. The preloaded demo knowledge base includes the reimbursement policy and a broader TechNova HR handbook for leave, holidays, payroll, benefits, workplace conduct, IT/security, onboarding, performance, safety, grievances, and separation. These are fictional assumptions.
9. In **Policy Management**, upload an updated PDF using the same filename as an existing document to replace and re-index that document. The old file, chunks, and semantic cache entry are replaced together. You can also upload a new policy as a separate PDF, re-index it, or delete it.
10. Administrators can compare real runs in **Cost Analytics** and run **Evaluation**. Evaluation sends 30 live model requests and incurs provider usage charges.

The preloaded policies are included as formatted PDFs and editable Markdown sources in `sample_policies/`. On startup, the backend extracts each PDF page by page and indexes it; existing database indexes are updated when a bundled sample's content changes.

## Modes and retrieval

- **Baseline** disables semantic caching, uses a fixed configured model, retrieves a wider policy context, and retains full conversation history.
- **Optimized** uses a high-threshold semantic cache scoped to the current policy version, simple/complex model routing, a smaller evidence set, and bounded recent conversation history.
- Both modes use the same corpus. Similarity scores use local token vectors with reimbursement-specific synonym expansion. This offline implementation does not require a hosted embeddings API.
- Citations are returned as source metadata and the Gemini prompt is instructed to answer only from retrieved evidence and identify policy gaps.

## Cost methodology

Each successful chat request stores a stage trace and cost record. Gemini token counts use provider usage metadata when available, with a clearly marked estimate fallback. LLM rates, USD-to-INR conversion, local compute, infrastructure allocation, and ingestion amortization are configurable in `.env.example`. Local embedding/retrieval/reranking and infrastructure are estimates, not invoices. Vector search does not count as LLM tokens. Evaluation requests are ordinary instrumented executions.

Cost environment settings:

- `GEMINI_INPUT_USD_PER_MILLION`, `GEMINI_OUTPUT_USD_PER_MILLION`
- `GEMINI_COMPLEX_INPUT_USD_PER_MILLION`, `GEMINI_COMPLEX_OUTPUT_USD_PER_MILLION`
- `ENABLE_CHROMA`, `EMBEDDING_MODEL`, `ENABLE_CROSS_ENCODER`, `RERANKER_MODEL`
- `USD_TO_INR`
- `LOCAL_COMPUTE_USD_PER_SECOND`, `INFRA_USD_PER_QUERY`
- `INGESTION_AMORTIZATION_QUERIES`

For a defensible comparison, verify the model and current provider prices, then ask the same set of questions in both modes. Cost results are only shown for completed executions; accuracy is only shown for completed evaluation runs.

## Data and limitations

- SQLite is the persistent local database for documents, chunks, employee profiles and records, sessions, conversations, cache entries, execution records, and evaluation reports. Set `DATABASE_PATH` to change its location.
- Uploaded PDFs are stored under `backend/data/uploads`. The included `.gitignore` excludes local data and secrets.
- PDF text extraction uses PyMuPDF. Scanned/image-only PDFs need OCR, which is not currently included.
- The default retrieval is an offline local term-vector implementation with reimbursement synonym expansion and persistent SQLite chunks. To enable Sentence Transformers embeddings with persistent ChromaDB, install `backend/requirements-vector.txt` and set `ENABLE_CHROMA=true`. To use the optional CrossEncoder reranker, also set `ENABLE_CROSS_ENCODER=true`. Model IDs are configurable; first use downloads model weights and uses local compute.
- Redis and MongoDB are not required; SQLite provides persistent local storage. Employee profile and record context is sent to Gemini when selected in the HR Assistant. This prototype uses local password accounts and signed session cookies, not organization SSO; replace the published demo credentials and add deployment-specific security controls before exposing it beyond localhost.
- Infrastructure and local compute figures are configurable estimates. Accuracy is a deterministic phrase-criteria proxy, not a human-reviewed quality score.
- The default model names and price assumptions may need updating for your Google account and current provider pricing.

## Project layout

```text
backend/main.py                 FastAPI routes, persistence, RAG and cost engine
backend/requirements.txt        Python dependencies
frontend/src/App.jsx            React pages and live API integration
frontend/src/styles.css         Responsive dark SaaS interface
sample_policies/                Reimbursement policy source
.env.example                    Backend configuration template
```

