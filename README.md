# AI Model Testing — Interview Prep Mini Project

Hands-on practice for an **AI testing / LLM QA** style interview (RAG, prompts, safety, evaluation).

## What is inside

- **Concept notes:** `docs/INTERVIEW_PREP.md`
- **Mini project 1 — RAG + failure testing:** `src/rag_*`, `src/ollama_client.py` (optional local LLM), `scripts/build_index.py`, `scripts/demo_rag.py`, `tests/test_rag_*.py`
- **Mini project 2 — prompt variants:** `src/prompt_variants.py`, `scripts/run_prompt_experiments.py`
- **Mini project 3 — QA scenario harness:** `src/chatbot_policy.py`, `tests/test_ai_scenarios.py`
- **Tiny agent router demo:** `src/agent_stub.py`, `tests/test_agent_stub.py`
- **Sample knowledge base (replace with your PDFs):** `data/documents/`

## How each mini project flows (end-to-end)

### Mini project 1 — RAG + failure testing

Indexed offline, queried online. Default retrieval is **TF‑IDF vectors + cosine similarity** (not neural embeddings); the *testing story* (chunking, retrieval quality, context → model) is the same as embedding + vector DB stacks.

1. **Ingest** — Read files from `data/documents/` (`.pdf`, `.txt`, `.md`) via `load_documents_from_dir` in `src/documents.py`.
2. **Chunk** — Split each document’s text into overlapping segments (`chunk_text` in `src/chunking.py`) so search hits are smaller than whole files.
3. **Index (“vector space”)** — Fit a `TfidfVectorizer` on all chunk texts and store a sparse similarity matrix plus the chunk list (`RagVectorStore` in `src/rag_store.py`).
4. **Persist** — `scripts/build_index.py` saves a pickle under `--out` (default `artifacts/index/`, file `tfidf_store.pkl`).
5. **Retrieve** — `scripts/demo_rag.py` loads the index, runs `search(query, k)`, optionally drops low scores with `--min-score`.
6. **Context** — Top chunks are merged into one prompt context string (`format_context` in `src/rag_pipeline.py`).
7. **Generate** — By default `stub_llm_answer` prints a placeholder (no API). Pass **`--ollama`** on `scripts/demo_rag.py` to call a **local Ollama** server instead (`src/ollama_client.py` uses the standard library only—no extra pip package for the client).

```mermaid
flowchart LR
  subgraph index_build [Index build - offline]
    D[Documents on disk] --> L[Load text]
    L --> C[Chunk overlap]
    C --> V[TF-IDF matrix plus chunks]
    V --> P[Save artifacts or index]
  end
  subgraph query_path [Query - online]
    Q[User query] --> S[Search top-k]
    S --> F[Format context]
    F --> G[Stub or real LLM]
  end
  P -.-> S
```

### Mini project 2 — Prompt variants

No model call in the default script: you compare **prompt shapes** for the same intent.

1. **Define variants** — `loan_prompts()` in `src/prompt_variants.py` returns several `PromptExperiment` objects (same topic, different system/user instructions).
2. **Normalize to API shape** — `render_openai_messages()` turns each experiment into `system` + `user` chat messages (what many APIs expect).
3. **Inspect** — `scripts/run_prompt_experiments.py` prints each variant as JSON so you can discuss structure, tone, and risk disclosure in interviews.

```mermaid
flowchart LR
  T[Topic e.g. loan] --> V[PromptExperiment list]
  V --> M[OpenAI-style messages]
  M --> Out[Print or log for comparison]
```

### Mini project 3 — QA-style policy tests

1. **Input** — Raw user string goes to `safety_policy()` in `src/chatbot_policy.py`.
2. **Policy** — Empty input → refuse; otherwise regex patterns flag a small “unsafe” set → **refuse**; else **allow** (real products add more layers).
3. **Test** — `tests/test_ai_scenarios.py` uses a parametrize table (category tags mirror QA: functional / safety / edge).

```mermaid
flowchart TD
  U[User message] --> E{Empty?}
  E -->|Yes| R1[REFUSE]
  E -->|No| P[Pattern match unsafe list]
  P -->|Hit| R2[REFUSE]
  P -->|No| A[ALLOW]
```

### Tiny agent router (`src/agent_stub.py`)

1. **Parse** — `parse_tool_intent()` uses a tiny regex (e.g. “weather in \<city\>”) instead of an LLM.
2. **Route** — If a tool name matches, `run_stub_agent()` calls the corresponding function from a `tools` dict; otherwise it returns a **NO_TOOL** string.

Use `tests/test_agent_stub.py` to see expected routing behavior.

## Setup

```bash
cd /Users/emk/Documents/ai-model-testing-interview-prep
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Default retrieval uses **TF‑IDF + cosine similarity** (fast install). Optional `sentence-transformers` + `faiss-cpu` are listed in `requirements.txt` comments if you want the “classic” embedding stack.

## Mini project 1: build index + query

```bash
cd /Users/emk/Documents/ai-model-testing-interview-prep
source .venv/bin/activate
python scripts/build_index.py --docs data/documents --out artifacts/index
python scripts/demo_rag.py --index artifacts/index --query "What is a fixed deposit?"
python scripts/demo_rag.py --index artifacts/index --query "What is quantum entanglement in banking FD docs?"
python scripts/demo_rag.py --index artifacts/index --query "What is quantum entanglement in banking FD docs?" --min-score 0.25
# With a local Ollama model (see "Optional: local LLM with Ollama"):
python scripts/demo_rag.py --index artifacts/index --query "What is a fixed deposit?" --ollama
```

Interview angles:

- The **unrelated** question often still retrieves *something* (lexical overlap). Use `--min-score` to simulate a production guardrail: weak retrieval → empty context → safer “I don’t know” stub output.
- A **vague** query often causes **wrong retrieval** unless you add query rewriting, metadata filters, or hybrid search.

Add real PDFs by dropping files into `data/documents/` (supported: `.pdf`, `.txt`, `.md`).

## Mini project 2: prompt engineering experiments

```bash
python scripts/run_prompt_experiments.py
```

This prints the same banking intent (`loan`) under multiple prompt shapes — useful to discuss **relevance**, **structure**, and **risk disclosure**.

## Mini project 3: test like QA

```bash
pytest -q
```

Open `tests/test_ai_scenarios.py` and extend the table with your own cases (safety, bias probes, edge inputs).

## Optional: local LLM with Ollama

Use this when you want **real answers** on your machine without wiring OpenAI.

1. **Install and run Ollama** — Download from [https://ollama.com](https://ollama.com). On macOS the app usually keeps the API listening on `http://127.0.0.1:11434`; otherwise start the daemon (`ollama serve` in a terminal).
2. **Pull a model** — The demo defaults to **`llama3.2`**. Example: `ollama pull llama3.2`. The name must match what you pass to **`--ollama-model`** (see `ollama list`).
3. **Query with generation** — After building the index (see above):

```bash
python scripts/demo_rag.py --index artifacts/index --query "What is a fixed deposit?" --ollama
```

Use **`--ollama-model`** to pick another tag (e.g. `mistral`, `llama3.2:latest`) and **`--ollama-url`** if the API is not on the default `http://127.0.0.1:11434`.

**Behavior notes**

- Retrieval is unchanged (still TF‑IDF + `format_context`). Ollama only replaces the **generation** step.
- If retrieval returns **no context** (empty hits or everything below **`--min-score`**), the script still prints the **stub** answer so you are not sending an empty-context chat by accident.

## Optional: real LLM generation (OpenAI)

Uncomment `openai` in `requirements.txt`, copy `.env.example` → `.env`, and wire a client where `stub_llm_answer` is used.

## Project layout

```
data/documents/          # knowledge files (PDF/TXT/MD)
artifacts/index/         # saved TF-IDF store (pickle; local)
src/                     # library code
scripts/                 # runnable demos
tests/                   # pytest suite
docs/INTERVIEW_PREP.md    # condensed interview notes
```
