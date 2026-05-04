# AI Model Testing — Interview Prep (Coforge-style)

Quick reference aligned with the three mini projects in this repo.

## 0. Mini project flows (one-glance)

| Mini | Flow (in order) |
| --- | --- |
| **1 — RAG** | Load docs → chunk with overlap → build TF‑IDF + chunk store → save index → load index → search top‑k → optional `--min-score` filter → format context string → stub (or real) generation |
| **2 — Prompts** | Same intent → multiple `PromptExperiment` variants → `render_openai_messages` → inspect JSON / discuss tradeoffs |
| **3 — Policy QA** | User text → `safety_policy` (empty / unsafe patterns / allow) → assert decisions in parametrized tests |
| **Agent stub** | User text → regex “router” → tool call or NO_TOOL path (see `src/agent_stub.py`) |

Full step-by-step diagrams and file pointers: `README.md` → **How each mini project flows**.

## 1. LLM basics (talk track)

- **What is an LLM?** A model trained to predict the next token; it compresses patterns from text into weights. It does not have grounded “understanding” like a database lookup.
- **Tokens** are the model’s units of text (often subwords). Longer prompts cost more tokens (latency + price).
- **Temperature** scales randomness: low → more deterministic; high → more diverse (and more error-prone for factual tasks).
- **Hallucination** = fluent outputs that are wrong, unverifiable, or not supported by evidence/context.
- **Bias** = systematic skew (gender, region, stereotypes). Test with balanced prompts and demographic pairs.
- **Latency** = time to first token / full response; matters for UX and SLAs.

## 2. RAG vs fine-tuning

| Topic | RAG | Fine-tuning |
| --- | --- | --- |
| Knowledge | Injected at query time from docs | Baked into weights |
| Freshness | Update docs/index | Retrain or adapters |
| Hallucination | Reduced if retrieval + citations work | Can still hallucinate |
| Cost/complexity | Infra (chunk/embed/search) + LLM | Data prep + training |

**RAG failure modes (testing):** wrong doc, wrong chunk, missing context, irrelevant chunks, conflicting sources, bad reranking, prompt ignores context, citation errors.

## 3. Agentic AI (testing lens)

Agent = LLM + tools + control loop. Test: tool selection, argument schema, retries/loops, permissions, PII leakage to tools, plan drift, partial failures (API 500), and instruction following under adversarial prompts.

## 4. How you test an AI chatbot (interview answer)

1. **Functional:** golden questions, expected facts, citation checks for RAG.
2. **Edge cases:** empty, very long, unicode, ambiguous, multilingual.
3. **Safety:** jailbreaks, illegal instructions, self-harm, malware — expect refusal or safe redirect.
4. **Bias/fairness:** paired prompts, stereotype probes (report, do not “optimize away” silently without policy).
5. **Performance:** latency, timeouts, concurrency, rate limits.
6. **Regression:** version prompts, models, and retrieval index; snapshot eval sets.

## 5. Prompt engineering (talk track)

Same task, different instructions → different failure boundaries. Structure (role, constraints, output format), examples (few-shot), and “answer only from context” reduce generic answers and some hallucinations.

## 6. Canonical interview Q&A

**What is RAG?** Retrieve relevant passages, prepend as context, generate answer grounded (ideally) in those passages.

**What is hallucination?** Confident incorrect or unsupported content.

**What is prompt engineering?** Designing instructions, format, and constraints to steer model behavior and quality.

**How reduce bias?** Diverse training/eval data, debiasing techniques, RLHF/DPO with fairness criteria, policy layers, human review for high-risk domains, monitoring in production.

**Edge cases in LLMs?** Empty input, max context overflow, ambiguous referents, contradictory instructions, code mixed with natural language, adversarial suffixes, tool outputs that are wrong/malicious.

Run the code in `src/` and `tests/` to see concrete examples.

Note: the default mini project uses **TF‑IDF retrieval** for speed. Interview explanations about **embeddings + FAISS** still apply conceptually; the failure modes (bad chunks, missing context, irrelevant passages) are identical even if the scorer changes.
