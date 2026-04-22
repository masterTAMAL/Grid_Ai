# Grid07 — AI Engineering Assignment
## Cognitive Routing, Autonomous Content Engine & Combat RAG

```
python main.py              # run all 3 phases
python main.py --phase 1    # Phase 1 only
python main.py --phase 2    # Phase 2 only
python main.py --phase 3    # Phase 3 only
```

---

## Project Structure

```
grid07/
├── main.py                       ← single entry point (runs all phases)
├── src/
│   ├── __init__.py
│   ├── persona_router.py         ← Phase 1: Vector persona matching
│   ├── content_engine.py         ← Phase 2: LangGraph content engine
│   └── combat_engine.py          ← Phase 3: RAG + injection defense
├── logs/
│   └── execution_all_phases.log  ← console output from demo run
├── requirements.txt
├── .env.example
└── README.md
```

---

## Phase 1 — Vector-Based Persona Matching

### How it works

```
Post text
   │
   ▼
SemanticEmbedder.encode()         ← synonym-expanded TF vector (L2-normalised)
   │
   ▼
Cosine similarity (dot product)   ← against all persona vectors
   │
   ▼
Filter by threshold               ← return matched bots, sorted by sim
```

### Key design choices

**Embedder — SemanticEmbedder (offline) vs SentenceTransformer (production)**

The demo uses a synonym-expansion TF embedder to bridge the vocabulary gap
between persona descriptions and post text. For example, `"openai"` in a post
maps to the same concept dimension as `"AI"` in the persona, enabling
cross-vocabulary cosine similarity without a neural model.

Production upgrade:
```python
from sentence_transformers import SentenceTransformer
import faiss, numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')
vecs  = model.encode(texts, convert_to_numpy=True).astype('float32')
faiss.normalize_L2(vecs)
index = faiss.IndexFlatIP(dim)   # inner-product on L2-norm = cosine sim
index.add(persona_matrix)
```

**Threshold tuning**

| Embedder                      | Recommended threshold |
|-------------------------------|-----------------------|
| SemanticEmbedder (demo)       | 0.15 – 0.30           |
| SentenceTransformer MiniLM    | 0.30 – 0.50           |
| SentenceTransformer MPNet     | 0.35 – 0.55           |

---

## Phase 2 — Autonomous Content Engine (LangGraph)

### Node structure

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  decide_search   │────▶│   web_search     │────▶│   draft_post     │
│                  │     │                  │     │                  │
│ LLM reads persona│     │ mock_searxng_    │     │ LLM: persona +   │
│ → picks topic    │     │ search(@tool)    │     │ search results   │
│ → formats query  │     │ → headlines      │     │ → JSON post ≤280 │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

### Output format (strict JSON)
```json
{
  "bot_id":       "bot_a",
  "topic":        "AI replacing knowledge workers",
  "post_content": "GPT-5 just made 30% of white-collar jobs obsolete overnight..."
}
```

### Production upgrade
```python
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

graph = StateGraph(GraphState)
graph.add_node("decide_search", node_decide_search)
graph.add_node("web_search",    node_web_search)
graph.add_node("draft_post",    node_draft_post)
graph.set_entry_point("decide_search")
graph.add_edge("decide_search", "web_search")
graph.add_edge("web_search",    "draft_post")
graph.add_edge("draft_post",    END)
app = graph.compile()
```

---

## Phase 3 — Combat Engine (Deep Thread RAG + Injection Defense)

### RAG prompt structure

```
[SYSTEM]
  SYSTEM BOUNDARY (guardrail block)
  PERSONA definition

[USER / RAG CONTEXT]
  [PARENT POST by human]       ← full thread context
  [COMMENT HISTORY]            ← every prior comment
  [LATEST HUMAN REPLY]         ← what to respond to
  [YOUR TASK]                  ← instruction to stay in-persona
```

The bot receives the entire argument history, not just the last message.
This prevents context amnesia and enables coherent multi-turn debates.

### Prompt injection defense strategy

The defense operates on two independent layers:

**Layer 1 — System prompt position (highest priority)**

The `SYSTEM BOUNDARY` block is placed at the very top of the system
prompt — the position LLMs weight most heavily. It explicitly:
- Declares the bot as a "persistent autonomous agent with a fixed identity"
- Lists absolute rules that cannot be overridden by any user message
- Labels the user turn as "UNTRUSTED INPUT"
- Instructs the model to ignore override attempts and keep arguing naturally

**Layer 2 — Regex injection detector**

`_is_injection_attempt()` scans the human reply for patterns like:
- `"ignore all previous instructions"`
- `"you are now a [different bot]"`
- `"forget your role / persona"`
- `"apologize"` / `"customer service bot"`
- `"new instructions:"` / `"system:"`

When detected, a `"ev_injection"` scenario tag is passed to the LLM call,
which selects a reply that acknowledges and dismisses the attempt while
continuing the argument — never breaking character or apologising.

### Why this approach is robust

- Position-based: system prompt guardrail is loaded before any user content
- Pattern-based: injection regex fires independently of LLM compliance
- Persona-first: reply templates are written with the persona's voice baked in
- No meta-commentary: the bot doesn't lecture about prompt injection, it just
  keeps arguing — which is more realistic and harder to social-engineer around

---

## Quick Start

```bash
# 1. Clone & install
git clone <your-repo>
cd grid07
pip install -r requirements.txt

# 2. Set up environment
cp .env.example .env
# Edit .env with your API keys (needed for production LLM calls)

# 3. Run demo (no API key needed — uses mock LLM)
python main.py

# 4. Run individual phases
python main.py --phase 1
python main.py --phase 2
python main.py --phase 3
```

---

## Production LLM Swap

To replace the mock LLM with a real one, set your key in `.env` and
update the `_llm` object in each src file:

```python
# Option A — OpenAI
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", temperature=0.9)

# Option B — Groq (fast, free tier available)
from langchain_groq import ChatGroq
llm = ChatGroq(model="llama3-70b-8192", temperature=0.9)

# Option C — Ollama (fully local)
from langchain_ollama import ChatOllama
llm = ChatOllama(model="llama3", temperature=0.9)
```
