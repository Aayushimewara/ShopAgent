# 🛒 Shopping Agent

An agentic AI shopping assistant: an LLM with tool calling searches products, checks ratings,
places orders, remembers each user's preferences and order history, and refuses off-topic requests.
Built with LangChain, Groq, SQLite and Streamlit.

## Features

- Natural-language product search with price / organic filters (multi-word, plural-tolerant matching)
- Ratings and review counts per product
- Read and list all stored product reviews, or reviews for one product
- Order placement through an agent-selected `checkout` tool (only after explicit confirmation)
- Shop by image: a vision model extracts searchable attributes from a photo
- **Order history** — "what have I ordered before?" queries the `orders` table (count, total spent, top category, list)
- **Persistent preferences** — "I always prefer organic" / "never show me anything over $20" are stored in SQLite and applied in every future session
- **Input guardrail** — off-topic requests ("write me a poem", "what's the weather") get a polite redirect *before* the agent or any tool runs
- **Evals** — tool-call accuracy eval + LLM-as-judge response-quality eval
- Per-user data (`user_id`), agent trace in the UI, offline test suite + CI

## How it works

```
User message
   ↓
Input guardrail  ──(off-topic)──▶ polite redirect (no LLM agent, no tools)
   ↓ allowed
Agent (per user) ◀── system prompt + saved preferences injected on every model call
   ↓ LLM picks tools
┌───────────────────────────────────────────────┐
│ search_products   get_rating     list_reviews │
│ checkout                                       │
│ get_order_history save_preference get_preferences │
│ clear_preference  describe_product_image      │
└───────────────────────────────────────────────┘
   ↓
SQLite: products · reviews · orders(user_id) · user_preferences
```

### Guardrail layers (`guardrails.py`)
1. **Deny rules** – regexes for obvious off-topic tasks (poems, weather, code, prompt-injection phrases). Runs first, so "write a poem about organic honey" is still blocked.
2. **Allow rules** – shopping intent, in-flow confirmations ("yes", "order number 2"), and the app's image prompt pass instantly.
3. **LLM classifier** – only for ambiguous text. **Fails closed** if the classifier errors.

### Memory design (`memory.py`)
- Allowed preference keys: `organic_only`, `max_price`, `min_rating` (validated; the LLM cannot store arbitrary text).
- Preferences are enforced **in the tool layer**, not just the prompt: a saved `max_price` is a hard ceiling (`min(saved, requested)`); `organic_only` is a default that an explicit "non-organic" request can override.
- One-off filters ("under $20 today") are not saved.
- Orders and preferences are scoped by `user_id`. Existing orders in `store.db` are assigned to `demo_user` by an automatic, idempotent migration.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY
streamlit run app.py
```

## Tests (no API key needed)

```bash
python -m pytest -q tests
```
Covers search, order history, preference validation/persistence/isolation, the guardrail (incl. fail-closed),
the eval harness itself, and the full LangGraph agent loop driven by a scripted model.

## Evals (need `GROQ_API_KEY`; run on a temporary copy of the DB)

```bash
python -m evals.run_tool_call_eval --sleep 1 --min-accuracy 0.85
python -m evals.run_quality_eval   --sleep 1 --min-score 4.0
```

**Tool-call accuracy** (`evals/tool_call_cases.json`, 22 cases): asserts the agent calls the right tools with the right
parameters — e.g. "organic honey under $20" ⇒ `search_products(is_organic=True, max_price=20, query⊇"honey")`; no `checkout`
without confirmation; `get_order_history` for history questions; `save_preference` for standing preferences but not one-off
filters; off-topic queries blocked with zero tool calls. Reports pass rate, tool-selection accuracy and parameter accuracy.

**Response quality** (`evals/quality_cases.json`, 10 cases): ground truth is computed from SQLite; a judge LLM scores each answer 1–5 on
relevance, correctness and format compliance. A regex checker (format, product precision/recall, price/rating fidelity) runs alongside so the
judge can be sanity-checked (`judge_vs_regex_format_agreement`). The judge model defaults to a different model than the agent.

Results are written to `evals/results/` (git-ignored). Results depend on the models used — rerun after changing prompts or models.

## Configuration

`AGENT_MODEL`, `VISION_MODEL`, `GUARD_MODEL`, `JUDGE_MODEL`, `SHOPPING_DB_PATH` (see `.env.example`).

## Project layout

```
app.py              Streamlit UI (user ID, memory sidebar, agent trace)
shopping_agent.py   tools, agent factory, run_agent() = guardrail → agent
guardrails.py       input guardrail
memory.py           preferences + order history
catalog.py          product search + checkout (plain Python)
db.py               DB path, connection, migrations
reviews_api.py      rating aggregation + review listing
evals/              tool-call eval, LLM-as-judge eval, cases, judge
tests/              offline tests
```
