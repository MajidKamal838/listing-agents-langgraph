# Listing Agents (LangGraph)

A multi-agent pipeline that writes marketplace listings (title, description, 13 tags) for handmade jewelry. A **planner** picks marketing angles, several **writers** draft listings **in parallel**, and a **judge** scores them and either approves the best one or sends feedback for another round.

The main goal is reliability: small local models fail often (broken JSON, wrong tag counts, made-up prices), so every agent handles failure and the run always ends with a clear status.

Built from my real experience running a handmade jewelry store on Etsy, Shopify and Amazon. Runs locally with [Ollama](https://ollama.com).

## The graph

```mermaid
flowchart LR
    S([START]) --> P[planner]
    P -- one Send per angle --> W1[writer: gift]
    P --> W2[writer: craftsmanship]
    P --> W3[writer: everyday style]
    W1 --> J[judge]
    W2 --> J
    W3 --> J
    J -- not good enough, rounds left --> P
    J -- approved or out of rounds --> F[finalize] --> E([END])
```

| Step | What it does |
|---|---|
| **plan** | Chooses the audience, 3 different angles and search keywords |
| **parallel** | LangGraph `Send` runs one writer per angle at the same time; results merge through a state reducer |
| **judge** | Deterministic rule checks (Etsy limits, real price, material mentioned) + LLM score. A draft that breaks rules can't win by sounding nice: final score = min(LLM score, rule score) |
| **failures** | See below |

## Failure handling

| Failure | What happens |
|---|---|
| Planner returns bad JSON / too few angles | Falls back to a default plan, logs it, keeps going |
| Writer breaks rules (too many tags, wrong price…) | Retries up to 3 times, with the exact problems fed back (self-correction) |
| Writer's model call fails every time | That angle is dropped; the other writers continue |
| Judge's model call fails | Uses rule-based score only |
| Best draft still not good enough | Planner gets the judge's feedback and runs another round (max 2) |
| Everything fails | Run still finishes with status `failed` and a full failure log |
| A later round is worse | The best draft from any round is kept |

Final status is one of `approved`, `needs_human_review` or `failed`, saved with all failures to `output/<product>.json`.

**Chaos mode** fails a share of model calls on purpose to show this working:

```bash
python run.py examples/silver_crescent_ring.json --chaos 0.3
```

## Setup

```bash
ollama pull gemma3:1b

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
python run.py examples/silver_crescent_ring.json
python run.py examples/turquoise_earrings.json
python run.py --graph           # print the compiled graph as Mermaid
```

Settings via environment variables: `CHAT_MODEL`, `N_ANGLES`, `MAX_ROUNDS`, `WRITER_ATTEMPTS`, `ACCEPT_SCORE`.

## Tests

```bash
pytest
```

Tests use a fake model (no Ollama needed) and cover: rule checks, the happy path with parallel writers, planner fallback, writer retries, total failure still finishing cleanly, and rule-breaking drafts being sent back for revision.

## Next steps

- [ ] Record approval rate and average rounds over 20 products, with and without chaos mode
- [ ] Try a bigger model as judge only (e.g. `gemma3:4b`) and compare
- [ ] Add a human-in-the-loop step with LangGraph interrupts for `needs_human_review`
