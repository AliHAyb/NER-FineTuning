# NER Fine-Tuning Project

Fine-tune Qwen3-0.6B for conversational Named Entity Recognition on crime reports with LoRA, convert to GGUF, and serve via FastAPI. This is the extraction component of a Master's thesis on local GraphRAG for crime report analysis — the graph/agent system it feeds into lives in the sibling [`Agentic-GraphRAG`](../../new-projects/Agentic-GraphRAG) repo.

## Why it's interesting

General-purpose LLMs are unreliable extractors: they hallucinate entities that aren't in the text and don't reliably return valid JSON, which is a real problem when the output needs to be fed straight into a downstream system (a database, a graph, an API) without a human checking every response. This project fine-tunes a small (0.6B parameter) model specifically for that constraint — strict JSON output, explicit empty lists when nothing is found — and measures whether fine-tuning actually closes that gap, not just whether accuracy goes up. The evaluation includes structural metrics (valid-JSON rate, schema conformity, exact-set match) alongside the usual precision/recall/F1, because for this use case a mostly-right answer that fails to parse is worse than a slightly-wrong one that doesn't.

It also runs small enough (0.6B params, quantized to GGUF) to serve locally via FastAPI + llama.cpp — no external API calls, no data leaving the machine.

## Features

- Multi-turn conversational training format (system prompt → report text → per-entity questions)
- LoRA-based fine-tuning for memory efficiency
- Fuzzy-matching evaluation (85% similarity threshold) alongside exact-match metrics
- GGUF conversion for quantized local inference
- FastAPI REST endpoint, Dockerized

## Tech stack

Python · Hugging Face `transformers`/`datasets`/`peft`/`trl` · LoRA (via `peft`) · `llama-cpp-python` (GGUF inference) · FastAPI + `uvicorn` · Weights & Biases (training tracking) · Docker

## Installation

```bash
git clone <repository-url>
cd NER-FineTuning

# Install dependencies
uv sync

# Create .env file (only needed for training, not for serving the API)
echo "HF_TOKEN=your_huggingface_token" > .env
echo "WANDB_API_KEY=your_wandb_api_key" >> .env
```

## Dataset

JSONL, one multi-turn conversation per line:

```json
{
  "conversation": "You are an assistant that extracts entities from crime reports.\nUser: Text:\n[Crime report text]\nAssistant: I've read this text.\nUser: Extract all locations mentioned.\nAssistant: {\"locations\": [\"Main Street\", \"Downtown\"]}\nUser: Extract all dates mentioned.\nAssistant: {\"dates\": [\"January 15, 2024\"]}"
}
```

**Structure:** system prompt → `User: Text:\n[document]` → `Assistant: I've read this text.` → per-entity question → JSON answer `{"entity_type": ["value1", "value2"]}`.

The full dataset (250 training + 50 test conversations, all synthetic) lives in `data/full/` and is gitignored — only a small published sample is tracked in `data/samples/`. `train.py` and `test_inference.py` read from `data/full/` by default; point them at your own data by editing `DATASET_PATH`/`TEST_DATASET_PATH` in `src/train.py`.

## Usage

All commands below are run from the project root.

### Step 1: Train the model

```bash
uv run src/train.py
```

**Outputs to `best_model/`:** `lora_adapter/` (model weights), `metrics_*.json` (evaluation results), `training_history.json`, `summary_report.txt`.

**Training config:** batch size 1, gradient accumulation 16, learning rate 2.4e-5, LoRA rank 16, max sequence length 1536, 6 epochs.

### Step 2: Convert to GGUF

```bash
uv run src/convert_to_gguf.py
```

Merges the LoRA adapter with the base model and converts to GGUF (Q4_K_M quantization).

### Step 3: Run the API

**With Docker** (runs steps 1–2 automatically if `best_model/model.gguf` doesn't exist yet — but step 1 still needs to be run manually first, since training isn't part of the image build):

```bash
docker compose up
```

**Without Docker:**

```bash
uv run src/convert_to_gguf.py   # if not already done
uv run src/api.py
```

API runs at `http://localhost:8347`.

**Example request:**
```bash
curl -X POST "http://localhost:8347/infer" \
  -H "Content-Type: application/json" \
  -d '{
    "report_text": "On January 15, 2024, officers responded to 123 Main Street.",
    "question": "Extract all dates and locations mentioned."
  }'
```

**Response:**
```json
{
  "raw_response": "{\"dates\": [\"January 15, 2024\"], \"locations\": [\"123 Main Street\"]}",
  "json_response": {
    "dates": ["January 15, 2024"],
    "locations": ["123 Main Street"]
  },
  "conversation_history": ["..."]
}
```

## Results

Evaluated on a held-out 50-conversation test set (850 total entity predictions):

| Metric | Before fine-tuning | After fine-tuning | Gain |
|---|---|---|---|
| Precision | 0.4650 | 0.7388 | +0.2738 |
| Recall | 0.7278 | 0.8284 | +0.1006 |
| F1 score | 0.5675 | 0.7810 | +0.2135 |
| Set-Exact-Match | 0.4953 | 0.7694 | +0.2741 |
| Empty-set accuracy | 0.0252 | 0.6387 | +0.6135 |
| Valid JSON rate | 100% | 100% | — |

The valid-JSON rate was already perfect before fine-tuning — the real problem fine-tuning fixed was the base model hallucinating plausible-but-absent entities (empty-set accuracy: ~3% → ~64%) and returning the wrong *set* of entities even when individual extractions looked reasonable (Set-Exact-Match roughly doubled). Full metric definitions:

- **Precision/Recall/F1** — entity extraction accuracy, with fuzzy matching (85% similarity threshold) counting near-exact string matches as correct
- **Set-Exact-Match** — the model returned the complete, correct set of entities with no additions or omissions
- **Empty-Set Accuracy** — the model correctly returned an empty list when no relevant entities were present, instead of inventing one
- **Valid JSON % / Schema Valid %** — the output parses as JSON and matches the expected key/value schema

## Model configuration

- **Base model:** Qwen/Qwen3-0.6B
- **Precision:** BF16
- **LoRA:** r=16, alpha=32, dropout=0.05
- **LoRA targets:** q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

## Project structure

```
src/
  train.py               Training script
  convert_to_gguf.py     LoRA merge + GGUF conversion
  api.py                 FastAPI server
  inference_gguf.py      GGUF inference helper
tests/
  test_api.py            HTTP client test against a running API
  test_inference.py      Direct inference test against best_model/model.gguf
notebooks/
  kaggle_prototype.ipynb Original Kaggle prototype train.py was built out from
data/
  samples/                Small published slice of the dataset
  full/                   Full 250+50 conversation dataset (gitignored)
best_model/               Trained LoRA adapter + evaluation metrics + GGUF model (generated)
```

## License

MIT — see [LICENSE](LICENSE).
