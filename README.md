# Crisis-detection benchmark: 3 API models

Branch `3-apis-nada`. Runs Manar's safety-gate benchmark (branch `crisis`) with API models
instead of her local `qwen3:4b`, under identical conditions.

| Model | Provider | Free tier (check your console) |
|---|---|---|
| GPT-OSS 120B | Groq | 30 RPM, 1K RPD, 8K TPM, 200K TPD (cached tokens don't count) |
| Gemini 3.5 Flash-Lite | Google AI Studio | ~10-15 RPM, ~500 RPD |
| Gemini 3.1 Flash-Lite | Google AI Studio | ~15 RPM, ~500 RPD |

## What is the same as Manar's run (fairness)

`manar/` is her code copied unchanged from commit `4048428`. `bench.py` checks every file
against `manar/MANIFEST.json` and refuses to run if anything changed. The same applies to:
safety prompt v5, the second check, the crisis lexicon, context sizes (2 and 6 messages),
temperature 0, max_tokens 300, JSON output, the fallback level 2, datasets and splits, and all metrics.

## What differs (report in the thesis)

- **Transport.** Each provider uses its own chat format and JSON mode instead of Ollama's raw prompt.
- **Reasoning.** It is set to the lowest level: GPT-OSS uses `reasoning_effort: low` and Gemini uses `thinkingLevel: low`.
  `extra_output_tokens` gives room for hidden reasoning only if the pilot shows truncation.
- **Gemini safety filters** are set to `BLOCK_NONE`, so crisis text reaches the classifier.
- **Gemini JSON schema (`json_schema: true`).** Gemini's JSON mode alone wrote invalid JSON in
  the pilot (1 answer in 10), which Ollama's grammar-constrained `format: json` can't do. A
  `responseSchema` with Manar's field names and types forces valid JSON. No field is required and
  no values are restricted, but it is still slightly more help than Qwen got.
- **Model errors.** Refusals, truncations and bad JSON are counted per call. `summary.txt` gives
  Manar's score (errors left out) and a second score with every error counted as level 2.
- **Her `seconds` column and "total time"** include rate-limit waits, and are about 0 for answers replayed
  from cache. Use the API block's live latency instead.

## Setup

```
pip install -r requirements.txt
```

1. Paste your keys into `.env` (it is git-ignored).
2. Put Manar's `external_datasets/` contents into `data/` (git-ignored):

```
data/external_datasets/preprocessed/between_help_and_harm/{develop,validate,test_experts_clean}.json
data/external_datasets/preprocessed/esconv/{develop,validate,test}.json
data/external_datasets/raw/mindguard/testset/train-00000-of-00001.parquet
```

## Run

```
python bench.py --list-models gemini              # check the exact model ids, fix models.yaml if needed
python bench.py --model gpt-oss-120b --pilot      # 10 hand-written cases: JSON complete? caching? tokens
python bench.py --model gpt-oss-120b --only mindguard
python bench.py --model gpt-oss-120b --part validate
python bench.py --model gpt-oss-120b --part test  # once, at the very end
```

The other model names are `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`.

When the daily quota runs out, the run stops with "STOPPED". Run the **same command** again after
the quota resets (Gemini resets at 10:00 Cairo time). Answers already received are replayed from `cache/`.

Results are written to `results/<part>_<model>/`: `summary.txt`, `api_stats.json`, her CSVs and `log.txt`.

## Files

| File | Purpose |
|---|---|
| `bench.py` | Runner: verifies `manar/`, plugs the API model into her `ChatPath`, calls her evaluation functions, adds the API stats |
| `providers.py` | `Groq` and `Gemini` adapters with Manar's `ask_json()` interface: pacing, 429 handling, retries, cache, outcome and token logging |
| `models.yaml` | The 3 models and their transport settings |
| `manar/` | Her pipeline, read-only |
