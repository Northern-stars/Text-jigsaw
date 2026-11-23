# Chapter context extraction

`chapter_context.py` reads OCR that is already present in the raw annotations
and creates one JSONL record per provisional chapter with an LLM summary prompt.
By default it performs no network calls. Add `--summarize` to call OpenAI Chat
Completions through the OpenAI Python SDK.

```bash
python Data/manga109_chapter_context.py \
  --input-dir Data/Manga109 \
  --output-dir Data/chapter_context

python Data/mangazero_chapter_context.py \
  --input-dir Data/Mangazero/raw \
  --output-dir Data/chapter_context

python Data/comix_chapter_context.py \
  --input-dir Data/comix/raw \
  --output-dir Data/chapter_context

OPENAI_API_KEY='...' python Data/manga109_chapter_context.py \
  --input-dir Data/Manga109 \
  --output-dir Data/chapter_context \
  --summarize --model gpt-4o-mini \
  --api-base-url https://api.example.invalid/v1
```

The output is `<dataset>_chapter_context.jsonl` plus a metadata file. Each
record has `pages`, `ocr_entry_count`, and `prompt`. Without `--summarize`,
`summary` remains null and status is `pending_api` (or `pending_ocr` when the
chapter contains no OCR text). With `--summarize`, the status is `completed`,
`failed`, or `skipped_no_ocr`. Failures are stored per chapter so other records
can still be processed.

The API key is read from `OPENAI_API_KEY`; `--api-key-env` can select another
environment variable. `OPENAI_BASE_URL` and `OPENAI_MODEL` are optional
environment defaults. The base URL defaults to the reserved fake host
`https://api.example.invalid/v1`; set it to the real OpenAI-compatible endpoint
before enabling API calls. Install `Data/requirements-chapter-context.txt` to
enable `--summarize`.

The current raw data does not provide a uniform chapter boundary. Manga109
therefore uses one XML book as a provisional chapter, MangaZero uses the source
path parent or `default`, and COMIX uses `page_class` or `default`. Review or
replace these assignments with a curated manifest before training. Samples
without existing OCR text produce no entries; they are reported by the count
fields rather than silently sent to an API.
