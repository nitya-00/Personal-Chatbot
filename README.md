# Personal Chatbot

This is a privacy-oriented, local-data foundation for a personal chatbot. The implemented work is mainly data inspection and ingestion, with early embedding, retrieval-quality, and controller prototypes. It is **not yet a runnable chatbot**: it has no UI, answer-generation flow, integrated vector search, CLI, or reusable application package.

## Verified status

“Implemented” below means that repository code or a local generated artifact exists. It does not mean the feature is production-ready or connected end to end.

| Area | Status | What is done | Limitation |
| --- | --- | --- | --- |
| Source inventory and inspection | Implemented | Notebooks inspect videos, handwritten images, WhatsApp exports, attachments, and media metadata. | Some notebooks use machine-specific absolute paths. |
| Record schema | Documented | `schema.ipynb` lists shared and source-specific fields. | It is not an enforceable schema or validator. |
| Video ingestion | Implemented and run | `video.ipynb` writes duration and resolution metadata to JSON. | No transcript; 3 of 51 current records have metadata exceptions. |
| Audio ingestion | Implemented and run | `audio.ipynb` writes duration, codec, sample rate, and channels to JSON. | No transcript; 4 of 514 current records have metadata exceptions. |
| WhatsApp text ingestion | Implemented and run | `text.ipynb` parses timestamped messages, preserves multiline content, and writes per-chat and combined JSON. | Supports one export format and keeps non-ISO timestamps. |
| Handwritten material | Partially implemented | Image inventory, filename capture-time extraction, sample pending-OCR record, and Tesseract experiments exist. | No batch record writer, accuracy evaluation, or reliable OCR pipeline. |
| TrOCR | Prototype | `line_segmentation.ipynb` creates line crops; `test_trocr.ipynb` reads their manifest and applies `microsoft/trocr-base-handwritten` line by line, using Apple MPS if available. | Crops and recognition require human review; the workflow is not integrated with handwritten records. |
| Ollama OCR review | Prototype | An optional cell sends raw OCR lines to a local Ollama server and saves separate suggestions. | Disabled by default; suggestions may be wrong and require human review. |
| Text embeddings | Partially implemented | Opt-in notebook uses SentenceTransformer and writes index metadata/manifest. | An earlier review found no `vectors.npy`; current index completeness has not been checked. |
| Lexical retrieval | Prototype | `retriever.ipynb` ranks in-memory records by exact query-token coverage. | Not an importable module and unrelated to the vector artifacts. |
| Retrieval evaluation | Prototype | Rule-based relevance, coverage, diversity, duplicate, recency, and conflict checks with synthetic cases. | Not run against real records or integrated. |
| Corrective controller | Prototype module | `src/crag/controller.py` accepts injected retriever/evaluator callables, retries once, then accepts or abstains. | Does not load data, search vectors, generate answers, or expose an API. |
| Local configuration/logging | Prototype | Settings reject non-loopback Ollama hosts; safe logging whitelists metadata fields. | Logic is duplicated in notebooks rather than packaged code. |
| Testing and packaging | Incomplete | Notebook assertions use synthetic data; `controller.py` compiles. | No normal test runner, lockfile, CI, or package modules. |

## Earlier local artifact snapshot

`data/` is intentionally ignored by Git because it contains private material. These counts were recorded during an earlier review and have not been rechecked; they may no longer describe the current files.

| Artifact | Verified contents | Notes |
| --- | --- | --- |
| `data/processed/video_records.json` | 51 records: 48 `processed`, 3 `metadata_exception` | All transcripts are `null`. |
| `data/processed/audio_records.json` | 514 records: 510 `processed`, 4 `metadata_exception` | All transcripts are `null`. |
| `data/processed/whatsapp_text/*.json` | Three files and 180,078 records total | All are `processed`; record IDs are unique across the three files. |
| `data/index/text_embeddings/manifest.json` | Declares 173,847 normalized, 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2` | `metadata.jsonl` has 173,847 lines, but the vector matrix file is absent. |

The generated records include absolute local paths in `provenance`. Keep these outputs private and regenerate with relative paths before sharing or moving the project.

## Repository map

```text
src/
├── data_work/
│   ├── inventory.ipynb                 # Count files and sizes by source
│   ├── inspection.ipynb                # Explore local data and media metadata
│   ├── schema.ipynb                    # Document proposed record fields
│   └── ingestion/
│       ├── video.ipynb                 # ffprobe metadata → JSON
│       ├── audio.ipynb                 # ffprobe metadata → JSON
│       ├── text.ipynb                  # WhatsApp export → JSON
│       └── handwritten.ipynb           # Image inventory and early OCR
├── embeddings/text_embeddings.ipynb    # Optional embedding build
├── crag/                               # Retrieval/evaluation/controller prototypes
├── journal_chat/                       # Local-only config and logging prototypes
└── handwritten_ocr/scripts/
    ├── line_segmentation.ipynb         # Create and review page line crops
    └── test_trocr.ipynb                # Line-wise TrOCR and optional Ollama review

tests/test_config.ipynb                 # Synthetic configuration assertions
```

## Record formats

The intended common fields are:

```text
id, source, source_file, timestamp, provenance, status
```

| Source | Source-specific fields |
| --- | --- |
| Video | `duration`, `width`, `height`, `video_timestamp`, `transcript` |
| Audio | `audio_file`, `duration`, `codec`, `sample_rate`, `channels`, `audio_timestamp`, `transcript` |
| WhatsApp text | `chat_id`, `chat_name`, `sender`, `message_timestamp`, `message`, `message_type` |
| Handwritten | `sequence_id`, `page_number`, `date`, `date_source`, `date_confidence`, `ocr_text` |

## Setup

The package metadata supports Python 3.11–3.14.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Media metadata requires `ffprobe` from FFmpeg. The handwriting notebook runs `pytesseract`, which is not in `requirements.txt`; it also requires a local Tesseract installation. TrOCR and SentenceTransformer may need model files. The embeddings notebook only permits a model download when `JOURNAL_CHAT_ALLOW_MODEL_DOWNLOAD=true` is explicitly set.

Copy `.env.example` to `.env` only when needed. Ollama defaults to disabled and is restricted to `http` loopback hosts (`127.0.0.1`, `localhost`, or `::1`); enabling it also requires a model name.

## Running the implemented work

Open the repository root in Jupyter and run cells in order. Before reusing ingestion notebooks on another machine, replace their hard-coded input/output paths with paths appropriate to that installation.

1. Run `src/data_work/inventory.ipynb` and `src/data_work/inspection.ipynb`.
2. Review `src/data_work/schema.ipynb`; it documents target fields but does not validate output.
3. Run relevant ingestion notebooks to write local JSON under `data/processed/`.
4. Evaluate handwriting OCR against known pages before treating text as evidence.
5. For embeddings, set `JOURNAL_CHAT_BUILD_EMBEDDINGS=true`, run `src/embeddings/text_embeddings.ipynb`, and confirm that both `vectors.npy` and `metadata.jsonl` exist.

For the handwriting prototype, first run `src/handwritten_ocr/scripts/line_segmentation.ipynb` and inspect every primary crop alongside its saved context crop. Its page-specific ink heuristics can miss or clip writing; each line remains marked for review. It refuses to use a non-empty crop output directory, so choose a new output directory for a new run. Then run `test_trocr.ipynb` to read the manifest and generate raw line text. TrOCR loads cached model files only and fails if they are unavailable. Generation uses a configurable `MAX_NEW_TOKENS` and records model-loading warnings with the result. The experimental `synthetic_threshold` preprocessing mode improved one printed synthetic fixture but can erase faint handwriting; it is disabled by default and must be inspected if enabled. The optional Ollama cell is disabled by default; configure `JOURNAL_CHAT_OLLAMA_MODEL` with an installed local model and explicitly enable the cell to save review suggestions separately. Both OCR and Ollama suggestions need human review. Displayed notebook outputs can contain private material; do not share them.

To run the handwriting segmentation and preprocessing checks on generated synthetic images without loading a model or personal inputs, use the existing Python environment with `numpy`, `opencv-python`, `Pillow`, and `jq` available:

```bash
python -m unittest discover -s tests -p test_handwritten_synthetic.py -v
```

These tests include a lighter-ink fallback, but do not establish that the thresholds detect all faint handwriting or that TrOCR transcribes it correctly.

The segmentation experiment detects slightly slanted rules, adapts spacing limits to image height, and removes detected long rules and vertical shadow boundaries only from its ink-detection mask; saved crops retain original pixels. For sideways pages, set `PAGE_ROTATION_DEGREES` to 90, 180, or 270 degrees counterclockwise after the image's EXIF orientation is applied. The manifest records the rotation and expresses bounding boxes in the oriented image's coordinates. The notebook keeps nearby detached marks where possible and records skipped band coordinates for inspection. These are still page-layout heuristics: sparse or light writing, skew, crowded lines, and text outside the body crop can be missed or split; blank or printed-template fragments can also become false candidates. Compare every primary crop with its context and the source page.

The TrOCR notebook also offers an opt-in `whitespace_trim` preprocessing mode, which attempts horizontal cropping without changing retained pixels. Its threshold and rule mask can miss light marks or preserve noise, so inspect the processed crop before relying on it. It is not a verified accuracy improvement and does not replace a checked transcription.

The cached TrOCR checkpoint reports missing `encoder.pooler.dense.weight` and `.bias` parameters. For the tested local ViT encoder and installed Transformers inference path, the decoder uses the sequence output rather than the separate pooler output. A synthetic offline experiment changed the pooler parameters and observed identical decoder logits and generated token IDs; this finding does not automatically apply to other models or library versions. Other missing or unexpected keys still require investigation. To repeat this optional test, provide a local model directory without downloading anything:

```bash
JOURNAL_CHAT_TEST_MODEL_DIR=/path/to/local/model python -m unittest discover -s tests -p test_trocr_pooler_synthetic.py -v
```

## Retrieval prototype behavior

The CRAG work is three separate proofs of concept:

1. `retriever.ipynb` performs in-memory exact-token ranking and returns copied records with retrieval metadata.
2. `retrieval_evaluator.ipynb` labels evidence `GOOD`, `WEAK`, or `POOR` using configurable heuristics; the fixed reference date is only for repeatable synthetic recency tests.
3. `controller.py` accepts external retriever/evaluator callables. It accepts `GOOD`, performs one expanded retrieval for `WEAK` or `POOR`, then returns `ABSTAIN` if evidence remains insufficient.

They currently do not read processed JSON, search embeddings, persist application state, or create a natural-language answer.

## Recommended next work

1. Move configuration, schema, parsers, validation, retrieval, and tests from notebooks into importable modules.
2. Replace absolute paths with project-relative configuration and stop writing absolute provenance paths.
3. Add record validation for required fields, IDs, timestamps, duplicates, and metadata errors.
4. Harden WhatsApp parsing for alternate date formats, system messages, attachments, and timezone normalization.
5. Build a repeatable handwriting pipeline with preprocessing, batch output, accuracy evaluation, and confidence handling.
6. Add local speech-to-text for audio and video.
7. Rebuild and verify the embedding index, including the vector matrix, metadata mapping, source-selection policy, and vector-query implementation.
8. Integrate retrieval, evaluation, controller, answer generation, citations, and abstention into a local UI or CLI.
9. Convert notebook assertions into `pytest` tests and add dependency pins/lockfile plus CI.
10. Clear notebook outputs and review all text before publishing.

## Privacy and license

`.gitignore` excludes raw inputs, processed records, indexes, media, databases, virtual environments, logs, credentials, and private handoff notes. This does not make notebooks safe to publish: their saved output may contain filenames, paths, metadata, or private content. Review and clear outputs before sharing.

The project metadata currently marks the software as proprietary and no open-source license is selected. Choose an appropriate license before accepting external contributions or distribution.
