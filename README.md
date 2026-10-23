# Personal Chatbot

A privacy-first foundation for a personal chatbot built from locally held multimodal material. The project currently focuses on inspecting source data, defining a common record schema, and converting supported sources into structured JSON that can later feed retrieval and chat features.

## Current capabilities

- Inspects local video, handwritten-image, and WhatsApp-export sources.
- Defines common and source-specific metadata schemas.
- Extracts metadata from video and audio files.
- Parses WhatsApp text exports, including multiline messages.
- Produces structured JSON records locally for supported sources.
- Includes an initial TrOCR experiment for handwritten-text recognition.

The conversational application, retrieval/indexing layer, embeddings, and production-quality handwritten OCR are not implemented yet.

## Repository layout

```text
src/
├── data_work/
│   ├── inspection.ipynb       # Explore source material
│   ├── inventory.ipynb        # Inventory local data
│   ├── schema.ipynb           # Define and validate record schemas
│   └── ingestion/             # Video, audio, text, and handwriting notebooks
└── handwritten_ocr/
    └── scripts/test_trocr.ipynb
requirements.txt
```

The application package is being built in verified stages:

```text
src/journal_chat/             # Local-only application notebooks
tests/                        # Synthetic-data test notebooks only
.env.example                  # Local configuration template
pyproject.toml                # Package and Python-version metadata
```

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebook cells in order. The configuration checks are in
`tests/test_config.ipynb` and use synthetic settings only.

Copy `.env.example` to `.env` only when configuration is needed. Ollama is
disabled by default and the configuration rejects non-loopback endpoints.

The notebooks also rely on `ffprobe` (from FFmpeg) for media metadata. Run them in Jupyter after placing your own source material under `data/raw/`.

## Data and privacy

Raw inputs, processed outputs, local databases, media files, credentials, and private handoff notes are excluded through `.gitignore`. Do not commit them.

The checked-in notebooks may contain output from local runs. Before publishing the repository, review and clear notebook outputs that could reveal filenames, paths, metadata, or content from private data.

## Suggested workflow

1. Use the inventory and inspection notebooks to understand a local dataset.
2. Confirm or adapt the schema in `src/data_work/schema.ipynb`.
3. Run the relevant ingestion notebook(s) to create local processed records.
4. Validate records before building chunking, embeddings, retrieval, and a chat interface.

## License

No license has been selected yet. Add one before accepting outside contributions or distributing the project.
