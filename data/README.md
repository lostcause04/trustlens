# Data layout

Recommended structure:
- `raw/` — Original datasets (LIAR, FakeNewsNet, GossipCop, etc.)
- `processed/` — Cleaned/tokenized splits
- `features/` — TF‑IDF, embeddings, and metadata feature files

Notes:
- Keep licenses in mind; do not commit restricted raw data.
- Store download links and checksums in a separate `DATA_SOURCES.md` if needed.

