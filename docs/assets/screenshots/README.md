# Dashboard screenshot provenance

These screenshots were captured from the latest React dashboard
(`frontend/`, Vite dev server) connected to a local disposable API backend
(`LLM_PROVIDER=none`, `ENABLE_RERANKING=false`, local Qdrant `1.20.4` with
unique demo collections, temporary SQLite metadata/lexical/control databases)
seeded through the public REST API with 24 synthetic demo memories for the
local demo user `demo_alice` and ten repeated recall queries. No production,
private or customer data, credentials or real API endpoints were used.

| File | Page | Demonstrates |
| --- | --- | --- |
| `dashboard-memories.png` | `/memories` | Memory search results and selected-memory inspection panel (README screenshot) |
| `dashboard-graph.png` | `/graph` | Knowledge graph with memory/entity/concept/tag nodes and links |
| `dashboard-analytics.png` | `/analytics` | Memory velocity, creation timeline, type evolution, tags and lifecycle breakdown |
| `dashboard-observability.png` | `/observability` | Runtime health cards, memory types, creation activity and retrieval configuration |

The images are unmodified browser captures at 1440px viewport width. They are
illustrative UI screenshots, not benchmark evidence.

## README before/after render evidence

`readme-before.png` and `readme-after.png` are rendered Markdown screenshots of
`README.md` before and after this showcase redesign (1200px-wide captures, light
theme, repository-relative assets). They are provided as pull-request evidence
and are not dashboard application screenshots.
