# Reading the agent's persistent memory

When `memory.provider` is set to `sqlite` in `config/models.json`, the agent persists every conversational turn to a single SQLite file (default path: `./voice_agent_data/memory.db`). SQLite files are binary, so they're not directly readable in a text editor — but the schema is small and any `sqlite3` CLI or short Python script will print them.

This guide shows the schema, the most useful queries, and a couple of safety notes.

---

## File layout

```
voice_agent_data/
├── memory.db        # the SQLite database (this guide is about reading this)
├── memory.db-wal    # write-ahead log (auto-created during runs; merged on close)
├── memory.db-shm    # shared-memory file for the WAL (same)
├── events/          # cross-layer event timeline (separate, also useful)
└── recordings/      # only present if recorder is enabled
```

The agent writes to `memory.db` in WAL mode, so reading while the agent runs is safe — open another terminal, no need to stop the agent.

---

## Schema

```sql
events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,           -- epoch seconds (float)
    kind      TEXT NOT NULL,           -- "user" | "assistant" | "system" | "tool" | "web_search" | …
    role      TEXT,                    -- "user" | "assistant" | "system" | "tool" | NULL
    content   TEXT,                    -- the spoken/serialised text
    payload   TEXT NOT NULL,           -- JSON blob: {"role":"...","text":"...", "thinking":"..."?}
    embedding BLOB,                    -- nomic-embed-text vector (NULL for non-recallable rows)
    metadata  TEXT                     -- JSON, set by tools (e.g. web_search: {source,url,query,fetched_at})
)

events_fts                            -- FTS5 virtual table for keyword search
```

`payload` carries the same content as `content` plus extras (e.g., the streaming-LLM thinking block when reasoning models are used). `metadata` is only set by the general-ingest path (`embed_and_store_raw`); regular conversation turns leave it NULL.

---

## Reading with `sqlite3` CLI

`sqlite3` ships with most Linux/macOS systems (`apt install sqlite3` on Ubuntu if missing).

### Last 20 turns, formatted

```bash
sqlite3 voice_agent_data/memory.db <<'SQL'
.headers on
.mode column
.width 8 19 8 80
SELECT
    id,
    datetime(ts, 'unixepoch', 'localtime') AS time,
    role,
    substr(content, 1, 80) AS preview
FROM events
ORDER BY id DESC
LIMIT 20;
SQL
```

### Pretty-print the entire history

```bash
sqlite3 voice_agent_data/memory.db <<'SQL'
.mode list
.separator "\n----\n"
SELECT
    datetime(ts, 'unixepoch', 'localtime') || '  [' || role || ']' || char(10) || content
FROM events
ORDER BY id ASC;
SQL
```

### Search for a keyword (FTS)

The agent indexes every assistant/user `content` into the `events_fts` virtual table on insert.

```bash
sqlite3 voice_agent_data/memory.db <<'SQL'
.headers on
.mode column
.width 19 8 80
SELECT
    datetime(events.ts, 'unixepoch', 'localtime') AS time,
    events.role,
    snippet(events_fts, 0, '«', '»', '…', 12) AS match
FROM events_fts
JOIN events ON events_fts.rowid = events.id
WHERE events_fts MATCH 'meditation OR breathing'
ORDER BY events.id DESC;
SQL
```

Use SQLite's standard FTS5 syntax: `word`, `word1 AND word2`, `word1 OR word2`, `phrase NEAR(word, 5)`, `prefix*`.

**Note:** the agent itself uses the FTS5 table only when `memory.recall_hybrid: true` is set in `config/models.json`. In that mode, per-turn `search()` runs both the dense cosine pass and a BM25 pass over `events_fts`, and fuses the two ranked lists via Reciprocal Rank Fusion. The CLI queries above hit FTS5 directly regardless of the agent's mode — the table is always populated by the insert trigger. See `AGENT_INTERNALS.md` §5b for the invariants.

### Just today's turns

```bash
sqlite3 voice_agent_data/memory.db <<'SQL'
.mode list
SELECT
    datetime(ts, 'unixepoch', 'localtime') || ' [' || role || '] ' || content
FROM events
WHERE date(ts, 'unixepoch', 'localtime') = date('now', 'localtime')
ORDER BY id ASC;
SQL
```

### Word-count by role (rough usage stats)

```bash
sqlite3 voice_agent_data/memory.db <<'SQL'
.headers on
.mode column
SELECT
    role,
    count(*) AS turns,
    sum(length(content)) AS chars,
    round(avg(length(content)), 1) AS avg_chars_per_turn
FROM events
WHERE role IN ('user', 'assistant')
GROUP BY role;
SQL
```

---

## Reading with Python

Useful for piping into a script or formatting differently:

```python
import json, sqlite3
from datetime import datetime, timezone

conn = sqlite3.connect("voice_agent_data/memory.db")
conn.row_factory = sqlite3.Row
for row in conn.execute(
    "SELECT id, ts, role, content, payload FROM events ORDER BY id DESC LIMIT 50"
):
    when = datetime.fromtimestamp(row["ts"], tz=timezone.utc).astimezone()
    payload = json.loads(row["payload"])
    extra = ""
    if "thinking" in payload:
        extra = f"  (thinking: {payload['thinking'][:80]}…)"
    print(f"[{when:%Y-%m-%d %H:%M:%S}] {row['role']:>9}: {row['content']}{extra}")
```

Run with:
```
uv run python read_memory.py
```
(or just `python3 read_memory.py` if you have `sqlite3` in your default Python — it's stdlib).

---

## Editing / deleting (use sparingly)

The agent re-hydrates working memory from the latest N events on boot, so editing is reflected on the next start.

### Wipe everything (fresh start)

```bash
rm voice_agent_data/memory.db voice_agent_data/memory.db-wal voice_agent_data/memory.db-shm
```

### Delete a single embarrassing turn

```bash
sqlite3 voice_agent_data/memory.db "DELETE FROM events WHERE id = <ID>;"
```

The FTS5 trigger fires on INSERT only, so for safety run `INSERT INTO events_fts(events_fts) VALUES('rebuild');` after batch deletes if you rely on search.

### Trim history older than 7 days

```bash
sqlite3 voice_agent_data/memory.db "DELETE FROM events WHERE ts < strftime('%s', 'now', '-7 days');"
```

---

## A few safety notes

- **Don't run `VACUUM` while the agent is live** — it locks the DB exclusively. Use it after stopping the agent if you want to reclaim space after large deletes.
- **WAL files (`*-wal`, `*-shm`) are normal.** SQLite merges them into the main file on clean close. You can delete them only when the agent is not running, and only if the main file has been closed cleanly.
- **The `payload` column is JSON.** Don't try to update it as plain text — use `json_set` / `json_extract` if you need to mutate fields. Schema may extend (e.g., embeddings in a future phase) without breaking older rows.
- **Privacy:** turns are stored verbatim. If you don't want them on disk, set `memory.provider` back to `in_memory` (the in-process stub). For redaction, you'd run a one-off `UPDATE events SET content = '[redacted]' ...` query before sharing the file.
- **Time-decay is "weighted forgetting", not deletion.** Rows are append-only and never auto-deleted; the recall pipeline applies an `exp(-age_days / recall_half_life_days)` multiplier on cosine score (default `recall_half_life_days: 30` in `config/models.json`). A 30-day-old row gets ~37 % of its raw score for ranking, but can still be returned if it's the only match. Set `recall_half_life_days: null` to disable decay; lower the value (e.g. 14) to make the agent track recent context tighter; raise (e.g. 90) to keep older context relevant longer. **Hybrid mode** (`recall_hybrid: true`) currently skips decay — RRF fusion would compress the effect; documented in `sqlite_rag.py:_search_hybrid`. **Per-row learned half-life** is unimplemented; for single-user data volumes the global parameter is sufficient (see `POSSIBLE_IMPROVEMENTS.md` if interested).

---

## Related data files (for completeness)

| File | What it is | How to read |
|---|---|---|
| `voice_agent_data/memory.db` | This guide | SQLite CLI / Python |
| `voice_agent_data/events/session-*.jsonl` | Per-session cross-layer event timeline (audio, STT, TTS, transport) | `cat` / `jq '.'` directly — already plain JSON-lines |
| `voice_agent_data/profile.json` | Long-term user profile — Layer 3 (only if `profile.enabled`) | `cat` / `jq '.'` directly |
| `voice_agent_data/agent_beliefs.json` | Agent's evolving opinions / self-observations — Layer 2 (only if `agent_beliefs.enabled`) | `cat` / `jq '.'` directly |
| `voice_agent_data/relationship_memo.json` | Shared conventions / themes / callbacks — Layer 4 (only if `relationship_memo.enabled`) | `cat` / `jq '.'` directly |
| `voice_agent_data/persona_consolidation_state.json` | Bookkeeping for the periodic merge / dedup pass | `cat` / `jq '.'` directly |
| `voice_agent_data/journal/YYYY-MM-DD.md` | Daily session journal (only if `journal.enabled`) | Plain markdown |
| `voice_agent_data/snapshots/<stem>/<UTC_us>.json` | Auto-archived prior version of every reflection write (beliefs, profile, memo, consolidation). Useful for evaluating whether the LLM-driven consolidation is actually any good — `diff` two snapshots to see what a session changed. | `diff snapshots/agent_beliefs/{old,new}.json` |
| `config/persona_core.md` | Immutable persona — Layer 1, version-controlled | Plain markdown |

The JSONL events file is the easiest to read directly when you just want to know what happened in the last session — try `tail -100 voice_agent_data/events/session-<latest>.jsonl | jq '.'`.

For the four-layer persona model (core / beliefs / user profile / relationship memo), see **`AGENT_INTERNALS.md` §5c** for the invariants and reflection cadence. Quick edits:

- **Layer 1 (persona core)**: edit `config/persona_core.md` directly, version-controlled. The file is plain markdown.
- **Layers 2 / 4 (agent beliefs, relationship memo)**: written by the LLM at session end. To wipe and start fresh, just delete the file. To inspect, `cat` it — small JSON, human-readable.
- **Layer 3 (user profile)**: same shape as Layers 2/4, also JSON.
