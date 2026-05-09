# Plan: making convers presentable on GitHub

Working draft. Goal: turn this repo into something a stranger lands on and stars within 60 seconds, using only docs / scripts / setup / layout changes. No new features, no promotion plan, no external venues, repo-only.

Drafted from a multi-perspective design review (breakit, futurist, educator, cynical, ietf, round 1; breakit + educator round 2 rebuttals) plus a peer-README scan of Pipecat, LiveKit Agents, RealtimeVoiceChat, HuggingFace speech-to-speech, Moshi, and OVOS-core.

---

## 1. Diagnosis: what a visitor sees today

In order of what kills trust first:

1. **No README at the repo root.** The project lives in `v2_proj/`. The outer dir contains only `local_voice_ai_setup.md` (an emoji-heavy LLM-style tutorial that contradicts the live stack, references `Ollama LLaMA-3.1 8B` while the actual chat path is `llama-server` + Qwen3-30B-A3B-2507) and an orphan `test_ollama.py`.
2. **`pyproject.toml:10`** advertises `readme = "ARCHITECTURE.md"`. Click that file → first line is `⚠️ STALE, DEPRECATED AS THE CANONICAL ARCHITECTURE DOC`. PyPI / GitHub render the deprecation banner as the project description.
3. **No LICENSE.** No `license` field in `pyproject.toml` or `Cargo.toml`. Default-restrictive in most jurisdictions; corporate adopters bounce on sight.
4. **3-commit git history**, all dated Sept 2025, with messages `first version` / `version 2 - memory` / `version 3 - before flag for residue`. No remote. ~2000 LoC of uncommitted refactor work (`-2035 / +840`, with `models.py` deleted) sitting in the working tree.
5. **Three names for one project.** Repo `convers`, Python package `voice_agent`, entry-point groups `convers.*`, CLI script `voice_agent`. Reads as amateur drift.
6. **Visible privacy hazard.** `stt_dumps/` (226 voice recordings of the maintainer, `utt_0001.wav` … `utt_0113.wav`) is in the working tree but NOT in `.gitignore`. One bad `git add -A` away from a public leak.
7. **Internal design exhaust on display.** `MODULARIZATION_PLAN.md` (101 KB) opens with `Pipecat substrate: REVERSED`. `POSSIBLE_IMPROVEMENTS.md` is a public TODO list. `ARCHITECTURE.md` self-deprecates. From outside, this stack reads as "never-finished side project."
8. **`AGENT_INTERNALS.md` subtitle**, `Companion to ARCHITECTURE.md ... for LLMs editing the runtime`, primes a 2026 visitor to read the rest as AI-generated.

The codebase underneath is genuinely good: ~16.5 K LoC Python with mixin-split orchestrator, ~600 LoC Rust PyO3 audio extension, real barge-in invariant chain documented in `AGENT_INTERNALS.md §3`, peer-reviewed `SIMILAR_PROJECTS.md` audit. The repo just hides it.

---

## 2. Genre scan: what peers do (and how to be different)

Read across 6 peer READMEs. The conventions:

| | Pipecat | LiveKit | RTVoiceChat | HF s2s | Moshi | OVOS |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Emoji headers | yes | yes | heavy | mild | **no** | yes |
| Badges row at top | yes | yes | no | no | yes (CI only) | yes |
| Logo banner image | yes | yes | no | yes | no | no |
| Hook = category claim | yes | yes | yes | yes | yes | yes |
| Verifiable perf number | no | no | "near real-time" | no | no | no |
| Comparison table | hidden | no | no | no | no | no |
| License warnings on weights | no | no | no | no | no | no |
| "Discord/Slack" badge | yes | yes | no | no | no | yes |
| "PRs welcome" | implied | yes | yes | no | no | yes |
| GIF/video demo | screenshots | banner | embedded video | no | external link | no |

**Genre failure mode:** vibes-first marketing prose. Everyone opens with "an open-source [framework/platform] for building [voice/multimodal] [agents/conversations]…". Nobody opens with a *behavior*. Nobody publishes a number. Nobody warns about non-commercial weights.

**Differentiation moves for convers (5 + bonuses):**

1. **Open with behavior, not category.** *"You can interrupt it mid-sentence and it stops talking."* Falsifiable; the reader can imagine doing it.
2. **No emoji headers.** Plain `## What it does`. Visual differentiation in 0.3 seconds against six peers that all use them.
3. **One verifiable number.** *"~1.4 s to first audio on an RTX 4070 SUPER"* with a footnote linking to `bench/2026-05-09-rtx4070s.json`. Nobody else commits.
4. **Front-load the comparison table.** Pipecat hides "Why Pipecat?" two scrolls down. A 4-row comparison near the top is unusually direct.
5. **Surface the scar list.** A "Runtime invariants" section in the README itself, calling out the bugs that bit hard once and the invariants that now prevent them, telegraphs real-software-with-maintenance-memory in a way the genre doesn't.

Bonuses (each is itself a differentiator now): no Discord/Slack badge, no "PRs welcome" shield, no "Roadmap" section in the README, no "Key Features ✨" bullet symphony, no fabricated community signals.

The register to aim for: **between Moshi (research-clean) and HF speech-to-speech (developer-clean)**, plus one beat of opinion that neither has, a behavioral hook and a verifiable number.

---

## 3. Pre-commit safety checks (run these before every push)

Three classes of bug a public push can leak. Each has a one-liner grep. Run all three before any `git push`. Save the recipes as a small script if they end up running often.

### 3.1 Author identity scrubbing

The repo must not expose a real email or anything beyond what you have already chosen to make public via your GitHub handle. Items to check, in order:

- `pyproject.toml` `authors = [...]` field. Current value `convers maintainers` stays as is. Do not change to a real name + email; PyPI metadata is forever.
- **Git config: reuse the identity that is already on the existing 3 prototype commits.** They use the GitHub noreply form, which attributes commits to your GitHub account without exposing a real email. Verify with `git log --pretty=fuller -3`; the `Author:` and `Commit:` lines should show `chcom <57728877+hsergiu@users.noreply.github.com>` (or whatever noreply form was in use at the time). Set `git config` to match before any new commit:
  ```bash
  git config user.name  "chcom"
  git config user.email "57728877+hsergiu@users.noreply.github.com"
  ```
  This means new commits land with the same identity as the prototype commits, the squash and rebase stay consistent, and no `--reset-author` is needed.
- If `git log --pretty=fuller -3` shows a different email (a real address, a different machine's config, etc.), the existing commits need rewriting before the public push. In that case use `git rebase -i --root --exec 'git commit --amend --reset-author --no-edit'` after setting the config above.
- Any markdown / source / config file that names a real person, hostname, or workplace. Run:
  ```bash
  grep -rniE "$(git config user.name|sed 's/.*/&/i')|$(git config user.email|sed 's/.*/&/i')" \
      --exclude-dir=.git --exclude-dir=.venv --exclude-dir=__pycache__ \
      --exclude-dir=target --exclude-dir=node_modules .
  ```
  The GitHub-handle and numeric ID are already public via the existing commits, so hits matching only those are fine. Hits that match a real-name `git config user.name` (if it ever was your real name) or a real email are the ones to scrub.
- `voice_agent_data/` is gitignored after Day 1, but inspect once before the cache-cleanup commit to be sure no stray journal entry, profile fragment, or transcript got staged.

### 3.2 Absolute path scrubbing

Any path beginning with `/home/<you>/`, `/Users/<you>/`, or `C:\Users\<you>\` is a leak. Use `~`, `$HOME`, env vars, or relative paths instead.

```bash
grep -rnE "/home/[^/[:space:]]+|/Users/[^/[:space:]]+|C:\\\\Users\\\\[^\\\\[:space:]]+" \
    --include="*.md" --include="*.py" --include="*.sh" --include="*.rs" \
    --include="*.toml" --include="*.json" --include="*.yaml" --include="*.yml" .
```

Hits to investigate:
- `scripts/start_llm_server.sh` already uses `$HOME/llama.cpp/build/bin/llama-server`, which is fine; the literal `~` is also fine.
- This plan file (`PRESENTATION_PLAN.md`) and any older docs may have hardcoded `/home/chcom/Desktop/repos/convers/...` strings from when I drafted them. Strip those before the doc commits land.
- `config/models*.json` may have absolute paths to model files. Use env vars (`$HOME/models/...`) or document a `models_root` config key.

### 3.3 Secrets scrubbing

```bash
grep -rnE "(api[_-]?key|secret|password|token|bearer)\s*[:=]\s*['\"]?[A-Za-z0-9_/+\-=]{8,}" \
    --include="*.py" --include="*.json" --include="*.toml" --include="*.yaml" --include="*.yml" \
    --include="*.sh" --include="*.md" --exclude-dir=.git --exclude-dir=.venv .

grep -rnE "sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]+" \
    --exclude-dir=.git --exclude-dir=.venv .
```

Items to verify:
- `SEARXNG_URL` is env-var only; never written into `config/models*.json`.
- `.env` and `.env.*` are gitignored.
- `voice_agent_data/cert/` (the self-signed HTTPS cert and key for the browser transport) is gitignored. The key file is sensitive; if it ever gets staged, regenerate it.
- No hardcoded LLM endpoints with embedded credentials. The repo's tested topology is local-only: `llama-server` on `127.0.0.1:8080` and Ollama on `127.0.0.1:11434`. Strip any code paths that reference remote LLM API keys; only LAN-local endpoints have actually been tested.

### 3.4 Acceptance criterion

All three greps should return 0 hits, OR every hit must be inspected and confirmed safe (env vars, `~`/`$HOME`, illustrative examples in markdown code blocks). Treat unexplained hits as blocking.

---

## 4. The 6-day plan

One commit per day, ordered. Each day lands a single decision; nothing depends on something later.

### Commit message style

Keep messages short and slightly lazy, the way a tired human types at the end of a day. Lowercase is fine. No conventional-commits prefixes (`chore:`, `docs:`, `feat:`), they read AI-formatted in a project that has never used them. No em dashes anywhere. The "Commit subject" column below is a suggested baseline; tweak to taste, just keep it terse.

Good shapes:
- `cleanup`
- `readme`
- `add license`
- `fix gitignore, push`
- `rename internals`
- `models.md, bench`
- `security, contributing, tag v0.3.0`

What to avoid:
- `chore: comprehensive cleanup of repository layout and gitignore configuration`
- `docs: add README with installation, runtime, and architecture sections`
- `feat: introduce MODELS.md detailing third-party model license posture`

The "AI commit message" smell is: structured prefix, comma-separated noun phrases, words like "comprehensive" / "introduce" / "leverage", and em dashes. None of those.

**Final docs after the plan executes: only `README.md`, `SETUP.md`, and `LICENSE` at the repo root.** No CONTRIBUTING.md, no MODELS.md, no INTERNALS.md, no MEMORY_GUIDE.md, no AGENTS.md, no SECURITY.md, no ARCHITECTURE.md, no POSSIBLE_IMPROVEMENTS.md, no MODULARIZATION_PLAN.md, no EVENT_BUS_ADDENDUM.md, no HEARS_ITSELF.md, no SIMILAR_PROJECTS.md. All of their material is folded into `README.md` (the "what this is" doc) or deleted as obsolete. `INSTALL.md` and `RUN.md` are folded into `SETUP.md` (the "how to install and run it" doc).

| Day | Commit subject | Outcome |
|---|---|---|
| 1 | `cleanup, push to github` | Run pre-commit safety checks (§3). `v2_proj/` contents → repo root; `stt_dumps/` + `voice_agent_data/` gitignored and `git rm --cached`'d; root `local_voice_ai_setup.md` and `test_ollama.py` deleted; `archive/` deleted. Then commit the working tree (the modularization) as its own labeled commit `modularize agent` against the existing 3 prototype commits; interactive-rebase to squash the 3 prototype commits into one `initial private prototype`; final log is two commits. Set neutral author identity for the rebase. Push to GitHub. |
| 2 | `license, rename to convers` | `LICENSE` (Apache-2.0); `Cargo.toml` license field; `pyproject.toml`, `name = "convers"`, `readme = "README.md"`, `license = { text = "Apache-2.0" }`, drop "scaffold" from description, leave authors as `convers maintainers` (or remove the field entirely); rename Python package dir `voice_agent/` → `convers/`; rename `mainv2.py` → `cli.py`; update `[project.scripts]`; search-replace imports; verify `maturin develop --release` and a smoke import still work after the rename. |
| 3 | `readme` | New `README.md` (outline in §6 below). Folds in: behavioural hook, comparison table, models/licenses table, architecture overview (from `AGENT_INTERNALS.md`), memory model summary (from `MEMORY_GUIDE.md`), module map (from `AGENTS.md`), security note (one paragraph), runtime-invariants pointer. One PNG `screenshot-phone.png` of the browser UI. One inline Mermaid flowchart. |
| 4 | `setup` | New `SETUP.md` (outline in §7 below). Folds in: prerequisites, install (80%-case + full extras matrix), Rust extension build, llama.cpp `llama-server` build, Ollama embedder install, `Run` instructions (two terminals), optional extras (web search, speaker verification, non-English profiles). Same human-prose constraints as the README. |
| 5 | `delete old docs` | Delete `INSTALL.md`, `RUN.md`, `AGENT_INTERNALS.md`, `MEMORY_GUIDE.md`, `AGENTS.md`, `ARCHITECTURE.md`, `POSSIBLE_IMPROVEMENTS.md`, `MODULARIZATION_PLAN.md`, `EVENT_BUS_ADDENDUM.md`, `HEARS_ITSELF.md`, `SIMILAR_PROJECTS.md`, and `PRESENTATION_PLAN.md` (this file) once the README + SETUP merges have been verified. After this commit, `find . -maxdepth 2 -name '*.md'` should show only `README.md` and `SETUP.md`. |
| 6 | `bench, screenshot, tag v0.3.0` | Run `scripts/bench_llm_endpoint.py --json > bench/2026-05-09-rtx4070s.json` and commit; capture `screenshot-phone.png` (already added in Day 3, re-run if you want a higher-quality shot now); update README footnote to point at the bench artifact; `git tag v0.3.0 && git push --tags`. |

### Day 1: concrete commands

```bash
# 0) Run the §3 pre-commit safety checks first. Stop and audit any hits.

# 1) Flatten v2_proj/ to the repo root.
#    Run from the OUTER repo dir (one level above v2_proj/).
rm local_voice_ai_setup.md test_ollama.py
rm -rf .pytest_cache
shopt -s dotglob                        # include dotfiles in the glob below
git mv v2_proj/* .                      # moves files (and dotfiles) up
shopt -u dotglob
rmdir v2_proj                           # should be empty now
rm -rf archive/                         # old prototype era; not worth keeping

# 2) Expand .gitignore (currently 10 lines, missing the privacy-critical entries).
cat >> .gitignore <<'EOF'

# privacy / data
stt_dumps/
voice_agent_data/

# build
target/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/

# environments
.venv/
.env
EOF

# 3) Stop tracking anything that should never have been tracked.
git rm --cached -r stt_dumps/ voice_agent_data/ 2>/dev/null || true

# 4) Reuse the identity already on the existing prototype commits, so the
#    new commits stay consistent and attributed to the same GitHub account
#    via the noreply form. (See §3.1 for verification.)
git config user.name  "chcom"
git config user.email "57728877+hsergiu@users.noreply.github.com"

# 5) Commit the modularization as its own labeled commit, on top of the 3
#    prototype commits. The diff is the receipt: -2035 / +840 with
#    models.py deleted = the modularization story.
git add -A
git commit -m "modularize agent"

# 6) Squash the 3 prototype commits into one. Interactive rebase, target
#    the modularization commit as HEAD; pick the modularization commit and
#    squash/fixup the 3 older ones into a single "initial private prototype"
#    underneath. End state is two commits in git log.
git rebase -i --root
#    In the editor that opens:
#      - mark the OLDEST commit as `pick` and rename its message to
#        `initial private prototype`
#      - mark the next two prototype commits as `fixup`  (or `squash` if
#        you want to merge their messages in)
#      - leave `modularize agent` as `pick`

# 7) Verify and push.
git log --oneline           # expect: two lines, top = modularize agent
git remote add origin git@github.com:<you>/convers.git
git push -u origin master
```

The rebase step is the one most likely to confuse. If it does, fall back to:
- `git reset --soft <oldest-prototype-sha>` to collapse the 3 prototype commits into the index;
- `git commit -m "initial private prototype"` once;
- `git commit -m "modularize agent"` for the modularization staged separately.

Either way the final `git log --oneline` should show exactly two entries with the modularization on top.

### Day 2: pyproject + license diff sketch

```diff
 [project]
-name = "voice_agent"
+name = "convers"
 version = "0.2.0"
-description = "Plug-n-play conversational voice agent (modularized scaffold)."
+description = "Local-first voice agent with real barge-in. Pluggable VAD/STT/LLM/TTS."
 requires-python = ">=3.11,<3.13"
-readme = "ARCHITECTURE.md"
+readme = "README.md"
+license = { text = "Apache-2.0" }
 authors = [{ name = "convers maintainers" }]
```

(`authors` stays as is per §9 decision; do not put a real name/email in PyPI metadata.)

```diff
 [package]
 name = "audio_processor"
 version = "0.2.0"
 edition = "2021"
+license = "Apache-2.0"
```

Then rename the package directory and `mainv2.py`, and search-replace imports:

```bash
git mv voice_agent convers
git mv mainv2.py cli.py

# Targeted import rewrites. Don't sweep the whole tree because
# voice_agent_data/ paths and VOICE_AGENT_* env vars must NOT change.
grep -rl 'from voice_agent' --include='*.py' \
  | xargs sed -i 's/from voice_agent/from convers/g'
grep -rl 'import voice_agent' --include='*.py' \
  | xargs sed -i 's/import voice_agent/import convers/g'

# Update entry-point values in pyproject.toml that reference voice_agent.<module>
sed -i 's/voice_agent\./convers./g' pyproject.toml

# Then by hand: in pyproject.toml's [project.scripts], make the script
# point at the renamed cli.py. The exact target depends on where cli.py
# ends up. If it stays at the repo root:
#   convers = "cli:main"
# If you move it inside the package:
#   convers = "convers.cli:main"
# Pick based on where cli.py actually lives.
```

Verify the audio extension still builds and imports cleanly after the rename:

```bash
uv sync
env -u CONDA_PREFIX uv run --no-sync maturin develop --release
uv run python -c "import convers; import audio_processor; print('ok')"
```

If the smoke test fails, stop and fix before committing. The Rust crate is named `audio_processor` independently of the Python package, so the rename should be safe; the verify step is there because `pyo3` linkage occasionally surprises.

Inspect `git diff` once more before committing. Things that should NOT have changed: `voice_agent_data/` directory paths, the `VOICE_AGENT_*` env-var names, any literal-quoted historical mentions in comments or docs.

### Day 3: the README

Full text in §6 below. Write it once, top to bottom; resist the urge to keep editing while you're writing. The screenshot goes at `screenshot-phone.png`: the browser UI from `convers/services/transport/static/index.html` running on a phone. Dark mode, blue circle, "tap to start" visible, "No data leaves your network" line readable.

While drafting, keep the source files (`AGENT_INTERNALS.md`, `MEMORY_GUIDE.md`, `AGENTS.md`, `SIMILAR_PROJECTS.md`, `ARCHITECTURE.md`) open in another tab and lift the relevant snippets from them. The README is meant to subsume those; trim aggressively.

### Day 4: SETUP.md

Full text in §7 below. Same approach as the README: keep `INSTALL.md` and `RUN.md` open in another tab, lift the relevant content, restructure under the new headings. Categorize so a returning reader can jump to the section they need without re-reading the prologue.

While merging, follow the kill-criteria rule (§8) on remote-LLM API keys: strip any such references from the new SETUP.md.

### Day 5: delete old docs

After verifying the README and SETUP.md cover everything that mattered:

```bash
git rm INSTALL.md RUN.md \
       AGENT_INTERNALS.md MEMORY_GUIDE.md AGENTS.md \
       ARCHITECTURE.md \
       POSSIBLE_IMPROVEMENTS.md MODULARIZATION_PLAN.md \
       EVENT_BUS_ADDENDUM.md HEARS_ITSELF.md \
       SIMILAR_PROJECTS.md \
       PRESENTATION_PLAN.md
```

Then verify:

```bash
find . -maxdepth 2 -name '*.md' \
  -not -path './.venv/*' -not -path './target/*' \
  -not -path './node_modules/*'
# expected output: ./README.md and ./SETUP.md, nothing else
```

Also remove any links from README or SETUP that pointed at deleted files. Do a grep:

```bash
grep -nE "AGENT_INTERNALS|MEMORY_GUIDE|MODELS\.md|SECURITY\.md|INTERNALS\.md|CONTRIBUTING\.md|ARCHITECTURE\.md|SIMILAR_PROJECTS\.md|MODULARIZATION_PLAN\.md|POSSIBLE_IMPROVEMENTS\.md|EVENT_BUS_ADDENDUM\.md|HEARS_ITSELF\.md|INSTALL\.md|RUN\.md" \
    README.md SETUP.md
```

Any hits are stale references; fix them before the commit lands.

### Day 6: bench, screenshot, tag

```bash
# Capture a fresh bench JSON
./scripts/start_llm_server.sh &
sleep 60                                    # let cold load complete
./scripts/bench_llm_endpoint.py --json > bench/2026-05-09-rtx4070s.json
kill %1                                     # stop the LLM server

# Quick-inspect the JSON for git_sha, GPU model, and the p50/p95 fields
jq '. | {git_sha, gpu, p50, p95}' bench/2026-05-09-rtx4070s.json
```

If the script does not yet emit `git_sha` and an `nvidia-smi` snapshot, add a small wrapper. This is a script change, allowed under the constraints:

```bash
# scripts/bench_capture.sh
#!/usr/bin/env bash
set -euo pipefail
out="${1:-bench/$(date -I)-$(hostname).json}"
mkdir -p "$(dirname "$out")"
git_sha=$(git rev-parse HEAD)
gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "no-gpu")
./scripts/bench_llm_endpoint.py --json | jq \
  --arg sha "$git_sha" \
  --arg gpu "$gpu" \
  '. + { git_sha: $sha, gpu: $gpu, captured: (now | strftime("%Y-%m-%dT%H:%M:%SZ")) }' \
  > "$out"
echo "Wrote $out"
```

Then take the phone-UI screenshot (or re-take a higher-quality one) and commit it as `screenshot-phone.png`. Update the README footnote to point at the bench JSON if you changed its name.

Final step:

```bash
git tag v0.3.0
git push --tags
```

---

## 5. Contested calls: rulings and rationale

Eight points debated across rounds 1 and 2 of the design review and through the user's subsequent constraints. Final rulings:

### 5.1 License: MIT vs Apache-2.0
**Ruling: Apache-2.0.** MIT steelman ("match Whisper/Silero/Piper/Kùzu upstreams") loses to the patent-grant argument. Voice stacks touch litigated patents (echo cancel, VAD, beamforming, codec adjacents); MIT gives no §3 patent license; Apache-2.0 does. SpeechBrain and MediaPipe are already Apache. Corporate adopters' OSPO triage looks for §3 first. Hobbyists won't notice the difference.

### 5.2 Sub-2s latency claim: drop / publish bench / hedge
**Ruling: hedge with hardware-stamped artifact.** Drop loses because the README hook is the strongest single line in the repo; removing the number guts it. Two-tier benches lose because tier-2 hardware nobody has invites "where's tier-3?" issues. Ship one tier, the maintainer's RTX 4070 SUPER, emit `--json`, link from README footnote with `~1.4 s` (not `<2 s`). The tilde and the explicit hardware do real work: they read as "approximately on this rig," not as a guarantee.

### 5.3 AGENT_INTERNALS framing
**Round-2 ruling was: rename to `INTERNALS.md` and reframe the subtitle.** Subsequent decision: dissolve INTERNALS into the README entirely. The runtime-invariants section in the README's "Architecture" / "Runtime invariants" / "Module layout" subsections is the new home. The framing fix (drop "for LLMs editing the runtime", say "read before editing the orchestrator") still applies wherever the text now lives.

### 5.4 Contributor doc: AGENTS.md / CONTRIBUTING.md / neither
**Ruling: neither.** Round 2 said keep AGENTS.md and add a small CONTRIBUTING.md pointer. The user's later constraint says no CONTRIBUTING.md and the doc consolidation deletes AGENTS.md. The README's "Module layout" section absorbs the small amount of AGENTS.md content that was load-bearing; the rest is git-archaeology if anyone cares. There is no contributor doc in the public repo. This is a personal project; do not invite external PRs until that decision changes.

### 5.5 v2_proj layout + git history
**Ruling: flatten + squash prototype history.** Three commits, no remote, no co-authors, the existing history has zero institutional value. Flatten `v2_proj/` to repo root. The educator's argument for preserving the modularization diff is real: commit the working tree's ~2000 LoC of uncommitted changes as their own labeled commit *before* the orphan-import (or instead of one). Two paths in §9; recommend the diff-preserving path.

### 5.6 POSSIBLE_IMPROVEMENTS.md / MODULARIZATION_PLAN.md / EVENT_BUS_ADDENDUM.md / HEARS_ITSELF.md
**Ruling: delete outright, no salvage.** Round 2 said preserve `MODULARIZATION_PLAN.md` and `POSSIBLE_IMPROVEMENTS.md` in `docs/design-notes/`. The user's later constraint says delete other md files. The design-notes versions of these files were genuine teaching artifacts but the user owns the trade-off; cutting them is consistent with "this is a personal project that does not invite contribution." Anything load-bearing has already been folded into the README. Anything not load-bearing was never going to be read.

### 5.7 SIMILAR_PROJECTS.md prominence
**Ruling: 4-row comparison inline in README, the rest of the audit deleted.** The TL;DR table is too valuable to drop (it anchors the niche claim against Pipecat / LiveKit / OVOS / RealtimeVoiceChat). The full 26 KB audit is design history that the user has chosen not to surface; commitments to keep it private are honored.

### 5.8 Remote-LLM API key references
**Ruling: strip from all shipped docs.** The user has only tested the local-only topology (`llama-server` + Ollama embedder + optional SearXNG). Mentioning `BRAVE_API_KEY`, `OPENAI_API_KEY`, etc. in shipped docs implies a tested path that does not exist. The optional remote-LLM provider may stay in the source tree (in `convers/services/llm/`) but is undocumented.

### 5.9 Project rename: convers / something else
**Ruling: keep `convers`, rename only the Python package.** The name is fine, short, distinct, no famous-OSS collision, pronounceable enough. Latin stem is on-brand for tech naming (nginx, prometheus, kubernetes, vite are all made-up). Engineers parse it. The actual problem is the three-way split (repo `convers` / Python package `voice_agent` / entry-points `convers.*` / CLI `voice_agent`). Make everything `convers`. Pre-1.0 cost is near-zero; post-PyPI cost is infinite.

**Cases where renaming would be justified** (none currently apply, but for reference):
- A trademark-active company demands it (Converse the shoe brand will not, different industry, no consumer confusion).
- The maintainer actively dislikes the name after a month of use. (Test: do *you* still want `convers` after a week? If yes, ship it.)
- A name collision with a >1k-star project emerges. (None today. `github.com/?q=convers` shows no big repo.)

**If renaming despite this ruling**, the names that survive a 30-second sanity check:
- **parley** (Anglo-Norman "talks/discussion"; 6 letters; clean; semantic match), check PyPI before committing.
- **voiceloop** (descriptive, 9 letters; says what the system does), probably available.
- **volley** (back-and-forth metaphor; 6 letters), probably has crypto/messaging collisions; verify.

The single highest-leverage thing for stars is the README, not the name. Don't burn cycles here.

---

## 6. The README, drafted (combined doc)

Goes at the repo root after Day 3. The single doc that covers everything except install/run (those live in `SETUP.md`). Target ~250-300 lines. Plain headers, no emoji, no badges, no community shields, no em dashes, no "comprehensive solution leveraging" prose.

The structure absorbs material from the now-deleted `AGENT_INTERNALS.md`, `MEMORY_GUIDE.md`, `AGENTS.md`, `MODELS.md`, `SECURITY.md`, and `SIMILAR_PROJECTS.md`. Each merged section is trimmed to the minimum a curious visitor needs; the deep version lives in the source files (and your git history before Day 5).

```markdown
# convers

You can interrupt it mid-sentence and it stops talking. About 1.4 s
to first audio on an RTX 4070 SUPER, llama-server + XTTS streaming.[^bench]
Local-first. No remote API keys; the only HTTP endpoints it talks to are
on `127.0.0.1`.

![phone UI screenshot](screenshot-phone.png)

## What it does

- Full-duplex turn-taking with a real barge-in cancellation chain. You
  speak over the agent, the agent stops mid-word, the streaming TTS gets
  cancelled and the browser flushes its playback buffer. Documented in
  the "Runtime invariants" section below.
- Pluggable VAD / STT / LLM / TTS via Python entry points. Adding a
  provider is one Protocol implementation plus an entry-point line in
  `pyproject.toml`. No core changes.
- Three-layer memory: rolling buffer (last ~30 seconds), SQLite RAG with
  embeddings (semantic recall across sessions), curated profile loaded
  at boot.
- Browser front-end over HTTPS + WebSocket on your LAN. Your phone is
  the mic and the speaker; no app install.
- Romanian + 16 other XTTS-v2 languages. Piper covers Romanian since
  XTTS does not.

## Run it

See [SETUP.md](./SETUP.md) for install. Once installed, two terminals:

    # Terminal 1
    ./scripts/start_llm_server.sh

    # Terminal 2
    python cli.py

Open the `https://0.0.0.0:8443/` URL it prints, accept the self-signed
cert, tap the circle, talk.

### What's actually running

Two processes, both local:

- **`llama-server`** on port 8080. Chat LLM. Built from source against
  `llama.cpp` so it can use `--n-cpu-moe 48`, which keeps the 30B MoE
  expert tensors in CPU RAM and the GPU under 4 GB. About a 5-minute
  compile. SETUP.md walks through it.
- **Ollama daemon** on port 11434. Embedder only, serving
  `nomic-embed-text` for RAG memory recall. Standard `curl ... | sh`
  install.

Why two: Ollama does not expose `--n-cpu-moe`, so a 30B-A3B MoE under
Ollama hits naive layer-offload and runs at about a third the speed.
The chat path needs the flag; the embedder path does not.

## Pipeline

```mermaid
flowchart LR
    M[mic / phone] --> V[VAD]
    V --> S[STT]
    S --> L[LLM]
    L --> T[TTS]
    T --> SP[speaker / phone]
    M -. "energy > threshold" .-> B{barge-in?}
    B -. yes .-> X[cancel chain]
    X --> T
```

## What it is, vs. what it isn't

|                              | convers      | Pipecat        | LiveKit Agents | OVOS                |
|------------------------------|--------------|----------------|----------------|---------------------|
| Local-first defaults         | yes          | bring-your-own | cloud-bias     | yes                 |
| Real barge-in (interrupt)    | yes          | yes            | yes            | n/a (intent-driven) |
| Built-in graph memory        | yes (Kùzu)   | no             | no             | no                  |
| Plugin discovery (entry pts) | yes          | import-time    | import-time    | yes                 |
| LLM-conversation-driven      | yes          | yes            | yes            | intent-matching     |

The serious peers in this niche are Pipecat (heavier substrate, cloud-
or self-host transports, no graph memory), LiveKit Agents (excellent if
you want a cloud SFU, overkill for a LAN-only assistant), and the
HuggingFace `speech-to-speech` reference repo (no memory, no transport
abstractions). End-to-end speech models like Moshi and Ultravox are a
different paradigm and out of scope for the current pipeline.

## Hardware reality check

Tested on RTX 4070 SUPER 12 GB. The MoE chat model (Qwen3-30B-A3B-2507)
needs `--n-cpu-moe 48` on 12 GB cards. Smaller GPUs can fall back to
`qwen3:8b` via Ollama with about 3 to 5 s to first audio instead of 1.4.
Apple Silicon: untested. Windows audio I/O: works only via WSL2.

## Memory model

Memory is split into layers because each one answers a different
question:

| Layer | Where | Answers |
|---|---|---|
| Profile | `voice_agent_data/profile.json`, prepended to system prompt at boot | "Who is this person?" |
| Semantic RAG | `SQLiteRAGMemoryStore.search` | "Have they said anything related to what they just said?" |
| Rolling | `ConversationMemory`, in-process, ~2000 chars | "What did we say in the last thirty seconds?" |

Profile is curated and always loaded. RAG covers session-spanning recall
with a similarity floor that keeps unrelated turns out of the prompt.
Rolling carries immediate continuity. Together they cover roughly thirty
times the conversation history of "dump everything into the prompt"
using about a quarter of the tokens.

There is also a four-layer persona (core + project-specific overlays +
session journal + relationship memo) that the agent updates after each
session if reflection is enabled. Off by default.

## Architecture: the shape of a turn

```
[phone browser] -- WebSocket --> [server]
                                 |
                                 v
   _BrowserAudioBuffer            ^
   |- _in_queue   (mic chunks)    |
   |- _out_queue  (TTS chunks) ---+
                  |
                  v
   _run_streaming_loop  <-- main thread
   (polls record_chunk, detects barge-in)
                  |
                  | on a finalized utterance
                  v
   _handle_utterance --> _process_text
                          |
                          |-- streaming branch --> spawn worker thread
                          |                         |
                          |                         v
                          |                       _stream_response (worker)
                          |                         |- producer  (asyncio loop)
                          |                         |    LLM.stream -> SentenceBuffer -> TTS.synth_stream
                          |                         |- consumer  (this worker)
                          |                              chunk_queue -> audio_buffer.play_audio
                          |
                          |-- non-streaming branch --> tts_executor.submit(_speak_via_rust)
```

Three threads matter: the main thread (listen loop, owns mic capture and
barge-in detection), a worker thread spawned per streaming response
(consumer of the chunk queue), and uvicorn's asyncio loop (hosts the
WebSocket handler, the LLM stream coroutine, and the TTS stream
coroutine). The main thread polls so that user speech can interrupt
the worker's playback at any time.

## Runtime invariants (read before editing the orchestrator)

A few non-obvious things are load-bearing. Each is one edit away from a
regression that would take a debugging session to find:

- **Listen loop must keep polling during streaming TTS.** That is what
  makes barge-in possible. The browser audio buffer's
  `play_audio_thread_safe = True` is the gate; if you swap in a
  non-thread-safe buffer, set it back to `False` and accept that
  barge-in degrades.
- **The barge-in cancel chain.** When user energy crosses the threshold,
  `_finish_tts_playback("interrupt")` calls
  `_cancel_streaming_if_active`, sets `_tts_playing = False`, and stops
  the audio buffer; the chunk-pump consumer drops anything still in
  flight from the producer. Removing the `if not self._tts_playing:
  continue` guard in the consumer makes the agent keep talking after a
  barge-in.
- **`_BROWSER_HEAD_START_S` must equal `FRESH_HEAD_MS` in
  `static/index.html`.** The browser schedules the first chunk of every
  new utterance 500 ms in the future to absorb jitter; the server's
  playback-end estimate has to match or the wait loop exits 500 ms
  early and the last words get cut.
- **Embeddings are computed at write time, never lazily.** L2-normalized
  for cosine-as-dot-product. If the embedder is unreachable, rows are
  written with a NULL embedding and a counter ticks; the conversation
  never blocks on the embedder.
- **Recall block is framed as "background, do not restate".** Earlier
  versions used role-tagged exemplars and triggered echo amplification
  on small models (the LLM copied its own past greetings verbatim). Do
  not revert.

The deeper list, including the `_out_queue` drop-newest semantics, the
RAG similarity floor, the `_update_tts_state` early-return during
streaming, and the rest, lives as code comments where the invariants
exist.

## Module layout

- `cli.py` is the CLI entrypoint.
- `convers/agent.py` holds `HybridVoiceAgent`, state-only; behaviour
  lives in seven mixins under `convers/orchestrator/` (`lifecycle`,
  `listen_loop`, `streaming`, `tts_state`, `prompt`, `persona`,
  `reflections`).
- `convers/services/` has pluggable provider implementations under
  `vad/`, `stt/`, `tts/`, `llm/`, `transport/`, `memory/`, `recorder/`,
  `graph/`, `vision/`, `emotion/`, `events/`, `speaker/`, `tools/`.
- `convers/contracts/` has the Protocol definitions every provider
  satisfies, one file per concern.
- `convers/registry.py` is the per-group provider registry plus the
  built-in autoload list.
- `src/` is the Rust audio extension (`audio_processor`); `cargo build`
  + `maturin develop --release` produces the Python module.
- `config/` holds model JSON profiles and the persona core.
- `tests/test_smoke.py` is a single-file pytest suite by convention.

## Models, weights, licenses

The code is Apache-2.0. The default model weights are not all
commercial-friendly. Check before deploying:

| Model                        | License            | Commercial?      |
|------------------------------|--------------------|------------------|
| Whisper (faster-whisper)     | MIT                | yes              |
| Silero VAD                   | MIT                | yes              |
| Piper voices                 | per voice (mostly MIT) | check per voice |
| **XTTS-v2 (Coqui)**          | **CPML**           | **no, non-commercial** |
| Coqui TTS code (idiap fork)  | MPL-2.0            | yes, with conditions |
| Qwen3-30B-A3B-2507 weights   | Apache-2.0         | yes              |
| ECAPA-TDNN (SpeechBrain)     | Apache-2.0         | yes              |
| Kùzu                         | MIT                | yes              |

The default `config/models.json` profile uses XTTS-v2, so the default
configuration is non-commercial. To go commercial, swap TTS to Piper in
`config/models.example.json` and check the per-voice license at
huggingface.co/rhasspy/piper-voices.

## Privacy and on-disk data

convers writes the following to `voice_agent_data/`:

- `profile.json`, the curated profile loaded at boot.
- `memory.db`, the SQLite RAG store with embeddings.
- Event JSONLs.
- Optional session journals if reflection is enabled (off by default).
- Optional recorder WAVs if the recorder is enabled (off by default).
- The self-signed HTTPS cert that the browser transport regenerates on
  first launch (and on LAN-IP change).

No data leaves the machine unless you set `SEARXNG_URL` for the optional
web-search tool, which talks to a SearXNG instance you control. There
are no remote LLM API keys involved in the tested topology; if you wire
in a remote LLM, that connection becomes the egress point.

To wipe everything: `rm -rf voice_agent_data/`.

## License

Apache-2.0. See [LICENSE](./LICENSE).

[^bench]: Reproduce: run `./scripts/bench_llm_endpoint.py --json` and
    compare with `bench/2026-05-09-rtx4070s.json`. Hardware in the
    artifact: RTX 4070 SUPER 12 GB, llama-server with `--n-cpu-moe 48`,
    XTTS-v2 streaming. Your numbers will differ; the JSON is the
    contract, not the prose.
```

---

## 7. SETUP.md, drafted (combined install + run)

Goes at the repo root after Day 4. Folds in everything from `INSTALL.md` and `RUN.md`. Categorized so a returning reader can jump to the section they need without re-reading the prologue. Same constraints: human prose, no em dashes, no LLM phrasing, no remote-API mentions.

```markdown
# Setting up and running convers

This document covers everything needed to install convers and run a
session. The README covers what convers is and why; this one covers
how. Two main parts: install (one-time) and run (every session).

If you already installed convers and just want to start it, jump to
[Run](#run).

---

## Prerequisites

### Required

Python 3.11 or 3.12. Python 3.13 will not work today because the
bundled Rust audio extension uses `pyo3 = 0.20`, which caps at 3.12.
If you must use 3.13, set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` and accept
the higher-latency Python audio path.

### Recommended system packages

| OS | Packages |
|---|---|
| Linux (Debian/Ubuntu) | `sudo apt install build-essential libsndfile1 portaudio19-dev libasound2-dev ffmpeg` |
| Linux (Fedora/RHEL) | `sudo dnf install gcc gcc-c++ libsndfile portaudio-devel alsa-lib-devel ffmpeg` |
| macOS | `brew install portaudio libsndfile ffmpeg` |
| Windows | Use WSL2 + the Linux instructions. Native Windows audio I/O is unsupported. |

### Optional (Rust audio extension)

If you want the Rust audio path (lower latency, cleaner barge-in), you
need the Rust toolchain (1.74+):

    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

If you skip Rust, convers falls back to `sounddevice` for audio I/O.
Higher latency, otherwise identical behaviour.

---

## Install

### Quick install (the 80%-case)

Local-only voice agent with VAD + STT + TTS + local LLM:

    git clone <your-fork>.git convers
    cd convers
    # If you don't have uv:
    #   curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync --python 3.12 --extra audio --extra vad --extra stt --extra tts

`uv sync` creates `.venv/` automatically, resolves the dependency graph,
writes `uv.lock` for reproducibility, and installs everything. Run
commands inside the env via `uv run <cmd>` or activate
`.venv/bin/activate` the usual way.

### Full install (everything turned on)

    uv sync --all-extras

This pulls in audio, vad, stt, tts, piper, torch, emotion, graph,
vision, browser, and dev. Pick what you need:

| Extra | What you get | When |
|---|---|---|
| `audio` | sounddevice + soundfile + pygame | always |
| `vad` | silero-vad | always |
| `stt` | faster-whisper | always |
| `tts` | coqui-tts | always (or `piper` instead) |
| `piper` | piper-tts | for streaming TTS or non-XTTS languages |
| `torch` | PyTorch (CUDA 12.4 wheels via `[tool.uv.sources]`) | required by Coqui TTS, wav2vec2, vision |
| `emotion` | transformers (wav2vec2 emotion) | optional |
| `graph` | kuzu | optional |
| `vision` | mediapipe + pillow + opencv-python | optional |
| `browser` | fastapi + uvicorn + cryptography | required for the phone-as-mic UI |
| `dev` | pytest + pytest-asyncio | running the test suite |

uv (not pip) is the recommended install path because the project pins
Torch to CUDA 12.4 wheels via `[tool.uv.sources]`. pip needs manual
`--index-url` juggling and a `--no-deps --force-reinstall` dance to
avoid silent CPU-wheel downgrades.

### Build the Rust audio extension

Higher-quality, lower-latency audio than the Python fallback. Skip if
you only care about correctness:

    uv pip install "maturin>=1.5,<2"
    uv run --no-sync maturin develop --release

If you have a conda env active, maturin will refuse with "Both
VIRTUAL_ENV and CONDA_PREFIX are set". Either `conda deactivate` first
or run with `env -u CONDA_PREFIX` prefixed. `setup.sh` handles this
automatically.

### Build llama-server (chat LLM)

convers's chat path uses a standalone `llama-server` from llama.cpp,
built from source. This is the slow step (about 5 minutes) but it only
happens once. The reason for source-building instead of using Ollama
for chat: Ollama does not yet expose `--n-cpu-moe`, and the default
model is a 30B-A3B MoE that needs that flag.

You build llama.cpp against a conda-managed CUDA toolchain so you do
not need `nvidia-cuda-toolkit` system-wide.

    # 1) conda env with the right libs (one-time)
    conda create -n llama python=3.11 -y
    conda activate llama
    conda install -c nvidia cuda-toolkit -y
    conda install -c conda-forge libstdcxx-ng -y
    conda deactivate

    # 2) build llama-server
    git clone --depth=1 https://github.com/ggerganov/llama.cpp ~/llama.cpp
    cd ~/llama.cpp
    cmake -B build -DGGML_CUDA=ON \
        -DCMAKE_PREFIX_PATH="$HOME/miniconda3/envs/llama" \
        -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
    cmake --build build --target llama-server --config Release -j$(nproc)

    # 3) verify
    ~/llama.cpp/build/bin/llama-server --version    # should print CUDA device line

Then pull the default GGUF:

    hf download unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \
        Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
        --local-dir ~/models/qwen3-30b-a3b-instruct-2507-gguf

`scripts/start_llm_server.sh` resolves the binary and the GGUF from
`$LLAMA_SERVER_BIN` and `$LLAMA_MODEL_PATH` (defaults are `~/llama.cpp/...`
and `~/models/...`). Override either via env var.

### Install Ollama (for the embedder)

The embedder runs under Ollama because the embedder workload does not
need MoE-aware offload.

    # https://ollama.com/download
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull nomic-embed-text

The agent talks to the Ollama daemon at `http://localhost:11434` for
embedding requests. The daemon usually starts itself on install; if
not, `ollama serve` in a separate terminal.

Do not point the chat path at Ollama for the default config. It will
fail to load the 30B-A3B MoE properly without `--n-cpu-moe`.

---

## Run

### The two-terminal flow

    # Terminal 1
    cd convers
    ./scripts/start_llm_server.sh

Wait for `server is listening on http://127.0.0.1:8080`. Cold load is
30 to 60 seconds; warm restart is about 7 seconds. Stays attached;
Ctrl-C stops it.

    # Terminal 2
    cd convers
    python cli.py

Open the `https://0.0.0.0:8443/` URL it prints. Accept the self-signed
cert. Tap the circle. Talk.

### Optional: web search via SearXNG

The repo only has SearXNG integration tested. To enable it, run a
SearXNG container locally and point convers at it:

    # one-time: start a local SearXNG (any standard recipe works)
    docker run --rm -d --name searxng -p 8888:8080 searxng/searxng

    # then in the agent terminal
    export SEARXNG_URL=http://localhost:8888
    python cli.py

Boot log should show `tools enabled: web_search`. Trigger by saying
"search the web for X".

### Optional: speaker verification

Drops voices that are not the registered user (TV, family, podcasts)
before they reach STT. Default `speaker.provider = "null"` accepts
everything. To gate STT on a registered voice:

    pip install -e ".[speaker]"
    sox in.wav -r 16000 -c 1 voice_agent_data/enrollment.wav   # ~30s of you talking
    # set in config/models.json:
    #   "speaker": { "provider": "ecapa", "enabled": true,
    #                "centroid_path": "./voice_agent_data/speaker_centroid.npy" }
    python scripts/enroll_speaker.py voice_agent_data/enrollment.wav
    python cli.py

Conservative on uncertainty: if the model fails to load or the centroid
is missing, the verifier passes everything through, so you cannot lock
yourself out. About 50 to 80 ms of listen-loop blocking per utterance
during verification.

### Optional: non-English language

`--language <code>` plumbs the chosen language to STT and TTS at once.
XTTS-v2 covers 17 languages but not Romanian; use Piper for Romanian:

    # one-time: download the official ro_RO Piper voice
    mkdir -p voice_agent_data/piper && cd voice_agent_data/piper
    wget https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx
    wget https://huggingface.co/rhasspy/piper-voices/resolve/main/ro/ro_RO/mihai/medium/ro_RO-mihai-medium.onnx.json
    cd ../..

    python cli.py --config config/models.ro.json --language ro

`config/models.ro.json` is a complete drop-in profile (multilingual STT,
Piper TTS, `language: ro` everywhere). Boot fails fast with a clear
error if the voice file is missing or you pair an English-only STT
model with a non-English language.

For an XTTS-supported language (Spanish, etc.):

    python cli.py --language es --stt-model medium

---

## Common issues

| Symptom | Fix |
|---|---|
| `ConnectionRefusedError` on first turn | Terminal 1 not running |
| `CUDA out of memory` at LLM load | `LLAMA_CPU_MOE=48 ./scripts/start_llm_server.sh` |
| `libcudart.so.12: cannot open` | `LLAMA_CONDA_ENV=llama` (default; the env must exist) |
| maturin "Both VIRTUAL_ENV and CONDA_PREFIX are set" | `conda deactivate` or `env -u CONDA_PREFIX uv run --no-sync maturin develop --release` |
| Python 3.13 import error on the audio extension | Use 3.11 or 3.12, or set `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` |
| Last 500 ms of every TTS response gets cut | The `_BROWSER_HEAD_START_S` server constant has drifted from `FRESH_HEAD_MS` in `static/index.html`; re-align them |

---

## Environment variables

Most config goes through `config/models.json`. A few env vars exist for
ad-hoc overrides:

- `SEARXNG_URL`, the SearXNG instance for the optional web-search tool.
- `LLAMA_SERVER_BIN`, `LLAMA_MODEL_PATH`, `LLAMA_HOST`, `LLAMA_PORT`,
  `LLAMA_N_CTX`, `LLAMA_CPU_MOE`, `LLAMA_CONDA_ENV`, `LLAMA_EXTRA_ARGS`
  for the LLM launcher; comments at the top of
  `scripts/start_llm_server.sh` enumerate defaults.
- `VOICE_AGENT_FORCE_PYTHON_AUDIO=1` to bypass the Rust audio path.
- `VOICE_AGENT_LOG_LEVEL=DEBUG` to surface chunk energy, ambient
  estimates, and segmentation decisions.
- `VOICE_AGENT_ENERGY_THRESHOLD`, `VOICE_AGENT_ENERGY_MULTIPLIER`,
  `VOICE_AGENT_AMBIENT_ALPHA` to tune the adaptive ambient tracker.
- `VOICE_AGENT_DUPLICATE_WINDOW` (default 2.0 s) for the repeat-phrase
  cool-down.
- `VOICE_AGENT_JOURNAL_ENABLED=1`, `VOICE_AGENT_PROFILE_ENABLED=1` to
  enable post-session reflection (off by default).
- `OLLAMA_KEEP_ALIVE=30s` if VRAM is tight.

The `VOICE_AGENT_*` prefix is legacy from when the Python package was
named `voice_agent`. Future versions may rename to `CONVERS_*`; for now
the env vars are stable.
```

---

## 8. Kill criteria: what NOT to do

- **No em dashes anywhere shipped.** README, SETUP, commits, comments. Em dashes are an LLM tell. Use periods, commas, semicolons, parentheses, or restructure the sentence. Applies to both spaced ` — ` and unspaced `—`.
- **No CONTRIBUTING.md.** Not as a real file, not as a symlink, not as a six-line pointer. The user has decided convers is a personal project and a CONTRIBUTING.md before there are any contributors invites a kind of attention the project does not want yet.
- **No remote-LLM API key references anywhere shipped.** No `BRAVE_API_KEY`, no OpenAI / Anthropic / Groq / DeepSeek / OpenRouter / Cohere / Together / Fireworks key names. The tested topology is local-only: `llama-server` on 127.0.0.1:8080 plus Ollama on 127.0.0.1:11434, plus `SEARXNG_URL` for the optional web-search tool. Anything that mentions a remote LLM key gets stripped from docs, configs, and code comments. The optional remote-LLM provider may exist in the source tree, but should not be surfaced or documented as a tested path.
- **Only `README.md`, `SETUP.md`, and `LICENSE` at the repo root after Day 5.** No INSTALL.md, RUN.md, INTERNALS.md, MEMORY_GUIDE.md, AGENTS.md, MODELS.md, SECURITY.md, ARCHITECTURE.md, POSSIBLE_IMPROVEMENTS.md, MODULARIZATION_PLAN.md, EVENT_BUS_ADDENDUM.md, HEARS_ITSELF.md, SIMILAR_PROJECTS.md, PRESENTATION_PLAN.md. Their material has either been folded into README.md / SETUP.md or judged not worth keeping.
- **No `🎙️` / `🔹` / `1️⃣` headers** in the README. Read `local_voice_ai_setup.md` once for the anti-pattern, then never again.
- **No "Key Features ✨" / "What You Can Build" bullet symphony.** Behavioral verbs only. If a bullet starts with "Powerful," "Comprehensive," "State-of-the-art," delete it.
- **No latency claim without a JSON artifact.** `<2 s` is a hostage; `~1.4 s on a 4070 SUPER` with a committed bench file is evidence.
- **No 600-line README.** The README is the main doc but it is still readable. Aim for under 350 lines after the consolidation. SETUP.md absorbs the install/run weight.
- **No CI / Discord / Slack / "PRs welcome" badges.** Don't fabricate community. CI badges only when there is real CI.
- **No "Sponsors" or "Thank you to our amazing community" sections.** There is no community yet.
- **No demo video or asciinema as a Day-3 blocker.** Worth a separate cycle. Screenshot + verifiable number do most of the work.
- **No "Roadmap" or "Coming soon" section.** What is in the repo is what exists. Future ideas live in private notes or git branches, not in the README.
- **No `git push --force` to `master`** during the squash. Since there is no remote yet, this is moot, but if you push first and squash later, **don't**.

---

## 9. Decisions (resolved)

The eight open questions have been answered. Captured here so future-you remembers what was chosen and why:

1. **Modularization commit ordering on Day 1: path (a).** Commit the current working tree as `modularize agent` against the existing 3 prototype commits, then interactive-rebase to squash the 3 prototype commits into one `initial private prototype`. Preserves the modularization diff (-2035/+840 with `models.py` deleted) as a discrete commit visible in `git log`. Reuse the same git identity already on the prototype commits (`chcom <57728877+hsergiu@users.noreply.github.com>`); do not introduce a new neutral identity. Day 1 commands below reflect this.
2. **Rename `mainv2.py` to `cli.py`.** Update `pyproject.toml [project.scripts]` so `convers` (or whatever script name) maps to `cli:main`. README and SETUP examples below now say `python cli.py`.
3. **Do not rename `VOICE_AGENT_*` env vars.** Keep as legacy. SETUP.md's environment variables section explains this once.
4. **Screenshot composition: your call.** Plan goes with `screenshot-phone.png` at the repo root (single file, no `assets/` or `screenshots/` indirection needed for one image). Phone in portrait, dark mode, "tap to start" button visible, "No data leaves your network" line visible. You take the photo.
5. **Verify `maturin develop` after the package rename.** Not assumed-safe; run `uv sync` and `maturin develop --release` after `voice_agent/` → `convers/` and confirm the audio extension imports cleanly. The verification step is now part of Day 2 concrete commands below.
6. **Keep `convers` as the project name.** No rename.
7. **Leave the optional remote-LLM provider code in the source tree** (`convers/services/llm/`). Undocumented in shipped docs. The README and SETUP do not mention it; the kill criteria forbid mentioning remote-LLM API keys.
8. **Bench JSON path: `bench/2026-05-09-rtx4070s.json`** at the repo root. No `docs/` directory at all. Same flat layout as the rest of the repo. The README footnote points there.

---

## 10. Quick reference: files touched, by day

### Created
- `LICENSE` (Day 2)
- `README.md` (Day 3), the single combined documentation doc
- `SETUP.md` (Day 4), the single combined install + run doc
- `screenshot-phone.png` (Day 3 or 6), phone-UI screenshot for the README
- `bench/2026-05-09-rtx4070s.json` (Day 6), bench artifact the README footnote points at

### Renamed
- `v2_proj/*` → repo root (Day 1)
- `voice_agent/` → `convers/` (Day 2; Python package)
- `mainv2.py` → `cli.py` (Day 2; also update `pyproject.toml [project.scripts]` and any examples in README / SETUP)

### Edited
- `.gitignore` (Day 1), add `stt_dumps/`, `voice_agent_data/`, `__pycache__/`, `.venv/`, `target/`, `.pytest_cache/`, `*.egg-info/`, `*.pyc`, `.env`
- `pyproject.toml` (Day 2), name, readme, license, drop "scaffold", neutral authors
- `Cargo.toml` (Day 2), `license = "Apache-2.0"`

### Deleted
Root-level cruft (Day 1):
- `local_voice_ai_setup.md` (the LLM-flavored tutorial outside `v2_proj/`)
- `test_ollama.py` (orphan from Sept 2025)
- `archive/` (old `lib.rs`, `main.py`, `mainv2.py`, README.md from a prior era; the archive's own README admits the contents are for reference only)
- The 3 prototype commits in git history (squashed into one)

Old docs collapsed into README.md (Day 5):
- `AGENT_INTERNALS.md` (architecture overview, runtime invariants, scar list, module layout, distilled into README sections)
- `MEMORY_GUIDE.md` (memory model, distilled into a README section)
- `AGENTS.md` (module map, distilled into README "Module layout" section)
- `ARCHITECTURE.md` (already deprecated; no salvage needed beyond what AGENT_INTERNALS already had)
- `MODELS.md` was never created standalone; the licenses table lives in README
- `SECURITY.md` was never created standalone; the privacy paragraph lives in README
- `SIMILAR_PROJECTS.md` (the comparison table is in README; the full audit is gone)

Old docs collapsed into SETUP.md (Day 5):
- `INSTALL.md` (entire content; categorized into prerequisites / install / build / optional in SETUP)
- `RUN.md` (entire content; folded into SETUP's "Run" section)

Other docs deleted outright (Day 5; not folded anywhere):
- `MODULARIZATION_PLAN.md` (101 KB design ladder; private design history)
- `POSSIBLE_IMPROVEMENTS.md` (public TODO list; private branch material)
- `EVENT_BUS_ADDENDUM.md` (internal addendum; subsumed by code comments where the event bus lives)
- `HEARS_ITSELF.md` (generic AEC checklist; no convers-specific content worth preserving)
- `PRESENTATION_PLAN.md` (this file; once executed, delete it)

After Day 5, `find . -maxdepth 2 -name '*.md' -not -path './.venv/*' -not -path './target/*'` should return only `./README.md` and `./SETUP.md`.

---

## 11. After execution: what to verify

Open the GitHub URL in an incognito tab. The 30-second tab-close test:

### Privacy and safety (the §3 checks, re-run)

- [ ] All three §3 greps (author identity, absolute paths, secrets) return either zero hits or only audited safe hits (env vars, `~`/`$HOME`, in-repo illustrative examples). Run them one more time before tagging.
- [ ] `pyproject.toml` `authors` field does not contain personal name or email.
- [ ] `git log --pretty=fuller -5` shows the same identity on every commit, matching the existing prototype commits: `chcom <57728877+hsergiu@users.noreply.github.com>`. No real email anywhere; no drift across commits.
- [ ] `git ls-files | xargs grep -l "/home/\|/Users/\|C:\\\\Users\\\\"` returns nothing (or only safe hits like `$HOME` substitutions).

### Content shape

- [ ] First file rendered is `README.md`, not `ARCHITECTURE.md` or anything else.
- [ ] First sentence is the behavioral hook, not a category claim.
- [ ] Screenshot loads.
- [ ] Comparison table is visible without scrolling on a desktop.
- [ ] Latency footnote resolves to the committed bench JSON.
- [ ] `LICENSE` file is at the root and shows Apache-2.0.

### What's there, what isn't

- [ ] `find . -maxdepth 2 -name '*.md' -not -path './.venv/*' -not -path './target/*'` returns only `./README.md` and `./SETUP.md`. No INSTALL.md, RUN.md, INTERNALS.md, MEMORY_GUIDE.md, AGENTS.md, MODELS.md, SECURITY.md, CONTRIBUTING.md, ARCHITECTURE.md, POSSIBLE_IMPROVEMENTS.md, MODULARIZATION_PLAN.md, EVENT_BUS_ADDENDUM.md, HEARS_ITSELF.md, SIMILAR_PROJECTS.md, PRESENTATION_PLAN.md.
- [ ] No `CONTRIBUTING.md` anywhere in the tree, including symlinks.
- [ ] `stt_dumps/` does not appear in the file list at all.
- [ ] `voice_agent_data/` does not appear in the file list at all.
- [ ] `archive/` directory is gone.

### Voice and style

- [ ] No `🎙️` / `🔹` / `1️⃣` / "Key Features ✨" headers anywhere in the shipped docs.
- [ ] No em dashes (`—`) anywhere in `README.md` or `SETUP.md` or recent commits. Run `grep -n "—" README.md SETUP.md` to verify; any hits should be inside literal code blocks only.
- [ ] No mention of `BRAVE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or any other remote-LLM API key name anywhere in the shipped docs. The only env var the README and SETUP should mention for external calls is `SEARXNG_URL`.
- [ ] No "PRs welcome" / Discord / Slack / "Sponsors" badges.
- [ ] `pyproject.toml` shows `name = "convers"` and `readme = "README.md"`.
- [ ] Recent commits read short and human. Skim `git log --oneline -20`. No `chore:` / `docs:` prefixes; no comma-separated noun-phrase laundry lists; no "comprehensive" / "introduce" / "leverage" verbs.

If any of these fail, fix before tagging `v0.3.0`.

---

## Notes / scratch space (edit freely)

<!-- jot decisions, deferred items, follow-ups here -->
