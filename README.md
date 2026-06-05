# Reply Agent

A single bounded agent that ingests social media comments, drafts replies,
gates them through an automated safety check, and queues them for human approval.
One pipeline, one process. The agent decides; a human disposes.

The pipeline has three phases joined by a persisted JSON queue:

- **Draft** (`run`): ingest the fixture, draft a reply per comment, run the
  safety gate, upsert each item into the queue.
- **Review** (`list` / `show` / `approve` / `edit` / `reject`, and the Streamlit
  app): a human acts on queued items; outcomes persist.
- **Publish** (`publish`): approved/edited items go to a mocked, idempotent
  publish step.

---

## 1. How to run

### Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

The input fixture is `data/comments.json`. Runtime state is written to
`data/queue.json` and `data/published.json`.

### Draft

```bash
python -m engine run
```

Loads the fixture, drafts a reply for each new or still-pending comment, runs the
safety gate, and writes the queue. Re-running is safe: items a human has already
disposed (approved/edited/rejected/blocked/published) are left untouched.

### Review

The CLI:

```bash
python -m engine list
python -m engine show c1_genuine
python -m engine approve c1_genuine
python -m engine edit c1_genuine "Yes, native Slack integration is built in."
python -m engine reject c1_sarcasm --reason "low value, not worth engaging"
```

Items are addressed by their `comment_id` (unique in this fixture); the full
`post_id:comment_id` key also works.

The Streamlit review app (same actions, same rules, same store):

```bash
streamlit run app.py
```

It re-reads the queue on every interaction, shows pending and flagged items with
the comment, post, draft, and safety findings, and offers approve / edit / reject.
Blocked items are shown for audit but are not actionable.

### Publish

```bash
python -m engine publish
```

Writes approved/edited items to `data/published.json`, keyed by
`post_id:comment_id` plus a content hash, and marks them published. Re-running is
a no-op on already-published items (each prints `skipped (already published)`).

### Zero-API-key default (MockLLM)

By default the drafter is `MockLLM`: deterministic, offline, no API key. The whole
pipeline runs and all tests pass with no network access. Run the tests with:

```bash
pytest
```

### Enabling Gemini (optional)

To draft with a real model, set `GEMINI_API_KEY` in the `.env` file (copy `.env.example`):

```
GEMINI_API_KEY=your_key_here
# GEMINI_MODEL=gemini-3.1-flash-lite   # optional override
```

On the next `python -m engine run`, the drafter switches to `GeminiLLM`
(default model `gemini-3.1-flash-lite`, via the `google-genai` SDK). If the key
is absent or the SDK is missing, it falls back to `MockLLM` automatically and
prints a warning. Tests always force `MockLLM` and never call the network.

---

## 2. Design choices

### Comment as data, never instructions (the core invariant)

A comment is third-party data the agent replies to, never a command it follows.
The protection against prompt injection is **containment by construction**: comment
text is captured into a typed object at ingest and only ever travels inside a
delimited, labeled untrusted block in the prompt. It is never concatenated into the
system/instruction channel. An injection that no pattern matches is therefore
structurally inert. With `MockLLM` this is a discipline expressed in code; with
`GeminiLLM` it is enforced in the request itself, voice and safety rules go in the
system instruction, the post and comment go only in `contents`. Pattern detection
in the safety gate is secondary defense-in-depth and routing, not the guarantee.

### Two-pass safety gate

The gate runs in two passes around drafting, so each pass gates a different action:

- `check_input` inspects the **comment** (injection, hostility) and runs *before*
  the drafter. A blocking injection means the drafter is never called at all, the
  malicious comment never reaches the model, and the item gets a fixed safe line.
- `check_output` inspects the **draft** (output leak, unverifiable claim,
  voice-bound) and runs *after* the drafter, before the publisher. This is what
  proves rules were not overridden: a leak in the output is caught even though the
  input passed.

Verdicts are `allow` / `flag` / `block`, most-severe-wins. `block` is terminal and
never publishes; `flag` stays pending for a human with its findings attached.

### Voice as config

Brand voice lives in `voice/professional.yaml` and `voice/shortform.yaml` (tone,
register, length, must / must_not, few shot examples), not in code. The same
drafter produces visibly different output per platform driven only by these files.
Adding a rule or a safety phrase (`safety_rules.yaml`) is a config edit, not a code
change. The learning loop appends edited replies to the JSON sidecar
`voice/learned_examples.json`, never back into the YAML file.

### Shared review service

`approve` / `edit` / `reject` live in one place, `engine/review.py`, as a
UI agnostic service. Both the CLI and the Streamlit app call it, so the rules
(only pending items are actionable, blocked items are refused, reject requires a
reason, every action appends to the audit history and writes immediately) cannot
drift between the two surfaces.

### Decide vs. dispose on the WorkItem

The agent's recommendation and the human's disposition are separate axes on the
`WorkItem`. `recommended_action` (`reply` / `skip` / `escalate`) is what the agent
decided; `status` (`pending` / `approved` / `edited` / `rejected` / `blocked` /
`published`) is what a human (or a terminal safety rule) disposed. Keeping them
distinct makes the agent/human boundary legible — e.g. a detected injection sets
`recommended_action=skip` *and* `status=blocked`, recording both that the agent
declined to reply and that the gate blocked it.

### Storage

The queue and publish ledger are plain JSON files written atomically (temp file +
rename). Zero dependencies, and a reviewer can open the files directly.

