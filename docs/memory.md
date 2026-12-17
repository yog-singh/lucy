# Lucy memory design

Memory is what lets Lucy build context over time: she records what happens, draws conclusions about the user from it, and revises those conclusions as evidence accumulates.

This document describes the design. The decisions behind it are recorded in ADRs [0010](adr/0010-sqlite-memory-store.md), [0011](adr/0011-statement-model.md) and [0012](adr/0012-learning-loop.md). The system around it is described in [`architecture.md`](architecture.md).

Status: implemented in `src/lucy/memory/` and active in `lucy chat`. The sections below describe the design; "As implemented" near the end records where the built system differs, with measurements.

Not yet built: telling Lucy in conversation to correct or forget something (the `lucy memory` commands do this for now), answering questions about the past from invalidated statements, merging near-duplicate predicates, and ingesting documents.

## Three layers

| Layer | Contents | Role |
|---|---|---|
| Episodes | Everything said, done and ingested, stored raw | Source of truth, append-only |
| Knowledge graph | Entities connected by statements | What Lucy currently believes, with provenance |
| Core profile | A generated summary of the user, about 500 tokens | Loaded into every turn |

The graph and the profile are derived from episodes. They can be rebuilt from the log when prompts or models improve.

## Entities

An entity is anything statements can be about: a person, place, organisation, project, object, event or topic. The user is an entity too, and the subject of most statements.

Each entity has a canonical name, a list of aliases ("Priya", "my sister"), a type, and a short generated summary that is refreshed during reflection.

## Statements

A statement is one thing Lucy believes, expressed as an edge from a subject entity to another entity or a literal value.

```
statement
  subject → entity          predicate        object → entity or value
  text         "Yogesh prefers short answers in the morning"
  kind         fact | preference | habit | decision | goal | instruction
               | focus | interest | opinion
  origin       stated | inferred
  confidence   0.0–1.0      evidence_count
  valid_from   invalid_at   superseded_by
  sources → episodes
```

- **Predicates are free text.** There is no fixed ontology. Reflection merges near-duplicate predicates over time.
- **`text` is the retrieval surface.** Every statement carries a natural-language sentence that is embedded and indexed, so finding it never depends on the predicate chosen at extraction time.
- **Two time axes.** `valid_from` / `invalid_at` describe when the statement was true in the world. `recorded_at` describes when Lucy learned it.
- **Nothing is overwritten.** A contradicted statement gets an `invalid_at` and a pointer to its replacement, so Lucy knows both what is true now and what used to be.

### Kinds

| Kind | Example | How it is learned | How it is used |
|---|---|---|---|
| Fact | "Your sister Priya lives in Pune" | Stated once | Retrieved when relevant |
| Preference | "Prefers short answers in the morning" | Stated, or inferred from repeated choices | Shapes responses and suggestions |
| Habit | "Gym on Mon/Wed/Fri around 7am" | Inferred from patterns across episodes | Anticipation, scheduling, reminders |
| Decision | "Chose SQLite over Neo4j, for simplicity" | Captured when made | Resurfaced when a similar choice comes up |
| Goal | "Wants to ship the voice loop by January" | Stated | Tracked until done or dropped |
| Instruction | "Don't read URLs aloud" | The user's corrections of Lucy's behaviour | Always loaded, every turn |
| Focus | "Has been asking about the kite festival lately" | Inferred by code from observations (ADR 0030) | Retrieved when relevant; never in the profile |
| Interest | "Is interested in kite flying" | Stated, or inferred when a focus keeps coming back | Retrieved when relevant; in the profile |
| Opinion | "Thinks the new kite design is flimsy" | Stated only | Retrieved when relevant; in the profile |

Decisions are stored as an entity of type `decision` with statements for the options considered, the option chosen, the reasoning, and later the outcome. This keeps the reasoning attached to the choice.

### Stated and inferred

`origin` records whether the user said it or Lucy concluded it.

- A stated statement starts with high confidence and does not decay.
- An inferred statement starts low, gains confidence with each supporting observation, and decays when it stops being observed.
- A stated statement always outranks an inferred one on the same subject.

## The learning loop

```
conversation goes quiet (5 minutes without a turn)
   │
   ▼
observe ──► observations
   │
   ▼
1. Extract ──► 2. Reconcile ──► graph
                                  │
            nightly               ▼
        3. Reflect ◄──────── episodes + graph
        4. Decay
        5. Rewrite profile
```

All steps run in the background lane (ADR 0005) using the `extraction` and `summary` model roles (ADR 0007).

### 1. Extract

Learning waits until a conversation has gone quiet (ADR 0030). A conversation is a run of turns in one session where each turn starts less than `[learning] conversation_gap_minutes` (default 5) after the previous one ended. Once no turn has started for that long, a job first notes what the user did in the conversation (observations, below), then reads each new turn with a little earlier conversation and produces candidate statements as structured output: subject, predicate, object, text, kind, origin and any time expressions ("since March", "next Friday") resolved to dates. With the gap at 0, each turn is extracted as soon as it ends and nothing is observed.

Observations are notes that something happened, not beliefs: the user asked about a subject (`asked_about`), brought one up (`mentioned`), asked Lucy to do something (`request`), or reacted to an answer (`reaction`: "shorter", "that's wrong", a rephrased question, an interruption). Each has a topic entity or none, a one-sentence note, the turn's time and its source episodes. They are never put in a chat prompt; the next stage counts them per topic to infer focus and interest.

Entity mentions are resolved against existing entities in three steps: exact name or alias match, then embedding similarity, then an LLM check for ambiguous cases. Unmatched mentions create new entities.

### 2. Reconcile

Each candidate is compared with existing statements about the same subject, found by embedding similarity. The outcome is one of:

| Outcome | When | Effect |
|---|---|---|
| Add | Nothing similar exists | New statement |
| Reinforce | Same meaning already known | `evidence_count` and confidence rise, new source linked |
| Supersede | Contradicts a current statement | Old one gets `invalid_at` and `superseded_by`; new one added |
| Ignore | Trivial, or already invalidated by a stated correction | Nothing stored |

Example: "I've switched to decaf" supersedes "drinks dark roast", which stays in the graph with an end date.

### 3. Reflect

A nightly job looks across many episodes for what no single turn shows.

- **Habits:** recurring activities at similar times or in similar contexts, using episode timestamps.
- **Inferred preferences:** consistent choices across similar situations.
- **Decision outcomes and goal progress:** open decisions and goals are checked against recent episodes.
- **Housekeeping:** duplicate entities and near-duplicate predicates are merged; entity summaries are refreshed.

Every inferred statement links to the statements and episodes that support it.

### 4. Decay

Inferred statements that have not been observed recently lose confidence on a slow schedule. Decay only lowers ranking; it never deletes. Stated statements, instructions, decisions and opinions do not decay. A focus has its own, faster rule (below), and the `part_of` links between topics are structure, not belief, so they do not decay.

### 5. Rewrite the profile

The core profile is regenerated from the strongest current statements: identity, key people, active projects and goals, strong preferences and habits. The previous version is kept, so changes to the profile can be reviewed.

### Checking inferences with the user

When an inferred statement would change Lucy's behaviour and its confidence is below a threshold, Lucy asks before acting on it ("You usually skip lunch on Fridays, should I stop suggesting it?"). The answer becomes a stated statement, confirming or superseding the inference. As built (ADR 0030 stage 6), Lucy asks about any uncertain inferred habit or preference, at most twice a week, in the daily slot of suggestions; see "Questions and feedback" under "As implemented".

## Retrieval

Each turn's context gets:

1. **Always:** the core profile and all active instructions. With a hosted chat model (the `relevant` memory mode, ADR 0030 section 5) the profile is replaced by a short core, the user's name, the statements below must pass a stricter bar, and a statement about health, money or relationships is sent only when the user's own words find it (see "Sensitivity" under "As implemented").
2. **Per turn:** a search over current statements and entity summaries combining
   - vector similarity on statement `text`,
   - full-text keyword match,
   - one hop of graph expansion from the entities found.

Results are ranked by relevance, confidence and recency, then packed into the memory section's token budget (ADR 0004). Invalidated statements are excluded unless the question is about the past. Past decisions are retrieved when the current turn involves a similar choice.

Recent turns that extraction has not processed yet are covered by the recent-conversation window, not by memory.

## User control

| Request | Behaviour |
|---|---|
| "What do you know about X?" | Answered from the graph |
| "Why do you think that?" | Answered from the statement's sources |
| "That's wrong" | Statement superseded by a stated correction with high confidence |
| "Forget that" | Statements and their source episodes are deleted |

"Forget that" is the only operation that deletes episodes. Deleting only the statement would let the next rebuild extract it again.

As implemented (`SQLiteGraphStore.forget_statements`, one transaction, with a `dry_run` preview):

1. Every episode of each turn that sourced a forgotten statement is deleted, including Lucy's reply and tool events, since they usually repeat the information.
2. The requested statements are deleted, along with any statement left with no source. A statement that still has a source elsewhere survives.
3. A statement that had been superseded by a forgotten one is pointed at the next surviving successor, or reopened as current if there is none. This matches what a rebuild from the remaining log would produce.
4. Traces of those turns are deleted, plus any other trace that contains the forgotten text.
5. Observations with a source among the deleted episodes are deleted. Entities left with no statements and no observations are deleted. Surviving entities touched by a deleted statement have their summary cleared.
6. Profile versions written since the earliest forgotten statement are deleted; the profile is regenerated.

Known gap: if the same information was repeated in turns that sourced no forgotten statement, those turns remain. The forget command should first collect related statements and show the preview.

## Storage

One SQLite file, behind the `MemoryStore` port. Schema changes are numbered migrations in `src/lucy/memory/migrations.py`, tracked with `PRAGMA user_version`. The `episodes` table below exists; the other tables are a sketch whose exact columns are settled when the graph is implemented.

```sql
-- Implemented (migration 1). Each row is one persisted event.
CREATE TABLE episodes (
  id INTEGER PRIMARY KEY,
  event_id TEXT NOT NULL UNIQUE,
  ts TEXT NOT NULL,
  session_id TEXT NOT NULL,
  turn_id TEXT,
  type TEXT NOT NULL,          -- user_message, assistant_message, tool_finished, ...
  schema_version INTEGER NOT NULL,
  payload TEXT NOT NULL,       -- the full event as JSON
  extracted_at TEXT            -- NULL until the extraction job has processed it
);

CREATE TABLE entities (
  id INTEGER PRIMARY KEY,
  type TEXT NOT NULL,
  name TEXT NOT NULL,
  aliases TEXT NOT NULL DEFAULT '[]',   -- JSON array
  summary TEXT,
  merged_into INTEGER REFERENCES entities(id)
);

CREATE TABLE statements (
  id INTEGER PRIMARY KEY,
  subject_id INTEGER NOT NULL REFERENCES entities(id),
  predicate TEXT NOT NULL,
  object_id INTEGER REFERENCES entities(id),
  object_value TEXT,
  text TEXT NOT NULL,
  kind TEXT NOT NULL,
  origin TEXT NOT NULL,                 -- stated | inferred
  confidence REAL NOT NULL,
  evidence_count INTEGER NOT NULL DEFAULT 1,
  valid_from TEXT,
  invalid_at TEXT,
  superseded_by INTEGER REFERENCES statements(id),
  recorded_at TEXT NOT NULL,
  last_observed_at TEXT NOT NULL
);

CREATE TABLE statement_sources (
  statement_id INTEGER NOT NULL REFERENCES statements(id),
  episode_id INTEGER NOT NULL REFERENCES episodes(id),
  PRIMARY KEY (statement_id, episode_id)
);

CREATE TABLE profile_versions (
  id INTEGER PRIMARY KEY,
  created_at TEXT NOT NULL,
  content TEXT NOT NULL
);
```

The implemented schema (migration 4) follows this sketch with added constraints. The user is entity id 1, created by the migration and never deleted or merged away.

Migration 8 rebuilds the `statements` table so that `kind` may also be `focus`, `interest` or `opinion` (SQLite cannot alter a CHECK). Ids, sources, supersession links, indexes, triggers and the full-text index are kept; the vector tables are keyed by statement id and need nothing.

Observations (migration 7, ADR 0030) are notes that something happened in a turn, not beliefs. They are counted later to infer what the user is focused on, and are never retrieved into a chat prompt or embedded.

```sql
CREATE TABLE observations (
  id INTEGER PRIMARY KEY,
  type TEXT NOT NULL,                -- asked_about | mentioned | request | reaction
  topic_id INTEGER REFERENCES entities(id),  -- NULL when there is no topic
  note TEXT NOT NULL,                -- one sentence: "Asked for Nvidia's share price"
  turn_id TEXT NOT NULL,
  observed_at TEXT NOT NULL,         -- the time of the turn
  conversation_start TEXT NOT NULL,  -- first turn of its conversation; identifies it
  recorded_at TEXT NOT NULL
);

CREATE TABLE observation_sources (   -- at least one per observation
  observation_id INTEGER NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
  episode_id INTEGER NOT NULL REFERENCES episodes(id),
  PRIMARY KEY (observation_id, episode_id)
);
```

A topic is an entity of type `topic`, or the existing person, organisation or place it names. A topic entity may have no statements: its observations keep it in use, so forget only deletes an entity left with neither. Merging entities moves the loser's observations to the survivor, as it does statements. `reset_graph` (and so `lucy memory rebuild`) deletes all observations, and `lucy memory status` counts them.

Derived indexes, both rebuildable:

- `sqlite-vec` tables of statement and entity embeddings, one set per embedding model and dimension. Search only uses the current model's vectors; after an embedder swap, a background job re-embeds what is missing.
- FTS5 tables over statement `text` and over entity names and aliases, kept in sync by triggers.

Measured with 20,000 statements and 1,000 entities at 768 dimensions (74 MB file): a full retrieval takes about 19 ms, and rebuilding the whole vector index takes about 6 seconds, excluding the time the embedding model needs.

Graph traversal uses ordinary joins for one hop and recursive queries beyond that.

## Measuring improvement

An eval set of scripted conversations followed by questions runs whenever a prompt or model changes. It covers:

- **Recall:** after these turns, does she know the fact?
- **Update:** after a contradiction, does she give the new value and still know the old one was true before?
- **Inference:** after a repeated pattern, has the habit or preference appeared with supporting evidence?
- **Restraint:** does she avoid storing trivia and avoid asserting weak inferences as fact?
- **Forgetting:** after "forget that", is the information gone and not re-extracted on rebuild?

## As implemented

All LLM roles use `gemma4:12b-mlx` with thinking off; the embedder is `embeddinggemma-2`. Thresholds below were measured for these models and must be re-measured if either changes.

### Extraction and reconciliation

- Runs as the background job `memory.extract` once the turn's conversation has gone quiet (see "Conversations and observations" below), one structured-output call per turn plus one per candidate that resembles something already known. About 2 seconds per turn. The context is still the earlier conversation only; later turns are not shown, so the same fact is not extracted twice.
- Statements come only from what the user said. Lucy's replies and tool results are context. Extraction never emits inferred statements; inference belongs to reflection.
- A single choice or order produces nothing. A preference is stored only when stated as one ("I always", "I can't stand"). A short-term plan is not a goal and produces nothing.
- A new person or thing must come with a statement linking it to the user; unlinked new entities are logged.
- Extraction also writes two stated kinds (ADR 0030 stage 3): an **interest** ("I'm really into astronomy") and an **opinion** ("I think the new pier is ugly"). Both have the user as subject and the subject of the interest or opinion as an object entity; code drops one without an object entity, or about anyone but the user. That statement is the entity's link to the user, so the subject needs no other. Asking about something, a one-off plan, liking a single thing and asking what Lucy thinks are neither. Opinions are never inferred.
- A later stated opinion of the user on the same object entity replaces the current one by a code rule, without a reconcile call: it supersedes the most recent one (and ends any older ones), or reinforces it when near-identical. A different subject goes through reconciliation as usual.
- A change of state is stored as the new state ("lives in Porto"), which supersedes the old one. The old statement ends at the date the user gave, or the date of the message, never the processing time.
- A candidate that is worded as a change ("switched to decaf") gets one dedicated reconcile call: it sees the subject's statements down to a lower similarity (0.76), rewrites the change as the new state in the form of the statement it replaces ("drinks decaf"), and supersedes the old one. A change that only says what ended ("left Brightline") is kept as it is.
- Giving something up is stored as a fact, and closes the goal and related habits.
- A guard against transcribed requests runs on every candidate before anything else and overrides the model (ADR 0030). It rejects a text that is a question (ends with "?", ignoring a trailing parenthetical); a near word-for-word copy of one of the user's messages in the turn, or one sentence of it, when that message is a question or a request to Lucy ("Switch to Hindi."), but not a copied declaration ("I live in Bengaluru"); a text in the first or second person whose words are mostly found in order in one of Lucy's replies; and a text that narrates the conversation ("Yogesh asks...", or "Yogesh says I'm..."). A standing instruction in the third person ("Lucy should answer in English") passes. Rejections are logged and listed with the turn's dropped candidates. Rules and test cases are in `src/lucy/memory/request_guard.py`.
- A turn of a session started with `--no-learn` (`lucy chat`, `voice` or `listen`) is logged as usual with a `NotLearned` record before its message, and memory is still read. Extraction skips such a turn as it skips a guest's: no model call, nothing stored, marked as processed, and left out of the context shown for other turns. The record is in the episode log, so the turn is skipped again after `lucy memory rebuild`.
- Code guard rails override the model: an inference never supersedes a stated statement; a statement is never superseded by one about a different subject; statements from the same turn are not reconciled against each other; near-identical additions become reinforcements.
- Confidence: stated starts at 0.9, inferred at 0.4, and each reinforcement moves it a quarter of the way to 1.0.

### Conversations and observations (ADR 0030 stage 2)

- `lucy.memory.conversations` splits a session's episodes into turns (first to last episode) and conversations (a turn starting `conversation_gap_minutes` or more after the previous one ended starts a new one). A turn is ready for extraction once its conversation is closed: a later turn of the session started after the gap, or the gap has passed by the extractor's clock. Turns of an open conversation are passed over, so another session's closed conversation is not held up.
- The app requests the extraction job for the gap (plus a second) after each turn ends; a pending request is pushed back by a newer turn, as the profile rewrite is. At startup, `lucy memory work` and `lucy memory rebuild` it is requested at once (a delayed request is brought forward). A job that finds only open conversations enqueues a follow-up for when the oldest one closes. The eval harnesses use a gap of 0.
- The observation pass (`lucy.memory.observing.Observer`) runs before the first of a conversation's turns is extracted: one call on the `extraction` role per chunk of at most 10 user turns (prompt `observations`), the earlier part of the conversation as context. The output has an entry for every numbered turn, each with a list of notes: type, topic (name and type) or null, broader topic or null, and the note. With a flat list of notes instead, `gemma4:12b-mlx` returned nothing for a whole chunk that began with small talk; listing every turn makes it go through them one by one. Turns nothing is learned from (a guest's, `--no-learn`) and turns without a user message are not shown and get nothing.
- In code: a `PlaybackInterrupted` episode gives a `reaction` ("Interrupted Lucy's reply") without a model call; an item with an empty note or a turn number outside the chunk is dropped and counted.
- Topics are resolved with the entity resolver in a mode that ignores the type on the name or alias step and applies no type penalty on the similarity step, so a "topic" Nvidia lands on the organisation Nvidia. A new topic entity gets the model's type, or `topic` when the type is empty or a null-like string ("null", "none"). Statement entities are resolved as before.
- Some topics are dropped in code and the observation is kept without one (the report lists them): a topic that resolves to the user; a name that refers to the user ("user location", "the user's name", "my schedule", the user's name alone) or to Lucy ("Lucy's features"); and a name on a stop-list of everyday look-ups and of Lucy's own functions (`observing.EVERYDAY_TOPICS`: the time, the date, the weather, the calendar, email, reminders, timers, alarms and close variants; replaceable with `Observer(stop_topics=...)`). Names are compared lower-cased, without punctuation, a leading "the", "today's", "current" or "your", and a plural "s". A replay of the real log had turned time and calendar look-ups into focus periods. The prompt says the same, but the code does not rely on it.
- A broader topic is resolved the same way and linked by one statement, `topic part_of broader` (fact, inferred, "Stripe IPO is part of Stripe"), skipped when a current one exists; no reconcile call. Being inferred, the link decays like other inferred statements.
- Sources are the turn's user messages (and the interruption episode); `observed_at` is the turn's first user message; `conversation_start` is the start of the conversation's first turn, the same for all its turns. A chunk's write replaces what its turns already had (`replace_observations`), and turns are marked observed (a `derived.` meta key, cleared by a rebuild) only afterwards, so a retried job does not double them.
- Failures follow the extraction job's rules: an outage fails the job without skipping; a conversation whose pass fails `max_turn_failures` times is marked observed without observations, and its turns still get statement extraction.
- `lucy memory about NAME` shows how many observations an entity has; `checks/learning_replay` reports them by type and the topics with the most.

### Focus and interest (ADR 0030 stage 3)

- `lucy.memory.focus.infer` is a set of pure functions over the observation log, the `part_of` links current at `now`, and `now`. No model is called, and the result depends only on the log, so it is the same however often it runs and after a rebuild. The numbers are `FocusPolicy` values (`lucy.memory.policy`), overridable in `[learning]`.
- Only `asked_about` and `mentioned` observations count, and only those at or before `now`. An observation on a narrower topic also counts for every broader topic reachable through `part_of` links; a cycle is followed once.
- A topic becomes a **focus** at the first counting observation at which the trailing 7 days (that observation included) hold counting observations in at least 3 distinct turns across at least 2 conversations. Its evidence is the observations of that window and every later one that continues it.
- A focus continues while each next counting observation comes less than 14 days after the previous one, and lapses 14 days after the last. A later burst that qualifies again starts a new period.
- A current focus's confidence is 0.9 at its last observation and halves every 7 days since, with no grace period. A lapsed one keeps the value it had when it lapsed (0.225).
- A topic becomes an **interest** at the moment its focus periods hold counting observations in 3 different ISO calendar weeks (of the UTC date), or when its third focus period starts, whichever comes first. A lapsing focus does not end it.
- `sync_focus` makes the graph match: one statement per focus period (`user focused_on topic`, kind focus, origin inferred, "Dana has been asking about kite flying lately"; `valid_from` the period's start, `invalid_at` its end once lapsed, `last_observed_at` its last observation, sources the episodes of its observations), and one per interest (`user interested_in topic`, kind interest, origin inferred, starting at 0.7). A continuing period updates its statement in place, matched by start, else by overlapping time. An interest's `last_observed_at` follows the topic's latest counting observation; its confidence is set to 0.7 again only when that moves, and otherwise decays as other inferences do (30 days' grace, 30-day half-life).
- A current stated interest in the topic blocks the inferred one. Stated statements are never touched. A focus or inferred interest that something else superseded or ended (a correction) is left alone and blocks recreating what it covered.
- Anything the rule no longer supports (observations forgotten or a link removed) is deleted, not closed, so the graph is what it would be had those observations never existed. The episodes are kept.
- It runs after each conversation's observation pass, and in the daily pass (`memory.focus`, after merging and before reflection, summaries and the profile). The profile never takes a focus; interests and opinions get a section of their own.
- `lucy memory status` counts the new kinds like the others. `checks/learning_replay` reports current and lapsed focus periods and interests as of the day it runs, with the counts behind them.
- When the sync deletes a focus or interest, an entity it pointed to that no statement and no observation refers to any more (a topic left behind after a forget or a re-observed turn) is deleted with it, as a forget does.
- Known limits: calendar weeks are UTC weeks, so a question late on a Sunday night in India counts for the next week.

### Suggestions (ADR 0030 stage 5)

- Off unless `[suggestions] enabled = true`. Stored in the `suggestions` table (migration 10): text, topic entity (nullable), the statements it rests on (`suggestion_statements`), trigger (`conversation_start`, or `on_date` with a local `not_before` date), expiry, status (`pending`, `delivered`, `expired`, `suppressed`, `dropped`), created and delivered times, the session and turn that said it, and `kind` (`suggestion`; the table already accepts `question`). A trigger on `statements` deletes every suggestion resting on a deleted statement, so `forget`, `rebuild` and a focus the rule no longer supports remove them; deleting the topic entity does too.
- **Writing** (`lucy.memory.suggesting`, job `memory.suggestions`, daily, after focus, reflection and the sensitivity backfill, before summaries and the profile; `summary` role). Candidates are chosen in code: current focus statements, interests observed in the last 14 days, open goals, and facts, decisions or goals whose `valid_from` is within the next 3 days (those get the `on_date` trigger, said from the day before). Only statements tagged `none` count, as candidates and as supporting lines. A topic with a pending suggestion, or one delivered within `cooloff_days` (7), is skipped; one candidate per topic; at most 4, and none while 3 are pending. The model (`prompts/suggestions.md`) gets each candidate with up to 3 other statements about its topic and writes at most one offer or nudge each, or none. Code rejects an empty text, one over 200 characters or two sentences, and one with a number or capitalised word found in none of its lines (`profile.unsupported_terms`, plus a few sentence openers such as "Want" and "You've"). Expiry: 3 days, or the end of the day after a dated one.
- **Suppression.** A current instruction whose text contains a stop phrase ("stop talking about", "don't mention", "never bring up", ...: `STOP_PHRASES`) covers a topic when its object entity is the topic or the topic's name or an alias appears in it as whole words; it also covers every topic linked under it by `part_of`. Pending suggestions on a covered topic are marked suppressed in the daily pass and again just before one is said. An instruction worded otherwise is not recognised.
- **Delivery** (`lucy.core.suggestions`): a proactive turn under the timer name `suggestion`, exactly as a reminder (ADR 0020): code-authored text, no model call, the client's floor lock and idle check, claim, renew, mark delivered after the words are logged, held while a confirmation question is open. `ProactiveService` gives the clients one `wait_due`/`fire`: a due reminder is fired first and alone. A suggestion is fired only when all hold: outside quiet hours (22:00 to 08:00 local by default); the session's latest user turn came after `conversation_gap_minutes` of quiet, has ended at most 2 minutes ago and nothing was said after it (no second user turn, no proactive turn, so not after a reminder in the same conversation); that turn is neither a guest's (`TurnWith`) nor `--no-learn` (`NotLearned`), and the app was not started with `--no-learn`; its statements are still current and its topic not suppressed; and fewer than `per_day` (1) were delivered since local midnight, counted in the store by the same statement that claims, so it holds across processes and restarts.
- A delivered suggestion is an ordinary assistant message in the log, and `delivered_turn` names the turn that said it. `lucy memory suggestions` lists pending and recent ones with the statements they rest on, and `--drop ID` drops a pending one; `lucy memory status` counts them by status.
- `checks/suggestions_live` runs the writer as a dry run with the real local model on an invented user in a temporary database.

### Questions and feedback (ADR 0030 stage 6)

- **Questions** (`lucy.memory.asking`, written by the same daily job after the suggestions, `summary` role, `prompts/questions.md`) are rows of kind `question` in the same queue, delivered exactly as suggestions are (same proactive turn, rules and daily slot). What is asked is chosen in code: a **gap**, a person linked to the user or a topic of a current focus or interest about which Lucy holds at most one current statement besides its links to the user (facts, focus or interest between the two; a goal or opinion counts as knowing more), for example "Mira is the user's sister" and nothing else; or an **uncertain inference**, a current inferred habit or preference under the 0.6 "uncertain" line with no current stated statement of the same predicate and object. Every statement about a gap entity, and the inference, must be tagged `none`. Excluded: suppressed topics, a topic or statement with a pending question, a topic within its cool-off (shared with suggestions), a topic or statement asked about in the last 30 days (`question_repeat_days`) whatever the answer, and everything while questions are paused. At most 2 written a run and none while 2 are pending; order: a person gap, an inference, a topic gap, then the rest.
- The model words each as one short question; an inference as a yes/no check stating Lucy's impression ("I have the impression you usually skip lunch on Fridays. Is that right?"). Code rejects it as a suggestion (length, two sentences, names and numbers not in its lines) and also when it does not end with "?" or holds more than one.
- **The slot.** `claim_next` takes a question only while fewer than `questions_per_week` (2) were delivered or are claimed in the 7 days before now, in the same statement as the daily budget, so it holds across processes. Order: a dated suggestion first; otherwise the kind not said last (a question after a suggestion, a suggestion after a question, a suggestion when nothing was said yet), then the earliest expiry. When questions are at their limit or paused, a pending suggestion still takes the slot.
- **The answer** is a normal user turn. Extraction shows the earlier conversation as context, so the question (an assistant message of the proactive turn) is in the context of the answering turn; "She's a vet in Pune" after "What does your sister Mira do?" gives "Mira works as a vet" and "Mira lives in Pune" on `gemma4:12b-mlx`. A bare "yes, that's right" or "no, I stopped doing that" gives nothing there, so code settles an inference check (`feedback.settle_inference_check`): when the first user message after the question, within the reaction window, is a plain affirmation from `AFFIRMS` ("yes", "that's right", ...) the inferred statement is superseded by the same statement as stated, sourced from the answer; a plain denial from `DENIES` ("no", "that's wrong", "not anymore", "I stopped doing that", ...) ends it. Anything else changes nothing, a refusal such as "not now" included.
- **Reactions** (`lucy.memory.feedback.record_reactions`, code only) run after the extraction backlog drains and at the start of the daily suggestions job, over delivered rows with no reaction yet: `interrupted` when the delivery turn has a `PlaybackInterrupted` (or ended interrupted); else the first user message of the same session after it, if within `reaction_window_minutes` (2), is `declined` when it is a plain refusal from `DECLINES` ("no thanks", "not now", "stop", and a bare "no" after a suggestion but not after a question, where "no" answers it) and `answered` otherwise; with none, `ignored` once the window is over (before that the row waits). Stored once on the row (`reaction`, `reacted_at`, migration 11) and as a `reaction` observation on the row's topic, attached to the delivery turn and sourced from its assistant message plus the answer or interruption. Writing it replaces that turn's observations, so a retry does not double it. The observation model pass never writes to a delivery turn (it has no user message), and reactions never count towards a focus. The model may still note a reaction on the answering turn; it counts for nothing.
- **What reactions do.** A topic's cool-off is `cooloff_days` (7), doubled for each ignored, declined or interrupted item on it in a row since the last answered one (14, 28, then the cap `max_cooloff_days`, 56); an answered item resets it. `pause_after` (3) items of one kind in a row (by delivery, counting only those with a reaction) ignored, declined or interrupted pause that kind for `pause_days` (14) from the last of them; after the pause, one more miss pauses it again. Both are derived from the stored reactions each time, never kept as state. A rebuild (`reset_graph`) keeps delivered rows, detached from their statements and topic, so the daily budget, the weekly limit and a pause are unchanged by it; per-topic cool-offs are lost with the topics.
- `lucy memory suggestions` shows each row's kind and reaction; `lucy memory status` shows a paused kind and until when.
- `checks/suggestions_live/suggestions_live.py` also runs the question writer as a dry run; `checks/suggestions_live/answers_live.py` runs extraction and the reaction pass on answering turns, both on the local model and an invented user.

### Reflection

- Runs as `memory.reflect` in the daily maintenance pass, when at least 10 new user messages have arrived.
- Reads the user's messages over 60 days, grouped by weekday, and proposes habits and preferences with the messages that support them. Code enforces the evidence: a habit needs 3 messages on 2 different days, a preference needs 2 messages.
- An inferred statement's evidence is its source episodes, so forgetting cascades to inferences.
- Reviews open goals and decisions against recent messages, closing achieved or dropped goals at the date of the message and recording decision outcomes.
- Messages of a `--no-learn` turn are left out of both parts, so they are never shown or cited as evidence. A guest's messages (ADR 0027) are not left out here yet.

### Decay

- Inferred facts, preferences, habits, goals and interests are untouched for 30 days after last being observed, then halve every 30 days, down to 0.05. A weekly habit that stops falls below the 0.6 "uncertain" line about 47 days after it was last seen. A monthly habit that continues keeps rising.
- The result is the same however often decay runs.
- A focus is left to `lucy.memory.focus`, and `part_of` links between topics never decay.

### Profile and maintenance

- The profile is rewritten after the extraction backlog drains (60 seconds after the user goes quiet in a running app) and in the daily pass. The model call is skipped when the selected statements are unchanged.
- Daily pass, in order: decay, duplicate-entity merging, focus and interest, reflection, the sensitivity backfill, suggestions (reactions, then suggestions, then questions), entity summaries, profile. "Daily" means at most once per 24 hours while Lucy is running, checked at start and hourly.
- Duplicate entities are found by name-to-name similarity (0.9) and confirmed by the model before merging.

### Retrieval

- A vector match needs similarity of at least 0.68 and within 0.06 of the best match; keyword matches use content words and need vector support; entity expansion needs 0.75. At most 8 statements are returned.
- Measured on 61 statements and 44 queries: recall at 5 of 0.86, mean reciprocal rank 0.93, and 2.2 irrelevant statements per personal query. Six of seven general-knowledge questions retrieve nothing personal; greetings still retrieve a few.
- Parameters are overridable in the `[retrieval]` config section.

Memory modes (2026-12-15, ADR 0030 section 5). `[context] memory` decides what a chat prompt carries: `full` (above, unchanged) or `relevant`. Unset, it is `relevant` when the chat role's adapter is hosted (`hosted_reason` in `lucy.core.config`: anything but `ollama` without a `base_url`, or `ollama`/`openai_compat` on a loopback address) and `full` otherwise. The startup banner says which.

- In `relevant` mode the profile is not sent. In its place, under the same "About the user" heading in the stable part of the prompt, goes a core built in code: "The user's name is Asha (also called Ash)." (nothing while the name is unknown). Standing instructions are sent as before. The profile is still written and `lucy memory profile` still shows it.
- A guest's turn (ADR 0027) gets no profile, core, instructions or statements in either mode; retrieval is not asked.
- Retrieval in `relevant` mode, with defaults in `RELEVANT_DEFAULTS` and overrides in `[retrieval.relevant]`: a message with no content words beyond stop words and greetings retrieves nothing (`skip_small_talk`); the best vector match must stand at least `min_lift` = 0.06 above the average of the 40 nearest statements (checked once there are 10), unless the message names an entity; only named entities are expanded (`similar_entities` off); vector margin 0.03, keyword matches need 0.68, at most 4 statements.
- Measured with `checks/retrieval_eval` (45 invented statements, 30 personal questions, 8 greetings, 5 small-talk and 10 general-knowledge queries, `embeddinggemma-2`). This is a new set: the 61-statement set behind the figures above no longer exists. Full mode, then relevant mode: irrelevant statements per personal question 1.93, then 0.67; recall at 5 0.91, then 0.78; MRR 0.94, then 0.82; statements on greetings 61 (all 8 got some), then 0; small talk 25 (4 of 5), then 0; general knowledge 4 (2 of 10), then 1 ("who wrote Pride and Prejudice?" still gets the user's favourite author). The recall lost is three personal questions whose best match does not stand out ("what games do I play?", "remind me what I've been looking into buying", a question about the user's sister without her name). With `min_lift` 0.05, recall at 5 is 0.85 and MRR 0.88, but 2 general and 1 small-talk query get statements.
- Each turn's trace records the mode and the statements sent (`TurnTrace.memory`: id, line and sensitivity tag, as many as fitted the memories section), the ids of statements the sensitivity gate withheld (no text), and whether the query included the previous message; a guest's turn records none.

Sensitivity (2026-12-15, ADR 0030 section 5, `lucy.memory.sensitivity`):

- Every statement has a `sensitivity` column (migration 9): `none`, `health`, `money`, `relationships`, or NULL while not classified. Existing rows start NULL.
- Extraction asks the model for a tag per candidate (`prompts/extraction.md`): `health` is illness, conditions, medication, therapy, the body and mental state; `money` is income, debts, savings, what something cost the user and investments they hold; `relationships` is romantic partners, dating, family conflict and intimate matters, while an ordinary fact such as a sibling's name or where a friend lives is `none`. A candidate without a tag is stored as NULL.
- A keyword floor in code raises the tag whatever the model said when the text contains an obvious word (`SENSITIVE_WORDS`: for example diagnosis, medication, therapist; salary, loan, debt; girlfriend, boyfriend, divorce). It never lowers a tag. `[learning] sensitive_words` replaces a category's list.
- Statements written by code (a focus, an inferred interest, a `part_of` link, a reflection result, a correction from `lucy memory correct`) start as NULL. The `memory.sensitivity` job tags NULL statements with the `extraction` role, 20 per call and at most 5 calls per run, continuing itself while work remains. It runs in the daily maintenance pass and after the extraction backlog drains, makes no call when nothing is NULL, and stops a run when a batch tags nothing.
- When a statement is reinforced or superseded, it keeps the stricter tag of the two: a category over NULL over `none`.
- `lucy memory about` and `search` show a category in the statement's brackets, `why` shows the tag (or "not classified yet"), and `status` counts tagged and unclassified current statements.
- The gate (`gate_sensitive`, on in `relevant` mode only): a statement tagged `health`, `money` or `relationships`, or still NULL, is sent only when it is among the vector hits for the user's message (at the mode's floor and margin). One that came only through a named entity's expansion or a keyword match is withheld. When the message names an entity, a gated vector hit must also reach the floor with the entity's names removed from the message, because the name alone can carry the match: "how is Mira doing?" scored 0.81 against "Mira takes medication for migraines", and 0.67 without the name. In `full` mode nothing is gated and the output is as before.
- What else retrieval puts in the prompt: in `relevant` mode only the core (the user's name) and the standing instructions, which are sent whole; no entity summary or profile text. In `full` mode the profile, which is written from all statements, is sent as before.
- Follow-ups: when the message alone retrieves nothing in `relevant` mode and is not small talk, the query is tried once more with the user's previous message of the same session put before it, if that message is no more than `[learning] conversation_gap_minutes` older and was not a guest's. Lucy's replies and tool results are never used. A `--no-learn` turn still counts: it reads memory.
- Measured on `checks/retrieval_eval` (now 50 invented statements, 7 of them tagged, plus 5 direct and 5 indirect questions about sensitive statements and 4 two-message follow-ups). `relevant` mode with the gate: all 5 direct questions get their statement; 1 of 5 indirect questions still gets one ("plan my Thursday evening" matches a fortnightly Thursday therapist appointment by meaning, with no name involved); without the gate, all 5 leak. The other figures are unchanged by the gate (irrelevant per personal question 0.70 with it and 0.73 without, recall at 5 0.78, MRR 0.82, nothing on greetings and small talk, 1 statement on 1 of 10 general questions). Follow-ups: 3 of 4 second messages already retrieve their statement alone; the retry finds the fourth. `full` mode: 2.2 irrelevant, recall at 5 0.91, MRR 0.94, all 5 indirect questions leak.
- Extraction (`checks/extract_eval`, `gemma4:12b-mlx`): the prompt change cost nothing once a worked example was taken out again (45 of 46 old expectations, 6 spurious, 24 of 24 nothing turns, no failed end-state checks, 5 of 5 stage 3 turns); on 8 new turns the model's tag was right 8 of 8 before the keyword floor and after it, and on 48 other matched statements 48 of 48 (counting "Leo is Rohan's partner" as relationships, as the definition says), so the floor changed nothing on this set.

### User control

`lucy memory` provides `status`, `profile`, `search`, `about`, `why`, `correct`, `forget`, `work` and `rebuild`. A correction is also written to the episode log as a user turn, so it survives a rebuild.

Do not run `work`, `correct`, `forget` or `rebuild` while `lucy chat` is open on the same database: the job queue assumes one process.

### Evaluation

`lucy eval` runs 18 scripted scenarios against the configured models on a temporary database with a simulated clock, grades by keywords and graph checks, and saves a JSON report under `data/evals/` for comparison with `--compare`.

- First full run, 2026-11-12, 17 scenarios: 16 passed. The failure was a scenario whose messages stated the habit outright while expecting it to be inferred; the scenario was rewritten and a separate one added for stated habits.
- Second full run, 18 scenarios: 16 passed. Failures: `recall_after_weeks` (passes 2 of 3 when re-run alone) and `update_preference_change`, where "switched to decaf" was stored as a change and superseded nothing. That was fixed in the reconciler.
- Latest full run, 18 scenarios: 17 passed. The failure is `recall_after_weeks`, which is intermittent.
- Results vary between runs, so compare runs and re-run a failing scenario alone before concluding.

### Known limits

- When extraction writes a new state itself but its wording is not similar enough to the old one, the old statement stays current: "works at Corvid Labs" against "works at Fernhill Bank" scores 0.82, under the 0.84 floor, so both employers remain.
- An ending fact can remain beside the new state ("stopped driving to the office" next to "cycles to the office").
- On open questions ("who do I call on Sundays?") the chat model often states an unconfirmed inference as fact; it hedges more reliably on yes/no questions.
- A preference shown only through repeated choices of one kind (always the window seat) was not inferred in testing.
- When ending an activity, only habits and goals that resemble it or share a keyword are closed.
- Forgetting leaves turns that repeated the information without producing a statement; `forget` lists them in its preview.
- The check for invented content in profiles catches invented names and numbers, and gendered pronouns when no statement mentions that gender. It does not work out who a pronoun refers to.
- The chat prompt's history file (`chat_history` beside the database) keeps what the user typed; `lucy memory forget` does not remove text from it.

## Open questions

- Whether ingested documents use the same extraction prompt as conversation or a separate one.
