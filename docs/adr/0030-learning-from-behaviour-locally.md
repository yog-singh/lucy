# 0030: Learn from behaviour on the local model, and send the hosted chat model only what the conversation needs

Date: 2026-12-14
Status: Accepted; all six stages built (stages 1 and 2 on 2026-12-14, stage 3 on 2026-12-15, stage 4 on 2026-12-15 (the core, stricter retrieval, the trace, the sensitivity tag and its gate), stages 5 (suggestions) and 6 (questions and feedback) on 2026-12-17). Not measured: the gold set is not labelled, the whole log has not been replayed, and no suggestion or question has been said in a real session

## Context

The learning loop (ADR 0012) was meant to make Lucy's knowledge of the user grow with every conversation. On 2026-12-14 the live database showed it does not:

- 505 user messages over a month (2026-11-11 to 2026-12-13) produced 18 current statements, 1 invalidated one and 3 entities (the user, a city and one person).
- About half of the statements are requests stored word for word as beliefs, all from voice turns on 2026-11-20: a question asking Lucy to check an app, stored as a preference, and a one-off command to switch language, stored as a standing instruction beside an earlier instruction that says the opposite.
- Nothing has been recorded since 2026-11-24, although about 100 user messages came later and none awaits extraction. The cause has not been traced.

The reasons are in the design, not only in the prompts:

1. Extraction stores only what the user declares ("I always", "I can't stand"). A single choice, a question or a short-term plan stores nothing. The user mostly asks Lucy for things, so most of what could be learned is in what they ask about and how they react.
2. Things the user keeps returning to (a company, a share listing, the car) never become entities, because a new entity needs a stated link to the user. There is nothing to connect.
3. The statement kinds (ADR 0011) have no place for what is on the user's mind: an interest, an opinion, a passing focus.
4. Extraction reads one turn at a time. Voice turns are fragments.
5. Lucy never asks, never brings anything up, and nothing records whether a memory was of use.

Two more facts frame the decision:

- Since ADR 0029 all four roles in the user's `lucy.toml` run on `claude-sonnet-5-5`, so every conversation reaches Anthropic twice: once for the reply and once for learning. Each chat prompt also carries the whole profile, every standing instruction and up to 8 retrieved statements; greetings still retrieve a few.
- Many of the 505 messages are the user testing Lucy, and they are learned from like any other. All of them share three session ids, so a session does not identify a test.

The user's decisions: learning stays on the machine; chat stays on Claude but is sent only memory related to the conversation; Lucy should answer better and bring things up herself, at most once a day; she may ask questions, rarely; she tracks both short-lived focus and durable interests, and a focus that keeps coming back becomes an interest.

### Local model check

`checks/extract_eval`, scenarios A and B (58 turns, 46 expected statements, 24 turns that must store nothing), one run per model, 2026-12-14, on the models already installed:

| Model | Found of 46 | Spurious | Nothing turns clean of 24 | End-state checks failed | Seconds per turn (A / B) |
|---|---|---|---|---|---|
| `gemma4:12b-mlx` | 45 | 5 | 24 | 0 | 2.9 / 2.3 |
| `gemma4:e4b-mlx` | 42 | 8 | 23 | 2 | 1.0 / 0.7 |
| `qwen3.5:2b-mlx` | 35 | 17 | 17 | 2 | 1.1 / 1.1 |
| `lfm3:1.7b` | 24 | 25 | 11 | 10 | 1.0 / 1.8 |

- `gemma4:e4b-mlx` missed one person and stored a plan as a belief. It is larger on disk than the 12b (9.5 GB against 7.7 GB); its memory use was not measured.
- `qwen3.5:2b-mlx` stores single choices and plans as preferences, but handled every update (job, city, dropped goal).
- `lfm3:1.7b` is not usable for this.
- The check uses clean typed sentences and the present rules, so it flatters every model: the junk of 2026-11-20 was written while extraction was on `gemma4:12b-mlx`. Models that are not installed were not looked at.

## Decision

This amends ADR 0011 (new kinds, a sensitivity tag), ADR 0012 (what is learned from, and when), ADR 0020 (a second proactive turn) and ADR 0029 (which roles are hosted).

### 1. Learning runs locally

- The `extraction` and `summary` roles go back to `gemma4:12b-mlx` on Ollama. `chat` and `chat_deep` stay on Claude. Learning is background work, so 2 to 3 seconds a turn costs the user nothing.
- Nothing the learning steps read or write is sent to a hosted model. What a hosted model sees is decided only by section 5.

### 2. One pass per conversation, writing statements and observations

- Extraction runs once a conversation has gone quiet (starting value: 5 minutes without a turn), and reads the whole conversation. The recent-conversation window covers the gap, as it does today.
- It still writes **stated statements** under the present rules, reconciled as today.
- It also writes **observations**: a note that something happened, not a belief. Each has a type (`asked_about`, `mentioned`, `request`, `reaction`), a topic, a time and its source episodes. A reaction is an interruption (`PlaybackInterrupted`), a rephrasing, or a remark such as "shorter".
- Observations are never retrieved into a chat prompt. They are only the evidence the next step counts.
- A `request` (check my email, set a timer) is a pattern of use. It feeds the present habit reflection and never counts towards a focus or an interest.
- **Code guard against transcribed requests:** a statement whose text is a question, or repeats the user's request word for word, is rejected whatever the model said.

As built (2026-12-14): statements are still extracted with one call per turn, using the earlier conversation only as context, and run once the conversation is quiet. Observations come from a separate call per conversation (in chunks of at most 10 user turns). Showing statement extraction the later turns of the conversation was left out, to avoid the same fact being extracted twice.

### 3. Topics are entities

- An observation's topic is an entity of type `topic` (or the existing person, organisation or place it names). A topic entity needs no stated link to the user; the observations are its link.
- A topic may be linked to a broader one by a statement between the two entities ("Stripe IPO" is part of "Stripe"). The schema already allows any entity as a subject.
- Topics are resolved with the present three steps (name or alias, embedding similarity, a model check when ambiguous). Counting is only as good as this matching, so it gets its own eval (section 9).

### 4. Focus, interest and opinion

Three kinds are added to the statement model:

| Kind | Meaning | How it is created | Decay |
|---|---|---|---|
| `focus` | On the user's mind now | Inferred by code from observations | Half-life of 7 days from the last observation, no grace period |
| `interest` | Lasting | Stated ("I follow chip stocks"), or promoted from focus | As inferred statements today: 30 days' grace, 30-day half-life |
| `opinion` | What the user thinks of a topic | Stated only | None; superseded by a later opinion on the same topic |

Starting rules, enforced in code and to be tuned on the replay (section 9):

- A topic becomes a **focus** when it has observations in at least 3 turns across at least 2 conversations within 7 days. Observations on a narrower topic count for the broader one.
- A focus becomes an **interest** when the topic was a focus in 3 different calendar weeks, or became a focus again twice after lapsing.
- The model proposes topics and types; it never creates a focus or an interest itself. The rule that a stated statement outranks an inferred one holds.

As built (2026-12-15):

- A focus lapses 14 days after its last counting observation. The ADR did not give this value.
- Calendar weeks are ISO weeks of the UTC date.
- A focus or inferred interest that its evidence no longer supports (observations forgotten, a link removed, a rebuild) is deleted, not closed, so the graph is what it would be had those observations never existed. A topic entity left with nothing referring to it is deleted too.
- Everyday look-ups through Lucy's tools (the time, the date, the weather, the calendar, email, reminders, timers, alarms) and questions about the user or about Lucy are kept out of topics by a stop-list in code; the observation is kept without a topic.
- Extraction writes stated interests and opinions, each with the user as subject and its subject as an object entity. A later opinion on the same subject supersedes the earlier one by a rule in code, without asking the model.

### 5. What the hosted chat model is sent

- **Always:** a small core only: the user's name, their language, and standing instructions about how Lucy behaves. The full profile is still written locally and shown by `lucy memory profile`, but is no longer put in the prompt.
- **When relevant:** retrieved statements, under a stricter bar than today. Targets, to be met by measurement: fewer than 1 irrelevant statement per personal query (2.2 today), and none on greetings or general-knowledge questions.
- **Sensitive statements:** every statement carries a `sensitivity` tag: none, `health`, `money` or `relationships`, set at extraction and checked in the eval. A tagged statement is sent only when the user's own words in the current conversation retrieve it. Graph expansion and keyword matches alone never bring one in.
- A current focus or interest is sent like any other statement: when the conversation is about it.
- The turn trace records which statements were sent, so what left the machine can be reviewed.

As built (2026-12-15, first half of stage 4): `[context] memory` is `full` or `relevant`, and defaults to `relevant` when the chat model is hosted. The core is the user's name and aliases only; the user's language is carried by the standing instructions, which are sent as before. Stricter retrieval in `relevant` mode: no retrieval for small talk, a minimum lift of the best match over the nearest statements, expansion of named entities only, a narrower margin and at most 4 statements. On a new invented set (`checks/retrieval_eval`): 0.67 irrelevant statements per personal question (1.93 in `full` mode on the same set), none on greetings or small talk, one on general knowledge (one of 10 questions), with recall at 5 down from 0.91 to 0.78 and MRR from 0.94 to 0.82. The targets are met except for that one general-knowledge question. The trace records the mode and the sent statements' ids and lines.

As built (2026-12-15, second half of stage 4): statements have a `sensitivity` column (`none`, `health`, `money`, `relationships`, or NULL until classified). Extraction asks the model for the tag, and a short keyword list in code raises it (never lowers it). Statements written by code start as NULL and a background job on the `extraction` role tags them, in the daily maintenance pass and after the extraction backlog drains. A reinforced or superseding statement keeps the stricter tag. In `relevant` mode a tagged or unclassified statement is sent only when it is a vector hit for the user's message, and, when the message names an entity, also without that name; expansion and keyword matches alone never bring one in. The user's own words in the current conversation are used in one way: a message that retrieves nothing and is not small talk is tried again with the user's previous message of the same conversation (never Lucy's replies, never a guest's message). The trace records each sent statement's tag and the ids of withheld ones. On `checks/retrieval_eval`: 5 of 5 direct questions about a sensitive statement get it, and 1 of 5 indirect questions still does (a question about Thursday evening matches a Thursday therapist appointment by meaning); the other figures are unchanged. Extraction (`checks/extract_eval`, `gemma4:12b-mlx`): the prompt change cost nothing once a worked example was taken out again (45 of 46 old expectations, 6 spurious, 24 of 24 nothing turns, no failed end-state checks, 5 of 5 stage 3 turns); on 8 new turns the model's tag was right 8 of 8 before the keyword floor and after it, and on 48 other matched statements 48 of 48 (counting "Leo is Rohan's partner" as relationships, as the definition says), so the floor changed nothing on this set. Differences from the text above: the user's own words are the latest message plus, only for a follow-up, the one before it, not the whole conversation; and a match by meaning alone, without a name or a shared keyword, still counts as the user raising the subject.

### 6. Bringing things up

- Consolidation (the daily maintenance pass) writes a short queue of **suggestions** on the local model. Each has its text, the topic it is about, a trigger (the start of a conversation, the topic coming up, a date) and an expiry.
- A suggestion is delivered as a proactive turn through `timer_handlers` (ADR 0020), as a reminder is: code-authored text, no model call, and all of that ADR's rules about idleness and open confirmation questions. It is not delivered while a guest's turn is the latest (ADR 0027).
- **Budget:** one unprompted item a day. Reminders do not count.
- A standing instruction such as "stop talking about X" suppresses suggestions on that topic and the topics under it.
- Once said, a suggestion is part of the conversation history, so the hosted model sees it with the user's next turn in that conversation. Unsaid suggestions never leave the machine.

As built (2026-12-17):

- Two triggers only: the start of a conversation, and a date (said from the day before a dated thing, at the start of a conversation). "The topic coming up" is left out: saying something in the middle of a conversation needs a design of its own (where in the turn, and how it mixes with the model's reply).
- "The start of a conversation" is the moment right after the first user turn that follows `conversation_gap_minutes` of quiet has ended (within 2 minutes), with nothing said since. A wake with no request says nothing; the request that follows is that first turn.
- Candidates are chosen in code (current focus, interests observed in 14 days, open goals, things dated in the next 3 days), only from statements tagged `none`, one per topic, at most 4, none while 3 are pending, and none on a topic said within 7 days. The local model writes at most one offer each; code rejects names and numbers not in the candidate's statements.
- Suppression is recognised mechanically: an instruction containing a stop phrase from a short list covers a topic through its object entity or the topic's name or alias in its text, and every topic `part_of` it. Other wordings are not recognised.
- The budget counts delivered suggestions since local midnight in the store, checked in the same statement that claims one, so it holds across processes. Also not said to a guest, in a `--no-learn` session, or between 22:00 and 08:00 local by default; off unless `[suggestions] enabled = true`.
- The turn that said a suggestion is recorded on it (`delivered_turn`), for the feedback of section 8.

### 7. Asking

- Consolidation also keeps a queue of questions: an entity Lucy knows almost nothing about, or an inference below the "uncertain" line that a suggestion would rest on.
- A question uses the same daily slot as a suggestion, and at most 2 of the slots in any 7 days are questions.
- It is asked only when the session is idle, never between a tool call and its result or while a confirmation is open. The answer is a normal user turn, so it becomes a stated statement through extraction.

As built (2026-12-17):

- A question is a row of kind `question` in the suggestions queue, delivered by the same proactive turn under the same rules. The weekly limit (`questions_per_week`, 2) is checked in the same statement that claims, so it holds across processes. When questions are at their limit or paused, a pending suggestion still takes the day's slot. When both are pending, a dated suggestion goes first; otherwise the kind not said last, so questions do not starve.
- What is asked is chosen in code: a gap (a person linked to the user, or a topic of a current focus or interest, with at most one current statement besides its links) or an uncertain inference (an inferred habit or preference under 0.6 with no stated statement of the same predicate and object). This widens "an inference that a suggestion would rest on" to any uncertain habit or preference: suggestions rest on focus, interests, goals and dated facts, never on a habit, so the narrower rule would never pick anything. Only statements tagged `none` are used, and an entity with any other statement is skipped. Not asked: suppressed topics, a topic within its cool-off, anything asked about in the last 30 days, one pending question per entity. The model (`prompts/questions.md`) only words it; code rejects a text that fails the suggestion checks, does not end with "?" or holds more than one.
- The question is in the extraction context of the answering turn (the earlier conversation is shown), and a short factual answer is learned through extraction. A bare "yes, that's right" or "no, I stopped doing that" to an inference check stored nothing on `gemma4:12b-mlx`, so code settles it: a plain affirmation from a fixed list supersedes the inference with the same statement as stated, sourced from the answer; a plain denial from a fixed list ends it. Anything else, "not now" included, changes nothing.

### 8. Feedback

- The reaction to a suggestion or question is recorded as an observation: answered, ignored, or interrupted.
- Ignored and interrupted suggestions lower the rank of later suggestions on that topic and with that trigger. The exact weighting is settled when suggestions are built.

As built (2026-12-17):

- Four reactions, recorded in code with no model call: `interrupted` (a `PlaybackInterrupted` in the delivery turn), `answered` (a user turn in the same session within 2 minutes), `declined` (that turn is a plain refusal from a fixed list, such as "no thanks", "not now" or "stop"; a bare "no" after a question answers it), and `ignored` (no user turn within the window). Each is stored on the row (migration 11) and as a `reaction` observation on its topic, attached to the delivery turn. They are recorded after the extraction backlog drains and at the start of the daily suggestions job, once per row, so they survive restarts. Reactions never count towards a focus.
- The effect is on topic and kind, not on trigger and rank (there are only two triggers and at most one item a day, so rank barely matters): a topic's cool-off (7 days) doubles for each ignored, declined or interrupted item on it in a row, up to 56 days, and returns to 7 after an answered one; three items of one kind in a row ignored, declined or interrupted pause that kind for 14 days. The cool-off applies to suggestions and questions alike. Both are derived from the stored reactions each time, and a rebuild keeps delivered rows (without their statements and topic), so a restart or rebuild gives the same pause. All the numbers are in `[suggestions]`.
- A declined inference check closes nothing; only the plain yes or no of section 7 changes a statement.

### 9. Test sessions, the existing graph and measurement

- **No-learn:** `lucy chat`, `lucy voice` and `lucy listen` take a `--no-learn` flag. Turns are still logged, marked, and skipped by extraction as a guest's turns are.
- **Past tests:** before the rebuild the user marks which past turns were tests. How they are picked out (a date range, or by hand) is settled then, since the session id does not separate them.
- **Rebuild:** the graph is dropped and rebuilt from the episode log with the new pipeline. The present 19 statements go; corrections made with `lucy memory correct` are in the log as user turns and survive.
- **Gold set:** about 50 real turns from the user's log, labelled by the user with what should be learned from each, kept under `data/` and out of git. Every prompt or model change replays the log and is scored against it.
- **Checks:** `checks/extract_eval` must stay at its present level for `gemma4:12b-mlx`. New scenarios cover topic matching, focus and its lapse, promotion to interest, the sensitivity gate and the suggestion budget.

### Build order

Each stage is measured before the next starts.

1. Local roles, the `--no-learn` flag, the guard against transcribed requests, the gold set and the replay harness.
2. Observations, topic entities and the per-conversation pass.
3. Focus, interest and opinion, with promotion and decay.
4. What the hosted model is sent: the core, the sensitivity tag, stricter retrieval.
5. Suggestions.
6. Questions and feedback.

## Consequences

- Conversations reach Anthropic once, for the reply, instead of twice. They still reach it: the user's words, Lucy's replies and tool results are in every chat prompt.
- Lucy loses ambient knowledge of the user in conversation. She will not connect a subject to something unrelated she knows unless retrieval finds the link; topic-to-topic statements are what make up for it.
- Learning lags further behind conversation than today: until the conversation goes quiet, not until the turn ends.
- The graph grows from behaviour, so it will hold more that is uncertain. Observations keep that out of beliefs until code-checked rules pass, at the cost of a new table and a new step to maintain.
- Every number above (the 5-minute gap, 3 turns in 2 conversations in 7 days, the 7-day half-life, 3 calendar weeks) is a starting value chosen without data.
- Lucy speaks without being spoken to. A badly chosen suggestion costs more than a missing one; the budget and the suppression rule bound the harm.
- `docs/memory.md` and the `[llm.roles]` comments in `lucy.example.toml` must be updated as each stage is built.

Not known yet:

- Why nothing has been learned since 2026-11-24.
- How well `gemma4:12b-mlx` tags topics and sensitivity on real voice transcripts. The check above measures neither.
- Whether the residency policy (ADR 0017) behaves well when the only local model serves background roles alone. With chat hosted, nothing in the foreground loads it.
- Memory use of the local model next to the speech models during a voice session.
- Whether hosted chat with a smaller memory section still passes `checks/grounding` and the memory evals; those figures are Gemma's (see `docs/todo.md`).
