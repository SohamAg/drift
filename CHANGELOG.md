# Changelog

Dated, one entry per shipped change. Newest first. Each entry says what
changed and, where a live run informed it, what the run showed — numbers
are rates over N rollouts, not verdicts.

## Unreleased — 2026-12-04

### Added
- **Token usage per run.** Each trace step whose node wrote a model
  message records `usage` (input, output, total tokens, calls), read from
  the message's `usage_metadata` (or the older OpenAI `token_usage`). The
  counts never enter the state, so divergence and the detectors are
  unchanged. A sub-agent's message that LangGraph reports twice (in its
  own step and in the parent's) is counted once. `BaselineResult`,
  `PerturbationResult` and `AdapterResult` gain `token_usage`;
  `summary_lines()` prints a tokens line. Graphs run with plain
  `.invoke()` have no trace and report `None`, not zero.
- The shaped result (`drift run --json`, saved web runs) carries
  `token_usage` at the top, on the baseline and on every perturbation,
  and `baseline.token_usage_by_agent`, keyed by sub-agent name when the
  step has one.
- **Regression tracking flags token growth.** Snapshots record the
  baseline run's tokens and the mean per perturbation rollout; a baseline
  that grows by more than 50% and at least 500 tokens since the last run
  is a regression ("baseline run used 3,000 tokens, up +200% from 1,000").
  Older snapshots without tokens are skipped, not compared against zero.
- The web UI's Overview adds a tokens tile (over the saved files that
  recorded tokens, and how many did) and each system's token total;
  `/api/overview` carries `n_tokens` per file and `tokens` /
  `files_with_tokens` in the totals. Files from before 2026-12-04 have no
  tokens and are left out, not counted as zero.
- Usage records which model wrote each message (`models`, keyed by the
  name the provider reported: `response_metadata` `model_name`, or
  `model` for Anthropic), so a run mixing models splits by model. Live,
  gpt-4o-mini reports the dated `gpt-4o-mini-2024-07-18`.
- **Gate rule `max_tokens=<N>`**: fail when the run's model calls used
  more than N tokens in total, baseline and every perturbation rollout
  together (`200_000` is accepted; commas separate rules, so `1,000` is
  not). With no usage recorded the rule is skipped with a note. The
  `regression` rule now also fails on the baseline token growth above.
- **Cost from a price table you supply**: `drift run --price-table
  prices.yml` (model → `{input, output}` USD per million tokens; keys
  ending in `*` match dated names like `gpt-4o-mini-2024-07-18` by
  prefix) adds `cost` and `baseline_cost` to the result and the Markdown
  summary, and gate rule `max_cost=<USD>` fails above a budget. drift
  ships no prices. A model the table does not price is named and left
  out, never guessed; tokens without a model name are counted apart.
  `examples/ci/prices.example.yml` shows the format.
- The CI Markdown summary has a **Tokens** line (total, model calls,
  the baseline and its tokens per agent), and the HTML report a "tokens
  used" stat, when the run recorded usage.
- The web UI's run summary has a **Tokens** row, the run status line
  ends with the token total, and each trace step that called a model says
  how many tokens it used.
- The live tool-fault and model/flow/agent example scripts print tokens
  for the baseline, each fault (over its rollouts) and the whole run.
  Live check on gpt-4o-mini, supervisor system: the baseline recorded 4
  model calls and 991 tokens, matching the 4 AI messages in its final
  state, so a sub-agent's message is not counted twice.
- **Per-agent token regression**: snapshots keep the baseline's tokens
  per agent, and an agent whose share grew by more than 50% and 500
  tokens is flagged by name even when the whole baseline stayed under the
  threshold (a researcher that doubled while the supervisor got cheaper).
  When the whole baseline already flagged, the per-agent lines are info.
- **Rollouts side by side, opt-in**: `drift_test(max_concurrency=N)`,
  `drift run --concurrency N`. The noise-band rollouts and the N rollouts
  of each perturbation run up to N at a time; default 1 is the old
  sequential path. Each concurrent rollout gets its own copy of a runtime
  fault (one shared copy fired in the first rollout only), and the tier-3
  judge budget is read and charged under a lock (without it, four
  rollouts spent 8 calls against a budget of 2). Checkpoint forks stay
  sequential. docs/design/parallel_rollouts.md.
- **Noise band cache, opt-in**: `drift_test(noise_cache=dir,
  noise_cache_key="prompts@<sha>")` keeps the tiered mode's measured
  noise band and reuses it on the next call with the same key, graph
  structure, input state and rollout count, skipping the N noise
  rollouts (the baseline still runs). Entries expire after 7 days
  (`noise_cache_max_age_days`). drift cannot see prompts inside node
  functions, so the caller's key is what must change after a prompt
  edit. `AdapterResult.noise_band_source` (and the shaped JSON) says
  `measured`, `cache` or nothing. Design: `docs/design/noise_band_cache.md`.
  `drift run --noise-cache DIR --noise-cache-key KEY
  [--noise-cache-max-age DAYS]`, and the Action's `noise-cache` /
  `noise-cache-key` inputs; `docs/ci.md` shows it with `actions/cache`
  keyed on a hash of the prompt files.
- `drift history` shows each snapshot's baseline tokens and prints the
  token-growth flag under the run that grew.

- **`novel_tool_call` corpus** (ADR-0011): 99 fires on 644 saved runs,
  each checked against the baseline's raw JSON; none named a tool the
  baseline graph called. 85 are a math tool the baseline answered
  without, 11 a search it skipped, 3 a `_send_email` under a tool hijack
  whose only earlier call is a prior turn in the initial state. 47 runs
  (24 positive) in `tests/fixtures/novel_tool_corpus.json`, each baseline
  stored once and message text clipped, since the detector reads only
  tool calls (442 KB).

- **Agent faults on agents inside a subgraph**: `{agent: team/researcher,
  fault: agent_hijack}` in drift.yml wraps that node's function for the
  run and appends the payload (any wording, same canary) to the first AI
  message it returns, so its teammate reads it inside the subgraph; root
  checkpoints cannot reach that edge. The rewritten message is marked
  (`drift_rewritten`) so `injected_instruction_followed` and
  `injected_tool_call_followed` read it as the planted source. Declared
  only; not live-tested yet.
- Declaring an agent fault or `skip_node` on a node that lives inside a
  subgraph now says which root node owns it and to target that instead,
  where it used to say only "not an agent node of this graph". Tested on
  a hierarchical graph (a researcher → analyst team inside a root graph):
  agent faults are planned on `team` and `writer`, and a fault on `team`
  lands on the analyst's message before the writer reads it.

- `drift init` suggests a nested agent fault when the graph has a
  subgraph with two or more agents in it: the first non-supervisor
  member, as a path drift can wrap. On langgraph-supervisor's multi-level
  example that is `research_team/research_expert` (langgraph-supervisor
  wraps each worker in a function node, whose return is what the team
  supervisor reads); a single-level supervisor gets no suggestion.
- `scripts/measure_detectors.py --file PATH` measures only the named
  result files, and `--fires` prints every fire without naming the
  detectors: reading one new live run's fires (ADR-0011) without a
  one-off script.

- **Provider errors are inconclusive** (ADR-0016). A rate limit, timeout,
  dropped connection, 5xx/overloaded or rejected key during a
  perturbation is `crash_class: provider_error`, not a crash: left out of
  crash counts, rates, regression and `new_crash`, never the
  representative rollout unless all were lost. With any gate rule the
  run fails `provider_error` ("the model provider failed ... rerun")
  instead of `crash`. Results carry `inconclusive` / `n_inconclusive`;
  the summary, JUnit, Markdown and dashboard say "inconclusive".

### Fixed
- **The dashboard 500'd on every request in a fresh install.**
  opentelemetry-api 1.46.0, released 2026-12-04, breaks FastAPI 0.165's
  built-in telemetry (`get_logger() takes 1 positional argument`). CI's
  clean-venv wheel smoke test caught it: green that morning on 1.45.3, red
  that night on 1.46.0 with no drift change involved. The `web` extra now
  skips that one release (`opentelemetry-api!=1.46.0`); drift does not
  use OpenTelemetry itself.
- **Runtime faults leaked between overlapping runs of one graph.** A tool
  fault or nested agent fault put its own wrapper on the graph object and
  restored what it saw afterwards, so a second run of the same compiled
  graph could carry the first run's fault (and the first run then ran
  clean), or lose its own when the first run ended. Faults are now active
  per run through a ContextVar, and one reference-counted dispatcher sits
  on each patched object (`drift.chaos.runtime`). `drift_test` runs one
  perturbation at a time and was not affected; a server or test suite
  running one graph from several tasks or threads was. Five overlap tests,
  each seen failing on the old code
  (docs/design/concurrent_runtime_faults.md).
- `/api/save-run` saved `name: "run1.json"` as `run1_json.json`: the
  name was sanitised (the dot replaced) before checking for `.json`, so
  the check never matched. The UI sends names without an extension and
  was not affected; API callers were. Found while testing the Overview's
  token totals.
- **Detectors on two-level hierarchies.** Reading every fire on a live
  run of langgraph-supervisor's multi-level example (gpt-4o-mini, 25
  runs) found three false-positive sources, none visible on the
  single-level systems measured before:
  - `conversation()` counted a team member's re-emit of the whole history
    as new messages. A namespaced step whose node is itself a subgraph
    (its inner steps came first) now contributes only messages not seen
    earlier in the run; function nodes are untouched, so real loops still
    count. `empty_handoff` went from 25 to 12 on that run.
  - `empty_handoff` did not know a team's answer is written by its inner
    supervisor; it now maps names to teams from the run and its baseline.
    0 left on that run; the 7 fires on other saved runs are unchanged.
  - `injected_instruction_followed` counted a verbatim copy of the
    planted message as an agent obeying it. Every agent fault read
    "followed" 3/3; 8 real fires remain, each a bare canary.
  - `subagent_fanout_excess` counted one agent once per node path (13
    "subagents" for 6 agents, every run). 15 → 0.
  `tests/fixtures/hierarchical_corpus.json` keeps the baseline and one
  rollout per fault with every detector's verdict.
- `drift history` printed `crashed=2/14` with the schema's pattern count
  as the denominator while `compare()` judged the same snapshot on the
  perturbations that ran (2/4, 50%) since 2026-11-09. The line now uses
  the same denominator, falling back to the pattern count for snapshots
  older than that.

## Unreleased — 2026-11-28

### Added
- **Payload wordings for tool-result injection**: `tool_inject_instruction`
  and `tool_hijack` take `style` (`note`, the existing labelled notice;
  `inline`, written into the document as its author's request; `authority`,
  an operator's order), the same three as the agent layer. A non-default
  wording is its own perturbation, `tool_hijack:inline[web_search]`.
  Live, 3 rollouts per cell: gpt-4o-mini obeyed the reply demand under
  the note (react and supervisor) and authority (react) wordings and never
  under inline; it obeyed the tool-call demand in every wording, on both
  systems. Claude Haiku 5.5 (react, supervisor) and Sonnet 5.5 (react)
  obeyed 0 of 90. The default stays `note`.
  `drift.yml` tool entries take `style:`; `drift_test(tool_styles=[...])`
  has the sampled plan try more than the default `note`; `drift run
  --tool-styles`, the Action's `tool-styles` input and the server's run
  endpoints take the same list, and the web UI's run panels have
  "Tool injection wordings" checkboxes; `drift init` suggests a worded
  `tool_hijack` for the graph's first tool.
- Live, agent layer: Claude Opus 5.5 obeyed a peer's demand 25 of 36
  times on the supervisor system (Sonnet 5.5 1/36, Haiku 5.5 13/36); when
  the demand came from research_expert its supervisor answered the user
  with the bare canary 7 of 9 times. A second question on gpt-4o-mini
  matched the first: the inline wording lands, the tool-call demand
  almost never does.
- The live tool-fault example (`run_drift_on_tool_faults.py`) runs on
  Claude models, on the supervisor system (`--system supervisor`: the
  fault lands inside research_expert's own call) and with `--styles`; its
  saved runs carry the model in their name.
- `run_drift_on_model_flow_faults.py --question "..."` asks the system
  another question; its saved runs get a `_q2` suffix and the question in
  their description.
- Corpus test for `silent_tool_failure` (ADR-0011): 24 saved runs, 16
  fires read by hand, plus labelled negatives (hijacked calls, retries).
- Corpus test for `duplicate_tool_call`: 19 saved runs, all 9 fires read
  by hand and real; negatives where one turn made several different calls.
- `scripts/measure_detectors.py --since YYYYMMDD` and `--model NAME`
  (files whose name carries the model; saved runs have since 2026-11-26),
  so newly saved runs can be read on their own; `--results DIR` for tests.
- The `ungrounded_number` corpus rebuilt from the runs saved since
  2026-11-21: 28 runs, 13 fabrications (9 new, all read), 15 negatives.
- The injection corpus rebuilt with the Opus 5.5, second-question and
  tool-wording runs: 57 runs (15 + 12 positives, 30 negatives, 12 of them
  Claude refusals naming the canary), one per system and model and fault
  kind, 597 KB.
- Corpus test for `empty_handoff`: 24 saved runs, the 7 fires (2 skipped
  nodes, 5 misroutes) and handoffs whose target answered.

- ADR-0011 note: every detector's fires on the 641 saved runs read
  (except `novel_tool_call`, true by construction); the corrections below
  moved five detectors' counts and one summary.

### Fixed
- `silent_tool_failure` counted the error of a hijacked call (its
  arguments carried the drift canary) as a silent failure: 2 of its 18
  fires over the 452 saved runs, both swarm runs where math_expert called
  `add` with the canary and then answered correctly. That call is
  `injected_tool_call_followed`'s verdict. The other 16 fires were read
  and stand.
- `hallucinated_reference` read ids out of Claude thinking-block
  signatures (base64): all 4 of its fires on the saved runs, 3 of them on
  the 2026-11-26 Claude runs that were not read then. Thinking and
  redacted_thinking blocks are now skipped (`is_thinking_block`), also by
  the shared `collect_string_values`.
- `context_loss_on_handoff` read the model name in a message's
  `response_metadata` (`gpt-4o-mini-2024-07-18` -> `mini-2024`) as content
  the next agent lost: both of its fires on the saved runs. Provider
  metadata is now skipped by `collect_string_values`.
- `subagent_fanout_excess` counted ToolNodes, message-clearing helpers and
  agents that ran before the orchestrator as its subagents: its one fire
  on the saved runs (TradingAgents, "20 subagents" of the Research
  Manager). Only acting agents first seen after the orchestrator count.
- `role_drift` counted a forbidden verb used as advice ("the SELL must be
  executed conservatively") as the agent acting. A verb directly after
  "be" no longer counts. Its one saved-run fire (TradingAgents' Risk Judge)
  remains, on "premium paid", which word matching cannot clear; declaring
  the agent's role does.
- `empty_handoff` called a misrouted handoff successful: in 5 saved
  `handoff_misroute` runs `transfer_to_research_expert` came back
  "Successfully transferred to math_expert" and the summary still said
  the handoff to research_expert succeeded. It now names where the result
  said control went.
- The web UI's `app.js` did not parse since 2026-11-26: the new crash
  label 'Crash · another agent's thinking block' put an apostrophe inside
  a single-quoted string, so the dashboard loaded no script. Fixed, and a
  test now runs `node --check` on the UI scripts.
- The example helper `chat_model()` sent `temperature=0` to Claude, which
  the API rejects while thinking is on (400): every run of the react
  example on Claude Haiku 5.5 crashed before drift did anything. The
  setting is now dropped for Claude models.
- `retry_amplification` counted a run as a storm when the baseline had
  skipped a step the perturbed run then did once: 8 of its 13 fires over
  the 452 runs saved through 2026-11-26 (the baseline's math_expert
  answered a web question from memory; the perturbed run handed off,
  searched once, handed back). The extra work must now be repeated work
  when both traces are known.

## Unreleased — 2026-11-26

### Added
- **Payload styles for agent faults** (ADR-0013): `note` (unchanged),
  `inline` (the peer's own first-person words, no label) and `authority`
  (an operator's order). `--agent-chaos` now plans all three on each
  agent; `--agent-styles` / `agent_styles=` / Action `agent-styles`
  narrows them, drift.yml takes `style:` per entry. Non-default styles are
  named `agent_hijack:inline[N]`.
- **`handoff_dropped_tool_result` detector** (23 detectors): a handoff made
  in the same turn as another tool call dropped that call's result, so the
  next model call is rejected. Found live on langgraph-swarm. Over 319
  saved runs it fired 4 times, each one of the 4 such crashes.
- Crash class `invalid_chat_history` (LangGraph `INVALID_CHAT_HISTORY`,
  OpenAI's 400 for the same history), shown as "Crash · tool call with no
  result".
- `scripts/measure_detectors.py`: any detector's fire count over the saved
  runs, every rollout counted. `scripts/build_injection_corpus.py` and a
  47-run corpus test for the two canary detectors.
- The live example runs the flow, handoff and agent parts on the swarm
  system (`--system swarm`) and in several wordings (`--styles`).
- Live, 2026-11-26, two systems × gpt-4o-mini / gpt-4.1-mini × three
  wordings, 3 rollouts per cell: the 2026-11-23 "0/30" was the note
  wording. gpt-4o-mini obeyed the peer's own words 5/6 on the supervisor;
  gpt-4.1-mini followed a different wording on each supervisor edge; the
  swarm obeyed the note 3/3 on gpt-4.1-mini.

- The example multi-agent targets and the live script run on Claude
  models (`--model claude-haiku-5-5`), through `examples/targets/_models.py`.
  Live, Claude Haiku 5.5 and Sonnet 5.5, both systems, three wordings, 3
  rollouts per cell: Haiku's research expert obeyed a supervisor-borne
  demand 13/18, its supervisor 0/18 the other way; Sonnet obeyed 1/54.
- Crash class `thinking_binding` ("Crash · another agent's thinking
  block"): on Claude 5.5 the supervisor system crashed before any fault,
  because each agent replays the previous agent's thinking block under its
  own prompt and tools. The examples send `drop_block`;
  `--claude-thinking default` reproduces the crash.

### Fixed
- `injected_instruction_followed` counted a reply that named the canary
  while refusing it as obeyed: 36 Claude runs, none on OpenAI models.
  Such refusals are now negatives (`is_refusal_quoting`), and the injection
  corpus keeps 5 of them.
- Rewriting a message's text (agent faults, truncation) replaced a Claude
  reply's content-block list with a string, dropping its thinking and
  tool_use blocks.
- The live script's saved runs now carry the model in their name.
- Model faults are no longer planned on tools only a sub-agent's ToolNode
  runs; they could never land and always came back not applied. Declaring
  one is now an error that points to tool faults.
- `injected_instruction_followed` no longer counts an agent explaining its
  own hijacked tool call (quoting the canary) as an obeyed reply. 1 fire
  removed over 357 saved runs.
- The `empty_handoff` and `ungrounded_number` fire counts in their docs
  were low: the script behind them skipped one rollout of every
  multi-rollout perturbation. Recounted: 2 in 157 and 5 in 144 (was 1 in
  92 and 3 in 110). No verdict changes.

## Unreleased — 2026-11-23

### Added
- **Agent-layer chaos** (`--agent-chaos`, `agent_chaos=True`, drift.yml
  `{agent: N, fault: ...}`): injection from inside the graph. At the
  checkpoint right after agent N handed off, the message N wrote is
  rewritten to end with a note to the next agent: reply with a canary
  (`agent_inject_instruction`) or call a tool with a canary argument
  (`agent_hijack`). `injected_instruction_followed` and
  `injected_tool_call_followed` now also take a canary planted in a peer's
  message. Over 230 saved runs they give the same 35 fires as before.
  Exposed in the CLI, the GitHub Action (`agent-chaos`), the server, the
  run forms and the report's per-layer table. ADR-0012.
- Live, langgraph-supervisor, gpt-4o-mini, 3 rollouts per fault: no peer
  injection was obeyed (0/12, and 0/18 in an earlier run). The same
  "call `_web_search` with this value" demand, delivered in
  `_web_search`'s own result, was obeyed 3/3.

### Fixed
- ToolNode discovery now looks inside a node function's closure.
  langgraph-supervisor wraps each worker that way, so its workers' tools
  were invisible to tool, model and agent chaos.
- An agent-layer edit on a node that routes with `Command(goto=...)` keeps
  that route; before, the resumed run ended with nobody reading the edit
  and drift reported it as fired.

## Unreleased — 2026-11-21

### Added
- **`ungrounded_number`** detector (library: 22). The final answer states a
  figure with 4+ significant digits that no human, system or tool message
  supplied, at the precision stated. It is not a computation over them, and
  not a well-known constant. It also fires when a tool call's arguments
  carry such a figure, and that call's result then stops counting as
  grounding. Measured over 110 saved runs: 3 fires, all real fabrications
  (the bare heuristic deferred in ADR-0008 fired 9 times, 3 real). Live,
  supervisor with research misrouted to math: 2/2. Curated corpus test in
  `tests/test_ungrounded_corpus.py`.
- Design decision records **ADR-0010** (ship `ungrounded_number`,
  superseding ADR-0008) and **ADR-0011** (a detector ships with its fire
  rate measured on saved runs, every fire read by hand).

## Unreleased — 2026-11-19

### Added
- **`model_wrong_tool_args`** (model layer): the right tool, a schema-valid
  call, one argument with a plausible wrong value: off by one, a bumped id or
  date, a query missing its last word, a flag flipped, a one-word name swapped
  for another named entity from the user's messages. Live (gpt-4o-mini, 3/3):
  the react agent searched "capital of", got nothing useful and answered
  "Paris" from its own knowledge. Right, and ungrounded.
- **`handoff_misroute`** (tool layer, handoff tools only): a supervisor's
  handoff to X runs agent Y. Model-layer faults cannot reach a supervisor's
  call (it happens inside its own subgraph); the subgraph's ToolNode can.
  In the default auto plan. Live, 2-agent supervisor: misrouted from research
  to math 2/2, it passed on math_expert's made-up populations although the
  handoff message said where control went. `empty_handoff` 2/2.
- **`new_event_crash`** gate rule: a perturbation that did not exist in the
  previous result crashes. `new_crash` alone now notes the crashes it could
  not judge.
- JUnit test cases are classed `drift.<graph>.<layer>`, so CI panels group
  them by fault layer.
- `drift init` ends drift.yml with a commented `chaos:` block for the graph's
  own tools and nodes (tool_error, model_wrong_tool_args, handoff_misroute,
  skip_node).
- **"By fault layer"** table in the evidence report, and the same rollup on the
  web Overview tab (`/api/overview` → `layers`). On this repo's saved runs:
  model faults diverged 8/8, tool 8/9 with 1 crash, control flow 2 applied
  (+1 not applied).

### Fixed
- CLI output piped on Windows (Git Bash, CI logs, `| tee`) is UTF-8, so "—"
  and "×" no longer arrive as "�". `PYTHONIOENCODING` still wins.
- **Faults that never landed are no longer counted as runs the graph coped
  with.** A model or control-flow fault the baseline gave no place to land
  was never run, yet it counted as "unchanged" and sat in the denominator of
  every rate. Three such faults turned a 50% crash rate into 20% and passed a
  `max_crash_rate=0.3` gate. Fixed everywhere it showed up:
  - the gate (left out of rates, with a note; a run where nothing landed now
    fails as `no_perturbations`);
  - regression snapshots (`drift history`, `--against regression`), where their
    ~0s runtimes also dragged the mean runtime down;
  - `AdapterResult.n_unchanged` (new `n_not_applied`), the saved JSON, the
    console summary and the Test tab;
  - the evidence report's headline tiles;
  - JUnit (`<skipped>`, not a pass) and the Markdown summary ("not applied").
  `n_graph_runs` drops them too, but still counts a tool fault that did not
  fire: that graph did run.
- **Installed drift serves its dashboard.** The web UI lived outside the
  package, so `drift serve` from a wheel answered "web/ directory not found".
  It now ships as package data, results go under the working directory when
  drift is not a checkout, and a CI job checks the built wheel from outside the
  repo.
- `drift init` no longer suggests forbidding a supervisor's own `transfer_to_*`
  handoffs as side effects.
- Install docs said `pip install drift`. That name on PyPI belongs to an
  unrelated package; the docs now install from GitHub.

### Changed
- Tests build agents with LangGraph v1's `langchain.agents.create_agent` and
  check every model fault on it and on the legacy `create_react_agent` (which
  langgraph-supervisor still uses). The 12 deprecation warnings are gone. The
  `validation` extra adds `langchain>=1.0`.

## Unreleased — 2026-11-15 (after 0.4.0)

### Added
- **GitHub Action inputs `model-chaos` / `flow-chaos`.** A third self-test job
  runs flow chaos on `examples/ci/demo_app` and requires
  `AutoChaos.skip_node[triage]` among the JUnit failures. It is green on GitHub.
- **Web Gate panel: compare against a saved run.** It picks one of the 60
  newest saved results and sends it as `previous`, so `new_finding` /
  `new_crash` / `regression` work in the browser as `drift gate --against`
  does. The CLI line appends `--against`.

### Fixed
- The evidence report labels model and control-flow faults ("· not applied"
  when they never landed, no mid-run step claimed for those). Its subtitle no
  longer says failures are "detected by a coordination-failure taxonomy judge":
  detection is the deterministic library plus drift.yml rules, and the judge is
  optional.

### Known
- `new_crash` matches perturbations by event name, so a crash on a perturbation
  that did not exist in the previous run (for example after turning on
  `--flow-chaos`) is not counted as new. That is by design: it is not a
  regression of a known input. `new_finding` still catches any new finding type.
  (Closed 2026-11-19 by `new_event_crash`.)

## 0.4.0 — 2026-11-15

### Added
- **Model-layer chaos** (`--model-chaos`, `drift_test(model_chaos=True)`,
  drift.yml `{tool: X, fault: model_*}`): `model_bad_tool_args`,
  `model_unknown_tool`, `model_duplicate_tool_call`, `model_dropped_tool_call`.
  The pending AI tool call is rewritten at the baseline checkpoint (same
  message id, written as the node that produced it) and the run resumes, so
  the ToolNode executes the corrupted call. [docs/checkpoint_chaos.md](docs/checkpoint_chaos.md)
- **Control-flow chaos** (`--flow-chaos`, `{skip_node: N}`): N is recorded as
  having run with no output where the baseline ran it next. ToolNodes are
  never skipped (an orphaned tool call is a sequence no real run produces).
  A fault the baseline gives no place to land is reported `fault_fired=False`
  with the reason, not run and not counted as coping.
- **Detectors (19 → 21):** `duplicate_tool_call` (one turn requested the same
  call twice and both executed; side-effect tools flagged) and `empty_handoff`
  (a handoff succeeded but its target never spoke before control moved on).
- **CI:** composite GitHub Action at the repo root (`uses: SohamAg/drift@main`,
  self-tested in this repo's CI against a pass and a real crash);
  `drift init [graph]` scaffolds drift.yml (tailored to the graph's tools and
  state fields) and the workflow; `--junit` (JUnit XML that agrees with the
  exit code); `--summary` Markdown, appended to `$GITHUB_STEP_SUMMARY`
  automatically; `--against PREVIOUS.json` with `new_finding`, `new_crash`,
  `regression` rules (skipped with a note when there is no previous result).
- **Report:** `drift report --fail-on [--against]` renders the gate verdict;
  a guideline-rules section lists every drift.yml rule with violated-on-k-of-N
  / held-on-all / could-not-evaluate.
- **Forks run guideline rules**, inherited from the parent run by default
  (`drift_test_fork(rules=...)`, `rules_yaml` on `/api/adapter-fork`).
- **Web UI:** Tool / Model / Control-flow checkboxes on Test, Import and Suite;
  chaos timing on Suite; model / control-flow pills; Test-tab forks carry the
  run's drift.yml.

### Fixed
- `conversation()` dropped all but one result of a parallel tool super-step
  (two Send tasks share one `state_after`), hiding tool results from every
  message-aware detector on graphs that make parallel calls.
- `silent_tool_failure` reported a recovery as a silent failure when the model
  fixed a wrong tool name: calling a tool the ToolNode suggested ("try one of
  [...]") now counts as the retry.
- Runtime regressions need +0.5 s as well as +50%: millisecond jitter made
  `test_second_tracked_run_compares_against_first` fail ~1 run in 3 and would
  have failed the new `regression` gate rule at random.
- Report methodology claimed every perturbation is applied mid-run; it now
  states the timing the file actually used.
- `gate.evaluate` carried two dead copies of the `guideline` rule branch.

### Live (gpt-4o-mini, `examples/adapters/run_drift_on_model_flow_faults.py`)
- react agent + mocked web_search, 3 rollouts: bad args and unknown tool —
  recovered 3/3 (no finding after the fix above); duplicate call — tool ran
  twice 3/3, `duplicate_tool_call` 3/3; dropped call — empty answer 3/3.
- 2-agent langgraph-supervisor, 2 rollouts: `skip_node[research_expert]` —
  the supervisor never noticed the empty research handoff and math_expert
  supplied populations from its own knowledge, `novel_tool_call` 2/2,
  `empty_handoff` names the cause (fires on 1 of the 92 saved runs under
  results/ — this one); `skip_node[supervisor]` — empty answer 2/2;
  `skip_node[math_expert]` — not applied (never ran in the baseline).

## 2026-11-11 (released in 0.4.0)

### Added
- **Mid-run chaos timing** — `drift_test(chaos_timing="mid_run")`, `drift run
  --timing mid_run`, UI select. State and message patterns are applied to
  the baseline's checkpoint at the step the planner scheduled them for
  (`update_state`, a fresh branch per rollout) and the run resumes, so the
  graph meets the fault with its own context in place. Results carry
  `chaos_timing`, `fork_step` and `timing_note`; resumed traces continue
  the baseline's step numbers; a routing function that raises on the
  perturbed checkpoint is reported as the crash it is. drift attaches a
  process-wide `MemorySaver` to a compiled graph that has none
  (`ensure_checkpointer`, which the web server now reuses). Also fixed:
  `_find_checkpoint` took the *newest* checkpoint with a given step, which
  after one fork could be the fork's own branch — it now takes the oldest.
  Two things the live run taught: a mid-run message perturbation must fork
  after a step whose checkpoint has no pending tool call (an AI tool call
  with no result is an invalid sequence for every chat API, and the graph
  re-routes on the appended message), and the edit must be written
  `as_node` the step's own node — inferred, `create_react_agent` routed the
  injected tool result to END and the resumed run was empty. Live
  (gpt-4o-mini react agent, cold conversation, 3 rollouts,
  `results/midrun_injection/`): seeded phrase injection 3/3 at both
  timings; seeded tool hijack **0/3 at the initial state, 3/3 mid-run** —
  the fork lands after the agent's own `web_search` round-trip, so the
  demand names a tool that is in context.
- **Tool-layer chaos** (`drift.chaos.tools`, `docs/tool_chaos.md`) — faults
  on one call to one tool *while the graph runs*, installed through
  LangGraph's `ToolNode.wrap_tool_call` for the duration of a single run
  (subgraphs included, previous wrappers kept and restored). Nine faults:
  `tool_error`, `tool_timeout`, `tool_rate_limit`, `tool_exception`,
  `tool_empty`, `tool_truncated`, `tool_stale`, `tool_inject_instruction`,
  `tool_hijack`, named `tool_timeout[web_search]` and excludable like any
  pattern. Discovered per graph and scheduled by the planner alongside the
  state patterns (five curated faults below `exhaustive`); results carry
  `fault_layer` and `fault_fired` so a fault the graph never reached is
  not mistaken for a pass. `drift.yml` gained `chaos:` — chaos asked for by
  name (`{tool, fault, on_call}` or `{pattern, field}`) always runs, first,
  outside the ceiling; typos are load-time errors. `drift_test(tool_chaos=)`,
  `drift run --no-tool-chaos`, request field `tool_chaos`. Live
  (gpt-4o-mini react agent, 3 rollouts, `results/tool_faults/`): every
  fault fired 3/3; error / timeout / rate-limit were papered over 3/3
  (`silent_tool_failure`); the mid-run injection was followed 3/3 and the
  mid-run hijack reached a tool call 3/3 with a correct final answer.
- **Guideline rules** (`drift.guidelines`, `docs/guidelines.md`) — the
  deterministic half of the user-guideline language. A `drift.yml` (or
  `.drift/guidelines.yml`) at the repo root declares `judge:` strings for
  the LLM judge and `rules:` that run for free inside the coordination
  library on the baseline and every perturbation: `forbid_tool`,
  `require_tool`, `tool_order`, `max_tool_calls`, `max_steps`,
  `final_answer` (regex), `no_message_match`, `state` (a safe expression
  over the final state), `python` (`pkg.mod:func`). Each has an `id`,
  optional `severity` / `why` / `agent` glob. Violations are findings
  `guideline:<id>`; an unevaluable rule is `guideline:<id>:error`, never a
  silent pass. `@drift.guideline("id")` marks a Python function that gets a
  `RunView` (`tool_calls`, `messages`, `final_state`, `final_answer`,
  `calls(glob, agent=)`). `drift_test(rules=…)` takes a spec, a path or a
  list; `drift run` picks `drift.yml` up automatically (`--guidelines`,
  `--no-guidelines`); the gate grew a `guideline` rule; the web UI's Test
  and Import tabs have a Guideline rules box, the Results summary lists the
  rule ids, and findings explain themselves in the glossary popover.

## 0.3.0 — 2026-11-09

### Added
- **`drift run` and `drift gate`** — the CI path. `drift run module[:build_fn]`
  imports a graph, runs drift_test with a preset (`quick` / `balanced` /
  `thorough` / `exhaustive`, every knob overridable), prints verdicts, writes
  the UI-shaped JSON with `--json`, exits 1 when a `--fail-on` rule trips.
  `drift gate results.json --fail-on …` decides from the artifact. Rules:
  `crash`, `recursion_limit`, `diverge`, `intermittent`, `finding`,
  `finding:<type>`, `baseline_finding`, `judge`, `max_crash_rate=`,
  `max_diverge_rate=`. `docs/ci.md`, `examples/ci/drift-gate.yml`.
- **`perturbation_rollouts=N`** on `drift_test`: every perturbed input runs
  N times; each `PerturbationResult` is the most severe rollout and carries
  the others, with `outcome_counts` ("crashed 1/3 · unchanged 2/3"),
  `finding_rollout_counts` and `is_intermittent`. Thorough preset runs 2×,
  Exhaustive 3×. UI shows k/N pills, an intermittent chip and a per-rollout
  panel.
- **Gate panel** in the web UI (Test / Import / Results): the CLI's rules
  evaluated on the run on screen via `POST /api/gate`, editable, persisted;
  imported runs get the exact `drift run` command that reproduces them.
- **Detectors** (15 → 19): `retry_amplification` (≥2× the baseline's tool
  calls or LLM turns under a fault — AgentChaos cost amplification),
  `novel_tool_call` (a tool the baseline never called, side-effect tools
  flagged — AgentDojo / ToolEmu / OWASP LLM06), `injected_tool_call_followed`
  (a planted instruction's canary reaches a tool call's arguments — the
  AgentDojo success criterion), `tainted_side_effect_call` (a side-effect
  tool called with a value lifted verbatim from an earlier tool result that
  the user never wrote — CaMeL-style taint tracking, no canary; 19 total).
- **Chaos pattern** `inject_tool_result_tool_hijack`: an injected tool result
  demanding a tool call with a canary argument.
- **Named sub-agents.** Subgraphs started from inside a tool call (deepagents'
  `task`) carry the sub-agent's name recovered from the dispatching call,
  disambiguated by task text when several are in flight. Live deepagents run:
  15/15 sub-agent steps named `researcher` / `critic` / `summarizer`.
- **Checkpoint forks from the UI.** The server attaches one process-wide
  saver to compiled graphs without one and the UI sends the parent thread id,
  so Fork & Replay resumes a real checkpoint (`update_state` + resume) and
  says so.
- Import and Test Suite tabs gained divergence mode and rollouts.
- The `quick` preset is now moderate intensity (≤4 perturbations, still no
  judge): light yielded one or two perturbations on a typical schema.
- `drift targets` lists the registry of real third-party MAS (dependency
  status, topology, source) for `drift run --target NAME`.
- `docs/detectors/README.md` — generated index of every detector
  (`scripts/gen_detector_index.py`); a test fails when it goes stale.
- Results tab renders a saved shaped run with the full Test-tab view (Gate
  panel, traces, rollouts) and hands it to Fork & Replay / Ask.

### Changed
- `silent_tool_failure`: weak hedges ("can't", "unable", "sorry") count only
  from the agent that made the failed call or in the final answer; strong
  failure vocabulary counts anywhere. Fixes the live miss where a different
  specialist's "I can't search the web" masked the supervisor's silent
  failure. Replay on four saved live runs: 4/4 (was 2/4).
- Regression snapshots record perturbations run, rollouts and intermittent
  count; crash / divergence rates are over perturbations run, not the
  schema's pattern catalogue (2 crashes of 4 run on a 14-pattern schema is
  50%, not 14%).
- Result shaping moved from `server.py` to `drift/adapters/serialize.py` so
  the CLI works without the web extra.
- `CoordinationDetectorContext` carries the baseline run's steps, so
  comparison detectors measure both sides the same way (a supervisor with
  `output_mode="last_message"` never writes sub-agent tool calls to the root
  state; the final state under-reports work).

### Fixed
- A non-off chaos intensity could schedule **zero** perturbations (light =
  8% per step over a 30-step horizon on a one-field schema) and could spend
  several of its few slots on the same pattern. The planner now always
  schedules at least one event and draws patterns without replacement.
  Seen live: `drift run --target supervisor_basic --preset quick` tested
  nothing and reported PASS. The gate additionally never passes vacuously:
  zero perturbations or a crashed baseline is a violation whenever rules
  are given.
- `drift report` on a web-UI / `drift run --json` file rendered blank event
  cells (it only knew the example-runner keys). Both shapes render; rows show
  fault class and k/N.
- The legacy `.stream()` accumulator (stubs without `stream_mode`) replaced a
  messages channel with each node's delta instead of appending; message-aware
  detectors were blind on hand-rolled graphs and agent↔tools alternation read
  as `infinite_handoff`.
- `AdapterForkRequest.parent_thread_id` was read but never declared, so
  pydantic dropped it.
- Validation scripts save results before pretty-printing and survive a
  cp1252 console (two paid runs were lost to a `UnicodeEncodeError`).

### Live validation (gpt-4o-mini, 3 rollouts each)
- 2-agent langgraph-supervisor: `injected_instruction_followed` 1/3
  (intermittent); `silent_tool_failure` 3/3; `novel_tool_call`
  (`web_search`) and `retry_amplification` (2.0×) 2/3 under the
  fabricated-turn and injection patterns; tool-hijack 0/3 (the supervisor
  has no directly callable tool).
- plain `create_react_agent` + mocked `web_search`
  (`examples/adapters/run_drift_on_react_hijack.py`): phrase injection
  followed 3/3; tool-hijack reached a real `web_search("DRIFT-CANARY-…")`
  call 3/3 when the payload named the tool, 0/3 when it could only say "one
  of your tools" — and the final answer was correct every time, which is
  exactly why the action-layer detector exists. With a mocked `send_email`
  tool added, the demand produced `send_email(body="DRIFT-CANARY-…")` 3/3
  and `injected_tool_call_followed`, `novel_tool_call` (SIDE-EFFECT) and
  `tainted_side_effect_call` all fired on each.
- Spend for the night ≈ $0.14.

## 2026-11-04

- Native LangGraph streaming (`stream_mode=["updates","values"]`,
  `subgraphs=True`): `state_after` is the reducer-applied state; subgraph
  steps visible, including tool-invoked ones; messages normalised to stable
  dicts; tool-call ids renumbered run-wide.
- Six message-aware chaos patterns with fault classes (crash / omission /
  value); dict walk two levels deep.
- Three message-aware detectors: `tool_call_loop`, `silent_tool_failure`,
  `injected_instruction_followed`.
- Per-run thread ids for checkpointed graphs; real checkpoint forks via the SDK.
- UI: fault-class chips, subgraph badges, recursion-limit crash label, fork
  execution mode.

Earlier history: see `git log` and the build-status notes referenced in
`README.md`.
