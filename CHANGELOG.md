# Changelog

## 0.0.6 (2026-12-11)
- Shorter long results. `query_constraints` and `compute_iis` print a row whose terms repeat an earlier row's as
  "same terms as <row>" with its own indices and limit; `feasibility_relaxation` shows more than 30 changes by family
  with the largest ones (`all_changes=True` from `run_python` lists every one); `query_constraints` cuts a wide row's
  expression but never its limit or activity. On recorded trial calls: 46-93 % shorter, every limit still printed.
- `compute_iis` ends with the next step: one conflict can hide another, so get candidate fixes from `fix_menu` and
  check them with `try_options`. `fix_menu` ends the same way and says a fix not on its menu is untested. On an
  infeasible restaurant model asked five times, every proposed fix was right in 3 of 5 answers (1 of 5 before), and
  the wrong extras were labelled untested.
- `drop_test` on a version that already solves gives each family's objective change instead of "restores
  feasibility".
- The plugin skill's description names what-if questions about a model's output or a published result, why two
  variants differ, and what a limit is worth, and says to change and re-solve the model with the tools rather than
  editing a copy and calling a solver from the shell. With the shell allowed on 28 restaurant-model questions, answers
  that re-solved outside optlens fell from 6 to 2.

## 0.0.5 (2026-12-05)
- `infeasibility_proof` and `optimality_proof` are checked again in exact rational arithmetic on the model's own
  numbers, with no solver tolerance, and say which check holds ("checked in exact arithmetic", or "in floating point"
  when only that one does). A solver's weights leave residues of about 1e-17 where coefficients are rounded decimals;
  they are corrected exactly, as exact LP solvers repair a floating-point certificate. On the benchmark's infeasible
  models 258 of 262 proofs hold exactly (the other 4 are Netlib's numerically hard infeasible set), and all 8
  optimality receipts; no proof is slower. In Python: `Certificate.rational`, `OptimalityCertificate.rational`.

## 0.0.4 (2026-10-24)
- New tool `optimality_proof` (24 tools), for when the user asks whether a better plan exists or for proof that this
  one is the best: the solver's checked receipt that no plan beats the objective, each binding constraint family shown
  as its share of what holds the plan where it is, and the sum named as the solver's check. For a MIP it comes from the
  LP relaxation, so it bounds every plan, whole or fractional: exact when it equals the plan's objective (7 of the
  benchmark's 20 business MILPs), else it says how far the bound lies from the plan. In Python:
  `od.optimality_certificate`. On eight "could we do better?" questions the answers stay in business terms (24/24
  without the tool, 23/24 with it, three runs each) at half the cost: the agent reads the bound instead of probing
  with re-solves.
- `suspicious_values` flags a variable or row whose lower limit exceeds its upper one, and a limit that is the only
  negative one in a group of at least 5 whose others are >= 0 (or the only positive among <= 0), with the others'
  median as the value the checked fix puts back. On the benchmark's cases: 4 more injected errors flagged, none lost.

## 0.0.3 (2026-10-24)
- New tool `infeasibility_proof` (23 tools), for when the user asks for proof or for the numbers behind a conflict:
  the solver's checked proof that no plan exists, as what the conflicting families require against what they allow,
  each row with its weight. Exact for an LP and for a MIP whose conflict holds without integrality (237 of the
  benchmark's 246 infeasible cases); it says so when the conflict needs whole numbers, and a crossed bound is its own
  proof. Computed by HiGHS, so a session on a licensed solver gets a note instead. In Python: `od.certificate`.
  It is a separate tool on purpose: shown inside `compute_iis`, it led answers to give the solver's sum instead of the
  business cause.
- `fix_menu` and `feasibility_relaxation` show the minimal change without solver noise: residues below the solvers'
  tolerance are dropped, and the best-plan split is scaled to the proven minimum whichever side it lands on (it printed
  `70 -> 50.0000000525` beside a phantom 5e-8 change on another row; an undershoot could print a fix on the
  infeasible side).
- `suspicious_values` flags a nonzero limit whose two siblings are 0, and in an infeasible model the odd sense in a
  family of 2-3 rows that mixes `<=` and `>=` (rows in the conflict only; the solved flip back says which one it is).
  On the benchmark's cases: 14 more injected errors flagged, none lost.
- Plugin: an icon, a display name for directory listings, and a README that says where it works (Claude Code fully;
  Cowork on the user's computer), that optlens makes no network calls, and what the eval measured; the eval suite has
  a twelfth question.

## 0.0.2 (2026-10-08)
- Solves work inside a sandbox that forbids Unix sockets (Claude Code's Bash sandbox): the solver workers start with
  spawn when the forkserver cannot start, as on Windows.
- The MCP server reports optlens's version when a client connects (it sent an empty version).
- The model context describes the model, not one data set: it is keyed by the model's families alone, so the same
  model with other data (more nights, new demand) reuses it, and open_model notes when the document changed. It no
  longer stores a documented result, and save_model_context asks for meanings without current values. A context saved
  by 0.0.1 is written once more.
- The method asks for one run_python call for a question that needs several engine calls (an infeasible model's IIS,
  suspicious values, fix menu and verifying re-solves; a what-if's change, re-solve and comparison).
- The plugin's skill points to the server's instructions instead of repeating them, so Claude Code loads the method
  once, and says what to do when the optlens tools are missing: install the engine and restart the client.
- The plugin has an eval suite (plugin/evals, run with claude plugin eval): twelve questions on the hotel pack's
  14-night week and 4-hotel year and on one Netlib model, with and without the plugin.
- The plugin manifest has a version, and the README names the package for the MCP Registry.

## 0.0.1 (2026-10-07)
- A family whose limits are all 0 is called a linking row only when its rows tie quantities together (coefficients of
  both signs); a ban such as the hotel's rate fence (last-minute discounted sales <= 0) is a business rule, and a
  relaxation no longer labels it "not a business lever".
- `run_python` calls keep to their time: solves and searches inside a call get at most what is left of it (the output
  says when one got less than asked), a step with under 10 s left is not started, and code still running at the limit
  is stopped with its variables, versions and solves kept; only a call stuck past that restarts the process, which
  then reuses the original model's solve. A large MIP's IIS search gives each fallback only what is left of its
  budget and says when it needs a larger `time_limit` (on an 837k-row model at 60 s it ran 180 s and failed).
- `feasibility_relaxation` no longer fails with a `TypeError` when HiGHS ends its best-plan phase OPTIMAL without a
  plan (found on a 4.7k-row blending model): HiGHS reports that as no verdict, and the phase's cap on the total change
  allows 1e-9 of slack.
- The second look for a smaller IIS gets at least 30 s (within the call's allowance) instead of whatever the first
  search left; when there is no time at all, the note says a smaller conflict may exist. The MCP server deletes its
  `run_python` workspace's temp folder when the workspace closes and when the server stops.
- Looking up a row by name uses a cached dict, as columns already did: dropping a 262,800-row family from a 279k-row
  model took about 560 s through `tuple.index` (found on Windows with Gurobi, where it held up `compute_iis` and
  `fix_menu`). `fix_menu` counts its own IIS search against the call's allowance (calling it again gets the menu, the
  IIS is kept), and a relaxation that runs out of time says what to try next.
- Python 3.12 or later (3.12 and 3.13 tested on Linux, macOS and Windows; 3.11 was never run, so it is not claimed).
- `fix_menu` keeps one deadline for the whole menu: on a large model fewer solves run at once than there are families,
  and a relaxation waiting for a solver now gets only what is left (with Gurobi on a 279k-row model the menu took 356 s
  against a 60 s limit). An IIS of more than 200 rows is searched again with its largest family left out, and a smaller
  conflict found that way replaces it (Gurobi returned 721 rows where a 13-row conflict exists).
- From the first Windows run (Python 3.12 and 3.13, with Gurobi):
  - An installed gurobipy that cannot run (no license, or a version the license server rejects: "No compatible runtime
    available for version 13.0.3") no longer blocks `auto`: Gurobi is checked once with a one-variable solve and left
    out if it fails, `open_model` says why and shows the gurobipy version, and a license or start-up error in a solve
    falls back to HiGHS or SCIP like the size limit (`optlens.SolverUnusable`). A user who chose Gurobi is still asked
    first. Tests skip on `optlens.gurobi_usable()` rather than on gurobipy being installed (16 failed there).
  - `sensitivity_report` uses the version's own solve instead of solving it again (at 279k rows the second solve timed
    out right after the first had finished in 30 s). It and `marginal_value` take a `time_limit` in the MCP server,
    and a result cut short by a limit suggests a larger one, or Gurobi when it can run.
  - `feasibility_relaxation` calls its result a minimal fix, saying other minimal fixes of the same size may exist
    (fix_menu lists single-family fixes), instead of "all required together": Gurobi spread a change over four rows
    where one row alone, by the same total, was enough.
  - Resumed conversations: the instructions and skill tell the agent to say when `open_model` restored versions and to
    check `version_history` before saying something was not done (an agent said no comparison had been run after 12
    versions came back); `version_history()` defaults to the latest version; "no model is open" says the server may
    have restarted and that `open_model` on the same file restores the versions. The skill says `open_model` reads
    `.lp.gz` itself and to read documents with Read, not `cat` or `gzip -dc`.
  - Docs: the `__main__` guard in scripts that solve, and why (Windows `spawn` re-runs a script without it in every
    solver process); gurobipy must match the user's Gurobi; installing from a local copy where GitHub cannot be
    reached; a permissions allowlist for the plugin's tools; the sandbox's steps in PowerShell.
- A large MIP's solve and its solve from a starting plan run side by side, and the first to finish wins: a large but
  easy model no longer waits for a plan it does not need (an 837k-row model took 48 s with the plan first, 28 s
  without; now the same as without), while a hard one still gets the plan (a 45 s gap of 3 % instead of 68 %). The
  note says which one answered.
- Try it without touching your own setup: `scripts/sandbox.sh DIR` builds a clean Claude Code with the plugin in one
  folder (its own venv from GitHub, its own Claude config, a project, `start.sh`), by default with the hotel pack's
  new `examples/try_week` (a week whose data load typed one group target as 1,200 for 120) and five questions.
- The plugin's tools and `run_python` share versions and solves: a version a tool made is in `run_python`'s `session`
  with its solve, and one made there is in the tools. The server saves the open model's versions to
  `.optlens/sessions/` and restores them when the same model (same numbers) is opened again, so a resumed conversation
  keeps its scenarios; versions made on earlier data of the model are listed, not restored.
- A solve with no verdict (no plan, and not proven infeasible or unbounded) is tried once on the other open-source
  solver within the call's time, which then serves that version: HiGHS ran 120 s without deciding an infeasible
  4.7k-row blending LP that SCIP decides in 5 s. An IIS cut short at more than 200 rows points to
  `feasibility_relaxation`.
- `suspicious_values` flags an objective cost an order of magnitude off its group's other costs (a freight of 0.0084
  among 0.6-3.2), one flag per value however many columns carry it.
- `run_python`'s description names the result fields (`session.solved(v)`: `.status`, `.obj`, `.bound`, `.gap`, `.x`,
  duals), `md.lp_relaxation()` and that a model is frozen; the skill keeps a MIP effect to its proven range (an LP
  relaxation's change is only an indication). A model that imports a missing package says which Python to install it
  into.
- `run_python`'s worker starts from the server's solve of the original model instead of solving it again (in a trial a
  90 s what-if after the worker's own 45 s base solve overran the 100 s call), and its `time_limit` may ask for up to
  15 s less than the call. Thousands of `set_rhs` changes apply 28x faster: a check compared the row count with `is not`
  and rebuilt the name sets for every change (6,240 changes took about 42 s on a 24k-row model, now 2 s).
- The plugin's call limit is 110 s (a `time_limit` up to 95 s): with 300 the agent asked for the maximum on its first
  what-if although the base solve showed more time would not help, Claude Code moved the call to the background past
  2 minutes, and the answer did not come. `run_python`'s description says `session` methods start large MIPs from a
  plan while `od.BACKENDS[...].solve` solves from scratch (an agent solved cold that way and got $83.7M against $27.7M).
- The default solve limit stays 45 s whatever `OPTLENS_CALL_LIMIT` says; that is now the most a tool's `time_limit` may
  ask for. In a plugin trial a 300 s default made `open_model` run past 2 minutes, Claude Code moved it to the
  background, and the agent started its own solve of the same model meanwhile. `modify_and_resolve` takes a
  `time_limit` through the MCP server. A solve from a starting plan says whether the solver improved on it; the
  instructions read the base solve as the probe (improving: a longer `time_limit` may help; not: report ranges) and
  say to wait for a call moved to the background instead of solving the model another way.
- A MIP of 5,000 rows or more starts from a plan built from its LP relaxation (`optlens.starting_plan`): the
  integers the LP uses rounded up and the LP solved with them fixed, else the integers it leaves whole kept and the
  rest solved as a small MIP. It takes at most a fifth of the solve limit (the solve gets the rest); the result says
  when a start was used, and keeps the start when the solver returns nothing better. On a 24k-row setup-run MILP the
  solvers' own plans stayed at a 68 % gap for 300 s; from the start the gap is 3 % at 45 s. Backends take
  `start=` (HiGHS, SCIP, Gurobi).
- `OPTLENS_CALL_LIMIT` (seconds per MCP tool call, default 60, at least 30) sets the server's limits together: solves
  15 s less, a large MIP's IIS search 20 s less, `run_python` calls 10 s less, and `run_python`'s session solves inside
  that. The Claude Code CLI waits longer than 60 s for a tool call, so its users can give slow MIP solves minutes; the
  plugin passes the variable through. The 60 s default keeps clients that stop at 60 s (Claude Desktop) working.
  The plugin's default is 300 (later 110, above), and its server's `timeout` is 10 minutes: Claude Code stops a tool call at
  `MCP_TOOL_TIMEOUT`, which an environment may set to 60 s (a cloud session did, and `open_model` timed out while its
  base solve ran); the server's own `timeout` overrides it. The instructions tell an agent whose call timed out to
  have the user lower `OPTLENS_CALL_LIMIT` rather than solve the model another way. A tool's `time_limit`, and the
  engine's own search budgets (an LP's IIS search had 300 s), stay within the solve limit, and a lowered
  `time_limit` is said in the result; `open_model` states the limits and the tools' schemas give the real default.
- The server's instructions and the plugin's skill say to load the tools before the first call: Claude Code defers
  them, and agents that searched for bare names (`open_model`) found nothing, worked without the descriptions and spent
  3-8 calls per session on `dir()` and `inspect.signature` (in a 2026-10-05 trial, `save_model_context` failed its
  first call in all four runs).
- Found in a trial on a 53k-row MILP (2,470 binaries) that no solver finishes in minutes (2026-10-05):
  - A MIP result carries the solver's bound (`SolveResult.bound`, `.gap`; HiGHS, SCIP and Gurobi). A plan not proven
    optimal is reported with its bound and gap, and an objective change between two such plans with the range the
    optimal change must lie in: a what-if difference smaller than the solvers' uncertainty no longer reads as a
    result. A time limit without a plan says it is not proof that none exists (`try_options` printed the right fix
    as a bare TIME_LIMIT next to worse fixes with objectives).
  - `run_python`'s session solves within the call's timeout (the call timeout less 10 s, at most the usual 60 s):
    it solved for 60 s inside a 50 s call, so every MIP solve that ran to its limit restarted the process.
  - `fix_menu` returns within its time limit: the drop-family screen gets a third of it and the relaxations, now
    all in parallel with the unrestricted one, the rest (it took 137 s with a 45 s limit).
  - The plugin manifest has no `version`, so Claude Code takes the commit as the version and `claude plugin update`
    picks up every change (a pinned 0.0.1 kept users on their first copy).
- Found in a fresh-install trial on a 48k-row LP (2026-10-05):
  - A large LP's IIS starts near the conflict, as a large MIP's does: HiGHS's whole-model IIS ran 305 s without
    finishing on an LP whose conflict is 2 rows; the localized search finds it in 0.4 s.
  - `fix_menu` 86 s -> 9 s: `ModelData.col_index` looked names up with `tuple.index` (76 s in one add_row of 103k
    terms); it now keeps a name -> position map per names tuple.
  - `compare_versions` no longer fails when a version dropped or added a constraint: it compares the rows both
    versions have and lists the others.
  - `suspicious_values` ranks each tier farthest from typical first (by order of magnitude). It listed flags in file
    order and cut at 40, so a demand of 35,200 against a typical 485 came 40th, after values 4x their group median.
  - The MCP server checks each call's arguments against the tool's schema and, when they do not fit, returns the
    problems and the schema without running anything. Claude Code can defer a server's tools, so an agent may call
    one whose schema it never saw (it guessed `label`, `constraint` and `rhs` for `modify_and_resolve`).
    `try_options` checks its changes against the same change schema as `modify_and_resolve`.
  - The install lines: `claude plugin install` has no `--marketplace` option (the site's line failed); the plugin
    installs with `claude plugin marketplace add jjd-lab/optlens`, then `claude plugin install optlens@optlens`. The
    Claude Code CLI waits longer than 60 s for a tool call; the 45 s solve limit is for MCP clients that stop at 60 s.
- Quadratic objectives: a non-convex one goes to SCIP automatically (HiGHS returned an unexplained status), and its
  sensitivity report says why there are no shadow prices; Gurobi no longer fails on one (it read shadow prices
  Gurobi does not have for a non-convex QP). `ModelData.convex_objective()` checks the sense-adjusted quadratic term.
- One way to use optlens from an agent: the MCP server now sends the method (open the model first, lead with the
  cause, every number from a solve, re-solve before recommending, `run_python` for many steps) as its instructions,
  so Codex, Cursor, Copilot, Claude Desktop and any MCP client get it with the tools. The Claude Code plugin is the
  same server plus a skill with the same text, and installs by name from this repository's marketplace
  (`claude plugin marketplace add jjd-lab/optlens`, `claude plugin install optlens@optlens`). The `model-analyst`
  subagent is gone: delegation cost 2.5x and added no correctness.
- Solver choice is respected: a session on Gurobi does every step on Gurobi (IIS, LP-relaxation IIS, repairs,
  checks); no step is handed to HiGHS or SCIP. If the user chose Gurobi (`OPTLENS_SOLVER=gurobi` or `open_model`'s
  `solver`) and it cannot run a model (size-limited license, not installed), the tool stops and asks instead of
  switching; under the default "auto" it falls back to HiGHS or SCIP and says so. HiGHS and SCIP, both open source, may
  stand in for each other where only one can do a step (HiGHS has no MIP IIS), and the result names the solver used.
  `sensitivity_report` takes shadow prices and ranges from Gurobi in a Gurobi session.
- Sensitivity ranges fixed for rows with slack: HiGHS's ranging for such a row is not a range of its limit, and the
  report printed it as one (a `<= 3` row with activity 0 showed "valid for RHS in [0, 3]"; the limit can move anywhere
  from 0 up). Such a limit now ranges from the row's activity to infinity (upper) or from minus infinity to it
  (lower), as Gurobi reports; checked against re-solves on 11 LPs. The report also says that at a degenerate solution
  the shadow price can differ on each side of a limit, and that `marginal_value` re-solves to check a change.
- Every native IIS is checked: one whose rows are feasible on their own is rejected and rebuilt by removing rows one at
  a time on the same solver. gurobipy 13.0.3's `computeIIS` leaves out a one-variable row on a binary whose fractional
  limit rounds it to 0 (`160 open <= 100` with `open >= 1` returns `open >= 1` alone, which is feasible).
- The package `optlens`, with `pyproject.toml` and the optional extras `scip`, `gurobi`, `pyomo`, `pulp` and `mcp`;
  `optlens.__version__`; type hints marked with `py.typed`.
- The tool layer `optlens.session`: `Session`, `Version` and the `TOOLS` schemas, with the time limit and the default
  solver as constructor arguments.
- `compare_versions`: what differs between two solved versions, per family and per variable, against the optimal plan
  closest to the first version's (`optlens.closest`, one extra solve), so on models with many equal-cost plans it
  reports the forced changes, not the solver's tie-breaking. `why_not` reports how many variables changed and groups
  them by family and by the forced variable's indices.
- `marginal_value` prints the new bound, the objective and the plain change each way; sensitivity cost ranges are
  printed in words.
- Hard solve time limits work on Windows (the worker processes fall back from forkserver to spawn).
- `optlens.lpfile`: an LP-file reader with no solver library, so Gurobi-written `.lp` files (bracketed names, which
  HiGHS rejects) load without gurobipy; it matched Gurobi's reader on every LP file it was tested on.
- Pyomo models load directly: `optlens.from_pyomo(model)`, or `load("model.py")` / `load("model.py:name")` for the
  file that builds one (also in the MCP `open_model`); Pyomo's names are kept, ranges stay one row, fixed variables
  stay fixed columns. Extra `optlens[pyomo]`.
- gurobipy and PuLP models load too: `from_gurobipy`, `from_pulp` (PuLP 2.x and 4.x), `from_object` for any of the
  three. Loading a `.py` file stops at its first solve call and reads that model, so scripts that solve at module
  level load without solving. Extra `optlens[pulp]`.
- Saved model context: the host model writes a model's business meanings once (`save_model_context` in the MCP
  server), validated against the model's families and kept as JSON in `.optlens/context/` (or `OPTLENS_CONTEXT_DIR`);
  `open_model` shows it in the same words in every later session. One renderer (`optlens.context.render`) for the
  plugin and any agent.
- Several models in one session: `Session.add_model(path, name)` and `compare_models` (status, objective and the same
  per-family metrics side by side), offered by the MCP server; `compare_versions` works across models that share their
  variables.
- The MCP server runs tool calls in parallel (only calls that open models are serialized; the session allocates
  version ids under a lock) and keeps each call within Claude Code's 60 s timeout. `compare_models` with one name gives that model's summary, including the value of each
  one-row constraint (a budget's spend).
- Suspicious values on anonymous models: senses are compared within rows of the same shape and within runs of
  consecutive rows, and a row flagged by several groups gets the tightest group's reason.
