"""Multi-agent orchestration (Phase 3, scripted mode).

Layers (each replaceable without touching the others):
  roles.py      identity, responsibilities, permissions (who may do what)
  policies.py   decision-making (ScriptedPolicy now; a local-LLM policy in Phase 4)
  views.py      what each role may observe (role-specific, holdout-free)
  tools.py      typed tool registry wrapping Phase 2 code
  engine.py     deterministic observe-decide-validate-act loop, budgets, routing
  store.py      SQLite persistence: events, trials, proposals, specs, memory, human requests
  service.py    lifecycle API used by the CLI (start, resume, pause, cancel, answer, ...)
"""
