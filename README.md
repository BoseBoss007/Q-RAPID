# Q-RAPID / RAQO

Reinforcement Learning-Based Adaptive Quantum Optimization for Resource Allocation in Quantum Cloud Environments (local Apple Silicon simulation prototype).

See `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` for the authoritative specification and `AGENTS.md` for development rules.

## Quickstart

```bash
make setup
make env-check
make calibrate
make gate-0
make gate-1
```

## Targets

- `make test` — run full test suite
- `make gate-N` — run acceptance gate `N`
- `make smoke` / `make bench` / `make bench-full` — run benchmark profiles
- `make api` / `make dash` / `make mlflow-ui` — start local services
