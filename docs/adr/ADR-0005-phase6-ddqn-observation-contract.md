# ADR-0005: Phase 6 DDQN Observation Contract

- **Status:** ACCEPTED IN PRINCIPLE / PENDING FORMAL GOVERNANCE
- **Date:** TBD; no approval date fabricated
- **Phase:** 6 design governance
- **Author:** Q-RAPID research governance record; human approver pending
- **Decision owner:** Human researcher

## Context

V2 §6.3 and §14.9 define the DDQN observation contract as 48 `float32` values with `Box(-1, 1, (48,), float32)`, preserving the V2 feature order and the exact `ddqn_state(...)->np.ndarray` interface. The current R3 Draft 9 design identifies seven measurement-availability facts that are important for reliable DDQN decisions, but the unmodified V2 state has no seven explicit availability indicators and its complete approved bounded encoding remains unresolved.

The human researcher provided the following decision:

> “I approve Option B (55 dimensions) because explicit measurement availability is important for reliable DDQN decisions.”

This ADR records that decision as an accepted-in-principle design direction only. It does not authorize implementation, change `STATE_DIM_DDQN`, change the current `observation_space`, or approve Gate 6.

## Options considered

### Option A — rejected modified 48-dimensional representation

Option A attempted to fit availability semantics into the existing 48 slots. It is rejected because it cannot add seven collision-free indicators while preserving all original feature positions and meanings. Overloading a numeric value risks confusing an unavailable measurement with a genuine measurement, especially a genuine zero. Option A is not an approved fallback and must not be implemented.

### Existing V2 baseline — 48 dimensions

The V2 baseline preserves the original 48 positions, has no seven explicit availability indicators, and remains the compatibility reference. Its bounded encoding for every operative feature must be resolved before implementation can be called ready. Option B's transformation and availability rules must not be silently applied to this baseline.

### Option B — proposed 55 dimensions

Option B preserves all 48 original V2 feature positions, numbered 0–47, and appends seven availability indicators at positions 48–54. The appended indicators correspond, in order, to feature positions 31–37:

| Proposed observation position | Availability for original feature position | Meaning |
|---:|---:|---|
| 48 | 31 | availability of feature 31 |
| 49 | 32 | availability of feature 32 |
| 50 | 33 | availability of feature 33 |
| 51 | 34 | availability of feature 34 |
| 52 | 35 | availability of feature 35 |
| 53 | 36 | availability of feature 36 |
| 54 | 37 | availability of feature 37 |

The seven appended values use `-1.0` for unavailable and `+1.0` for available. They are distinct observation coordinates, not replacements for the original features.

## Proposed Option B contract

### Bounded continuous transformation

For every proposed continuous feature to which the Option B encoding applies:

\[
T(x)=\frac{x}{1+|x|}.
\]

Only finite real inputs are accepted. Non-finite input values (`NaN`, `+∞`, `-∞`) must be rejected before transformation. The transform is strictly increasing over the reals, satisfies `-1 < T(x) < 1` for every finite `x`, and has `T(0)=0`. Where useful, its inverse is:

\[
T^{-1}(y)=\frac{y}{1-|y|}, \qquad -1<y<1.
\]

The transform does not alter the underlying raw feature definitions. Boolean and one-hot values use their separately specified encodings rather than being passed through `T`.

### Availability semantics

For a continuous measurement feature and its appended indicator:

- available genuine zero: `(feature, availability) = (0, +1)`;
- unavailable measurement: `(feature, availability) = (0, -1)`;
- available nonzero measurement: `(T(x), +1)`.

The availability indicator makes an available genuine zero distinguishable from an unavailable neutral value. This semantic is proposed only for Option B and does not exist in the unmodified V2 48-dimensional baseline.

### Interfaces and dimensions

If formally approved, Option B would require:

- `observation_space = Box(-1, 1, (55,), float32)`;
- `ddqn_state` to return the documented 55-value representation while preserving the original first 48 positions;
- a DDQN network input layer changing from 48 to 55, with all later layer contracts explicitly reviewed;
- replay transitions storing 55-dimensional `state` and `next_state` values and any approved availability metadata exactly once;
- checkpoint metadata binding the observation contract version, shape, slot order, transform version, and availability semantics;
- deterministic manifests and reproducibility records identifying the selected observation contract.

The exact V2 `hamiltonian_features(qp, greedy_obj, device, spec) -> np.ndarray` signature remains unchanged. The exact V2 `ddqn_reward(..., kind, oracle_gap=None)` signature remains unchanged. This ADR does not approve changing that signature or removing the V2 privileged-reward alternative. The Phase 6 restriction to `kind="obs", oracle_gap=None` is a proposed R3-D11 dependency pending the separate HD-04 human decision; this observation-contract ADR does not settle R3-D11 indirectly. No `init_chosen` parameter is introduced by this ADR.

## Compatibility and migration requirements

1. A 48-dimensional checkpoint cannot be silently loaded into a 55-input network. The first-layer tensor shape and feature semantics differ; a shape match cannot be assumed and a reshape is not a migration.
2. A 48-dimensional replay buffer cannot be silently replayed into a 55-dimensional learner. Existing transitions lack the seven indicators and therefore cannot be treated as if the missing values were known.
3. No implicit padding, truncation, zero-filling, sentinel substitution, or undocumented feature remapping is permitted.
4. If historical 48-dimensional checkpoints or replay artifacts are retained, they are for historical reproducibility only unless a separately approved, deterministic migration is specified and validated.
5. Historical experiments using the V2 contract must be reported as a distinct observation-contract condition. Results from 48- and 55-dimensional models must not be pooled or described as directly checkpoint-comparable without an explicit protocol.
6. Configuration snapshots, manifests, checkpoint metadata, replay serialization, and experiment reports must identify the observation-contract version and dimension.

Required future validation includes exact shape and slot-order tests, finite-input rejection, transform monotonicity/range/inverse tests, categorical and availability encoding vectors, Gymnasium containment, replay serialization, checkpoint rejection of incompatible dimensions, deterministic resume, and paired historical-comparability documentation. No such tests are claimed to have been executed by this ADR.

## Governance dependencies

Before implementation, the repository must complete and human-approve:

- the formal ADR acceptance decision;
- proposed `CC-008` recording the 48→55 observation-contract change;
- proposed `DEV-007` recording the departure from V2 §14.9;
- compatibility and reproducibility impact analysis;
- a separate human decision and governance record for R3-D11 / HD-04 concerning the proposed reward-path restriction; this ADR does not approve that restriction;
- the final R3 design review with explicit human `Decision: PROCEED`.

The original independent audit remains unchanged. Draft 9 remains `Decision: PENDING` and `Implementation Status: STOPPED (Design Only)` until the human governance process is complete.

## Decision

Option B is **ACCEPTED IN PRINCIPLE / PENDING FORMAL GOVERNANCE** as the selected design direction for the proposed Phase 6 observation contract. The 55-dimensional contract is not operative. The V2 48-dimensional contract remains the compatibility baseline until formal governance changes it.

## Consequences

Positive consequences include explicit measurement-availability information and a reproducible distinction between genuine zero and unavailable measurement. Negative consequences include a breaking observation-shape change, new network/replay/checkpoint contracts, migration restrictions, additional tests, and loss of silent comparability with 48-dimensional artifacts.

No Phase 5 behavior is changed. No source code, tests, experiments, or training are changed by this ADR.

## Verification plan

Verification is deferred until formal governance approval. The future Gate 6 plan must demonstrate all required mathematical, shape, encoding, replay, checkpoint, determinism, compatibility, and information-isolation properties. This ADR does not report test execution, benchmark results, or Gate 6 authorization.
