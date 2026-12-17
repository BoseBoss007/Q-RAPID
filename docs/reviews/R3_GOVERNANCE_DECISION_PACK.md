# Q-RAPID / RAQO — R3 Governance Decision Pack

- **Artifact:** `docs/reviews/R3_GOVERNANCE_DECISION_PACK.md`
- **Purpose:** Human governance decision support for R3-D7 (DDQN observation contract) and R3-D11 (privileged-reward removal)
- **Prepared from:** Uploaded current versions of `AGENTS.md`, `PROJECT_CONTEXT.md`, `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`, `docs/reviews/R3_INDEPENDENT_REVIEW.md`, and `docs/reviews/R3_ddqn_adaptive_ansatz.md` (Draft 9)
- **Status:** HD-01 accepted in principle as a design direction; formal governance and compatibility approval remain pending; no implementation authorization
- **R3 Draft 9 documentation audit:** Reported by the project owner as **ACCEPT for documentation consistency**. The current R3 design document itself remains `Decision: PENDING` and `Implementation Status: STOPPED (Design Only)`.

> **Governance warning.** An ACCEPT result for a documentation audit means the reviewed document is internally consistent to the auditor's stated scope. It is not a human `PROCEED` decision, does not amend V2, does not approve the proposed ADR or contract/deviation records, and does not authorize Phase 6 implementation.

---

## 1. Executive decision brief

Two decisions must be resolved before Phase 6 can be implemented:

1. **R3-D7 — Observation contract:** formalize the already selected-in-principle 55-dimensional Option B contract with seven explicit measurement-availability indicators. The V2 48-dimensional contract remains the historical compatibility reference, and the earlier modified-48 Option A is rejected and must not be revived as an approved fallback.
2. **R3-D11 — Reward governance:** decide whether to formally remove the V2 privileged-reward alternative from the Phase 6 training design, while retaining the exact V2 helper signature for compatibility. The proposed `kind="obs", oracle_gap=None` restriction remains conditional on HD-04 approval.

The technical rationale for Option B is that it preserves the 48 ordered feature meanings and adds explicit missingness information without overloading numeric values. HD-01 selected this direction in principle; formal ratification remains pending. Any future rejection or revision of Option B requires a new explicit human decision and documented governance change. The unmodified V2 48-vector remains only a historical compatibility reference and cannot be adopted silently as a fallback.

### HD-01 human decision — accepted in principle

The human researcher has selected Option B as the proposed design direction, subject to formal governance and compatibility work:

> “I approve Option B (55 dimensions) because explicit measurement availability is important for reliable DDQN decisions.”

This is an **ACCEPTED-IN-PRINCIPLE DESIGN DIRECTION**, not final implementation authorization. It does not change V2, `STATE_DIM_DDQN`, the current observation space, network architecture, replay buffers, or checkpoint formats. Formal ADR, contract-change, deviation, compatibility, reproducibility, and acceptance-test work remains pending. HD-02 through HD-06 remain unresolved.

For R3-D11, the technical recommendation is to remove privileged-reward alternatives from Phase 6 training and permit oracle comparison only in a sealed post-training evaluation path after model, checkpoint, and hyperparameter selection are frozen. This changes the V2 training/reward contract and therefore requires formal governance.

**Current authorization state:**

- Draft 9: documentation audit reported ACCEPT; design decision remains PENDING.
- HD-01 / R3-D7: Option B selected in principle; formal governance and compatibility approval pending.
- R3-D11: pending human decision.
- ADR-0005, proposed CC-008, and proposed DEV-007: prepared as pending governance records; none is approved.
- Gate 6 `PROCEED`: **not granted**; Phase 6 remains **STOPPED**.

## 2. Governing sources and interpretation

The pack was prepared by reading the complete uploaded files, not by relying solely on prior handoff summaries:

| Source | Relevant content | Key locations |
|---|---|---|
| `AGENTS.md` | Phase order; mandatory human `PROCEED`; contracts require ADR and contract-change record; plan departures require deviation entry; agent information boundary | Lines 3–12 |
| `PROJECT_CONTEXT.md` | Source precedence; Phase 0–5 reported completion; earlier R3 audit findings and no-implementation boundary | Lines 26–36, 120–150, 159–245, 250–288 |
| `Q_RAPID_IMPLEMENTATION_PLAN_V2.md` | Normative 48-dimensional DDQN interface; reward signature; training/checkpoint protocol; governance records; Gate 6 acceptance | §14.9, lines 1356–1400; §15.4–15.5, lines 1618–1626; §§19.2–19.3, lines 1857–1877; Gate 6, lines 1898–1899; ADR/deviation templates, lines 2012–2027 |
| `R3_INDEPENDENT_REVIEW.md` | Original independent audit, B-1/B-2 and H-1/H-2/H-3/M-1/M-2 findings; original REVISE recommendation | Lines 18–66; disposition lines 79–81 |
| `R3_ddqn_adaptive_ansatz.md` (Draft 9) | Current proposed R3 design, Option A/B distinction, unresolved baseline encoding, reward restriction, governance dependencies, Gate 6 tests, pending status | Lines 11–14, 24–29, 35–42, 74–82, 104–162, 174–185, 233–266, 289–294, 358–390, 394–423 |

### 2.1 Precedence

`AGENTS.md` says contracts are binding and changes require an ADR plus a contract-change entry; departures from the plan require a deviation record. It also requires a green gate and human sign-off before starting the next phase (AGENTS.md lines 3–5). V2 is the normative phase plan; `PROJECT_CONTEXT.md` is a handoff and explicitly says it does not override the governing plan, approved ADRs, or signed-off reviews (PROJECT_CONTEXT.md lines 26–36).

Accordingly:
- V2's existing signatures and shapes remain operative until formally changed.
- The R3 design document is a proposal, not a contract amendment.
- This decision pack records choices and consequences; it does not make those choices.
- No historical Phase 0–5 implementation, tests, tags, or approvals are reopened by this pack.

## 3. R3-D7 — Observation contract decision

### 3.1 The three states that must not be conflated

**Option A — rejected modified 48-dimensional proposal.** This was an attempted way to fit availability semantics into the existing 48 slots by changing feature meanings, repurposing values, or sacrificing information. It cannot simultaneously preserve all 48 feature meanings and add seven collision-free availability indicators. Draft 9 explicitly rejects it (Draft 9 §B.2, lines 104–105; revision history lines 26–29). It is not an approved fallback and must not be reintroduced as one.

**Option B — proposed 55-dimensional contract.** Preserve the 48 V2-ordered base features, apply the proposed bounded encoding to the continuous feature subset, and append seven explicit measurement-availability indicators. The seven indicators correspond to energy estimate, running-best energy, energy delta, feasibility probability, best feasibility probability, entropy, and best feasible objective. Unavailable measurements receive neutral numeric values and a separate unavailable indicator; available zero remains distinguishable from unavailable. In the proposed flat representation, availability indicators use `-1.0` for unavailable and `+1.0` for available. This is a proposed contract change, not an operative contract (Draft 9 lines 37, 76–81, 104–162).

**Existing V2 baseline — 48 dimensions, no explicit seven-indicator vector.** V2 §14.9 defines `ddqn_state(...) -> np.ndarray` with shape `(48,)`, `float32`, and `AnsatzDesignEnv.observation_space = Box(-1.0, 1.0, (48,), float32)` (V2 lines 1368–1380). The baseline does not carry the seven explicit availability indicators and is not semantically equivalent to Option B. Critically, Draft 9 says the approved bounded encoding for every operative V2 48-dimensional feature is not established unambiguously (Draft 9 lines 374–383). Therefore the V2 baseline is a compatibility reference, not a fully resolved implementation recipe.

### 3.2 Why bounded encoding is a blocker

V2 requires every observation coordinate to lie in `[-1, 1]`, but the current R3 feature definitions include quantities whose raw ranges can exceed that interval (for example, scaled error rates, circuit counts/depth, and slack-related quantities). An implementation must define a deterministic mapping from every raw feature to its contractual value.

The proposed Option B transform is:

\[
T(x)=\frac{x}{1+|x|}
\]

with finite inputs only. It is strictly increasing, maps finite real values into `(-1,1)`, preserves zero, and has inverse \(T^{-1}(y)=y/(1-|y|)\) for \(y\in(-1,1)\). Draft 9 specifies this transform for its proposed continuous feature subset and specifies separate categorical handling (Draft 9 lines 104–162).

However, the fact that a transform is mathematically suitable does **not** authorize applying it to the operative V2 baseline. The baseline's complete feature-by-feature bounded mapping, including categorical and pre-measurement semantics, must be specified as a V2-compatible decision or formally changed. Silently copying Option B's transform rules into the 48-dimensional path would effectively make an undocumented contract decision.

The blocker is therefore not merely “choose a scaler.” It is a reproducibility and interface question: the same raw state must map to the same 48-vector across runs, checkpoints, replay, validation, and later inference. Without a normative mapping, two implementations could both claim V2 compatibility while feeding different state distributions to the network.

### 3.3 Option A, Option B, and V2 baseline comparison

| Criterion | Option A — rejected modified 48 | Option B — proposed 55 | Unmodified V2 baseline — 48 |
|---|---|---|---|
| Contract compatibility | Superficially retains width but changes slot semantics; not genuinely compatible | Breaks V2 shape and input contract; requires formal change | Preserves V2 declared width/order/interface |
| Information available to agent | Availability is encoded by overloading or altering base features; collisions or lost meaning remain | Preserves 48 base meanings and adds seven explicit availability bits | No dedicated seven-bit availability channel |
| Missing-value handling | Ambiguous; unavailable may collide with valid numeric values or require sacrificing a feature | Explicit distinction between measured zero and unavailable | Not resolved by the shape alone; requires an approved baseline convention |
| Training stability / reproducibility | Risk of discontinuous or ambiguous feature semantics; difficult to audit | Explicit masks make pre-measurement states interpretable; 55-wide distribution still requires validation | Potentially stable only after one exact bounded mapping and missingness policy are specified |
| Replay-buffer implications | Width remains 48 but meaning changes; old/new replay is not safely interchangeable | State and next-state arrays become `float32[capacity,55]`; availability context must be represented consistently in transitions | State and next-state arrays remain `float32[capacity,48]`; no availability arrays under this contract |
| Model architecture | Input width may remain 48 but trained weights are semantically incompatible with V2 | Input layer changes from 48 to 55; new checkpoints and network metadata required | Existing V2 architecture `48 → 128 → 128 → 256` |
| Checkpoint compatibility | Not safe merely because tensor shape matches; feature meaning differs | Not compatible with 48-input checkpoints; checkpoint metadata must bind observation version/shape/encoding | Shape-compatible with V2 architecture only once feature semantics are specified |
| Testing / validation burden | High: prove no collisions and explain every overloaded feature; fundamentally difficult | High but explicit: transform, masks, zero/unavailable, replay, serialization, checkpoint and deterministic tests | High until all 48 bounded mappings and initial-state semantics are explicit; then targeted baseline tests |
| Implementation effort | Moderate coding, high conceptual and audit cost; rejected | Moderate-to-high: update state, replay, network, checkpoints, interfaces, tests and docs | Lower shape churn, but substantial specification work remains |
| Research defensibility | Weak: risks hiding missingness and altering feature semantics | Stronger scientific transparency if preregistered and evaluated fairly | Defensible only if the baseline mapping and missingness limitations are explicit and consistently applied |

### 3.4 Consequences of selecting Option B

For formal ratification of the HD-01 Option B direction, the governance change must cover the entire observation contract, not just the Gymnasium `Box`:

1. **Observation producer:** update `ddqn_state` to return 55 `float32` values, with a documented stable slot order and feature-by-feature mapping.
2. **Environment:** set `observation_space` to `Box(-1, 1, (55,), float32)` and define initial/pre-measurement semantics.
3. **Availability context:** preserve the seven availability bits as part of the observation. The availability vector must be generated from measurement provenance, not inferred from whether a numeric value happens to equal zero.
4. **Replay:** store `state` and `next_state` as `float32[capacity,55]`. The Draft 9 design also describes availability arrays as conditional on Option B; governance must decide whether those arrays are redundant audit metadata or necessary transition data. Do not silently count them twice or omit them without a reason.
5. **Network:** change the input layer from 48 to 55 while preserving the remaining proposed architecture `55 → 128 → 128 → 256`.
6. **Checkpoints:** include observation-contract version, dimension, slot schema, transform version, and availability semantics in checkpoint/config metadata. A 48-input checkpoint must not be loaded as a 55-input model or represented as compatible merely by reshaping.
7. **Compatibility:** update all relevant signatures, interface docs, contract registry, serialized replay/checkpoint formats, tests and experiment manifests. Define whether old 48-input checkpoints are retained for historical reproducibility only.
8. **Experimental protocol:** evaluate the observation change as a contract/design choice, not as an unnoticed implementation detail. Keep training/validation/test splits disjoint and do not use locked test results to select the representation.

Draft 9 explicitly makes Option B's 55-input MLP and replay availability fields conditional on formal R3-D7 ratification (Draft 9 lines 174–185, 289–294, 400–401).

### 3.5 Technical recommendation versus human decision

**Technical recommendation:** Option B is the clearer research design if the goal is to let DDQN distinguish “measurement unavailable” from “measurement observed as zero” while preserving all 48 base feature meanings. It improves observability and auditability at the cost of a deliberate contract break.

**Historical compatibility reference:** the V2 48-dimensional contract remains documented as the historical baseline. It has no seven explicit availability indicators, and no Option B semantics may be silently applied to it.

**Not recommended / not available:** Option A. It is rejected and is not an approval fallback.

No option is approved for implementation by this pack; HD-01 selects Option B only as an accepted-in-principle design direction.

## 4. R3-D11 — Reward governance decision

### 4.1 Exact V2 helper signature

V2 §14.9 defines the helper as:

```python
def ddqn_reward(
    prev: "ShotStats",
    cur: "ShotStats",
    deltas: "ResourceDelta",
    terminal: bool,
    cfg: DDQNRewardConfig,
    kind: Literal["obs", "priv"],
    oracle_gap: float | None = None,
) -> float: ...
```

Source: `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`, lines 1398–1399. Draft 9 preserves this exact signature for compatibility and restates it in §5.1 / §7 (Draft 9 lines 233–246 and 289–293).

The existence of `kind="priv"` and `oracle_gap` in the helper signature does not mean Phase 6 is authorized to use them. The proposed Phase 6 restriction, if HD-04 approves it, is:

```python
ddqn_reward(..., kind="obs", oracle_gap=None)
```

If HD-04 approves the restriction, every Phase 6 training call must pass those exact values. The Phase 6 environment, controller, and training caller must not expose a reward-mode selector or accept oracle data. A non-`None` `oracle_gap` supplied on a Phase 6 path must be rejected under that approved restriction. Draft 9 lines 38, 233–246, 289–293.

### 4.2 B-1 — Oracle-information isolation

The prohibition must apply to the full learning and model-selection pipeline, not merely to the observation vector. Oracle-derived values must not influence:

- training observations or state features;
- action selection or controller decisions;
- environment transitions or transition metadata consumed by learning;
- per-step or terminal rewards;
- replay-buffer contents or sampling priorities;
- curriculum progression;
- checkpoint selection or early stopping;
- hyperparameter, architecture, seed, or model selection;
- any feedback path that can change a later training update.

The allowed boundary is a separate post-training evaluator that compares already-frozen checkpoints against an oracle after all training, checkpoint selection, hyperparameter selection, and model/controller choices are frozen. Its output is evaluation-only. It must not feed back into training, model selection, reward shaping, or deployment/controller choices. This is the B-1 boundary in the original audit (original audit lines 20–25) and Draft 9's reward/oracle isolation sections (Draft 9 lines 38, 262–279).

### 4.3 B-2 — Exact-statevector isolation

Preserve B-2 independently of the reward decision: every inner optimization evaluation that can influence DDQN experience or subsequent parameters must use the permitted shot-based objective. Exact-statevector expectations, probabilities, diagnostics, and objective gaps may be computed only in an isolated diagnostic/evaluation path that cannot influence optimized parameters, observations, rewards, transitions, replay, checkpoint/hyperparameter selection, curriculum, or controller decisions. The original audit identifies the indirect leakage route where ideal-mode optimization changes parameters that then influence shot-based observations (original audit lines 27–32). Draft 9 keeps shot-only inner optimization and exact-diagnostic isolation (Draft 9 lines 88–92, 193–194, 401).

### 4.4 Why formal governance is required

V2 §14.9 exposes `reward: Literal["obs","priv"] = "obs"` on `AnsatzDesignEnv` and preserves `kind` / `oracle_gap` in `ddqn_reward` (V2 lines 1378–1380 and 1398–1399). V2 §15.4 explicitly mentions `R_priv` runs and a `privileged_reward` manifest field (V2 lines 1618–1625); Gate 6 includes a test expectation that privileged runs carry `privileged_reward=true` (V2 line 1898). The current R3 proposal recommends removing the Phase 6 privileged-reward training arm to satisfy the stricter B-1 scientific-validity boundary; HD-04 has not approved that recommendation.

That is a deliberate narrowing/departure from the V2 experiment and training contract. It changes what Phase 6 can train, which experiment arms exist, how manifests are interpreted, and which Gate 6 tests are valid. It cannot be accomplished solely by leaving the helper signature intact and quietly never calling the privileged mode. It requires a documented decision, explicit contract-change record, deviation entry, corresponding tests, and a human approver. Draft 9 explicitly assigns these dependencies to R3-D11 (Draft 9 lines 265–266, 368–372, 390).

### 4.5 Technical recommendation versus human decision

**Technical recommendation, pending HD-04:** approve the Phase 6 restriction to `kind="obs", oracle_gap=None`, remove the privileged-reward training arm, and keep oracle comparison only as isolated post-training evaluation. This produces a cleaner and more defensible claim about learning from deployable observables, but it is not an approved decision.

**Compatibility recommendation:** retain the exact helper signature. The restriction belongs at the Phase 6 call boundary and validation layer; do not silently rewrite the normative V2 helper signature.

**Human decision required:** approve the V2 deviation and its scientific rationale through R3-D11 governance. No approval is implied here.

## 5. Required governance artifacts and dependencies

These artifacts are prerequisites for implementation after the human decisions. The proposed ADR, CC-008, and DEV-007 records are prepared alongside this pack, but this pack does **not** approve them.

### 5.1 ADR-0005

**Purpose:** record the architecture/algorithm decision and its rationale. ADR-0005 is prepared as a proposed record by this task and remains pending formal governance acceptance.

**Scope should include:**
- the HD-01-selected Option B 55-slot order, transform, availability semantics, API changes, checkpoint/replay versioning and migration policy;
- the precise status of the V2 48-dimensional contract as a historical compatibility reference, not an active fallback;
- an explicit record that any future rejection or revision of Option B requires a new human decision and documented governance change;
- the proposed, separately pending R3-D11 reward-path restriction, without treating it as approved;
- B-1/B-2 isolation boundaries;
- rejected alternatives and rationale;
- compatibility, reproducibility, scientific-validity and validation consequences;
- explicit status, author, date, approver, and verification plan.

V2 Appendix A requires context, options, decision, consequences and verification (V2 lines 2012–2023). The ADR is marked `ACCEPTED IN PRINCIPLE / PENDING FORMAL GOVERNANCE` and must not be treated as accepted for implementation until the compatibility work and required human approval are complete.

### 5.2 `CONTRACT_CHANGES.md` — entry CC-008

**Purpose:** maintain the canonical ledger of contract changes. CC-008 is prepared as a proposed R3-D7 entry and remains pending formal approval.

**Scope should identify:**
- old and new observation shape, dtype, bounds, slot meanings and function/environment interfaces;
- network input shape and replay/checkpoint serialization changes;
- whether `ddqn_state` and `hamiltonian_features` signatures remain unchanged or are formally revised;
- exact bounded-encoding and missingness semantics;
- compatibility and migration policy for 48- versus 55-input models;
- associated tests and the ADR link.

CC-008 must explicitly document the HD-01 Option B 48→55 contract change once formal ratification is granted. The V2 48 shape remains a historical compatibility reference and is not an alternative route under HD-02. Any rejection or revision of Option B would require a new human decision and corresponding governance correction; it must not be inferred from this pending record.

R3-D11 may require a separate contract-change entry if the repository's contract ledger records behavioral/reward-path restrictions separately; do not overload CC-008 unless the governance owner explicitly decides that it covers both and the record remains unambiguous. Draft 9 describes a reward-path restriction under R3-D11 (lines 368–372).

### 5.3 `DEVIATIONS.md` entry

**Purpose:** record every departure from V2, including why it is justified and how it affects results and claims.

At minimum, the R3-D11 entry should record removal of the V2 privileged-reward training alternative, the scientific-validity rationale, affected plan sections (§6.3, §14.9, §15.4, Gate 6), implications for experiment arms/manifests/tests, linked ADR, and the human approver.

DEV-007 is the proposed record of the HD-01 Option B 48→55 departure from V2. The V2 48 shape is retained only as a historical compatibility reference, not as an active fallback. Any rejection or revision of Option B requires a new human decision and corresponding governance documentation. V2 §19.3 defines required deviation fields: ID, date, phase, plan section, deviation, reason, impact on results/claims, linked ADR, and human approver (V2 lines 1871–1877 and Appendix B lines 2025–2027).

### 5.4 Compatibility and reproducibility impact analysis

This analysis should be attached to the ADR or linked as a companion review. It must cover:

- **API/interface compatibility:** `ddqn_state`, `hamiltonian_features`, `AnsatzDesignEnv.observation_space`, replay transition schema, network constructor, checkpoint save/load, and controller/environment call sites.
- **Tensor compatibility:** 48- versus 55-input first-layer weights; prohibit silent reshape/padding/truncation.
- **Replay compatibility:** state and next-state shape, any explicit availability arrays, transition serialization, buffer capacity/memory, resume behavior.
- **Checkpoint compatibility:** schema/version metadata, exact feature order, transform identifier, dtype, observation dimension, and whether old checkpoints remain evaluation-only.
- **Determinism:** identical raw inputs and availability provenance must produce bit-identical state vectors under fixed versions/seeds; replay/resume must preserve the same learning trace within the V2 tolerance.
- **Scientific reproducibility:** training, validation, test and OOD separation; no test access during selection; no oracle/exact-statevector feedback; manifests disclose observation and reward contract versions.
- **Result comparability:** explain whether any historical 48-input run can be compared to a 55-input run and under what matched conditions. Do not pool them as if they used the same observation contract.

### 5.5 Required tests and evidence

At minimum, the governance decision must map to tests before implementation is authorized:

**Observation-contract tests**
- exact shape, dtype, bounds, slot order, and finite-value rejection;
- feature-by-feature bounded mapping with hand-computed vectors;
- deterministic mapping from raw inputs to observations;
- categorical/Boolean one-hot encodings and neutral pre-initialization state;
- explicit distinction between measured zero and unavailable for Option B;
- for 48 baseline, tests proving the approved baseline-specific missingness policy without claiming seven availability bits;
- Gymnasium observation-space containment;
- checkpoint schema rejects incompatible 48/55 input contracts.

**Replay/network/checkpoint tests**
- state and next-state storage shapes/dtypes;
- action masks, terminated/truncated flags and sampling consistency;
- memory calculation verified against actual array allocation;
- deterministic save/resume with replay and RNG state;
- model input dimension and checkpoint metadata validation.

**Reward/information-boundary tests**
- exact V2 helper signature preserved;
- if HD-04 approves the proposed restriction, Phase 6 must invoke `kind="obs", oracle_gap=None`;
- non-`None` `oracle_gap` on Phase 6 path raises a contract error;
- no environment/controller/training API exposes a reward-mode selector;
- oracle invariance: two otherwise identical environments differing only in oracle data yield identical training observations, transitions, rewards, replay content and controller decisions;
- static and runtime leak audits ensure oracle/exact-statevector data cannot flow into agent/training paths;
- exact-statevector diagnostics cannot affect inner optimization parameters or any training/model-selection artifact;
- post-training oracle evaluation is demonstrably read-only with respect to frozen model/checkpoint/hyperparameter selection.

**Protocol and Gate 6 tests**
- action-table index layout and maximum size; mask completeness for reachable states;
- reward telescoping and initialization semantics;
- hand-computed Double-DQN target, target sync, replay sampling and finite training smoke;
- deterministic curriculum and validation checkpoint selection on a fixed validation panel;
- locked test data cannot be read by training/selection;
- termination/truncation, bootstrap masks, budget exhaustion, wall-clock safety, exceptions, fallback and invalid action/circuit semantics;
- no Phase 5 regressions and cross-cutting import/RNG/qubit/memory/no-network invariants.

The exact Gate 6 acceptance matrix remains in Draft 9 §11 (lines 394–416) and V2 Gate 6 (line 1898). Any test requirement that conflicts with the human-approved decision must be reconciled through the same governance process; tests must not silently decide the contract.

## 6. Human decision register

**HD-01 is accepted in principle only. HD-02 through HD-06 remain PENDING.** “Technical recommendation” is advice only and is not final implementation approval.

| ID | Question requiring resolution | Available alternatives | Technical consequences | Required evidence before decision | Approval status |
|---|---|---|---|---|---|
| HD-01 / R3-D7 | Will the human formally ratify the already selected-in-principle Option B 55-dimensional observation contract after its complete specification and compatibility work are reviewed? | Ratify Option B after the required evidence, or issue a new explicit human decision to reject/revise it with a documented governance change. Option A is unavailable; V2 48 remains only a historical compatibility reference. | Ratification governs the 55-dimensional observation, replay, network and checkpoint contracts. A rejection/revision would require a new decision and must not silently fall back to V2 48. | Full Option B feature map; missingness semantics; compatibility/reproducibility analysis; memory/replay/checkpoint impact; test plan; ADR-0005 and proposed CC-008/DEV-007. | **ACCEPTED IN PRINCIPLE — formal ratification pending; implementation not authorized** |
| HD-02 / R3-D7 | What complete normative specification is required for the already selected-in-principle Option B contract? | Complete the Option B specification without reopening the 48-versus-55 decision; any missing field remains explicitly unresolved and blocks implementation. | The specification fixes the meaning, bounds, provenance, initialization behavior, replay representation and reproducibility of the 55-dimensional state. | (1) Exact mapping of all original positions 0–47; (2) continuous/Boolean/categorical/one-hot classification; (3) exact bounded transform for every continuous feature, currently `T(x)=x/(1+|x|)`; (4) Boolean/categorical encodings; (5) positions 48–54 mapped to original positions 31–37; (6) provenance and availability determination; (7) available-zero versus unavailable semantics; (8) initial/pre-measurement states; (9) rejection of NaN, `+∞`, `-∞`; (10) `float32`, `[-1,1]`, deterministic output requirements; (11) hand-calculated golden vectors; (12) whether replay availability metadata is necessary or redundant. | **PENDING — no human approval** |
| HD-03 / R3-D7 | Should an `init_chosen` parameter be introduced into a V2 helper/interface? | (A) No; derive it from existing state/spec or other already-contracted context. (B) Yes, only as an explicit formal signature change. | Adding the parameter changes a V2 interface and call sites. It must not be slipped into `hamiltonian_features` or `ddqn_state` under the guise of an implementation detail. | Exact V2 signature comparison; justification that existing contracted inputs cannot provide the required fact; caller/interface impact; ADR and contract-change proposal; compatibility tests. | **PENDING — no human approval** |
| HD-04 / R3-D11 | Should privileged-reward alternatives be removed from Phase 6 training? | (A) Approve removal; Phase 6 uses only `kind="obs", oracle_gap=None`, with oracle evaluation isolated post-training. (B) Retain V2 alternatives only if a separately governed, scientifically valid protocol is proposed and shown not to leak into the authorized training path. | Option A narrows V2 training behavior and changes Gate 6 expectations/manifests/experiment arms. Retaining a privileged path risks violating B-1 if it influences training or selection. | Threat-to-validity rationale; data-flow boundary; reward tests; manifest and experiment changes; ADR, contract-change and deviation records. | **PENDING — no human approval** |
| HD-05 / B-2 | Are shot-only inner optimization and exact-statevector diagnostic isolation accepted as mandatory? | (A) Accept the Draft 9 B-2 boundary. (B) Propose a different formally reviewed boundary that demonstrably prevents exact information from influencing training. | Determines whether inner parameter updates can indirectly leak ideal-mode information into subsequent DDQN experience. | Data-flow diagram; shot-estimator tests; exact-diagnostic isolation tests; audit of parameters, observations, rewards, replay and selection paths. | **PENDING — no human approval** |
| HD-06 / Gate 6 | Does the human authorize Phase 6 implementation after all design/governance prerequisites are satisfied? | (A) `PROCEED` with explicitly selected and recorded R3-D7/R3-D11 decisions. (B) `REVISE` / remain stopped pending further evidence. | Only `PROCEED` opens implementation. A documentation audit ACCEPT and HD-01 accepted in principle are not equivalent. | Final R3 document; accepted ADR; CC-008 and required reward contract record; DEVIATIONS entries; compatibility/reproducibility review; Gate 6 test matrix; explicit named human decision/date. | **PENDING — Gate 6 `PROCEED` not granted** |

### 6.1 Decision recording rule

For each row, the human decision should record:
- selected alternative and rejected alternatives;
- rationale and evidence reviewed;
- explicit approval or rejection;
- approver and date;
- linked ADR, contract-change and deviation identifiers;
- any conditions or implementation limits.

Until then, keep the R3 design decision `PENDING`. Do not infer approval from silence, an ACCEPT audit, a green documentation scan, or the existence of a draft ADR.

## 7. Gate 6 authorization checklist

Phase 6 must remain stopped until every applicable prerequisite is complete and independently verifiable.

### 7.1 Design and human governance

- [x] HD-01 recorded: Option B selected as the proposed design direction in principle, preserving the condition that formal governance and compatibility approval remain pending.
- [ ] R3-D7 formally ratified for implementation: Option B's complete 55-dimensional contract specification and compatibility work are accepted. Any rejection or revision requires a new explicit human decision and governance documentation; V2 48 remains only a historical compatibility reference.
- [ ] Option A remains rejected and is not used as a fallback.
- [ ] Any `init_chosen` parameter change is either rejected or separately approved through formal interface governance.
- [ ] R3-D11 resolved by human decision; Phase 6 reward behavior and V2 deviation are explicit.
- [ ] B-1 oracle isolation and B-2 exact-statevector isolation are retained and testable.
- [ ] R3 design document updated only through a separately authorized change, with its decision status set to `PROCEED` only by the human reviewer.
- [ ] Fresh independent audit of the final, governance-updated design reports no blocking findings.
- [ ] Explicit human `PROCEED` decision is recorded. Documentation-audit ACCEPT alone does not satisfy this item.

### 7.2 Governance records

- [ ] ADR-0005 or the next valid ADR is created, reviewed and accepted by the human.
- [ ] CC-008 accurately records the approved observation-contract outcome; any separate reward-path contract change is also recorded.
- [ ] `DEVIATIONS.md` contains every departure from V2, including R3-D11 and Option B if selected.
- [ ] Compatibility/reproducibility impact analysis is complete and linked.
- [ ] `THREATS_TO_VALIDITY.md` / relevant research validity records reflect the oracle-free training choice and observation limitation.
- [ ] Governance records agree with R3, V2 references, interfaces, tests and manifests; no unresolved contradiction remains.

### 7.3 Technical implementation readiness

- [ ] Exact observation shape, slot order, dtype, bounds, transforms, categorical values and missingness semantics are frozen.
- [ ] `hamiltonian_features` retains exact V2 signature unless separately approved otherwise.
- [ ] `ddqn_reward` retains the exact V2 helper signature. Only if HD-04 approves the proposed restriction may Phase 6 call sites be fixed to `kind="obs", oracle_gap=None`; HD-04 remains pending.
- [ ] Replay, network, checkpoint and resume schemas are versioned for the selected observation contract.
- [ ] Training/validation/test/OOD separation and fixed validation checkpoint-selection protocol are frozen.
- [ ] Oracle data and locked test data remain outside training and model-selection paths under the information-isolation requirements; exact-statevector diagnostics remain isolated under B-2; privileged-reward selection is prohibited on Phase 6 training paths only if HD-04 formally approves the proposed restriction.
- [ ] Termination/truncation, bootstrap, safety timeout, fallback and exception semantics are frozen.
- [ ] Test plan covers all Draft 9 Gate 6 assertions and the V2 cross-cutting invariants.

### 7.4 Gate execution and review

- [ ] Only after explicit human `PROCEED`, implement Phase 6 in phase order and within `AGENTS.md` scope.
- [ ] Run the authorized Gate 6 test suite; do not weaken tests to obtain a green result.
- [ ] Record measured training runtime, memory, evaluation counts and calibration assumptions; keep projections labeled as projections until measured.
- [ ] Run independent implementation audit and resolve findings.
- [ ] Obtain human Gate 6 sign-off before any subsequent phase.
- [ ] Do not start Phase 7 or later phases until their own gates and review approvals are satisfied.

## 8. Gate 6 acceptance criteria — consolidated reference

The final R3 design's Gate 6 matrix (Draft 9 §11, lines 394–416) and V2 Gate 6 (V2 line 1898) include, at minimum:

1. Canonical action-table layout for `n ∈ {6,9,12,14}`, table size ≤ 256, legal-action mask rules, and at least one legal action in every reachable state.
2. Environment determinism under identical seeds/actions.
3. State construction from shot estimates only; identical shots yield identical state; consistency with shot/binomial uncertainty.
4. Oracle-invariance: changing oracle-only information does not change training observations or `R_obs`; extend the test to transitions, replay and controller decisions.
5. Bounded-observation correctness: finite-input rejection, transform monotonicity/range/inverse where the approved contract uses that transform, categorical/Boolean/one-hot semantics, and Gymnasium containment.
6. Availability semantics: for Option B, available-zero and unavailable states are distinguishable by explicit indicators; for V2 48, test only the human-approved baseline policy and do not claim seven indicator semantics.
7. Reward telescoping and explicit first-measurement initialization semantics.
8. Double-DQN target against a hand-computed example; target-network synchronization; replay sampling and action-mask correctness.
9. Shot-only inner optimization and exact-statevector diagnostic isolation.
10. Training/validation/test/OOD split hygiene; deterministic fixed-panel checkpoint selection; no locked-test or oracle feedback.
11. Separate normal termination, truncation, budget exhaustion, wall-clock safety timeout, deployment exception, classical fallback, and invalid action/circuit behavior, including bootstrap masks and replay insertion rules.
12. 100-episode training smoke with finite losses; soft validation outcomes recorded honestly, without coercing a result threshold.
13. Checkpoint/replay resume determinism and metadata compatibility.
14. Cross-cutting constraints: no global RNG; seeded generators; qubit caps; memory ceiling; no network access in tests; no Phase 0–5 regression; no extensions E1–E3 before M2.

The exact assertions and wording must be checked against the approved final design before implementation. This summary is not a replacement for the normative test specification.

## 9. Open risks and questions for the human reviewer

- **48-dimensional historical compatibility limitation:** the V2 48-dimensional baseline has no seven explicit availability indicators and is not semantically equivalent to Option B. Do not describe neutral numeric sentinels alone as equivalent to explicit availability.
- **Transform governance:** the Option B transform is mathematically specified in the proposal, but that does not settle the V2 48 path. The baseline needs its own approved complete mapping.
- **Checkpoint comparability:** 48- and 55-input models are distinct model contracts. Comparisons must disclose the difference and must not imply checkpoint interchangeability.
- **Reward-plan mismatch:** V2's privileged-reward experiment language and Gate 6 test must be reconciled with the approved B-1 decision before code or tests are written.
- **`init_chosen` interface:** Draft 9 identifies any new parameter as an unapproved contract change. Avoid adding it unless evidence demonstrates necessity and governance approves it.
- **Audit scope:** the reported Draft 9 ACCEPT is a documentation-consistency audit. It does not independently verify source-code behavior, because Phase 6 implementation has not been authorized and the R3 audit is design-focused.
- **Historical evidence:** `PROJECT_CONTEXT.md` contains prior repository state and audit history. Those historical reports are not a fresh Git/status check and should not be presented as current runtime verification.

## 10. Final governance status

| Item | Status |
|---|---|
| Draft 9 documentation audit | **ACCEPT reported by project owner** |
| R3 design decision | **PENDING** |
| HD-01 / R3-D7 observation contract | **OPTION B ACCEPTED IN PRINCIPLE — FORMAL GOVERNANCE PENDING** |
| Historical V2 48-dimensional baseline encoding | **UNRESOLVED — compatibility/reference limitation; not the active HD-02 specification path** |
| Option A | **REJECTED** |
| Option B | **SELECTED DESIGN DIRECTION IN PRINCIPLE — NOT APPROVED FOR IMPLEMENTATION** |
| Active R3-D7 blocker | **Option B 55-dimensional specification and compatibility analysis incomplete; formal ratification pending** |
| R3-D11 privileged-reward removal | **PENDING — separate HD-04 decision required** |
| ADR-0005 / CC-008 / DEV-007 | **PREPARED AS PROPOSED RECORDS — NOT APPROVED** |
| Human Gate 6 `PROCEED` | **NOT GRANTED** |
| Phase 6 implementation | **UNAUTHORIZED — STOPPED (DESIGN ONLY)** |

**Final statement:** HD-01 records Option B as the selected design direction in principle and preserves the exact human rationale. This decision pack does not amend V2, authorize the 55-dimensional contract, approve the 48-dimensional encoding, approve removal of privileged-reward alternatives, approve an `init_chosen` signature change, or authorize Gate 6. Formal governance and compatibility approval remain pending. Gate 6 `PROCEED` has not been granted, and Phase 6 remains **STOPPED**.

---

## Source reference index

- `AGENTS.md`: lines 3–12.
- `PROJECT_CONTEXT.md`: lines 26–36 (source precedence); 120–150 (reported Phase 0–5 status and historical metrics); 159–245 (prior R3 findings and governance rules); 250–288 (phase roadmap and handoff instructions).
- `Q_RAPID_IMPLEMENTATION_PLAN_V2.md`:
  - §14.9 interfaces and exact signatures: lines 1356–1400.
  - §15.4 DDQN workflow and checkpoint selection: lines 1618–1620.
  - §15.5 checkpoint/resume metadata: lines 1622–1626.
  - §19.2 human review protocol: lines 1857–1869.
  - §19.3 ADR, deviations and contract-change records: lines 1871–1877.
  - Gate 6: line 1898.
  - ADR template: lines 2012–2023; deviation entry schema: lines 2025–2027.
- `R3_INDEPENDENT_REVIEW.md`: B-1 lines 20–25; B-2 lines 27–32; H-1/H-2/H-3 lines 36–52; M-1/M-2 lines 56–66; disposition lines 79–81.
- `R3_ddqn_adaptive_ansatz.md` (Draft 9):
  - revision/status: lines 11–14, 24–29;
  - observation and reward governance: lines 35–42, 74–82, 104–162;
  - replay/network: lines 174–185;
  - reward/oracle boundary: lines 233–279;
  - exact interface signatures: lines 289–294;
  - decision register and governance dependencies: lines 358–390;
  - Gate 6 and stopped/pending status: lines 394–423.
