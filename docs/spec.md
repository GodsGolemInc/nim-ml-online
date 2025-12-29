# nim-ml-online Specification

## Overview

Online Learning（リアルタイム学習）を提供する。
LoRA/Adapter更新方式、Shadow Evaluation、Gatingを実装。

---

## Module Structure

```
nim-ml-online/
├── src/
│   ├── nimml_online.nim         # エントリポイント
│   └── nimml_online/
│       ├── adapter.nim          # LoRA adapter管理
│       ├── shadow_eval.nim      # Shadow evaluation
│       └── gating.nim           # Gating policy
└── nimml_online.nimble
```

---

## 1. Adapter Module (`nimml_online/adapter.nim`)

### Purpose

Adapterの管理（登録、バージョン管理、昇格、ロールバック）。

### Types

```nim
type
  AdapterKind* = enum
    akLoRA          # Low-Rank Adaptation
    akDoRA          # Weight-Decomposed LoRA
    akPrefix        # Prefix tuning
    akPrompt        # Prompt tuning
    akAdapter       # Bottleneck adapter

  AdapterSpec* = object
    kind*: AdapterKind
    rank*: int                # LoRA rank
    alpha*: float             # Scaling factor
    dropoutRate*: float
    targetLayers*: seq[string]

  AdapterVersion* = object
    version*: string          # Semantic version (e.g., "1.2.3")
    adapterSpec*: AdapterSpec
    weightsRef*: TensorRef
    metadata*: Table[string, string]
    createdAt*: Time
    createdBy*: string        # Worker/user ID

  AdapterState* = enum
    asShadow        # Under evaluation
    asCandidate     # Passed shadow eval
    asActive        # Currently serving
    asRolledBack    # Demoted
    asRetired       # No longer used

  AdapterEntry* = object
    adapterId*: string
    baseModelRef*: TensorRef  # Reference to base weights (frozen)
    currentVersion*: AdapterVersion
    state*: AdapterState
    history*: seq[AdapterVersion]
    promotedAt*: Option[Time]
    metrics*: Table[string, float]

  AdapterRegistry* = ref object
    space*: TupleSpace
    tensorStore*: TensorStore
    adapters*: Table[string, AdapterEntry]
```

### Tuple Patterns

```
# Adapter登録
(AdapterRegister, adapter_id: string, base_model_ref: string,
 spec_json: string, weights_ref: string, version: string)

# Adapter状態変更
(AdapterStateChange, adapter_id: string, version: string,
 from_state: string, to_state: string, reason: string, timestamp: int64)

# Adapter昇格
(AdapterPromote, adapter_id: string, version: string,
 promoted_by: string, timestamp: int64)

# Adapterロールバック
(AdapterRollback, adapter_id: string, from_version: string,
 to_version: string, reason: string, timestamp: int64)
```

### API

```nim
proc newAdapterRegistry*(space: TupleSpace,
                         tensorStore: TensorStore): AdapterRegistry

# Registration
proc register*(ar: AdapterRegistry, adapterId: string,
               baseModelRef: TensorRef, spec: AdapterSpec,
               initialWeights: TensorData): Future[AdapterEntry]

proc update*(ar: AdapterRegistry, adapterId: string,
             newWeights: TensorData, version: string,
             metadata: Table[string, string] = initTable()): Future[AdapterVersion]

# State management
proc promote*(ar: AdapterRegistry, adapterId: string,
              version: string, promotedBy: string): Future[bool]
  ## Promote adapter to active state.

proc rollback*(ar: AdapterRegistry, adapterId: string,
               toVersion: string, reason: string): Future[bool]
  ## Rollback to previous version.

proc retire*(ar: AdapterRegistry, adapterId: string): Future[void]
  ## Mark adapter as retired.

# Queries
proc get*(ar: AdapterRegistry, adapterId: string): Future[Option[AdapterEntry]]
proc getActive*(ar: AdapterRegistry, adapterId: string): Future[Option[AdapterVersion]]
proc getHistory*(ar: AdapterRegistry, adapterId: string): Future[seq[AdapterVersion]]
proc listAdapters*(ar: AdapterRegistry): Future[seq[AdapterEntry]]

# Loading
proc loadForInference*(ar: AdapterRegistry, adapterId: string,
                       executor: Executor): Future[Module]
  ## Load base + active adapter for inference.

proc loadForTraining*(ar: AdapterRegistry, adapterId: string,
                      executor: Executor): Future[Module]
  ## Load base (frozen) + adapter (trainable).
```

---

## 2. Shadow Evaluation Module (`nimml_online/shadow_eval.nim`)

### Purpose

新しいAdapterを本番適用前にShadow環境で評価する。

### Types

```nim
type
  ShadowEvalSpec* = object
    evalId*: string
    adapterId*: string
    candidateVersion*: string
    baselineVersion*: Option[string]  # Compare against baseline
    evalDataRef*: TensorRef
    metricsSpec*: seq[MetricSpec]
    sampleSize*: int
    timeout*: Duration

  MetricSpec* = object
    name*: string             # e.g., "accuracy", "latency_p99"
    aggregation*: Aggregation
    threshold*: Option[float]
    higherIsBetter*: bool

  Aggregation* = enum
    agMean, agMax, agMin, agP50, agP95, agP99

  ShadowEvalResult* = object
    evalId*: string
    adapterId*: string
    candidateVersion*: string
    passed*: bool
    metrics*: Table[string, float]
    baselineMetrics*: Option[Table[string, float]]
    comparison*: Table[string, MetricComparison]
    duration*: Duration
    sampleCount*: int
    errors*: seq[string]

  MetricComparison* = object
    candidate*: float
    baseline*: Option[float]
    delta*: Option[float]
    percentChange*: Option[float]
    meetsThreshold*: bool

  ShadowEvaluator* = ref object
    space*: TupleSpace
    adapterRegistry*: AdapterRegistry
    executor*: Executor
    activeEvals*: Table[string, ShadowEvalSpec]
```

### Tuple Patterns

```
# Shadow評価リクエスト
(ShadowEvalRequest, eval_id: string, adapter_id: string,
 candidate_version: string, baseline_version: string,
 eval_data_ref: string, metrics_json: string)

# Shadow評価結果
(ShadowEvalResult, eval_id: string, adapter_id: string,
 passed: bool, metrics_json: string, errors_json: string)
```

### API

```nim
proc newShadowEvaluator*(space: TupleSpace,
                         adapterRegistry: AdapterRegistry,
                         executor: Executor): ShadowEvaluator

# Evaluation
proc evaluate*(se: ShadowEvaluator, spec: ShadowEvalSpec): Future[ShadowEvalResult]
  ## Run shadow evaluation.

proc evaluateAsync*(se: ShadowEvaluator, spec: ShadowEvalSpec): string
  ## Start async evaluation, return eval_id.

proc getResult*(se: ShadowEvaluator, evalId: string): Future[Option[ShadowEvalResult]]
  ## Get evaluation result.

proc cancel*(se: ShadowEvaluator, evalId: string): Future[bool]
  ## Cancel running evaluation.

# Comparison
proc compare*(se: ShadowEvaluator, candidate, baseline: Table[string, float],
              specs: seq[MetricSpec]): Table[string, MetricComparison]
  ## Compare metrics against baseline.

proc meetsAllThresholds*(result: ShadowEvalResult,
                         specs: seq[MetricSpec]): bool
  ## Check if all thresholds are met.

# Reporting
proc generateReport*(result: ShadowEvalResult): string
  ## Human-readable evaluation report.
```

---

## 3. Gating Module (`nimml_online/gating.nim`)

### Purpose

Adapterの自動昇格/ロールバックを制御するGating Policy。

### Types

```nim
type
  GatingPolicy* = object
    name*: string
    conditions*: seq[GatingCondition]
    autoPromote*: bool
    autoRollback*: bool
    cooldownDuration*: Duration
    maxPendingVersions*: int

  GatingCondition* = object
    metric*: string
    operator*: ComparisonOp
    threshold*: float
    weight*: float            # For weighted decision

  ComparisonOp* = enum
    coGt,                     # Greater than
    coGe,                     # Greater than or equal
    coLt,                     # Less than
    coLe,                     # Less than or equal
    coEq,                     # Equal
    coNe                      # Not equal

  GatingDecision* = enum
    gdPromote       # Promote to active
    gdReject        # Reject candidate
    gdRollback      # Rollback current active
    gdPending       # Need more data
    gdManualReview  # Requires human decision

  GatingResult* = object
    decision*: GatingDecision
    confidence*: float
    reasons*: seq[string]
    metrics*: Table[string, float]
    timestamp*: Time

  GatingController* = ref object
    space*: TupleSpace
    adapterRegistry*: AdapterRegistry
    shadowEvaluator*: ShadowEvaluator
    policies*: Table[string, GatingPolicy]
    history*: seq[GatingResult]
    lastDecision*: Table[string, Time]
```

### API

```nim
proc newGatingController*(space: TupleSpace,
                          adapterRegistry: AdapterRegistry,
                          shadowEvaluator: ShadowEvaluator): GatingController

# Policy management
proc registerPolicy*(gc: GatingController, adapterId: string,
                     policy: GatingPolicy): void

proc getPolicy*(gc: GatingController, adapterId: string): Option[GatingPolicy]

proc updatePolicy*(gc: GatingController, adapterId: string,
                   policy: GatingPolicy): void

# Gating decision
proc evaluate*(gc: GatingController, adapterId: string,
               evalResult: ShadowEvalResult): GatingResult
  ## Evaluate based on shadow eval result.

proc decide*(gc: GatingController, adapterId: string,
             metrics: Table[string, float]): GatingResult
  ## Make gating decision based on metrics.

proc apply*(gc: GatingController, result: GatingResult,
            adapterId: string): Future[bool]
  ## Apply gating decision (promote/rollback).

# Auto-gating
proc startAutoGating*(gc: GatingController, adapterId: string): Future[void]
  ## Start automatic gating loop.

proc stopAutoGating*(gc: GatingController, adapterId: string): void

# Monitoring
proc getHistory*(gc: GatingController, adapterId: string,
                 since: Time): seq[GatingResult]

proc getCurrentState*(gc: GatingController,
                      adapterId: string): tuple[active: AdapterVersion,
                                                 pending: seq[AdapterVersion]]

# Alerts
type
  GatingAlert* = object
    adapterId*: string
    alertType*: AlertType
    message*: string
    timestamp*: Time

  AlertType* = enum
    atPromoted, atRolledBack, atDegradation, atManualRequired

proc onAlert*(gc: GatingController,
              callback: proc(alert: GatingAlert)): void
```

### Default Policies

```nim
proc defaultProductionPolicy*(): GatingPolicy =
  ## Conservative policy for production.
  GatingPolicy(
    name: "production",
    conditions: @[
      GatingCondition(metric: "accuracy", operator: coGe, threshold: 0.98),
      GatingCondition(metric: "latency_p99", operator: coLe, threshold: 100.0),
      GatingCondition(metric: "error_rate", operator: coLe, threshold: 0.01)
    ],
    autoPromote: false,      # Require manual approval
    autoRollback: true,      # Auto rollback on degradation
    cooldownDuration: initDuration(hours = 1),
    maxPendingVersions: 3
  )

proc defaultExperimentPolicy*(): GatingPolicy =
  ## Lenient policy for experimentation.
  GatingPolicy(
    name: "experiment",
    conditions: @[
      GatingCondition(metric: "accuracy", operator: coGe, threshold: 0.90)
    ],
    autoPromote: true,
    autoRollback: true,
    cooldownDuration: initDuration(minutes = 10),
    maxPendingVersions: 10
  )
```

---

## Dependencies

```nim
# nimml_online.nimble
requires "nim >= 2.0.0"
requires "nimml_core >= 0.1.0"
requires "nimml_nn >= 0.1.0"
requires "nimml_dist >= 0.1.0"
```

---

## Usage Example

```nim
import nimml_online
import nimml_nn
import nimml_runtime

# Initialize
let adapterRegistry = newAdapterRegistry(space, tensorStore)
let shadowEval = newShadowEvaluator(space, adapterRegistry, executor)
let gating = newGatingController(space, adapterRegistry, shadowEval)

# Register adapter
let loraSpec = AdapterSpec(
  kind: akLoRA,
  rank: 8,
  alpha: 16.0,
  targetLayers: @["attention.q_proj", "attention.v_proj"]
)
let entry = await adapterRegistry.register(
  "my-lora-adapter",
  baseModelRef,
  loraSpec,
  initialWeights
)

# Register gating policy
gating.registerPolicy("my-lora-adapter", defaultProductionPolicy())

# Training loop produces new adapter version
let newWeights = trainAdapter(...)
let newVersion = await adapterRegistry.update(
  "my-lora-adapter",
  newWeights,
  "1.1.0",
  {"trained_on": "dataset-v2"}.toTable
)

# Shadow evaluation
let evalSpec = ShadowEvalSpec(
  evalId: "eval-" & $genOid(),
  adapterId: "my-lora-adapter",
  candidateVersion: "1.1.0",
  baselineVersion: some("1.0.0"),
  evalDataRef: evalDataRef,
  metricsSpec: @[
    MetricSpec(name: "accuracy", aggregation: agMean,
               threshold: some(0.98), higherIsBetter: true),
    MetricSpec(name: "latency_p99", aggregation: agP99,
               threshold: some(100.0), higherIsBetter: false)
  ],
  sampleSize: 1000
)

let evalResult = await shadowEval.evaluate(evalSpec)

# Gating decision
let gatingResult = gating.evaluate("my-lora-adapter", evalResult)
case gatingResult.decision
of gdPromote:
  discard await gating.apply(gatingResult, "my-lora-adapter")
  echo "Adapter promoted to active!"
of gdReject:
  echo "Adapter rejected: ", gatingResult.reasons
of gdRollback:
  echo "Rolling back to previous version"
  discard await gating.apply(gatingResult, "my-lora-adapter")
of gdManualReview:
  echo "Manual review required"
of gdPending:
  echo "Need more evaluation data"

# Auto-gating (optional)
asyncCheck gating.startAutoGating("my-lora-adapter")

# Alert handling
gating.onAlert proc(alert: GatingAlert) =
  case alert.alertType
  of atRolledBack:
    echo "ALERT: Adapter rolled back - ", alert.message
  of atDegradation:
    echo "WARNING: Performance degradation detected"
  else:
    discard
```
