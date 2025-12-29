## Shadow Evaluation Module
##
## Evaluates new adapters in shadow mode before promotion.

import std/[options, tables, times, strformat, json, math, strutils, algorithm]
import nimml_core
import adapter

type
  ShadowEvalError* = object of CatchableError

  Aggregation* = enum
    agMean          ## Mean value
    agMax           ## Maximum value
    agMin           ## Minimum value
    agP50           ## 50th percentile
    agP95           ## 95th percentile
    agP99           ## 99th percentile
    agSum           ## Sum of values

  MetricSpec* = object
    name*: string             ## e.g., "accuracy", "latency_p99"
    aggregation*: Aggregation
    threshold*: Option[float]
    higherIsBetter*: bool

  ShadowEvalSpec* = object
    evalId*: string
    adapterId*: string
    candidateVersion*: string
    baselineVersion*: Option[string]
    sampleSize*: int
    timeout*: Duration
    metricsSpec*: seq[MetricSpec]

  MetricComparison* = object
    candidate*: float
    baseline*: Option[float]
    delta*: Option[float]
    percentChange*: Option[float]
    meetsThreshold*: bool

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
    timestamp*: Time

  EvalStatus* = enum
    esPending       ## Evaluation pending
    esRunning       ## Evaluation in progress
    esCompleted     ## Evaluation completed
    esFailed        ## Evaluation failed
    esCancelled     ## Evaluation cancelled

  ShadowEvalEntry* = object
    spec*: ShadowEvalSpec
    status*: EvalStatus
    result*: Option[ShadowEvalResult]
    startedAt*: Option[Time]
    completedAt*: Option[Time]

  ShadowEvaluator* = ref object
    evaluations*: Table[string, ShadowEvalEntry]
    adapterRegistry*: AdapterRegistry

# Metric Spec

proc newMetricSpec*(name: string,
                    aggregation: Aggregation = agMean,
                    threshold: Option[float] = none(float),
                    higherIsBetter: bool = true): MetricSpec =
  MetricSpec(
    name: name,
    aggregation: aggregation,
    threshold: threshold,
    higherIsBetter: higherIsBetter
  )

proc accuracySpec*(threshold: float = 0.95): MetricSpec =
  newMetricSpec("accuracy", agMean, some(threshold), higherIsBetter = true)

proc latencyP99Spec*(threshold: float = 100.0): MetricSpec =
  newMetricSpec("latency_p99", agP99, some(threshold), higherIsBetter = false)

proc errorRateSpec*(threshold: float = 0.01): MetricSpec =
  newMetricSpec("error_rate", agMean, some(threshold), higherIsBetter = false)

proc lossSpec*(threshold: float = 0.5): MetricSpec =
  newMetricSpec("loss", agMean, some(threshold), higherIsBetter = false)

proc meetsThreshold*(spec: MetricSpec, value: float): bool =
  ## Check if value meets the threshold
  if spec.threshold.isNone:
    return true

  let thresh = spec.threshold.get
  if spec.higherIsBetter:
    value >= thresh
  else:
    value <= thresh

# Shadow Eval Spec

var evalIdCounter {.global.} = 0

proc generateEvalId(): string =
  inc evalIdCounter
  "eval-" & $evalIdCounter

proc newShadowEvalSpec*(adapterId: string,
                        candidateVersion: string,
                        baselineVersion: Option[string] = none(string),
                        sampleSize: int = 1000,
                        timeout: Duration = initDuration(minutes = 10),
                        metricsSpec: seq[MetricSpec] = @[]): ShadowEvalSpec =
  if sampleSize <= 0:
    raise newException(ShadowEvalError, "sampleSize must be positive")

  ShadowEvalSpec(
    evalId: generateEvalId(),
    adapterId: adapterId,
    candidateVersion: candidateVersion,
    baselineVersion: baselineVersion,
    sampleSize: sampleSize,
    timeout: timeout,
    metricsSpec: metricsSpec
  )

proc hasBaseline*(spec: ShadowEvalSpec): bool =
  spec.baselineVersion.isSome

# Metric Comparison

proc newMetricComparison*(candidate: float,
                          baseline: Option[float] = none(float),
                          meetsThreshold: bool = true): MetricComparison =
  result = MetricComparison(
    candidate: candidate,
    baseline: baseline,
    delta: none(float),
    percentChange: none(float),
    meetsThreshold: meetsThreshold
  )

  if baseline.isSome:
    let base = baseline.get
    result.delta = some(candidate - base)
    if base != 0:
      result.percentChange = some((candidate - base) / abs(base) * 100)

proc isImprovement*(comp: MetricComparison, higherIsBetter: bool): bool =
  ## Check if candidate is an improvement over baseline
  if comp.delta.isNone:
    return true  # No baseline, any value is acceptable

  let delta = comp.delta.get
  if higherIsBetter:
    delta >= 0
  else:
    delta <= 0

# Shadow Eval Result

proc newShadowEvalResult*(evalId: string,
                          adapterId: string,
                          candidateVersion: string): ShadowEvalResult =
  ShadowEvalResult(
    evalId: evalId,
    adapterId: adapterId,
    candidateVersion: candidateVersion,
    passed: false,
    metrics: initTable[string, float](),
    baselineMetrics: none(Table[string, float]),
    comparison: initTable[string, MetricComparison](),
    duration: initDuration(),
    sampleCount: 0,
    errors: @[],
    timestamp: getTime()
  )

proc setMetric*(result: var ShadowEvalResult, name: string, value: float) =
  result.metrics[name] = value

proc setBaselineMetrics*(result: var ShadowEvalResult,
                         metrics: Table[string, float]) =
  result.baselineMetrics = some(metrics)

proc addError*(evalResult: var ShadowEvalResult, error: string) =
  evalResult.errors.add(error)
  evalResult.passed = false

proc hasErrors*(evalResult: ShadowEvalResult): bool =
  evalResult.errors.len > 0

proc compare*(evalResult: var ShadowEvalResult, specs: seq[MetricSpec]) =
  ## Compare metrics against thresholds and baseline
  evalResult.passed = true

  for spec in specs:
    if spec.name notin evalResult.metrics:
      evalResult.addError(fmt"Missing metric: {spec.name}")
      continue

    let candidate = evalResult.metrics[spec.name]
    let baseline = if evalResult.baselineMetrics.isSome and
                      spec.name in evalResult.baselineMetrics.get:
      some(evalResult.baselineMetrics.get[spec.name])
    else:
      none(float)

    let meetsThresh = spec.meetsThreshold(candidate)
    let comp = newMetricComparison(candidate, baseline, meetsThresh)
    evalResult.comparison[spec.name] = comp

    if not meetsThresh:
      evalResult.passed = false
      evalResult.addError(fmt"{spec.name} ({candidate}) does not meet threshold")

proc meetsAllThresholds*(evalResult: ShadowEvalResult,
                         specs: seq[MetricSpec]): bool =
  ## Check if all thresholds are met
  for spec in specs:
    if spec.name notin evalResult.metrics:
      return false
    if not spec.meetsThreshold(evalResult.metrics[spec.name]):
      return false
  true

proc toJson*(evalResult: ShadowEvalResult): JsonNode =
  var j = newJObject()
  j["eval_id"] = newJString(evalResult.evalId)
  j["adapter_id"] = newJString(evalResult.adapterId)
  j["candidate_version"] = newJString(evalResult.candidateVersion)
  j["passed"] = newJBool(evalResult.passed)
  j["sample_count"] = newJInt(evalResult.sampleCount)
  j["duration_ms"] = newJInt(evalResult.duration.inMilliseconds)

  var metricsJson = newJObject()
  for k, v in evalResult.metrics:
    metricsJson[k] = newJFloat(v)
  j["metrics"] = metricsJson

  var errorsJson = newJArray()
  for e in evalResult.errors:
    errorsJson.add(newJString(e))
  j["errors"] = errorsJson

  j

proc generateReport*(evalResult: ShadowEvalResult): string =
  ## Generate human-readable evaluation report
  let status = if evalResult.passed: "PASSED" else: "FAILED"
  var lines: seq[string] = @[]
  lines.add(fmt"Shadow Evaluation Report")
  lines.add(fmt"========================")
  lines.add(fmt"Eval ID: {evalResult.evalId}")
  lines.add(fmt"Adapter: {evalResult.adapterId}")
  lines.add(fmt"Candidate Version: {evalResult.candidateVersion}")
  lines.add(fmt"Status: {status}")
  lines.add(fmt"Samples: {evalResult.sampleCount}")
  lines.add(fmt"Duration: {evalResult.duration.inMilliseconds}ms")
  lines.add("")

  lines.add("Metrics:")
  for name, value in evalResult.metrics:
    var line = fmt"  {name}: {value:.4f}"
    if name in evalResult.comparison:
      let comp = evalResult.comparison[name]
      if comp.delta.isSome:
        line &= fmt" (delta: {comp.delta.get:+.4f})"
      if not comp.meetsThreshold:
        line &= " [FAIL]"
    lines.add(line)

  if evalResult.errors.len > 0:
    lines.add("")
    lines.add("Errors:")
    for err in evalResult.errors:
      lines.add(fmt"  - {err}")

  lines.join("\n")

# Shadow Eval Entry

proc newShadowEvalEntry*(spec: ShadowEvalSpec): ShadowEvalEntry =
  ShadowEvalEntry(
    spec: spec,
    status: esPending,
    result: none(ShadowEvalResult),
    startedAt: none(Time),
    completedAt: none(Time)
  )

proc start*(entry: var ShadowEvalEntry) =
  entry.status = esRunning
  entry.startedAt = some(getTime())

proc complete*(entry: var ShadowEvalEntry, evalResult: ShadowEvalResult) =
  entry.status = esCompleted
  entry.result = some(evalResult)
  entry.completedAt = some(getTime())

proc fail*(entry: var ShadowEvalEntry, reason: string) =
  entry.status = esFailed
  var failResult = newShadowEvalResult(entry.spec.evalId,
                                        entry.spec.adapterId,
                                        entry.spec.candidateVersion)
  failResult.addError(reason)
  entry.result = some(failResult)
  entry.completedAt = some(getTime())

proc cancel*(entry: var ShadowEvalEntry) =
  entry.status = esCancelled
  entry.completedAt = some(getTime())

proc duration*(entry: ShadowEvalEntry): Option[Duration] =
  if entry.startedAt.isSome and entry.completedAt.isSome:
    some(entry.completedAt.get - entry.startedAt.get)
  elif entry.startedAt.isSome:
    some(getTime() - entry.startedAt.get)
  else:
    none(Duration)

proc isComplete*(entry: ShadowEvalEntry): bool =
  entry.status in {esCompleted, esFailed, esCancelled}

# Shadow Evaluator

proc newShadowEvaluator*(adapterRegistry: AdapterRegistry): ShadowEvaluator =
  ShadowEvaluator(
    evaluations: initTable[string, ShadowEvalEntry](),
    adapterRegistry: adapterRegistry
  )

proc submit*(evaluator: ShadowEvaluator, spec: ShadowEvalSpec): string =
  ## Submit a new evaluation
  # Verify adapter exists
  if evaluator.adapterRegistry.get(spec.adapterId).isNone:
    raise newException(ShadowEvalError, fmt"Adapter {spec.adapterId} not found")

  let entry = newShadowEvalEntry(spec)
  evaluator.evaluations[spec.evalId] = entry
  spec.evalId

proc getEntry*(evaluator: ShadowEvaluator, evalId: string): Option[ShadowEvalEntry] =
  if evalId in evaluator.evaluations:
    some(evaluator.evaluations[evalId])
  else:
    none(ShadowEvalEntry)

proc getResult*(evaluator: ShadowEvaluator, evalId: string): Option[ShadowEvalResult] =
  let entry = evaluator.getEntry(evalId)
  if entry.isSome:
    entry.get.result
  else:
    none(ShadowEvalResult)

proc startEval*(evaluator: ShadowEvaluator, evalId: string): bool =
  if evalId notin evaluator.evaluations:
    return false

  var entry = evaluator.evaluations[evalId]
  if entry.status != esPending:
    return false

  entry.start()
  evaluator.evaluations[evalId] = entry
  true

proc completeEval*(evaluator: ShadowEvaluator, evalId: string,
                   evalResult: ShadowEvalResult): bool =
  if evalId notin evaluator.evaluations:
    return false

  var entry = evaluator.evaluations[evalId]
  entry.complete(evalResult)
  evaluator.evaluations[evalId] = entry
  true

proc failEval*(evaluator: ShadowEvaluator, evalId: string, reason: string): bool =
  if evalId notin evaluator.evaluations:
    return false

  var entry = evaluator.evaluations[evalId]
  entry.fail(reason)
  evaluator.evaluations[evalId] = entry
  true

proc cancelEval*(evaluator: ShadowEvaluator, evalId: string): bool =
  if evalId notin evaluator.evaluations:
    return false

  var entry = evaluator.evaluations[evalId]
  if entry.isComplete():
    return false

  entry.cancel()
  evaluator.evaluations[evalId] = entry
  true

proc listPending*(evaluator: ShadowEvaluator): seq[ShadowEvalEntry] =
  result = @[]
  for entry in evaluator.evaluations.values:
    if entry.status == esPending:
      result.add(entry)

proc listRunning*(evaluator: ShadowEvaluator): seq[ShadowEvalEntry] =
  result = @[]
  for entry in evaluator.evaluations.values:
    if entry.status == esRunning:
      result.add(entry)

proc listCompleted*(evaluator: ShadowEvaluator): seq[ShadowEvalEntry] =
  result = @[]
  for entry in evaluator.evaluations.values:
    if entry.isComplete():
      result.add(entry)

proc count*(evaluator: ShadowEvaluator): int =
  evaluator.evaluations.len

# Aggregation utilities

proc aggregate*(values: seq[float], agg: Aggregation): float =
  ## Aggregate a sequence of values
  if values.len == 0:
    return 0.0

  case agg
  of agMean:
    var total = 0.0
    for v in values:
      total += v
    total / values.len.float
  of agMax:
    var maxVal = values[0]
    for v in values:
      if v > maxVal:
        maxVal = v
    maxVal
  of agMin:
    var minVal = values[0]
    for v in values:
      if v < minVal:
        minVal = v
    minVal
  of agSum:
    var total = 0.0
    for v in values:
      total += v
    total
  of agP50, agP95, agP99:
    var sorted = values
    sorted.sort()
    let idx = case agg
      of agP50: (values.len.float * 0.50).int
      of agP95: (values.len.float * 0.95).int
      of agP99: (values.len.float * 0.99).int
      else: 0
    sorted[min(idx, sorted.len - 1)]

# Summary

proc summary*(spec: MetricSpec): string =
  let threshStr = if spec.threshold.isSome: fmt" threshold={spec.threshold.get}" else: ""
  fmt"MetricSpec[{spec.name}] agg={spec.aggregation}{threshStr}"

proc summary*(spec: ShadowEvalSpec): string =
  fmt"ShadowEvalSpec[{spec.evalId}] adapter={spec.adapterId} version={spec.candidateVersion}"

proc summary*(evalResult: ShadowEvalResult): string =
  let status = if evalResult.passed: "PASSED" else: "FAILED"
  fmt"ShadowEvalResult[{evalResult.evalId}] {status} metrics={evalResult.metrics.len}"

proc summary*(evaluator: ShadowEvaluator): string =
  fmt"ShadowEvaluator: {evaluator.count()} evaluations"

