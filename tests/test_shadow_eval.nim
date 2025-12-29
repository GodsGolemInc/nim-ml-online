## Tests for shadow evaluation module

import unittest
import std/[options, tables, strutils, json, math]
import nimml_core
import ../src/nimml_online/adapter
import ../src/nimml_online/shadow_eval

suite "Metric Spec":
  test "create metric spec":
    let spec = newMetricSpec("accuracy")
    check spec.name == "accuracy"
    check spec.aggregation == agMean
    check spec.threshold.isNone
    check spec.higherIsBetter

  test "metric spec with threshold":
    let spec = newMetricSpec("accuracy", agMean, some(0.95), higherIsBetter = true)
    check spec.threshold.get == 0.95

  test "accuracy spec factory":
    let spec = accuracySpec(0.98)
    check spec.name == "accuracy"
    check spec.threshold.get == 0.98
    check spec.higherIsBetter

  test "latency spec factory":
    let spec = latencyP99Spec(100.0)
    check spec.name == "latency_p99"
    check spec.aggregation == agP99
    check not spec.higherIsBetter

  test "error rate spec factory":
    let spec = errorRateSpec(0.01)
    check spec.name == "error_rate"
    check not spec.higherIsBetter

  test "loss spec factory":
    let spec = lossSpec(0.5)
    check spec.name == "loss"
    check not spec.higherIsBetter

  test "meets threshold - higher is better":
    let spec = accuracySpec(0.95)
    check spec.meetsThreshold(0.96)
    check spec.meetsThreshold(0.95)
    check not spec.meetsThreshold(0.94)

  test "meets threshold - lower is better":
    let spec = errorRateSpec(0.01)
    check spec.meetsThreshold(0.005)
    check spec.meetsThreshold(0.01)
    check not spec.meetsThreshold(0.02)

  test "meets threshold - no threshold":
    let spec = newMetricSpec("custom")
    check spec.meetsThreshold(0.0)
    check spec.meetsThreshold(100.0)

  test "metric spec summary":
    let spec = accuracySpec(0.95)
    let s = spec.summary()
    check "accuracy" in s

suite "Shadow Eval Spec":
  test "create eval spec":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    check spec.adapterId == "adapter1"
    check spec.candidateVersion == "1.0.0"
    check spec.sampleSize == 1000

  test "eval spec with baseline":
    let spec = newShadowEvalSpec("adapter1", "1.1.0", some("1.0.0"))
    check spec.hasBaseline()
    check spec.baselineVersion.get == "1.0.0"

  test "eval spec unique ids":
    let spec1 = newShadowEvalSpec("adapter1", "1.0.0")
    let spec2 = newShadowEvalSpec("adapter1", "1.0.0")
    check spec1.evalId != spec2.evalId

  test "invalid sample size":
    expect(ShadowEvalError):
      discard newShadowEvalSpec("adapter1", "1.0.0", sampleSize = 0)

  test "eval spec summary":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    let s = spec.summary()
    check "adapter1" in s
    check "1.0.0" in s

suite "Metric Comparison":
  test "create comparison without baseline":
    let comp = newMetricComparison(0.95)
    check comp.candidate == 0.95
    check comp.baseline.isNone
    check comp.delta.isNone

  test "create comparison with baseline":
    let comp = newMetricComparison(0.95, some(0.90))
    check comp.candidate == 0.95
    check comp.baseline.get == 0.90
    check abs(comp.delta.get - 0.05) < 0.0001

  test "percent change":
    let comp = newMetricComparison(0.95, some(0.90))
    check comp.percentChange.isSome
    let pct = comp.percentChange.get
    check pct > 5.0 and pct < 6.0  # ~5.56%

  test "is improvement - higher is better":
    let comp1 = newMetricComparison(0.95, some(0.90))
    let comp2 = newMetricComparison(0.85, some(0.90))
    check comp1.isImprovement(higherIsBetter = true)
    check not comp2.isImprovement(higherIsBetter = true)

  test "is improvement - lower is better":
    let comp1 = newMetricComparison(0.05, some(0.10))
    let comp2 = newMetricComparison(0.15, some(0.10))
    check comp1.isImprovement(higherIsBetter = false)
    check not comp2.isImprovement(higherIsBetter = false)

suite "Shadow Eval Result":
  test "create result":
    let result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    check result.evalId == "eval-1"
    check not result.passed

  test "set metrics":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.setMetric("accuracy", 0.95)
    result.setMetric("loss", 0.1)
    check result.metrics["accuracy"] == 0.95
    check result.metrics["loss"] == 0.1

  test "set baseline metrics":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    var baseline = initTable[string, float]()
    baseline["accuracy"] = 0.90
    result.setBaselineMetrics(baseline)
    check result.baselineMetrics.isSome

  test "add error":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.addError("Test failed")
    check result.hasErrors()
    check not result.passed

  test "compare metrics":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.setMetric("accuracy", 0.96)

    let specs = @[accuracySpec(0.95)]
    result.compare(specs)

    check result.passed
    check "accuracy" in result.comparison

  test "compare fails threshold":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.setMetric("accuracy", 0.90)

    let specs = @[accuracySpec(0.95)]
    result.compare(specs)

    check not result.passed
    check result.errors.len > 0

  test "compare missing metric":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    # No metrics set

    let specs = @[accuracySpec(0.95)]
    result.compare(specs)

    check not result.passed

  test "meets all thresholds":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.setMetric("accuracy", 0.96)
    result.setMetric("error_rate", 0.005)

    let specs = @[accuracySpec(0.95), errorRateSpec(0.01)]
    check result.meetsAllThresholds(specs)

  test "result to json":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.setMetric("accuracy", 0.95)
    result.passed = true
    result.sampleCount = 1000

    let j = result.toJson()
    check j["eval_id"].getStr() == "eval-1"
    check j["passed"].getBool()
    check j["sample_count"].getInt() == 1000

  test "generate report":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.setMetric("accuracy", 0.95)
    result.passed = true
    result.sampleCount = 1000

    let report = result.generateReport()
    check "eval-1" in report
    check "PASSED" in report
    check "accuracy" in report

  test "result summary":
    var result = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    result.passed = true
    let s = result.summary()
    check "PASSED" in s

suite "Shadow Eval Entry":
  test "create entry":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    let entry = newShadowEvalEntry(spec)
    check entry.status == esPending
    check entry.result.isNone

  test "start entry":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    var entry = newShadowEvalEntry(spec)
    entry.start()
    check entry.status == esRunning
    check entry.startedAt.isSome

  test "complete entry":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    var entry = newShadowEvalEntry(spec)
    entry.start()

    var result = newShadowEvalResult(spec.evalId, "adapter1", "1.0.0")
    result.passed = true
    entry.complete(result)

    check entry.status == esCompleted
    check entry.result.isSome
    check entry.completedAt.isSome

  test "fail entry":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    var entry = newShadowEvalEntry(spec)
    entry.start()
    entry.fail("Connection timeout")

    check entry.status == esFailed
    check entry.result.isSome
    check entry.result.get.hasErrors()

  test "cancel entry":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    var entry = newShadowEvalEntry(spec)
    entry.start()
    entry.cancel()
    check entry.status == esCancelled

  test "is complete":
    let spec = newShadowEvalSpec("adapter1", "1.0.0")
    var entry = newShadowEvalEntry(spec)
    check not entry.isComplete()
    entry.start()
    check not entry.isComplete()
    entry.cancel()
    check entry.isComplete()

suite "Shadow Evaluator":
  test "create evaluator":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    check evaluator.count() == 0

  test "submit evaluation":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("adapter1", "0.0.1")
    let evalId = evaluator.submit(evalSpec)

    check evalId.len > 0
    check evaluator.count() == 1

  test "submit evaluation - adapter not found":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("nonexistent", "0.0.1")

    expect(ShadowEvalError):
      discard evaluator.submit(evalSpec)

  test "get entry":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("adapter1", "0.0.1")
    let evalId = evaluator.submit(evalSpec)

    check evaluator.getEntry(evalId).isSome
    check evaluator.getEntry("nonexistent").isNone

  test "start evaluation":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("adapter1", "0.0.1")
    let evalId = evaluator.submit(evalSpec)

    check evaluator.startEval(evalId)
    let entry = evaluator.getEntry(evalId).get
    check entry.status == esRunning

  test "complete evaluation":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("adapter1", "0.0.1")
    let evalId = evaluator.submit(evalSpec)
    discard evaluator.startEval(evalId)

    var result = newShadowEvalResult(evalId, "adapter1", "0.0.1")
    result.passed = true
    check evaluator.completeEval(evalId, result)

    let entry = evaluator.getEntry(evalId).get
    check entry.status == esCompleted

  test "fail evaluation":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("adapter1", "0.0.1")
    let evalId = evaluator.submit(evalSpec)

    check evaluator.failEval(evalId, "Test failure")
    let entry = evaluator.getEntry(evalId).get
    check entry.status == esFailed

  test "cancel evaluation":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let evalSpec = newShadowEvalSpec("adapter1", "0.0.1")
    let evalId = evaluator.submit(evalSpec)
    discard evaluator.startEval(evalId)

    check evaluator.cancelEval(evalId)
    let entry = evaluator.getEntry(evalId).get
    check entry.status == esCancelled

  test "list pending":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    discard evaluator.submit(newShadowEvalSpec("adapter1", "0.0.1"))
    discard evaluator.submit(newShadowEvalSpec("adapter1", "0.0.2"))

    check evaluator.listPending().len == 2

  test "evaluator summary":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let s = evaluator.summary()
    check "0 evaluations" in s

suite "Aggregation":
  test "aggregate mean":
    let values = @[1.0, 2.0, 3.0, 4.0, 5.0]
    check aggregate(values, agMean) == 3.0

  test "aggregate max":
    let values = @[1.0, 5.0, 3.0, 2.0, 4.0]
    check aggregate(values, agMax) == 5.0

  test "aggregate min":
    let values = @[3.0, 1.0, 4.0, 2.0, 5.0]
    check aggregate(values, agMin) == 1.0

  test "aggregate sum":
    let values = @[1.0, 2.0, 3.0]
    check aggregate(values, agSum) == 6.0

  test "aggregate p50":
    let values = @[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    let p50 = aggregate(values, agP50)
    check p50 >= 5.0 and p50 <= 6.0

  test "aggregate p99":
    let values = @[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    let p99 = aggregate(values, agP99)
    check p99 >= 9.0

  test "aggregate empty":
    let values: seq[float] = @[]
    check aggregate(values, agMean) == 0.0

