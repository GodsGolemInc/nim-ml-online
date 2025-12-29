## Tests for gating module

import unittest
import std/[options, tables, times, strutils]
import nimml_core
import ../src/nimml_online/adapter
import ../src/nimml_online/shadow_eval
import ../src/nimml_online/gating

suite "Gating Condition":
  test "create condition":
    let cond = newGatingCondition("accuracy", coGe, 0.95)
    check cond.metric == "accuracy"
    check cond.operator == coGe
    check cond.threshold == 0.95

  test "evaluate greater than":
    let cond = newGatingCondition("accuracy", coGt, 0.95)
    check cond.evaluate(0.96)
    check not cond.evaluate(0.95)
    check not cond.evaluate(0.94)

  test "evaluate greater or equal":
    let cond = newGatingCondition("accuracy", coGe, 0.95)
    check cond.evaluate(0.96)
    check cond.evaluate(0.95)
    check not cond.evaluate(0.94)

  test "evaluate less than":
    let cond = newGatingCondition("latency", coLt, 100.0)
    check cond.evaluate(99.0)
    check not cond.evaluate(100.0)
    check not cond.evaluate(101.0)

  test "evaluate less or equal":
    let cond = newGatingCondition("latency", coLe, 100.0)
    check cond.evaluate(99.0)
    check cond.evaluate(100.0)
    check not cond.evaluate(101.0)

  test "evaluate equal":
    let cond = newGatingCondition("version", coEq, 1.0)
    check cond.evaluate(1.0)
    check cond.evaluate(1.00001)  # Within tolerance
    check not cond.evaluate(1.1)

  test "evaluate not equal":
    let cond = newGatingCondition("version", coNe, 1.0)
    check cond.evaluate(1.1)
    check cond.evaluate(0.9)
    check not cond.evaluate(1.0)

  test "condition summary":
    let cond = newGatingCondition("accuracy", coGe, 0.95)
    let s = cond.summary()
    check "accuracy" in s
    check "0.95" in s

suite "Gating Policy":
  test "create policy":
    let policy = newGatingPolicy("test")
    check policy.name == "test"
    check policy.conditions.len == 0
    check not policy.autoPromote
    check policy.autoRollback

  test "policy with conditions":
    let policy = newGatingPolicy(
      "prod",
      conditions = @[
        newGatingCondition("accuracy", coGe, 0.95),
        newGatingCondition("error_rate", coLe, 0.01)
      ]
    )
    check policy.conditions.len == 2

  test "default production policy":
    let policy = defaultProductionPolicy()
    check policy.name == "production"
    check policy.conditions.len == 3
    check not policy.autoPromote
    check policy.autoRollback

  test "default experiment policy":
    let policy = defaultExperimentPolicy()
    check policy.name == "experiment"
    check policy.autoPromote
    check policy.autoRollback

  test "default canary policy":
    let policy = defaultCanaryPolicy()
    check policy.name == "canary"
    check policy.autoPromote

  test "evaluate all - pass":
    let policy = newGatingPolicy(
      "test",
      conditions = @[
        newGatingCondition("accuracy", coGe, 0.95),
        newGatingCondition("error_rate", coLe, 0.01)
      ]
    )
    var metrics = initTable[string, float]()
    metrics["accuracy"] = 0.98
    metrics["error_rate"] = 0.005

    let (passed, failed) = policy.evaluateAll(metrics)
    check passed
    check failed.len == 0

  test "evaluate all - fail":
    let policy = newGatingPolicy(
      "test",
      conditions = @[
        newGatingCondition("accuracy", coGe, 0.95)
      ]
    )
    var metrics = initTable[string, float]()
    metrics["accuracy"] = 0.90

    let (passed, failed) = policy.evaluateAll(metrics)
    check not passed
    check failed.len == 1

  test "evaluate all - missing metric":
    let policy = newGatingPolicy(
      "test",
      conditions = @[
        newGatingCondition("accuracy", coGe, 0.95)
      ]
    )
    var metrics = initTable[string, float]()
    # No accuracy metric

    let (passed, failed) = policy.evaluateAll(metrics)
    check not passed
    check "Missing metric" in failed[0]

  test "policy summary":
    let policy = defaultProductionPolicy()
    let s = policy.summary()
    check "production" in s
    check "3" in s

suite "Gating Result":
  test "create result":
    let result = newGatingResult(gdPromote)
    check result.decision == gdPromote
    check result.confidence == 1.0

  test "result with reasons":
    let result = newGatingResult(gdReject, 0.8, @["accuracy too low"])
    check result.decision == gdReject
    check result.reasons.len == 1

  test "result summary":
    let result = newGatingResult(gdPromote, 0.95)
    let s = result.summary()
    check "Promote" in s
    check "0.95" in s

suite "Gating Alert":
  test "create alert":
    let alert = newGatingAlert("adapter1", atPromoted, "Promoted to v1.0.1")
    check alert.adapterId == "adapter1"
    check alert.alertType == atPromoted
    check "v1.0.1" in alert.message

suite "Gating Controller":
  test "create controller":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)
    check controller.policies.len == 0

  test "register policy":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultProductionPolicy())
    check controller.getPolicy("adapter1").isSome

  test "get nonexistent policy":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    check controller.getPolicy("nonexistent").isNone

  test "update policy":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultProductionPolicy())
    controller.updatePolicy("adapter1", defaultExperimentPolicy())

    let policy = controller.getPolicy("adapter1").get
    check policy.name == "experiment"

  test "decide - no policy":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    var metrics = initTable[string, float]()
    let result = controller.decide("adapter1", metrics)
    check result.decision == gdManualReview

  test "decide - promote":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultExperimentPolicy())

    var metrics = initTable[string, float]()
    metrics["accuracy"] = 0.95

    let result = controller.decide("adapter1", metrics)
    check result.decision == gdPromote

  test "decide - rollback":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultExperimentPolicy())

    var metrics = initTable[string, float]()
    metrics["accuracy"] = 0.85  # Below threshold

    let result = controller.decide("adapter1", metrics)
    check result.decision == gdRollback

  test "decide - manual review when no auto promote":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultProductionPolicy())

    var metrics = initTable[string, float]()
    metrics["accuracy"] = 0.99
    metrics["latency_p99"] = 50.0
    metrics["error_rate"] = 0.001

    let result = controller.decide("adapter1", metrics)
    check result.decision == gdManualReview  # Production policy requires manual approval

  test "evaluate from shadow":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultExperimentPolicy())

    var evalResult = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    evalResult.setMetric("accuracy", 0.95)
    evalResult.passed = true

    let result = controller.evaluateFromShadow("adapter1", evalResult)
    check result.decision == gdPromote

  test "evaluate from shadow - with errors":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.registerPolicy("adapter1", defaultExperimentPolicy())

    var evalResult = newShadowEvalResult("eval-1", "adapter1", "1.0.0")
    evalResult.addError("Evaluation failed")

    let result = controller.evaluateFromShadow("adapter1", evalResult)
    check result.decision == gdReject

  test "record result":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    let result = newGatingResult(gdPromote)
    controller.recordResult("adapter1", result)

    let history = controller.getHistory("adapter1")
    check history.len == 1

  test "get history":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    controller.recordResult("adapter1", newGatingResult(gdPromote))
    controller.recordResult("adapter1", newGatingResult(gdRollback))

    let history = controller.getHistory("adapter1")
    check history.len == 2

  test "get history - nonexistent":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    let history = controller.getHistory("nonexistent")
    check history.len == 0

  test "alert callback":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    var alertReceived = false
    controller.onAlert proc(alert: GatingAlert) =
      alertReceived = true

    controller.emitAlert(newGatingAlert("adapter1", atPromoted, "Test"))
    check alertReceived

  test "apply promote":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    var alertType: Option[AlertType] = none(AlertType)
    controller.onAlert proc(alert: GatingAlert) =
      alertType = some(alert.alertType)

    let result = newGatingResult(gdPromote)
    discard controller.apply("adapter1", result)

    let entry = registry.get("adapter1").get
    check entry.state == asActive
    check alertType.get == atPromoted

  test "apply rollback":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let w1 = newTensorRef(newShape(8, 768), dtFloat32)
    let w2 = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, w1, version = "1.0.0")
    discard registry.update("adapter1", w2, "1.0.1")
    discard registry.promote("adapter1", "1.0.1")

    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)

    var alertType: Option[AlertType] = none(AlertType)
    controller.onAlert proc(alert: GatingAlert) =
      alertType = some(alert.alertType)

    let result = newGatingResult(gdRollback, 1.0, @["accuracy too low"])
    discard controller.apply("adapter1", result)

    let entry = registry.get("adapter1").get
    check entry.currentVersion.version == "1.0.0"
    check alertType.get == atRolledBack

  test "controller summary":
    let registry = newAdapterRegistry()
    let evaluator = newShadowEvaluator(registry)
    let controller = newGatingController(registry, evaluator)
    let s = controller.summary()
    check "0 policies" in s

