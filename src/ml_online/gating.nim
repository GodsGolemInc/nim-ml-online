## Gating Module
##
## Controls automatic promotion/rollback of adapters based on policies.

import std/[options, tables, times, strformat, strutils, math]
import adapter, shadow_eval

type
  GatingError* = object of CatchableError

  ComparisonOp* = enum
    coGt              ## Greater than
    coGe              ## Greater than or equal
    coLt              ## Less than
    coLe              ## Less than or equal
    coEq              ## Equal (within tolerance)
    coNe              ## Not equal

  GatingCondition* = object
    metric*: string
    operator*: ComparisonOp
    threshold*: float
    weight*: float            ## For weighted decision

  GatingPolicy* = object
    name*: string
    conditions*: seq[GatingCondition]
    autoPromote*: bool
    autoRollback*: bool
    cooldownDuration*: Duration
    maxPendingVersions*: int

  GatingDecision* = enum
    gdPromote       ## Promote to active
    gdReject        ## Reject candidate
    gdRollback      ## Rollback current active
    gdPending       ## Need more data
    gdManualReview  ## Requires human decision

  GatingResult* = object
    decision*: GatingDecision
    confidence*: float
    reasons*: seq[string]
    metrics*: Table[string, float]
    timestamp*: Time

  AlertType* = enum
    atPromoted      ## Adapter was promoted
    atRolledBack    ## Adapter was rolled back
    atDegradation   ## Performance degradation detected
    atManualRequired  ## Manual review required

  GatingAlert* = object
    adapterId*: string
    alertType*: AlertType
    message*: string
    timestamp*: Time

  AlertCallback* = proc(alert: GatingAlert)

  GatingController* = ref object
    adapterRegistry*: AdapterRegistry
    shadowEvaluator*: ShadowEvaluator
    policies*: Table[string, GatingPolicy]
    history*: Table[string, seq[GatingResult]]
    lastDecision*: Table[string, Time]
    alertCallbacks*: seq[AlertCallback]

# Gating Condition

proc newGatingCondition*(metric: string,
                         operator: ComparisonOp,
                         threshold: float,
                         weight: float = 1.0): GatingCondition =
  GatingCondition(
    metric: metric,
    operator: operator,
    threshold: threshold,
    weight: weight
  )

proc evaluate*(condition: GatingCondition, value: float): bool =
  ## Check if value meets the condition
  case condition.operator
  of coGt: value > condition.threshold
  of coGe: value >= condition.threshold
  of coLt: value < condition.threshold
  of coLe: value <= condition.threshold
  of coEq: abs(value - condition.threshold) < 0.0001
  of coNe: abs(value - condition.threshold) >= 0.0001

proc summary*(condition: GatingCondition): string =
  fmt"{condition.metric} {condition.operator} {condition.threshold}"

# Gating Policy

proc newGatingPolicy*(name: string,
                      conditions: seq[GatingCondition] = @[],
                      autoPromote: bool = false,
                      autoRollback: bool = true,
                      cooldownDuration: Duration = initDuration(hours = 1),
                      maxPendingVersions: int = 3): GatingPolicy =
  GatingPolicy(
    name: name,
    conditions: conditions,
    autoPromote: autoPromote,
    autoRollback: autoRollback,
    cooldownDuration: cooldownDuration,
    maxPendingVersions: maxPendingVersions
  )

proc defaultProductionPolicy*(): GatingPolicy =
  ## Conservative policy for production
  newGatingPolicy(
    name = "production",
    conditions = @[
      newGatingCondition("accuracy", coGe, 0.98),
      newGatingCondition("latency_p99", coLe, 100.0),
      newGatingCondition("error_rate", coLe, 0.01)
    ],
    autoPromote = false,  # Require manual approval
    autoRollback = true,
    cooldownDuration = initDuration(hours = 1),
    maxPendingVersions = 3
  )

proc defaultExperimentPolicy*(): GatingPolicy =
  ## Lenient policy for experimentation
  newGatingPolicy(
    name = "experiment",
    conditions = @[
      newGatingCondition("accuracy", coGe, 0.90)
    ],
    autoPromote = true,
    autoRollback = true,
    cooldownDuration = initDuration(minutes = 10),
    maxPendingVersions = 10
  )

proc defaultCanaryPolicy*(): GatingPolicy =
  ## Policy for canary deployments
  newGatingPolicy(
    name = "canary",
    conditions = @[
      newGatingCondition("accuracy", coGe, 0.95),
      newGatingCondition("error_rate", coLe, 0.02)
    ],
    autoPromote = true,
    autoRollback = true,
    cooldownDuration = initDuration(minutes = 30),
    maxPendingVersions = 5
  )

proc evaluateAll*(policy: GatingPolicy, metrics: Table[string, float]): tuple[pass: bool, failed: seq[string]] =
  ## Evaluate all conditions against metrics
  var failed: seq[string] = @[]

  for condition in policy.conditions:
    if condition.metric notin metrics:
      failed.add(fmt"Missing metric: {condition.metric}")
      continue

    if not condition.evaluate(metrics[condition.metric]):
      let value = metrics[condition.metric]
      failed.add(fmt"{condition.metric}={value} does not meet {condition.operator} {condition.threshold}")

  (failed.len == 0, failed)

proc summary*(policy: GatingPolicy): string =
  fmt"GatingPolicy[{policy.name}] conditions={policy.conditions.len} autoPromote={policy.autoPromote}"

# Gating Result

proc newGatingResult*(decision: GatingDecision,
                      confidence: float = 1.0,
                      reasons: seq[string] = @[],
                      metrics: Table[string, float] = initTable[string, float]()): GatingResult =
  GatingResult(
    decision: decision,
    confidence: confidence,
    reasons: reasons,
    metrics: metrics,
    timestamp: getTime()
  )

proc summary*(gatingResult: GatingResult): string =
  fmt"GatingResult[{gatingResult.decision}] confidence={gatingResult.confidence:.2f}"

# Gating Alert

proc newGatingAlert*(adapterId: string,
                     alertType: AlertType,
                     message: string): GatingAlert =
  GatingAlert(
    adapterId: adapterId,
    alertType: alertType,
    message: message,
    timestamp: getTime()
  )

# Gating Controller

proc newGatingController*(adapterRegistry: AdapterRegistry,
                          shadowEvaluator: ShadowEvaluator): GatingController =
  GatingController(
    adapterRegistry: adapterRegistry,
    shadowEvaluator: shadowEvaluator,
    policies: initTable[string, GatingPolicy](),
    history: initTable[string, seq[GatingResult]](),
    lastDecision: initTable[string, Time](),
    alertCallbacks: @[]
  )

proc registerPolicy*(controller: GatingController,
                     adapterId: string,
                     policy: GatingPolicy) =
  controller.policies[adapterId] = policy

proc getPolicy*(controller: GatingController,
                adapterId: string): Option[GatingPolicy] =
  if adapterId in controller.policies:
    some(controller.policies[adapterId])
  else:
    none(GatingPolicy)

proc updatePolicy*(controller: GatingController,
                   adapterId: string,
                   policy: GatingPolicy) =
  controller.policies[adapterId] = policy

proc onAlert*(controller: GatingController, callback: AlertCallback) =
  controller.alertCallbacks.add(callback)

proc emitAlert*(controller: GatingController, alert: GatingAlert) =
  for callback in controller.alertCallbacks:
    callback(alert)

proc inCooldown*(controller: GatingController, adapterId: string): bool =
  ## Check if adapter is in cooldown period
  if adapterId notin controller.lastDecision:
    return false

  if adapterId notin controller.policies:
    return false

  let lastTime = controller.lastDecision[adapterId]
  let policy = controller.policies[adapterId]
  getTime() - lastTime < policy.cooldownDuration

proc decide*(controller: GatingController,
             adapterId: string,
             metrics: Table[string, float]): GatingResult =
  ## Make gating decision based on metrics
  let policyOpt = controller.getPolicy(adapterId)
  if policyOpt.isNone:
    return newGatingResult(gdManualReview, 0.0, @["No policy registered"])

  let policy = policyOpt.get

  # Check cooldown
  if controller.inCooldown(adapterId):
    return newGatingResult(gdPending, 0.5, @["In cooldown period"], metrics)

  # Evaluate conditions
  let (passed, failed) = policy.evaluateAll(metrics)

  if passed:
    if policy.autoPromote:
      return newGatingResult(gdPromote, 1.0, @["All conditions met"], metrics)
    else:
      return newGatingResult(gdManualReview, 1.0, @["Passed but requires manual approval"], metrics)
  else:
    if policy.autoRollback:
      return newGatingResult(gdRollback, 1.0, failed, metrics)
    else:
      return newGatingResult(gdReject, 1.0, failed, metrics)

proc evaluateFromShadow*(controller: GatingController,
                         adapterId: string,
                         evalResult: ShadowEvalResult): GatingResult =
  ## Evaluate based on shadow eval result
  if evalResult.hasErrors():
    return newGatingResult(gdReject, 1.0, evalResult.errors, evalResult.metrics)

  controller.decide(adapterId, evalResult.metrics)

proc recordResult*(controller: GatingController,
                   adapterId: string,
                   gatingResult: GatingResult) =
  ## Record a gating result in history
  if adapterId notin controller.history:
    controller.history[adapterId] = @[]

  controller.history[adapterId].add(gatingResult)
  controller.lastDecision[adapterId] = getTime()

proc apply*(controller: GatingController,
            adapterId: string,
            gatingResult: GatingResult): bool =
  ## Apply gating decision (promote/rollback)
  controller.recordResult(adapterId, gatingResult)

  case gatingResult.decision
  of gdPromote:
    let entry = controller.adapterRegistry.get(adapterId)
    if entry.isSome:
      discard controller.adapterRegistry.promote(
        adapterId,
        entry.get.currentVersion.version
      )
      controller.emitAlert(newGatingAlert(
        adapterId, atPromoted,
        fmt"Promoted version {entry.get.currentVersion.version}"
      ))
      return true

  of gdRollback:
    let entry = controller.adapterRegistry.get(adapterId)
    if entry.isSome:
      let prev = entry.get.previousVersion()
      if prev.isSome:
        discard controller.adapterRegistry.rollback(
          adapterId,
          prev.get.version,
          gatingResult.reasons.join("; ")
        )
        controller.emitAlert(newGatingAlert(
          adapterId, atRolledBack,
          fmt"Rolled back to version {prev.get.version}"
        ))
        return true

  of gdManualReview:
    controller.emitAlert(newGatingAlert(
      adapterId, atManualRequired,
      "Manual review required: " & gatingResult.reasons.join("; ")
    ))

  else:
    discard

  false

proc getHistory*(controller: GatingController,
                 adapterId: string,
                 since: Option[Time] = none(Time)): seq[GatingResult] =
  if adapterId notin controller.history:
    return @[]

  let history = controller.history[adapterId]
  if since.isNone:
    return history

  result = @[]
  for r in history:
    if r.timestamp >= since.get:
      result.add(r)

proc getCurrentState*(controller: GatingController,
                      adapterId: string): tuple[active: Option[AdapterVersion], pending: seq[AdapterVersion]] =
  let entry = controller.adapterRegistry.get(adapterId)
  if entry.isNone:
    return (none(AdapterVersion), @[])

  let e = entry.get
  let active = if e.state == asActive: some(e.currentVersion) else: none(AdapterVersion)

  var pending: seq[AdapterVersion] = @[]
  for v in e.history:
    if v.version != e.currentVersion.version:
      pending.add(v)

  (active, pending)

# Summary

proc summary*(controller: GatingController): string =
  fmt"GatingController: {controller.policies.len} policies, {controller.history.len} adapters tracked"

