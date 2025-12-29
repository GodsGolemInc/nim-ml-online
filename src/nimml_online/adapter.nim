## Adapter Module
##
## Manages LoRA and other adapter types for online learning.

import std/[options, tables, times, strformat, json]
import nimml_core

type
  AdapterError* = object of CatchableError

  AdapterKind* = enum
    akLoRA          ## Low-Rank Adaptation
    akDoRA          ## Weight-Decomposed LoRA
    akPrefix        ## Prefix tuning
    akPrompt        ## Prompt tuning
    akAdapter       ## Bottleneck adapter

  AdapterSpec* = object
    kind*: AdapterKind
    rank*: int                ## LoRA rank (r)
    alpha*: float             ## Scaling factor (alpha/r)
    dropoutRate*: float       ## Dropout rate for adapter
    targetLayers*: seq[string]  ## Layers to apply adapter

  AdapterVersion* = object
    version*: string          ## Semantic version (e.g., "1.2.3")
    adapterSpec*: AdapterSpec
    weightsRef*: TensorRef
    metadata*: Table[string, string]
    createdAt*: Time
    createdBy*: string        ## Worker/user ID

  AdapterState* = enum
    asShadow        ## Under evaluation
    asCandidate     ## Passed shadow eval
    asActive        ## Currently serving
    asRolledBack    ## Demoted
    asRetired       ## No longer used

  AdapterEntry* = object
    adapterId*: string
    baseModelRef*: TensorRef  ## Reference to base weights (frozen)
    currentVersion*: AdapterVersion
    state*: AdapterState
    history*: seq[AdapterVersion]
    promotedAt*: Option[Time]
    metrics*: Table[string, float]

  AdapterRegistry* = ref object
    adapters*: Table[string, AdapterEntry]
    maxHistorySize*: int

# Adapter Spec

proc newAdapterSpec*(kind: AdapterKind = akLoRA,
                     rank: int = 8,
                     alpha: float = 16.0,
                     dropoutRate: float = 0.0,
                     targetLayers: seq[string] = @[]): AdapterSpec =
  if rank <= 0:
    raise newException(AdapterError, "rank must be positive")
  if alpha <= 0:
    raise newException(AdapterError, "alpha must be positive")
  if dropoutRate < 0 or dropoutRate >= 1:
    raise newException(AdapterError, "dropoutRate must be in [0, 1)")

  AdapterSpec(
    kind: kind,
    rank: rank,
    alpha: alpha,
    dropoutRate: dropoutRate,
    targetLayers: targetLayers
  )

proc scalingFactor*(spec: AdapterSpec): float =
  ## Compute LoRA scaling factor (alpha / rank)
  spec.alpha / spec.rank.float

proc defaultLoRASpec*(rank: int = 8): AdapterSpec =
  ## Create default LoRA spec
  newAdapterSpec(akLoRA, rank = rank, alpha = rank.float * 2)

proc defaultDoRASpec*(rank: int = 8): AdapterSpec =
  ## Create default DoRA spec
  newAdapterSpec(akDoRA, rank = rank, alpha = rank.float * 2)

proc toJson*(spec: AdapterSpec): JsonNode =
  result = newJObject()
  result["kind"] = newJString($spec.kind)
  result["rank"] = newJInt(spec.rank)
  result["alpha"] = newJFloat(spec.alpha)
  result["dropout_rate"] = newJFloat(spec.dropoutRate)
  var layers = newJArray()
  for l in spec.targetLayers:
    layers.add(newJString(l))
  result["target_layers"] = layers

# Adapter Version

proc newAdapterVersion*(version: string,
                        spec: AdapterSpec,
                        weightsRef: TensorRef,
                        createdBy: string = "system",
                        metadata: Table[string, string] = initTable[string, string]()): AdapterVersion =
  AdapterVersion(
    version: version,
    adapterSpec: spec,
    weightsRef: weightsRef,
    metadata: metadata,
    createdAt: getTime(),
    createdBy: createdBy
  )

proc age*(version: AdapterVersion): Duration =
  ## Time since version was created
  getTime() - version.createdAt

proc toJson*(version: AdapterVersion): JsonNode =
  result = newJObject()
  result["version"] = newJString(version.version)
  result["spec"] = version.adapterSpec.toJson()
  result["created_at"] = newJInt(version.createdAt.toUnix())
  result["created_by"] = newJString(version.createdBy)
  var meta = newJObject()
  for k, v in version.metadata:
    meta[k] = newJString(v)
  result["metadata"] = meta

# Adapter Entry

proc newAdapterEntry*(adapterId: string,
                      baseModelRef: TensorRef,
                      initialVersion: AdapterVersion): AdapterEntry =
  AdapterEntry(
    adapterId: adapterId,
    baseModelRef: baseModelRef,
    currentVersion: initialVersion,
    state: asShadow,
    history: @[initialVersion],
    promotedAt: none(Time),
    metrics: initTable[string, float]()
  )

proc isActive*(entry: AdapterEntry): bool =
  entry.state == asActive

proc canPromote*(entry: AdapterEntry): bool =
  entry.state in {asShadow, asCandidate}

proc canRollback*(entry: AdapterEntry): bool =
  entry.state == asActive and entry.history.len > 1

proc getVersion*(entry: AdapterEntry, version: string): Option[AdapterVersion] =
  ## Find a version in history
  for v in entry.history:
    if v.version == version:
      return some(v)
  none(AdapterVersion)

proc previousVersion*(entry: AdapterEntry): Option[AdapterVersion] =
  ## Get the version before current
  if entry.history.len < 2:
    return none(AdapterVersion)

  # Find current version index and return previous
  for i, v in entry.history:
    if v.version == entry.currentVersion.version and i > 0:
      return some(entry.history[i - 1])
  none(AdapterVersion)

proc setMetric*(entry: var AdapterEntry, name: string, value: float) =
  entry.metrics[name] = value

proc getMetric*(entry: AdapterEntry, name: string): Option[float] =
  if name in entry.metrics:
    some(entry.metrics[name])
  else:
    none(float)

# Adapter Registry

proc newAdapterRegistry*(maxHistorySize: int = 10): AdapterRegistry =
  AdapterRegistry(
    adapters: initTable[string, AdapterEntry](),
    maxHistorySize: maxHistorySize
  )

proc register*(registry: AdapterRegistry,
               adapterId: string,
               baseModelRef: TensorRef,
               spec: AdapterSpec,
               initialWeightsRef: TensorRef,
               version: string = "0.0.1",
               createdBy: string = "system"): AdapterEntry =
  ## Register a new adapter
  if adapterId in registry.adapters:
    raise newException(AdapterError, fmt"Adapter {adapterId} already exists")

  let initialVersion = newAdapterVersion(version, spec, initialWeightsRef, createdBy)
  let entry = newAdapterEntry(adapterId, baseModelRef, initialVersion)
  registry.adapters[adapterId] = entry
  entry

proc get*(registry: AdapterRegistry, adapterId: string): Option[AdapterEntry] =
  if adapterId in registry.adapters:
    some(registry.adapters[adapterId])
  else:
    none(AdapterEntry)

proc update*(registry: AdapterRegistry,
             adapterId: string,
             newWeightsRef: TensorRef,
             version: string,
             createdBy: string = "system",
             metadata: Table[string, string] = initTable[string, string]()): AdapterVersion =
  ## Update adapter with new weights
  if adapterId notin registry.adapters:
    raise newException(AdapterError, fmt"Adapter {adapterId} not found")

  var entry = registry.adapters[adapterId]

  # Check version doesn't already exist
  for v in entry.history:
    if v.version == version:
      raise newException(AdapterError, fmt"Version {version} already exists")

  let newVersion = newAdapterVersion(
    version,
    entry.currentVersion.adapterSpec,
    newWeightsRef,
    createdBy,
    metadata
  )

  entry.history.add(newVersion)
  entry.currentVersion = newVersion
  entry.state = asShadow  # New version starts as shadow

  # Trim history if needed
  while entry.history.len > registry.maxHistorySize:
    entry.history.delete(0)

  registry.adapters[adapterId] = entry
  newVersion

proc promote*(registry: AdapterRegistry,
              adapterId: string,
              version: string,
              promotedBy: string = "system"): bool =
  ## Promote adapter version to active state
  if adapterId notin registry.adapters:
    raise newException(AdapterError, fmt"Adapter {adapterId} not found")

  var entry = registry.adapters[adapterId]

  # Find the version
  var foundVersion: Option[AdapterVersion] = none(AdapterVersion)
  for v in entry.history:
    if v.version == version:
      foundVersion = some(v)
      break

  if foundVersion.isNone:
    raise newException(AdapterError, fmt"Version {version} not found")

  entry.currentVersion = foundVersion.get
  entry.state = asActive
  entry.promotedAt = some(getTime())

  registry.adapters[adapterId] = entry
  true

proc rollback*(registry: AdapterRegistry,
               adapterId: string,
               toVersion: string,
               reason: string = ""): bool =
  ## Rollback to a previous version
  if adapterId notin registry.adapters:
    raise newException(AdapterError, fmt"Adapter {adapterId} not found")

  var entry = registry.adapters[adapterId]

  # Find the version
  var foundVersion: Option[AdapterVersion] = none(AdapterVersion)
  for v in entry.history:
    if v.version == toVersion:
      foundVersion = some(v)
      break

  if foundVersion.isNone:
    raise newException(AdapterError, fmt"Version {toVersion} not found")

  entry.currentVersion = foundVersion.get
  entry.state = asRolledBack

  registry.adapters[adapterId] = entry
  true

proc retire*(registry: AdapterRegistry, adapterId: string) =
  ## Mark adapter as retired
  if adapterId notin registry.adapters:
    raise newException(AdapterError, fmt"Adapter {adapterId} not found")

  var entry = registry.adapters[adapterId]
  entry.state = asRetired
  registry.adapters[adapterId] = entry

proc setState*(registry: AdapterRegistry, adapterId: string, state: AdapterState) =
  ## Set adapter state
  if adapterId notin registry.adapters:
    raise newException(AdapterError, fmt"Adapter {adapterId} not found")

  var entry = registry.adapters[adapterId]
  entry.state = state
  registry.adapters[adapterId] = entry

proc getActive*(registry: AdapterRegistry, adapterId: string): Option[AdapterVersion] =
  ## Get the active version of an adapter
  let entry = registry.get(adapterId)
  if entry.isSome and entry.get.state == asActive:
    some(entry.get.currentVersion)
  else:
    none(AdapterVersion)

proc getHistory*(registry: AdapterRegistry, adapterId: string): seq[AdapterVersion] =
  ## Get version history
  let entry = registry.get(adapterId)
  if entry.isSome:
    entry.get.history
  else:
    @[]

proc listAdapters*(registry: AdapterRegistry): seq[AdapterEntry] =
  ## List all adapters
  result = @[]
  for entry in registry.adapters.values:
    result.add(entry)

proc listActive*(registry: AdapterRegistry): seq[AdapterEntry] =
  ## List all active adapters
  result = @[]
  for entry in registry.adapters.values:
    if entry.state == asActive:
      result.add(entry)

proc count*(registry: AdapterRegistry): int =
  registry.adapters.len

proc countActive*(registry: AdapterRegistry): int =
  var count = 0
  for entry in registry.adapters.values:
    if entry.state == asActive:
      count += 1
  count

# LoRA weight utilities

proc computeLoRAOutputShape*(inputDim, outputDim, rank: int): tuple[aShape, bShape: Shape] =
  ## Compute shapes for LoRA A and B matrices
  ## W = W0 + BA where A: (r, input), B: (output, r)
  (newShape(rank, inputDim), newShape(outputDim, rank))

proc estimateLoRAParams*(inputDim, outputDim, rank: int): int =
  ## Estimate number of parameters for a single LoRA layer
  rank * inputDim + outputDim * rank

proc estimateTotalParams*(spec: AdapterSpec, layerDims: seq[tuple[input, output: int]]): int =
  ## Estimate total parameters for adapter across all target layers
  result = 0
  for dims in layerDims:
    result += estimateLoRAParams(dims.input, dims.output, spec.rank)

proc compressionRatio*(originalParams, loraParams: int): float =
  ## Compute compression ratio (how much smaller is LoRA)
  if loraParams == 0:
    return 0.0
  originalParams.float / loraParams.float

# Summary

proc summary*(spec: AdapterSpec): string =
  fmt"AdapterSpec[{spec.kind}] rank={spec.rank} alpha={spec.alpha} layers={spec.targetLayers.len}"

proc summary*(version: AdapterVersion): string =
  fmt"AdapterVersion[{version.version}] by={version.createdBy}"

proc summary*(entry: AdapterEntry): string =
  fmt"AdapterEntry[{entry.adapterId}] state={entry.state} version={entry.currentVersion.version} history={entry.history.len}"

proc summary*(registry: AdapterRegistry): string =
  fmt"AdapterRegistry: {registry.count()} adapters, {registry.countActive()} active"

