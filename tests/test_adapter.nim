## Tests for adapter module

import unittest
import std/[options, tables, times, strutils, json]
import nimml_core
import ../src/nimml_online/adapter

suite "Adapter Spec":
  test "create default LoRA spec":
    let spec = newAdapterSpec()
    check spec.kind == akLoRA
    check spec.rank == 8
    check spec.alpha == 16.0
    check spec.dropoutRate == 0.0

  test "create custom spec":
    let spec = newAdapterSpec(
      kind = akDoRA,
      rank = 16,
      alpha = 32.0,
      dropoutRate = 0.1,
      targetLayers = @["layer1", "layer2"]
    )
    check spec.kind == akDoRA
    check spec.rank == 16
    check spec.targetLayers.len == 2

  test "invalid rank":
    expect(AdapterError):
      discard newAdapterSpec(rank = 0)

  test "invalid alpha":
    expect(AdapterError):
      discard newAdapterSpec(alpha = 0.0)

  test "invalid dropout":
    expect(AdapterError):
      discard newAdapterSpec(dropoutRate = 1.0)

  test "scaling factor":
    let spec = newAdapterSpec(rank = 8, alpha = 16.0)
    check spec.scalingFactor() == 2.0

  test "default LoRA spec factory":
    let spec = defaultLoRASpec(rank = 4)
    check spec.kind == akLoRA
    check spec.rank == 4
    check spec.alpha == 8.0  # rank * 2

  test "default DoRA spec factory":
    let spec = defaultDoRASpec(rank = 16)
    check spec.kind == akDoRA
    check spec.rank == 16

  test "spec to json":
    let spec = newAdapterSpec(targetLayers = @["q_proj", "v_proj"])
    let j = spec.toJson()
    check j["kind"].getStr() == "akLoRA"
    check j["rank"].getInt() == 8
    check j["target_layers"].len == 2

  test "spec summary":
    let spec = newAdapterSpec()
    let s = spec.summary()
    check "LoRA" in s
    check "8" in s

suite "Adapter Version":
  test "create version":
    let spec = defaultLoRASpec()
    let weights = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weights, "user1")
    check version.version == "1.0.0"
    check version.createdBy == "user1"

  test "version with metadata":
    let spec = defaultLoRASpec()
    let weights = newTensorRef(newShape(8, 768), dtFloat32)
    var meta = initTable[string, string]()
    meta["dataset"] = "train-v2"
    let version = newAdapterVersion("1.0.0", spec, weights, "user1", meta)
    check version.metadata["dataset"] == "train-v2"

  test "version age":
    let spec = defaultLoRASpec()
    let weights = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weights)
    let age = version.age()
    check age.inSeconds >= 0

  test "version to json":
    let spec = defaultLoRASpec()
    let weights = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weights, "user1")
    let j = version.toJson()
    check j["version"].getStr() == "1.0.0"
    check j["created_by"].getStr() == "user1"

  test "version summary":
    let spec = defaultLoRASpec()
    let weights = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weights)
    let s = version.summary()
    check "1.0.0" in s

suite "Adapter Entry":
  test "create entry":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weightsRef)
    let entry = newAdapterEntry("my-adapter", baseRef, version)
    check entry.adapterId == "my-adapter"
    check entry.state == asShadow
    check entry.history.len == 1

  test "is active":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weightsRef)
    var entry = newAdapterEntry("my-adapter", baseRef, version)
    check not entry.isActive()
    entry.state = asActive
    check entry.isActive()

  test "can promote":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weightsRef)
    var entry = newAdapterEntry("my-adapter", baseRef, version)
    check entry.canPromote()  # Shadow can promote
    entry.state = asCandidate
    check entry.canPromote()  # Candidate can promote
    entry.state = asActive
    check not entry.canPromote()  # Active cannot promote

  test "can rollback":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let v1 = newAdapterVersion("1.0.0", spec, weightsRef)
    var entry = newAdapterEntry("my-adapter", baseRef, v1)
    check not entry.canRollback()  # Only one version, can't rollback

  test "get version":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weightsRef)
    let entry = newAdapterEntry("my-adapter", baseRef, version)
    check entry.getVersion("1.0.0").isSome
    check entry.getVersion("2.0.0").isNone

  test "set and get metric":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weightsRef)
    var entry = newAdapterEntry("my-adapter", baseRef, version)
    entry.setMetric("accuracy", 0.95)
    check entry.getMetric("accuracy").get == 0.95
    check entry.getMetric("loss").isNone

  test "entry summary":
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let version = newAdapterVersion("1.0.0", spec, weightsRef)
    let entry = newAdapterEntry("my-adapter", baseRef, version)
    let s = entry.summary()
    check "my-adapter" in s
    check "Shadow" in s

suite "Adapter Registry":
  test "create registry":
    let registry = newAdapterRegistry()
    check registry.count() == 0

  test "register adapter":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    let entry = registry.register("adapter1", baseRef, spec, weightsRef)
    check entry.adapterId == "adapter1"
    check registry.count() == 1

  test "register duplicate":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    expect(AdapterError):
      discard registry.register("adapter1", baseRef, spec, weightsRef)

  test "get adapter":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    check registry.get("adapter1").isSome
    check registry.get("nonexistent").isNone

  test "update adapter":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    let newWeights = newTensorRef(newShape(8, 768), dtFloat32)
    let newVersion = registry.update("adapter1", newWeights, "1.0.1")
    check newVersion.version == "1.0.1"

    let entry = registry.get("adapter1").get
    check entry.history.len == 2
    check entry.currentVersion.version == "1.0.1"

  test "update nonexistent":
    let registry = newAdapterRegistry()
    let weights = newTensorRef(newShape(8, 768), dtFloat32)
    expect(AdapterError):
      discard registry.update("nonexistent", weights, "1.0.0")

  test "update duplicate version":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef, version = "1.0.0")
    expect(AdapterError):
      discard registry.update("adapter1", weightsRef, "1.0.0")  # Same version

  test "promote adapter":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    check registry.promote("adapter1", "0.0.1")

    let entry = registry.get("adapter1").get
    check entry.state == asActive
    check entry.promotedAt.isSome

  test "promote nonexistent version":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    expect(AdapterError):
      discard registry.promote("adapter1", "9.9.9")

  test "rollback adapter":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let w1 = newTensorRef(newShape(8, 768), dtFloat32)
    let w2 = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, w1, version = "1.0.0")
    discard registry.update("adapter1", w2, "1.0.1")
    discard registry.promote("adapter1", "1.0.1")

    check registry.rollback("adapter1", "1.0.0")
    let entry = registry.get("adapter1").get
    check entry.currentVersion.version == "1.0.0"
    check entry.state == asRolledBack

  test "retire adapter":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    registry.retire("adapter1")

    let entry = registry.get("adapter1").get
    check entry.state == asRetired

  test "get active":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)

    check registry.getActive("adapter1").isNone  # Not active yet
    discard registry.promote("adapter1", "0.0.1")
    check registry.getActive("adapter1").isSome

  test "get history":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let w1 = newTensorRef(newShape(8, 768), dtFloat32)
    let w2 = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, w1)
    discard registry.update("adapter1", w2, "1.0.1")

    let history = registry.getHistory("adapter1")
    check history.len == 2

  test "list adapters":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    discard registry.register("adapter2", baseRef, spec, weightsRef)

    check registry.listAdapters().len == 2

  test "list active":
    let registry = newAdapterRegistry()
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let weightsRef = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, weightsRef)
    discard registry.register("adapter2", baseRef, spec, weightsRef)
    discard registry.promote("adapter1", "0.0.1")

    check registry.listActive().len == 1
    check registry.countActive() == 1

  test "history limit":
    let registry = newAdapterRegistry(maxHistorySize = 3)
    let spec = defaultLoRASpec()
    let baseRef = newTensorRef(newShape(768, 768), dtFloat32)
    let w = newTensorRef(newShape(8, 768), dtFloat32)
    discard registry.register("adapter1", baseRef, spec, w, version = "1.0.0")
    discard registry.update("adapter1", w, "1.0.1")
    discard registry.update("adapter1", w, "1.0.2")
    discard registry.update("adapter1", w, "1.0.3")
    discard registry.update("adapter1", w, "1.0.4")

    let history = registry.getHistory("adapter1")
    check history.len == 3  # Limited to maxHistorySize

  test "registry summary":
    let registry = newAdapterRegistry()
    let s = registry.summary()
    check "0 adapters" in s

suite "LoRA Utilities":
  test "compute LoRA output shape":
    let (aShape, bShape) = computeLoRAOutputShape(768, 768, 8)
    check aShape.dims == @[8, 768]
    check bShape.dims == @[768, 8]

  test "estimate LoRA params":
    let params = estimateLoRAParams(768, 768, 8)
    # A: 8 * 768 = 6144, B: 768 * 8 = 6144, total = 12288
    check params == 12288

  test "estimate total params":
    let spec = defaultLoRASpec(rank = 8)
    let layers = @[(768, 768), (768, 3072), (3072, 768)]
    let total = estimateTotalParams(spec, layers)
    check total > 0

  test "compression ratio":
    let original = 768 * 768  # ~589K
    let lora = estimateLoRAParams(768, 768, 8)  # ~12K
    let ratio = compressionRatio(original, lora)
    check ratio > 40.0  # LoRA is ~48x smaller

