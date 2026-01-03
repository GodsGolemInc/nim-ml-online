# nim-ml-online

Online learning library with LoRA adapters, shadow evaluation, and gating.

## Overview

nim-ml-online provides infrastructure for online model updates:

- **Adapter Management** - LoRA, DoRA, Prefix, Prompt adapters
- **Shadow Evaluation** - A/B testing for model updates
- **Gating Policies** - Automated promotion/rollback decisions

## Installation

```bash
nimble install ml_online
```

## Modules

| Module | Description | Tests |
|--------|-------------|-------|
| adapter | LoRA/DoRA adapter registry and versioning | 43 |
| shadow_eval | Shadow evaluation with metrics comparison | 52 |
| gating | Policy-based promotion/rollback | 38 |

**Total: 133 tests passing**

## Usage

### Adapter Management

```nim
import ml_online

# Create adapter registry
let registry = newAdapterRegistry()

# Register a LoRA adapter
let spec = defaultLoRASpec(rank = 8, alpha = 16.0)
registry.register("my_adapter", spec)

# Update with new weights
registry.update("my_adapter", weights, version = "v2")

# Promote to active
registry.promote("my_adapter")
```

### Shadow Evaluation

```nim
# Create evaluator
let evaluator = newShadowEvaluator()

# Define metrics
let specs = @[accuracySpec(0.95), latencyP99Spec(100.0)]

# Submit evaluation
let evalSpec = newShadowEvalSpec(
  adapterId = "my_adapter",
  baselineVersion = "v1",
  candidateVersion = "v2",
  metrics = specs
)
let evalId = evaluator.submit(evalSpec)
```

### Gating Policies

```nim
# Create gating controller
let controller = newGatingController(registry, evaluator)

# Register policy
controller.registerPolicy("my_adapter", defaultProductionPolicy())

# Make decision based on metrics
let result = controller.decide("my_adapter", metrics)
case result.decision
of Promote: controller.apply("my_adapter", result)
of Rollback: controller.apply("my_adapter", result)
else: discard
```

## License

Apache-2.0
