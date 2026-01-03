# Package

version       = "0.0.3"
author        = "jasagiri"
description   = "Online learning library with LoRA adapters, shadow evaluation, and gating"
license       = "Apache-2.0"
srcDir        = "src"

# Dependencies

requires "nim >= 2.0.0"
requires "ml_core >= 0.0.4"

# Tasks
task test, "Run tests":
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_adapter.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_shadow_eval.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_gating.nim"

