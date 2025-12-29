# Package

version       = "0.0.3"
author        = "jasagiri"
description   = "Online learning library with LoRA adapters, shadow evaluation, and gating"
license       = "MIT"
srcDir        = "src"

# Dependencies

requires "nim >= 2.0.0"
requires "nimml_core >= 0.0.4"

# Tasks
task test, "Run tests":
  exec "nim c -r --path:../nim-ml-core/src tests/test_adapter.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_shadow_eval.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_gating.nim"

