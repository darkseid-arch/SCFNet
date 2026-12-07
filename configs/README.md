# Configurations

`fg_sad.json` uses seven fine-grained classes; `aircraft_binary.json` requires explicitly collapsed labels. `gpu_config.json` in the repository root keeps the same full model with batch 2/workers 0 as an unmeasured starting point. Paths resolve relative to the JSON file. Epoch count, batch size and many detailed settings are explicit implementation choices; see [implementation notes](../docs/IMPLEMENTATION.md).
