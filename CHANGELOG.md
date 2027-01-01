# Changelog

## [0.2.0] - 2027-01-01

### Added
- Offline inspection of local model config.json metadata.
- Architecture allowlist reporting, model dimensions, declared quantization and local weight-file inventory.
- CLI `layeragent inspect PATH` and inspection safety/error tests.

### Limitations
- No model weights are loaded and no network access is performed.
- Weight-file sizes are not treated as per-layer weight measurements.
- Architecture metadata support does not imply inference or layer-offload support.

## [0.1.0] - 2027-01-01

### Added
- Single-agent foundation and validated execution configuration.
- Model profile metadata and memory estimation.
- Sequential, prefetch and adaptive execution-plan selection.
- CLI plan preview and unit tests.

### Not included yet
- Real inference backends, agent tools, MCP, persistent sessions or hardware benchmarks.
