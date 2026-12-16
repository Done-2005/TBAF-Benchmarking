# Model behavior: interface only

This directory contains an interface for a **separate downstream model-behaviour
workstream**. It contains no training loop, no inference code, no calibration
code and no evaluation implementation. `model_behavior.run()` always raises
`ModelBehaviorNotAuthorized`.

## Why this exists

Tokenizer-intrinsic metrics (fertility, OOV, round-trip, latency, memory,
robustness) answer questions about the tokenizer itself. They do not answer
questions about downstream model quality. The two must never be combined into
one score, one table of "results", or one winner declaration.

## Required independent inputs

A future authorized study must provide its own:

- `study_id` and independent configuration file validated against
  `MODEL_BEHAVIOR_CONFIG_SCHEMA.json`;
- explicit authorization (`training_authorized`, authorizer, reference,
  training status);
- dataset identity (`dataset_id`, manifest path and SHA-256);
- model identity (architecture, parameter count, tokenizer arm ID and the
  tokenizer identity SHA-256 it consumes);
- training configuration with at least **three seeds**;
- evaluation tasks, metrics and splits;
- an evidence directory separate from tokenizer-intrinsic evidence.

## Hard stops

- `load_model_behavior_config()` rejects configurations with fewer than three
  seeds and any configuration that fails schema validation.
- `assert_execution_authorized()` raises even when a configuration claims
  authorization, because no execution implementation exists in TBAF.
- `run()` always raises.

## Status

`execution_status()` reports `INTERFACE_ONLY`, `training_executed: false`,
`inference_executed: false`, `results: null`. TBAF makes no model-behaviour
claim and reports model behaviour as **NOT MEASURED**.
