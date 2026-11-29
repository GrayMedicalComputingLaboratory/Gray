# Commercial Baseline

Gray is a reusable computer-vision framework and project scaffold, not a production medical-device release.

## Current contracts

- `gray init` creates a new editable project for classification, segmentation, or detection. Project code and configuration are generated under `source/`.
- `gray train`, `validate`, `analyze`, `predict`, and `local_infer` dispatch to project-owned Python entrypoints configured as `package.module:function`.
- A self-contained YAML file defines the experiment; its filename is the `experiment_id`. Relative paths resolve from the config directory.
- `gray.experiment.artifact_dir` generates deterministic local paths. The framework does not provide remote experiment lifecycle management.
- `gray server_infer` consumes a TorchScript model, a `gray.server.v1` manifest, and an image without importing training-project code.
- Dataset schemas, model architectures, task-specific losses/metrics, augmentation, validation policy, and clinical interpretation remain project-owned.

## Before regulated deployment

Add approved data-version records, access control, audit trail, model card, software bill of materials, vulnerability scanning, protected Git/CI, production health checks, deployment rollback, monitoring, clinical evaluation, and human review controls. These controls cannot be claimed from a code template alone.