# Extending Gray

Keep task-specific implementation in its project until two independent projects share the same stable behavior.

## Project workflows

Use `gray init <path> --task <classification|segmentation|detection>` for a starter layout. Implement dataset, model, loss, metric, and transform functions under the generated `source/` tree. Workflow entrypoints use `package.module:function` strings in a self-contained YAML; Gray passes them the resolved configuration dictionary.

## Shared framework APIs

The reusable APIs currently cover config loading and path resolution, local artifact paths, deterministic seeding and device validation, test-time augmentation, classification ensembles, DICOM processing, optional nnU-Net v2 execution, generic logging, and standalone TorchScript server inference. A new API should have focused tests, docs, and a single clear module owner.

## Project-owned policies

Do not put dataset-specific CSV formats, patient-level splitting, task-specific losses/metrics, augmentation, clinical thresholds, DICOM Series selection, or deployment policy in Gray Core. Keep those in the project or a dedicated plugin.