# Gray Architecture

Gray is a reusable computer-vision framework. It owns stable infrastructure helpers and project scaffolding; each consuming project owns its dataset schema, model, task-specific loss and metrics, transforms, and training details.

| Location | Responsibility |
| --- | --- |
| `source/gray/cli.py` | Dispatch workflow stages, initialize projects, and run independent server inference. |
| `source/gray/project_init.py` | Generate the editable task-specific project scaffold without overwriting existing paths. |
| `source/gray/core/config.py` | Load one self-contained YAML, derive `experiment_id` from its filename, and resolve paths relative to it. |
| `source/gray/experiment/artifacts.py` | Create deterministic local artifact paths by experiment and stage. |
| `source/gray/runtime/` | Validate CPU/CUDA devices and seed Python, NumPy, and PyTorch. |
| `source/gray/inference/` | Provide test-time augmentation, classification ensembles, and independent TorchScript image inference. |
| `source/gray/dicom/` | Provide stateless pydicom decoding and NumPy volume operations. Series discovery and selection remain project-owned. |
| `source/gray/nnunet/` | Integrate nnU-Net v2 execution, paths, and log reporting. |
| `source/gray/utils/logging.py` | Write Rich console and file logs with an optional generic tracker protocol. |
| `source/gray/templates/source_project/` | Supply the `gray init` project scaffold; generated code and config are under `source/`. |

## Workflow boundary

A project may declare `train`, `validate`, `analyze`, `predict`, or `local_infer` entrypoints as `package.module:function` in its YAML. Gray calls the function with the resolved config dictionary. If the function returns a dictionary, Gray writes it to `<output_root>/<experiment_id>/<stage>/summary.json`.

The config filename is the experiment identity. Configs are self-contained: Hydra `defaults` and config groups are not supported. Relative paths are resolved from the YAML's directory, not from the current working directory.

## Inference boundary

`local_infer` belongs to the project and may import project code. The generated project's `server_infer.py` is a standalone TorchScript runner. Gray's `gray server_infer` command separately loads only a TorchScript image model, a `gray.server.v1` manifest, and the input image; it does not load a training project.

## Promotion rule

Keep project-specific logic in its project. Promote a helper into Gray only after two independent projects need the same stable behavior, with tests and a documented owner.