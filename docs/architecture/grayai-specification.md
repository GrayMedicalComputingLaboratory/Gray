# GrayAI Architecture Specification

**Status** · Proposed for approval · 2026-12-16 · Phase 0 only

**Distribution and import** · `grayai` · **Brand** · GrayAI

**Principle** · Independent Components, Unified Ecosystem.

GrayAI supplies reusable engineering components for PyTorch projects. A user can adopt early stopping, a sampler, or a profiler independently. The application owns the model, task definitions, scores, control flow, configuration and process lifecycle. No GrayAI base class, configuration file, registry, runner or global session is required.

## 1. Decisions for review

| Decision | Recommendation | Practical consequence |
| --- | --- | --- |
| Package identity | One distribution with twelve public domains under `src/grayai` | Install only the dependencies needed for selected capabilities. Keep the existing Gray distribution distinct. |
| Ownership | Pass values, tensor mappings and small callables across boundaries | No hidden model lifecycle, task dispatch, event bus or training state. |
| Interoperability | Standard PyTorch objects, explicit schemas and small consumer-defined protocols | Users can replace one dependency without adopting the rest of GrayAI. |
| Dependencies | Standard library and PyTorch as the base, optional providers loaded at first use | No forced CUDA build, vision stack, tracker or distributed framework. |
| Compatibility | Version Python APIs and persisted data separately | A file remains interpretable when its producing component moves. |
| Delivery | Approve the specification before Phase 1 | This document proposes contracts. No listed API is advertised as shipped. |

### Scope limits

- Exclude `models/`, `augmentation/`, `metrics/` and `training/`, including equivalent features hidden in helpers, integrations, templates or examples. No model zoo, architecture lookup, initialization, freezing, rewriting, surgery, management or export pipeline. External PyTorch or timm code supplies models.
- No Trainer, lifecycle dispatcher, train/validation loop, automated fold fitting, or policy that advances the optimizer for the user. A finite inference iterator and benchmark repetitions have narrowly defined inputs and outputs.
- No training transforms or general augmentation library. Inference-only TTA pairs caller-supplied views with output alignment and reduction.
- No metric catalog, metric state protocol, score implementations or confusion matrix computation. Analysis consumes provided values, predictions or a task-specific scoring callable. Differentiable losses stay in `losses`.
- Interpret “model loading” and “model serialization” narrowly as read/write of caller-supplied tensor state. Users construct external objects and apply state themselves. Profiling and visualization can observe an existing module or execution. Neither changes its architecture, weights or persistent mode.

## 2. Existing Gray and migration

The working tree at base commit `7faf626` describes **Gray 0.5.1**. Its setuptools build packages `source/gray`, a `gray` CLI and project templates. Its metadata requires Hydra, NumPy, pydicom, Rich and SciPy, with torch in the server extra. The proposed GrayAI package has a different audience and dependency contract. A wholesale directory rename would carry the old framework into the new library.

| Current evidence | Proposed treatment |
| --- | --- |
| `source/gray/callbacks/early_stopping.py` and template callback utilities | Characterize both implementations before reuse. Preserve and test the library behavior where patience 0 stops at the first missed improvement, strict delta comparison, latched stop and state restoration. Implement averaging once in `optim`. |
| `runtime/device.py`, `runtime/reproducibility.py`, `utils/logging.py` | Move applicable behavior to `utils`. Keep NumPy seeding explicit and isolate Rich presentation. Avoid installing global handlers. |
| `utils/io.py`, `utils/hashing.py`, `experiment/artifacts.py`, `core/config.py` | Retain atomic JSON, checksums and generic path handling after tests. Drop filename-derived experiment IDs, workflow dispatch and Hydra assumptions. |
| `inference/tta.py`, `inference/ensemble.py` | Keep test cases for spatial axes, duplicate views and normalized weights. Require aligned outputs before aggregation. Keep probability averaging separate from logit blending. |
| `inference/server.py`, `sdk/__init__.py` | Leave TorchScript server manifests and the `gray_sdk` compatibility import with legacy Gray. No service runtime or SDK re-export. |
| `cli.py`, `project_init.py`, templates and generated CV projects | Keep project generation and task entrypoints outside the wheel. Extract only independently tested split, OOF and callback behavior. |
| `dicom/`, `preprocess/`, `nnunet/` | Leave domain-specific preprocessing, external execution and score parsing outside GrayAI. Generic image I/O can use an optional codec. |
| `tests/test_project_init.py`, existing Pages workflow | Retain legacy tests separately during transition. They exercise generated projects. Add direct component tests and build the new documentation into a separate site output. |

**Transition plan.** Record a reproducible legacy revision and its install instructions before switching root packaging. Preserve local changes separately from that reference. Select only `src/grayai` for the wheel and explicitly enumerate sdist contents. Keep legacy source accessible without shipping it or promising `import gray` aliases. Publish a migration table for renamed APIs, data formats, and removed entrypoints. Deleting legacy files or publishing a replacement is a separate decision.

**Repository checks.** Git currently ignores both `src/grayai/data/__init__.py` and `tests/data/test_split.py` via the unanchored `data/` rule. Narrow the rule in Phase 1 and verify tracked files in a clean checkout. The existing Pages job uploads raw `docs/`. Switch to the generated MkDocs site deliberately and preserve legacy links or document redirects. A root license is absent from the tracked files. Confirm authorized license text before publication. The requested package name is a target, with ownership and publisher setup still to verify.

## 3. Domain contracts

Each row names the single owner of a capability. File groupings in section 5 are proposed implementation locations. Only documented exports constitute the public API.

| Domain | Inputs, behavior and outputs | Boundary |
| --- | --- | --- |
| `callbacks` | Individual observations and explicit state produce decisions, reports or writes. See section 4 for all 17 components. | No required hooks, common context or runtime. |
| `optim` | Optimizer and scheduler factories accept parameters and explicit constructors or supported names. Compute warmup, parameter groups, layer-wise learning rate decay from supplied layer IDs, clipping, gradient checks and norms, accumulation boundaries and scaling, optimizer state transfer, EMA and SWA tensor state. | No architecture traversal rules, automatic parameter freezing, backward calls or implicit optimizer steps. Reject conflicting group membership. |
| `losses` | Differentiable classification, segmentation, detection, contrastive and metric learning objectives. Pair functional losses with modules where state or configuration warrants it. Share masking, weighting, reductions, combinations and multi-task weighting. | Inputs are aligned predictions, targets and optional supplied assignments or pairs. No detector, decoding pipeline, metric API or implicit cross-rank communication. |
| `data` | Dataset views and inspection, validation, descriptive statistics, exact duplicate detection, manifest serialization, deterministic random/stratified/group splits, samplers, balanced and weighted sampling, hard negative indices from supplied scores, collation, padding, loading and batch utilities. | Single-process sample semantics. Return indices and metadata. No augmentation, model-driven mining, scoring or worker orchestration service. |
| `inference` | Execute a supplied prediction callable on batches, align TTA results, combine ensemble outputs by ID, blend logits or average probabilities, stream predictions and serialize prediction records via `io`. Offer opt-in inference mode, bounded batching and autocast. | No model discovery or mutation. Supply weights through `io`. No silent score-space conversion. The caller chooses evaluation mode and any compilation. |
| `evaluation` | Compose splits into cross-validation plans, validate fold coverage and assemble out-of-fold (OOF) records. Search thresholds using an external objective, fit calibration parameters on held-out data, analyze errors and predictions, align experiments, compare provided results and aggregate statistical summaries. | No fitting user models, validation pass, score framework or plotting. Explicit sample IDs, objective direction, tie policy, aggregation weights and uncertainty method. |
| `profiling` | Observe caller-owned modules and callables. Report parameter counts, model summaries, supported FLOPs and MACs, CPU/GPU memory, latency, throughput, benchmarks, memory traces, runtime and operator profiles. | Report device, input shapes, precision, warmup, repetitions, timing boundaries, counting convention and unsupported operators. Partial estimates carry coverage warnings. |
| `visualization` | Render predictions, supplied confusion matrices, feature and attention maps, Grad-CAM, error galleries, segmentation and detection overlays, training curves, tensors and supplied model graphs. Return figure or graph objects. | Consume supplied labels, errors, traces and histories. Prefer supplied activations and gradients for Grad-CAM. No score calculation, persistent hooks, graph rewriting, implicit display or file writes. |
| `distributed` | Explicit process-group helpers, rank queries, synchronization, tensor and object gathering, distributed samplers, DDP checks and synchronization contexts, rank-aware seeds, distributed checkpoint coordination and an optional Accelerate adapter. | Caller controls launch, wrapping, process ownership and training. No implicit rendezvous, global barrier or required framework. |
| `io` | Checkpoints and tensor-state serialization, atomic local writes, paths, cache, checksums, image codecs, JSON/YAML config serialization, locks, file management and downloads. | Own bytes, integrity and format versions. Domain modules own meanings. No configuration composition, executable object loading or model construction. |
| `registry` | Explicit local registries, registration decorators, factories, opt-in component discovery and dynamic construction from registered names and validated arguments. | No global plugin scan, arbitrary import from config, task dispatch or built-in model registry. Direct constructors remain available. |
| `utils` | Random generators and reproducibility, seed and state capture, devices, nested tensor operations, environment/system/version information, standard logging, monotonic timing, generic type checks, memory units and contextual exception handling. | Only small cross-domain primitives. Measurements, file policy, batch semantics, trackers and domain errors stay with their owners. |

### Overlap decisions

| Question | Rule |
| --- | --- |
| Who controls steps and saving? | The application advances execution. Callbacks decide when. `optim` maintains numeric state. `distributed` coordinates writers. `io` commits the bytes. |
| Who splits data and evaluates it? | `data` creates index sets. `evaluation` checks fold and prediction alignment. `distributed` partitions a chosen set by rank. |
| Where does mining belong? | `data` selects examples from detached scores. `losses` computes a differentiable objective on selected tensors. |
| Who owns prediction formats? | `inference` defines prediction rows. `evaluation` accepts structural records and adds fold provenance. Both delegate persistence to `io`. |
| Who measures and reports? | `utils` reads a clock. `profiling` measures a workload. `callbacks` schedules observations and emits records. `visualization` renders supplied series. |
| How do factories differ? | `registry` resolves explicitly registered callables. `optim` validates optimizer and scheduler arguments and binds supplied parameters. No domain must register itself. |
| Where does tensor movement belong? | `utils` maps tensor leaves while preserving container structure. `data` defines collated batch semantics. `distributed` owns collectives. |

## 4. Independent callback contracts

Call a component at the point where its input exists. The application decides what to do with the result. A scalar monitor requires no model or optimizer. A logger requires no other callback. A checkpoint policy can receive a recording writer in a unit test. The step unit must be documented for each component.

| Component | Caller supplies | Result and invariants |
| --- | --- | --- |
| `EarlyStopping` | One finite observation per decision point, direction, patience, minimum delta | Return a latched stop flag. Preserve the best observation and counter across resume. |
| `ModelCheckpoint` | Observation, step, state supplier and writer | Select last, best or top-k. Resolve ties deterministically. Record a successful save before retiring an older owned file. |
| `LearningRateMonitor` | Optimizer parameter groups and update index | Return group-keyed learning rates. Never advance the scheduler. |
| `GradientMonitor` | Named gradients after unscaling | Report norms, missing and nonfinite entries without clipping or retaining graphs. |
| `ModelEMACallback` | Named tensors and successful update index | Schedule detached EMA updates in `optim`. Skip failed or skipped optimizer steps. |
| `SWACallback` | Named tensors, start and cadence | Schedule running averages in `optim`. Expose count and state. No weight swap or batch normalization pass. |
| `ProgressBar` | Completed count, optional total and stream | Render progress on request. Handle unknown totals, disabled output and cleanup. |
| `Timer` | Explicit start/stop or context boundary and optional clock | Return elapsed time. Document whether device synchronization was requested. |
| `ProfilerCallback` | Explicit trace window and profiler handle | Start, advance and close a capture. Delegate measurements to `profiling`. |
| `TerminateOnNaN` | Observed scalar or tensor | Return a stop signal for nonfinite values, with an explicit raise option. Never terminate the process. |
| `DeviceStatsMonitor` | Device and sampling interval | Emit timestamped memory observations. Distinguish unavailable readings from zero. |
| `OnExceptionCheckpoint` | State supplier and writer inside a caller-owned exception boundary | Attempt a recovery save. Preserve the original exception if saving also fails. |
| `CSVLogger` | Named scalar records, step and destination | Write a stable column schema. Validate append compatibility and flush on close. |
| `TensorBoardLogger` | Scalar records and supplied writer or optional provider | Forward events and flush. Close only owned resources. |
| `WandBLogger` | Supplied run and scalar records | Log explicitly. No automatic login, network startup, or termination of a borrowed run. |
| `BatchSizeFinder` | Bounds and a caller-owned, isolated trial callable | Return feasible size and trial history. Handle only recognized capacity failures. Caller restores any mutable trial state. |
| `GradientAccumulationScheduler` | Piecewise schedule and explicit index | Return the accumulation factor. Apply changes at window boundaries. `optim` computes scaling and the final short window. |

Each stateful decision component supports reset and resumable state. Live streams, writers, locks, profiler handles and borrowed objects are reattached by the caller. A simple `EarlyStopping.step(value)` followed by a user-controlled branch is the entire integration contract for stopping.

## 5. Proposed repository layout

This is the target at feature completion. File stems inside domain directories illustrate cohesion. Phase 1 creates infrastructure only. Add implementations, tests and API pages together when each component lands.

```text
GrayAI/
├── pyproject.toml                 # Hatchling, metadata, extras and tool settings
├── uv.lock                        # contributor and CI resolution
├── README.md
├── README.zh-CN.md
├── LICENSE
├── CHANGELOG.md
├── CONTRIBUTING.md
├── changes/                       # Towncrier fragments
├── mkdocs.yml
├── .github/
│   ├── dependabot.yml
│   └── workflows/                 # ci.yml, pages.yml, release.yml
├── src/grayai/
│   ├── __init__.py
│   ├── py.typed
│   ├── callbacks/                 # stopping, checkpoint, monitors, averaging, logging, scheduling
│   ├── optim/                     # factories, schedules, groups, gradients, averaging, state
│   ├── losses/                    # functional, reduction, composition, task-specific objectives
│   ├── data/                      # datasets, inspect, split, samplers, collate, batches, manifests
│   ├── inference/                 # predict, tta, ensemble, records
│   ├── evaluation/                # folds, oof, thresholds, calibration, analysis, comparison
│   ├── profiling/                 # counts, memory, benchmark, trace, summary
│   ├── visualization/             # plots, overlays, attribution, graphs
│   ├── distributed/               # ranks, collectives, sampling, ddp, checkpoint, seed
│   ├── io/                        # files, atomic, cache, checkpoint, config, images, download
│   ├── registry/                  # registry, factory, discovery
│   └── utils/                     # random, device, tensor, environment, logging, time, types
├── tests/
│   ├── callbacks/   optim/       losses/       data/
│   ├── inference/   evaluation/  profiling/    visualization/
│   ├── distributed/ io/          registry/     utils/
│   ├── architecture/              # import graph, exports, optional isolation
│   ├── integration/               # narrow cross-domain and provider tests
│   └── packaging/                 # wheel, sdist and installed imports
├── docs/
│   ├── getting_started/
│   ├── user_guide/
│   ├── api/
│   └── architecture/
└── examples/
    ├── classification/
    ├── segmentation/
    └── detection/
```

Every shipped domain has a small `__init__.py` export list. Optional provider code lives in a private module within its owner, for example `callbacks/_wandb.py` or `distributed/_accelerate.py`. Do not add a shared provider package, catch-all core, or mirror the legacy project generator.

## 6. Dependency direction

Read each row as **consumer → allowed direct GrayAI imports**. These are upper bounds. An individual component should import only what it uses. Standard library, PyTorch and each owner's approved optional providers are outside this table.

| Consumer | Allowed direct imports | Why |
| --- | --- | --- |
| `utils` | None | General primitives |
| `registry` | None | Local name resolution |
| `io` | `utils` | Small generic helpers |
| `losses` | None | Tensor math and local reductions |
| `optim` | `utils`, `registry` | Tensor state and optional explicit registration |
| `profiling` | `utils` | Time and device primitives |
| `visualization` | `utils` | Tensor conversion |
| `data` | `utils`, `io` | Randomness and manifests |
| `inference` | `utils`, `io` | Nested tensors and prediction storage |
| `evaluation` | `utils`, `data`, `io` | Split composition and result storage |
| `distributed` | `utils`, `data`, `io` | Seeds, partitioning and shard writes |
| `callbacks` | `utils`, `optim`, `io`, `profiling` | Scheduling, saves and observations |

Keep the package root free of domain imports. No module imports callbacks to emit an event. Inject a writer for distributed checkpointing, an external score function for threshold search and a rendering input for visualization. This keeps callbacks independent of process groups, and evaluation independent of inference and plotting.

**Enforcement.** Parse static imports including relative, local and typing-only imports in architecture tests. Reject undeclared edges and cycles. Restrict dynamic provider resolution to reviewed locations. Run isolated subprocess imports with optional dependencies absent to catch side effects and runtime edges. Review changes to this table alongside their tests.

**Delivery ordering.** Phase 2 defines callback inputs for optional profiling through a small consumer-owned protocol. Tests use an injected clock or recorder. Wire the concrete profiling provider in Phase 4. Distributed writers arrive in Phase 5. Defer providers until they work end to end.

## 7. Public API and data contracts

### Import and behavior rules

- Canonical imports come from the owning domain, for example `from grayai.callbacks import EarlyStopping` and `from grayai.io import save_checkpoint`. The root exposes `__version__` from distribution metadata. Avoid wildcard re-exports, duplicate top-level aliases and dependency checks during import.
- List documented exports in `__all__`. Private paths and underscore-prefixed adapters carry no stability promise. Use PascalCase for classes, snake_case for functions and keyword-only policy arguments. Provide typed signatures, return values, generics and narrow protocols. Ship `py.typed`. Keep provider types out of required public signatures.
- Prefer functions for stateless operations and small classes for state or lifecycle. No registry lookup required for direct construction. State-bearing components provide `state_dict()`, `load_state_dict(state)` and, when meaningful, `reset()`. Validate a complete incoming state before mutating live state.
- Explicitly state tensor layout, dimensions, dtype, device, broadcasting, gradient behavior, mutation, copies and units. Preserve placement by default. Make detaching, device transfers and synchronization visible. In-place tensor operations follow PyTorch's trailing underscore convention.
- Raise `TypeError` for invalid input kinds, `ValueError` for invalid values and `KeyError` for missing keys. Preserve filesystem and backend exceptions with context. Missing optional features report the exact installation extra. Never silently retry a failed operation with weaker semantics.
- Honor caller ownership of generators, handlers, files, modules and process groups. Limit changes in precision, gradients, hooks, RNG or profiling to an explicit scope with restoration on exceptions. No network access, device initialization, plugin loading, logging setup or worker startup at import time.

### Interchange and failure handling

| Contract | Required behavior |
| --- | --- |
| Checkpoint | Store a format identifier, schema version, producer version, logical step and named component states. Use plain metadata and tensors. Make optimizer, scheduler, partial accumulation, sampler, scaler, callback and RNG state explicit. Require a safe boundary or full partial-window state to claim exact resume. |
| Weights | Accept a name-to-tensor mapping, validate requested keys and shapes, and expose explicit device mapping. Load restricted tensor data without fallback to arbitrary object unpickling. Treat untrusted artifacts as untrusted even with restricted loading. See [PyTorch serialization guidance](https://docs.pytorch.org/docs/stable/notes/serialization.html). |
| Writes | Write a sibling temporary file and replace the target after a successful close. Bound lock waits, clean up failed writes and retain the prior good file. Document filesystem limitations. A distributed manifest is committed only after all referenced shards succeed. |
| Dataset and split | Store stable sample IDs, optional group, fold, repeat, source fingerprint and split parameters. Validate disjointness and coverage against the intended population. Reject impossible constraints or require explicit relaxation. |
| Prediction | Include sample ID, prediction space, payload shape, dtype and applicable class order or coordinate system. Persist schema version and provenance. Align by key before combining. Reject ambiguous duplicate IDs, incompatible spaces and missing outputs by default. |
| OOF and comparison | Require one held-out prediction per expected key per repeat for full OOF. Explicitly label partial coverage. Distinguish scores averaged over folds from a caller's score on pooled predictions. Keep calibration and threshold selection data separate from final reporting. |
| Averaging and accumulation | Match tensors by name, shape and dtype. Update detached floating statistics using an explicit precision policy. Define handling of integral buffers and shared parameters. Scale short accumulation windows by their real contribution and count successful updates separately from microbatches. |
| Distributed | Define rank-local vs global returns, ordering, uneven lengths, padding removal and failure propagation. Prefer tensor collectives. Limit object gathering to trusted peers. See [PyTorch distributed guidance](https://docs.pytorch.org/docs/stable/distributed.html). |

### Compatibility policy

Start an independent GrayAI version line. Use PEP 440 versions with semantic major, minor and patch intent. Document any pre-1.0 breaks in a minor release and migration guide. Once stable, deprecate public names and behavior with a warning and replacement for at least two minor releases before removal in a major release. Never silently change score space, reduction, device defaults or serialization meaning. Maintain fixtures for supported historical schemas, migrate known versions explicitly and reject unknown future versions without partial writes.

## 8. Dependencies and implementation choices

**Base install.** Propose Python 3.10+ as the initial compatibility target inherited from Gray and PyTorch as the only direct runtime requirement. Verify supported Python/PyTorch pairs and select the lowest tested torch version in Phase 1. Do not promise every cross-product. Publish a tested matrix, avoid arbitrary upper bounds, and leave accelerator wheels and index selection to users. No direct CUDA package pins. Keep the top-level import lightweight.

### Proposed install extras

| Extra | Direct packages | Capability |
| --- | --- | --- |
| `vision` | Pillow | Read and write images in `io`. No image transforms. |
| `numpy` | NumPy | Explicit array interchange and optional NumPy RNG state |
| `yaml` | PyYAML | Safe data-only configuration loading and dumping |
| `cache` | filelock | Cross-platform lock coordination for shared caches |
| `evaluation` | scikit-learn, SciPy | Advanced grouped stratification, calibration and statistical routines |
| `profiling` | psutil | Process memory and system readings alongside native torch profiling |
| `distributed` | accelerate | Optional Accelerate interoperability. Native collectives use a compatible torch build. |
| `visualization` | Matplotlib, NumPy | Figures, arrays and overlays |
| `graph` | graphviz | Render supplied graph data. Document the external Graphviz executable separately. |
| `progress` | Rich | Optional interactive progress display |
| `tensorboard` | tensorboard | TensorBoard event writer |
| `wandb` | wandb | Explicit experiment logging |
| `all` | Union of the supported runtime extras | Validate the union in CI. Exclude development tools, external executables and drivers. |

Only expose an extra when its feature and installation test exist. For example, `pip install "grayai[vision,visualization]"` should enable both file decoding and plotting. Avoid requiring the visualization stack to read images. A feature using an optional package imports it at use time, checks the expected missing module name, and names the exact install command in the error. Preserve nested import failures for diagnosis. Avoid auto-installing dependencies.

**Development environment.** Use uv with a committed lockfile and separate `test`, `lint`, `docs` and `release` [development dependency groups](https://packaging.python.org/en/latest/specifications/dependency-groups/). Hatchling builds distributions independently of the contributor environment. Run both locked checks and clean consumer installs without the repository lock.

### Build internally or integrate

| Area | GrayAI owns | Delegate to |
| --- | --- | --- |
| Optimization and objectives | Group validation, accumulation semantics, named averages, composition, missing reductions and specialized losses | PyTorch optimizer classes, native schedulers, autograd, clipping and standard losses. Link directly to unchanged primitives. |
| Sampling and analysis | Index contracts, reproducible partitions, overlap and leakage checks, OOF alignment, objective search, result provenance | PyTorch dataset and sampler interfaces, selected scikit-learn splitters or calibrators and SciPy statistical functions |
| Prediction and observation | Output alignment, weighting rules, efficient batching, timing protocol, coverage and result records | PyTorch inference contexts, native [operator profiler](https://docs.pytorch.org/docs/stable/profiler.html) and device counters. Use psutil for process memory. |
| Persistence | Versioned schemas, safe defaults, recovery, checksums and commit policy | Standard library JSON, paths, hashing and transport, PyTorch tensor serialization, safe YAML, Pillow and filelock |
| Presentation | Scalar record and plot semantics, tensor preparation, Grad-CAM from supplied tensors | Standard logging and CSV, Matplotlib, Graphviz, Rich and official tracker clients |
| Distribution and extensions | Rank policy, partition rules, writer selection, trusted registration and duplicate checks | PyTorch collectives, DDP and distributed checkpoint primitives, optional caller-owned Accelerator, standard entry point metadata |

A provider needs a concrete GrayAI responsibility such as validation, interoperability, or recovery. A one-to-one forwarding function should instead be a documentation link. For example, the scheduler factory may validate step units and warmup handoff. A second spelling for each PyTorch scheduler adds no value.

## 9. Missing engineering details worth adding

These proposals refine existing domains and can be evaluated independently. They do not create new top-level modules.

| Priority | Proposal | Observable benefit |
| --- | --- | --- |
| Phase 2 | RNG snapshots, versioned component state and atomic failure recovery | Interrupted runs can resume at a documented boundary. A failed replacement leaves the previous checkpoint readable. |
| Phase 2 | Strict parameter coverage and skipped-step accounting | Detect omitted or repeated parameters and keep averages aligned with successful optimizer updates. |
| Phase 3 | Stable sample IDs, dataset fingerprints and split audit reports | Detect duplicate groups, changed input populations and stale saved folds before use. |
| Phase 4 | Streaming prediction shards, explicit score space and class order | Merge large outputs without assuming matching row or channel order. |
| Phase 4 | Benchmark provenance and unsupported-operator coverage | Distinguish partial counts from total work and compare measurements under equivalent conditions. |
| Phase 5 | Shard checksums, completion manifests and replayable sampler positions | Reject partial distributed saves and distinguish resumable from best-effort recovery. |

**Example acceptance scenarios**

1. A user supplies validation values to early stopping and a checkpoint policy. A write fails on an improved value. The prior best checkpoint remains readable, and the checkpoint policy can retry without losing its retained files.
2. A segmentation predictor supplies two spatial views of a nonsquare input. The inverse mapping restores both outputs to the original pixel grid before averaging. A missing inverse for spatial output raises a clear error.
3. Two folds contain predictions for the same held-out ID in a single repeat. OOF assembly reports the duplicate and refuses to compute comparisons. A caller can correct the split without rerunning unrelated GrayAI components.
4. A CPU-only user imports the package and uses a loss with no optional providers. Calling the image reader identifies the `vision` extra. Importing the loss never loads a plotting backend or tracker.

## 10. Verification standards

Use pytest with small deterministic CPU fixtures, independent temporary directories and no network by default. Each component needs a direct-use test, boundary cases, invalid input handling and a test for documented side effects. Include state round trips for resumable components. Use tolerances appropriate to the dtype and backend.

| Domain | Required focused evidence |
| --- | --- |
| `callbacks` | Patience, ties, skipped steps, checkpoint failure, exception preservation, resume equivalence, fake clocks, injected writers and resource closure |
| `optim` | Analytic gradient and averaging references, layer IDs, shared parameters, tail windows, skipped updates, scheduler boundaries and state placement |
| `losses` | Known values, gradient checks on smooth inputs, masked or empty targets, reduction denominators, mixed precision and task weights |
| `data` | Reproducible splits and workers, no group leakage, invalid weights, duplicate IDs, collate layout and manifest round trips |
| `inference` | TTA inverse alignment, batch equivalence, class-order mismatch, normalized weights, stream ordering and prediction round trips |
| `evaluation` | OOF gaps and repeats, objective ties, disjoint calibration data, paired IDs and seeded statistical results |
| `profiling` | Known tiny operator counts, shared tensors, unsupported operations, warmup exclusion, synchronization and cleanup. Avoid fixed latency thresholds on shared CI. |
| `visualization` | Headless axes, labels, dimensions, overlay alignment, known Grad-CAM input and closed figures. Limit pixel snapshots to pinned environments. |
| `distributed` | Local fallback plus two CPU processes with timeouts, uneven gathers, rank seeds, partition coverage, shard failure and teardown |
| `io` | Concurrent writes, interrupted replace, lock timeout, malformed files, unknown versions, path handling, checksums and old fixtures |
| `registry` | Duplicate names, isolated registries, explicit discovery, unknown targets, bad arguments and constructor exception chains |
| `utils` | RNG restoration, device validation, nested containers, timer behavior, logging isolation and missing environment information |

### CI and packaging gates

- **On pull requests** run Ruff checks and formatting, Pyright strict checks on shipped code, pytest and Coverage.py branch measurement, architecture assertions, documentation checks and builds. Propose a combined coverage floor of 90% once production components land. Require explicit failure-path tests regardless of percentage.
- **Compatibility** covers the lowest supported pair and a recent supported pair on Linux CPU, with Windows and macOS import, path and component jobs. Test minimal install, each extra separately and the full union. Mark CUDA, multiprocess, network and slow checks separately. A skipped accelerator job provides no accelerator validation.
- **Integration** uses real installed provider imports and local smoke tests alongside deterministic fakes. Run network-dependent checks only with explicit environment configuration. Verify distributed timeouts and cleanup. Record hardware for optional GPU benchmarks.
- **Artifacts** build the sdist and wheel with uv and Hatchling. Build a wheel from the sdist as well. Inspect file lists, metadata, `py.typed`, dependencies and extras. Install into clean environments and import outside the checkout. Verify no legacy `gray`, scaffold, generated examples or accidental local artifacts ship.
- **Maintenance** configure Dependabot for GitHub Actions and supported Python dependency manifests. Resolve lockfile updates with uv and rerun the matrix. Keep publishing permissions out of pull request jobs.

## 11. Documentation and release standards

Use MkDocs Material with mkdocstrings for API reference. Build with strict warnings and check links, including legacy documentation destinations. Keep both READMEs aligned on identity, installation, scope, maturity, supported versions and one independently executable example.

| Location | Content contract |
| --- | --- |
| `getting_started/` | Base install, accelerator choice, extras, minimal CPU example and troubleshooting |
| `user_guide/` | One standalone recipe per capability, failure behavior, provider selection, resource ownership and reproducibility |
| `api/` | Only documented public exports. Google-style docstrings include parameters, return types, exceptions, shapes, dtype/device, mutation, gradient and state semantics where relevant. |
| `architecture/` | This specification, decision records, dependency table, schema versions and Gray migration guide |
| `examples/` | Small classification, segmentation and detection examples with synthetic tensors or supplied predictions. No project generator, model implementation, training harness, downloads or credentials. |

Execute documented snippets against installed artifacts. Label optional requirements and availability by release. Keep private helpers out of generated navigation. Include a Towncrier fragment for each user-facing change, with migration instructions for compatibility changes. Assemble and review `CHANGELOG.md` before tagging.

**Release path.** A protected GitHub Actions release job verifies the version, tag, reviewed license, package ownership, changelog and CI evidence. Build once and retain hashes. Upload to TestPyPI through a separately configured [trusted publisher](https://docs.pypi.org/trusted-publishers/). Preinstall dependencies from the normal trusted index, install the exact staged GrayAI version without resolving dependencies from TestPyPI, verify hashes, run import, dependency and example checks. After explicit release approval, publish the same verified artifacts to PyPI and smoke-test the public install. Use separate environments and short-lived publishing credentials. No upload is part of this review.

## 12. Delivery and approval

| Phase | Deliverable | Exit evidence |
| --- | --- | --- |
| 0 · Architecture | This review, scope decisions and migration plan | Owner approves the proposed boundaries and Phase 1 |
| 1 · Infrastructure | Package metadata, src layout, ignore rules, uv lock, tool configuration, import contracts, CI, docs scaffold, release configuration and contributor guidance | Clean checkout builds both formats, minimal install imports, architecture and quality checks pass, docs build, publishing disabled pending authorization |
| 2 · Core | Independent callbacks, optimization, I/O, registry and utilities | Standalone CPU examples, state resume and failure tests, direct constructors with no plugins |
| 3 · Data and losses | Losses, datasets, samplers and split utilities | Gradient references, repeatable sampling, audited partitions and manifest round trips |
| 4 · Inference and analysis | Prediction, evaluation, profiling and visualization | Aligned TTA, OOF checks, measured benchmarks, integrated profiling callbacks and headless gallery tests |
| 5 · Distributed and integrations | Collectives, advanced checkpoints, optional providers and performance work | Multiprocess recovery tests, provider matrix and reproducible before/after benchmarks |
| 6 · Release | Full suite, compatibility review, site, verified distributions, TestPyPI and approved PyPI release | Recorded CI and install results for the released artifacts |

**Decision requested.** Approve the twelve-domain design, the state-only boundary for weights, the single PyTorch-based distribution and the separation from legacy Gray. Approval starts Phase 1 only. The exact supported version matrix will follow installation tests. License choice and publishing authority remain separate release decisions.
