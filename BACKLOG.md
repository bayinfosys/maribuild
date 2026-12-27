# Backlog

## Record identifiers

Records written from now on name the environment, run and code version they belong to, so lineage is a lookup. Existing runs and packages keep the records they have.

- Write the environment id, run id (the hash already used in the run directory name) and code version into new `RunRecord`s, `EvalRecord`s, step and validation log rows, and package manifests.
- Identify a new package by the hash of its `manifest.json`.
- Add `maribuild lineage PACKAGE`, which walks from a package back to its source revisions.

## Data and plan join at run time

Training plans name no data. `maribuild train run PLAN DATA` joins a plan to a data specification when the run starts, so plans carry no environment ids and no placeholders, and one plan runs unchanged against any data.

- Remove `environment` from `TrainingPlan` and `TrainingSpecification`; `train run`, `evaluate`, `compare` and `publish` take a `DataSpecification` beside the plan.
- At the start of each command, build the data specification or find its environment already built.
- Pin source revisions in the data specifications in `specs/data`, so an environment id is computed without asking the Hub.
- Record the joined environment id in every run record; run directories stay `<environment>/<plan>/<run>-<hash>`.
- Replace the data-mix plan with one plan run against several data specifications, and let `compare` tabulate one plan across environments.

## Training cost

A training plan prices itself from measured runs, so a quote for a model of any size and token budget comes from the same records as the results.

- Record each run's GPU name and count in its `RunRecord`, beside the throughput already logged in `steps.jsonl`.
- Add `maribuild train cost PLAN --gpu NAME --price PER_HOUR [--tokens-per-param R]`, printing compute parameters, tokens, FLOPs (6 x compute parameters x tokens), GPU-hours and cost for each run in the plan.
- Take throughput from finished runs of the same model family and size on the named GPU; with none, use the GPU's peak bf16 rate at a stated utilisation, marked as an assumption in the output.
- Report total parameters beside compute parameters, and the memory they need for weights, gradients and AdamW states (16 bytes per parameter), with the number of GPUs that memory implies.
- A benchmark plan in `specs/training` (the 38M GPT and a 1B GPT, a few hundred steps each) to measure throughput on rented GPUs in the container.

## Local data sources

Client data enters an environment from files on disk, hashed, split and attested like the open sources.

- A source that reads JSONL or Parquet files from a folder, with a text field and an optional group field named in the `DataSpecification`.
- Record each file's SHA-256 in the environment in place of a Hub revision, so the environment id changes when any file does.
- Group by the named field (a customer, a ticket thread, a document) so splits keep related records together.
- A conversation record (a list of turns with roles) for post-training data, written with the existing chat specials.
- Documentation for mounting a client's data folder read-only in the container.

## Training objectives

The objective is a field of the training specification, so one pipeline trains models other than next-token predictors, each with its own data records and metrics.

- An `objective` field on `TrainingSpecification`, defaulting to causal language modelling; each objective names the record fields it reads, its loss and the metrics `evaluate` reports.
- Masked language modelling with bidirectional attention, reported in masked-token bits per byte.
- Sequence classification: a label field on records, a head on an encoder, and accuracy, macro F1 and calibration error in `eval.json`.
- Token labelling: span labels on records, a per-token head, and span F1.
- Encoder models as subclasses (a BERT-style encoder and a ModernBERT-style encoder at the small and large dimensions), and a plan that trains a ticket-routing classifier end to end.

Depends: local-data-sources

## Qwen-style decoder

The modules of the Qwen3.6 family at small scale, proved against the transformers implementation and compared with `GPT` at matched compute.

- RMSNorm, rotary positions with YaRN scaling, SwiGLU feed-forward blocks, grouped-query attention with QK-norm, and gated attention.
- Gated DeltaNet in plain PyTorch, then with a chunked kernel; hybrid layer patterns (three DeltaNet layers to one attention layer).
- Fine-grained MoE with a shared expert, and a multi-token prediction head whose loss is weighted into training.
- A logit-equivalence test against a tiny transformers configuration, and export in that class's layout.
- A plan comparing the Qwen-style model with `GPT` at 21M and 38M compute parameters.

Depends: moe-variants-and-dispatch

## Models outside the core

Client and experimental models live in their own installed packages and register with maribuild by name, so the core holds shared components and the models that serve comparison or delivery. Model code arrives only by installation, never with weights.

- A `maribuild.models` entry-point group: an installed package lists its model classes in its `pyproject.toml`, and `models list`, `models inspect` and training plans see them beside the built-in models.
- Record the providing distribution's name, version and wheel hash in each `RunRecord` and package manifest.
- Packages carry no code. `load_package` looks up the recorded distribution among installed packages and refuses to load when it is missing or its version or hash differs; it never downloads code.
- An image for a model library is the maribuild image plus that library's model package, installed with `pip --require-hashes`.
- A test with a small external package that registers a model, trains it, publishes it and loads the package again.

## Architecture lineage

The published decoder architectures from GPT-2 to Qwen3.6, each as a short subclass built from shared components, trained at the same size on the same data, so the effect of architecture is measured apart from data and compute.

- Components: parallel attention and feed-forward blocks, multi-query attention, banded sparse attention, sliding-window attention, alternating local and global attention, partial rotary positions, logit soft-capping, bias-free linear layers.
- Subclasses at the small and large dimensions: GPT-3 (alternating dense and banded attention), PaLM, Pythia, LLaMA, Llama 2, Mistral, Mixtral, Gemma 2, OLMo 2, with DeepSeek-V3 and Qwen3.6 from the Qwen-style item. Each docstring names the paper and the choices it reproduces; models whose architecture is unpublished (GPT-3.5, GPT-4, Claude) are left out.
- A lineage plan training every subclass at 21M compute parameters on one environment, compared in one table and one set of curves.
- Reference points from models with published training data: score Pythia-70M and the smallest OLMo checkpoints on the same test split, and train the Pythia-style subclass on the Pile subset that Pythia saw, where its licence allows.

Depends: qwen-style-decoder, models-outside-the-core

## Model names and run index

Names are derived from the records, and an index over the records answers questions about runs, so nothing has to be encoded in a name by hand and publishing works from a run id.

- `modelname()` on `TrainingSpecification`, `RunRecord` and package manifests: the model family, compute parameters to two significant figures, the tokeniser, the environment name, the objective and the tokens-per-parameter ratio, joined in that order, then six characters of the specification hash (`gpt-21m-gpt2-text-clm-20x-a3f9c1`). The readable part places a run among similar ones; the hash identifies it. `name` in plans becomes an optional label.
- Compute parameters for the name are measured on the meta device, so a name exists before training starts.
- `maribuild index [--root]` builds a SQLite file under `.cache` from every `specification.json`, `run.json`, `eval.json` and package manifest, with tables for environments, runs, evaluations and packages and their links. The JSON records stay the source; the index is rebuilt from them and can be deleted.
- `maribuild query SQL` and a few named queries (runs of a plan, runs on an environment, compare runs) over the index, printing tables or JSON, for people and for agents.
- `maribuild train publish RUN_ID [--name LABEL]`: one repository per label, each run or checkpoint a revision named from `modelname()` and its step, and the full attribute set in the model card YAML.

Depends: record-identifiers

## Model library template

A repository holding only specifications and a run script, pinned to an image tag, as the starting point for a client's private model library.

- A template repository with `specs/data`, `specs/training`, a container run script and a README naming the image version.
- A check, run at the start of each command, that the specifications parse with the image's maribuild version.

## Evaluation environments

Models trained on different data are scored on the same documents, which no training environment contains.

- Build fixed evaluation environments once, one per domain, from sources or groups held out for evaluation.
- Name evaluation environments as exclusions in a `DataSpecification`; the build drops every record whose group appears in them.
- Let `maribuild train evaluate` score a run on any evaluation environment its training environment excludes, and refuse the others.
- Write a table of training mix against evaluation domain from `maribuild train compare`.

Depends: record-identifiers

## Membership index

Each environment publishes a compact index of its training records, so anyone can test an evaluation set against a model's training data without holding the data.

- Hash every normalised document (exact matches).
- Build a Bloom filter of hashed 13-word n-grams (overlapping passages) and MinHash signatures (near-duplicates).
- Put the index format and the check in a small standalone library that depends only on hashing, for use by Marigold.
- Add `maribuild data check EVAL ENVIRONMENT`, reporting exact, near-duplicate and n-gram overlap for each evaluation item.
- State the limit in the report: the check catches copied and lightly edited text and misses paraphrase and translation.

Depends: record-identifiers

## Data attestation

Every package carries a statement of exactly which data trained it, in a format maribuild defines.

- Define the attestation format as a pydantic model serialised to JSON: the `DataEnvironment` id, resolved source revisions, the membership index hash, and the package manifest hash.
- Write `attestation.json` into every package `maribuild train publish` writes.
- Sign the attestation with the publisher's key, and verify the signature in `load_package` and in the check library.
- List contamination results for named evaluations in each model card.

Depends: membership-index

## Data packages

An environment's records are published with its models, so the training data survives upstream revisions being removed.

- Package the raw and split JSON Lines files with a manifest of sizes and SHA-256 hashes.
- Record each source's licence and attribution in the package.
- Exclude sources whose licences forbid redistribution, and say so in the package.

Depends: record-identifiers

## Transformers wrapper

Every architecture loads with `AutoModelForCausalLM` from an installed maribuild, with no code in the model folder.

- One `PretrainedConfig` and one `PreTrainedModel` with generation, wrapping any model in the registry.
- Register both with `AutoConfig` and `AutoModelForCausalLM` when `maribuild.models` is imported.
- Add a KV cache to generation once the wrapper works without one.
- Keep `GPT` exporting as native GPT-2.

## Tokeniser export

Every tokeniser loads with `AutoTokenizer`.

- Write `tokenizer.json` for the byte tokeniser: 256 byte symbols in order, then the specials.
- Convert the tiktoken encodings to `tokenizer.json`.
- Test that each exported tokeniser gives the same ids as maribuild's.

## Reference evaluation

Published small models are scored on the same test splits and benchmarks as maribuild's.

- Score GPT-2 124M, Pythia and SmolLM on each environment's test split with `maribuild train evaluate`.
- Run EleutherAI's lm-evaluation-harness on every package, with tasks that separate models at this scale: BLiMP, LAMBADA, WikiText.
- Mark reference models' contamination as unknown, since their training data is undisclosed.

Depends: transformers-wrapper, tokeniser-export

## Marigold evaluation application

A Marigold application runs standard benchmarks on any list of models and reports, for each model with an attestation, the score on items absent from its training data. This work lives in the Marigold repository.

- Install Marigold, install the `evaluation-llm` application, list models in `models.yaml`, run.
- Check every benchmark item against each attested model's membership index; report full score, clean score and overlap count.
- Report contamination as unknown for models without an attestation.

Depends: data-attestation, reference-evaluation

## Torrent distribution

Packages travel peer to peer through Marigold, with a static index and web seeds. This work lives in Marigold or a shared library.

- Create BitTorrent v2 or hybrid torrents of package folders as they stand.
- Publish a signed static index of magnet links and per-file hashes.
- Serve web seeds (BEP 19) from a static host so a package downloads with no peers online.
- Verify every file against `manifest.json` after download.

Depends: data-attestation

## Post-training

Each base model gets instruct variants trained on conversations.

- Add conversation sources and the chat template over the reserved role tokens.
- Write loss masks for assistant tokens in the tokenise step.
- Train instruct variants of the `gpt-sizes` runs and publish them beside their bases.

## Preference optimisation

Instruct models are tuned on preference pairs, and the effect on their behaviour is measured.

- Implement DPO with a frozen reference model.
- Add preference-pair sources.
- Measure agreement with the user's stated view before and after, as a probe for sycophancy.

Depends: post-training, behaviour-probes

## Remaining looped architectures

The looped models from the reference notes not yet in the catalogue.

- Koi: Gated DeltaProduct layers in the prelude, core and coda, with a learned step size.
- Looped Prediction Transformer: later passes read the first pass's KV cache and keep a 64-token window.
- Universal Transformer halting (adaptive computation time).
- LOOM's running average of attention outputs and segment-wise losses.

## Generated-weight models

The models whose weights a generator computes, from the reference notes for draft 128.

- HyperNetworks: layer weights from per-layer codes.
- HyperMoE: an extra expert per token from the unselected experts' embeddings.
- IntBMoE: mixing coefficients over stored matrices, cached after training.
- MoEGen: half of a LoRA update from routed codes over a frozen base.
- Doc-to-LoRA and the Infinite-Parameter LLM: adapters generated from documents, trained by distillation.

## MoE variants and dispatch

MoE models vary in experts and choices per token, and train at close to dense speed.

- Subclasses for expert counts (4, 16, 32) and choices per token (1, 2, 4).
- Replace the Python loop over experts with sorted tokens and grouped matrix multiplies.
- Record MoE tokens per second against the dense baseline.

## Byte-level models and tokenisers

Byte and character models, which need no learnt vocabulary or a small one learnt from the data.

- Character tokeniser with byte fallback: the 4,096 most frequent characters of the training split, saved with the environment.
- MEGABYTE: fixed byte patches, a global model across patches and a local model within each.
- Byte Latent Transformer: patches sized by next-byte entropy.
- Trained BPE, SentencePiece and Hugging Face tokenisers through the existing interface.

## Synthetic probes

Small generated tasks measure what each architecture can compute, alongside bits per byte.

- Associative recall, induction (copying), multi-digit addition and parity.
- Length generalisation: train on short instances, test on longer ones.
- Report probe scores in `compare`.

## Behaviour probes

Prompt sets per domain show how training data shapes what a model writes.

- Prompt sets for each source domain.
- Generate completions from every package with fixed sampling settings.
- Measure them with simple scorers (domain classifier, repetition, length) and store the completions with the scores.

## Data filters

Quality classifiers and deduplication run as named filters, recorded in the environment.

- Registered record filters and scorers, listed in the `DataSpecification`.
- Exact and near-duplicate removal within and across sources.
- Record each filter's name, version and counts in the `DataEnvironment`.

## Data sources

The domain sources from the specification, and a faster code source.

- Common Pile subsets, Cosmopedia, CC OpenBooks, clinical guidelines, EDGAR 10-K filings and the insurance subset, HICRIC, Pile of Law (non-commercial), and the opt-in forum source.
- Warn when a specification includes a non-commercial licence.
- A code source with file contents included and per-language files, so Python downloads without scanning every language.

## Split checks

Splits are checked for matching distributions and for leakage between them.

- Stratify by length with `StratifiedGroupKFold`.
- Kolmogorov-Smirnov tests on record lengths and Jensen-Shannon divergence on token distributions between splits.
- Near-duplicate checks between train and test, reported in the data report.

## Multi-GPU training

Runs use both GPUs in one machine with data parallelism, and resume exactly.

- Launch with `torchrun`; wrap the model in DDP.
- Seed one sampler per rank and save each rank's state in the checkpoint.
- Write logs and checkpoints from rank 0 only.
- Define resuming on a different number of GPUs.

## Multi-host training

Runs span several machines, and models too large for one GPU are sharded.

- FSDP for parameters, gradients and optimiser state.
- Expert parallelism for MoE models.
- Distributed checkpoints and restart after a machine fails.

Depends: multi-gpu-training

## Scaling fits

`compare` fits loss against compute across a plan's sizes, to check that a pipeline behaves before committing to a large run.

- Fit a power law to test bits per byte against training compute.
- Plot each plan's curves and fits as a standalone page.

## Hyperparameter search

An Optuna stage over a `TrainingPlan` with a search space, pruning runs early.

- Search spaces as a field of the plan.
- Pruning on validation bits per byte with successive halving or ASHA.

## Model documentation site

Architecture pages on marigold.run, built from the repository.

- Publish `docs/models` (index, viewer, graphs) from a GitHub Actions job.
- A page per model: docstring, parameter counts, graph, and results from published packages.
- Link each page to its source file and its paper.

## Vision-language models

Models that read images and text, trained on openly licensed image-text data.

- A third record body: an image file with its hash, plus text.
- An image encoder (ViT patches trained here, or a frozen published encoder) and a projection into the token stream.
- Captioned and interleaved image-text sources with their licences.
- Loss on text tokens only, through the existing mask.

## Model security

Packages resist tampering, and their threats are documented.

- Document the threat model: code in weight files, tampered files, poisoned training data.
- Verify the attestation signature and the manifest before loading in `load_package`.
- Record the training data's provenance as the defence against poisoning.

Depends: data-attestation
