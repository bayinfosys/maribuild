# maribuild

Open implementations of common language-model architectures.

Small language models from the recent literature on looped transformers and mixtures of experts, each written as a short subclass of one GPT, trained by one shared loop on data described in JSON. Every stage records its inputs and their hashes, so a trained model traces back to the documents it learned from.

The repository accompanies two articles in the Bay Information Systems library: [Rolling the Loop Back Up](https://www.bayis.co.uk/library/127-looped-transformers-compiler-loops.html), on looped transformers, and [Experts Made to Order](https://www.bayis.co.uk/library/128-generated-experts.html), on generated experts.

## What it is for

Architecture papers describe their models as changes to a transformer, and the changes are often small: a loop over some layers, a router in place of an MLP, a gate between passes. Here each model is a subclass of `GPT`, and its file holds only the change. The models train on a single consumer GPU with 12GB of memory, in hours, which suits reading them, comparing them and taking them apart. At this size they do not compete with production models.

Comparisons need equal conditions. Every model trains on the same `DataEnvironment`, with the same loop and a token budget set by one rule (20 tokens per compute parameter, after Chinchilla), and is scored in bits per byte, which does not depend on the tokeniser.

The training data is part of what the repository publishes. A `DataEnvironment` pins every source's revision, cap and split, so the exact training, validation and test records behind a model can be rebuilt and checked. An open-weight model gives no way to tell whether a benchmark's questions were in its training data; here the question has an answer, which makes the scores of these models, and the evaluations run against them, open to verification (overlap checks catch copied and lightly edited text, and miss paraphrase).

A trained model leaves the repository as a package in the Hugging Face folder layout: weights, configuration, a model card, its data-flow graph and its provenance, with no code. The baseline exports as a standard GPT-2 that `transformers` loads directly. A package suits any host, including peer-to-peer distribution through [Marigold](https://github.com/bayinfosys/marigold), so training, publishing, fetching and serving a model need no central platform. The aim is a set of libraries from which people build their own model pipelines and distribution networks, alongside the platforms that exist.

## Stages

Each stage reads JSON and writes JSON, so any stage reruns or resumes from its inputs alone.

| Stage | Command | Reads | Writes |
|---|---|---|---|
| Build data | `maribuild data build` | a `DataSpecification` in `specs/data/` | a `DataEnvironment` and token files in `.cache/data` |
| Report on data | `maribuild data report` | every `DataEnvironment` | counts, groups, token statistics in `.cache/data/reports` |
| Train | `maribuild train run` | a `TrainingPlan` in `specs/training/` | a run directory per model in `.cache/models` |
| Evaluate | `maribuild train evaluate` | finished runs | test-split bits per byte, `eval.json` |
| Compare | `maribuild train compare` | a plan's runs | `comparison.csv` and `curves.csv` |
| Package | `maribuild train publish` | finished runs | Hugging Face layout folders in `.cache/dist` |
| Draw | `maribuild models inspect` | the model classes | graphs and a viewer in `docs/models` |

## Quick start

```bash
pip install bayis-maribuild            # or, from a clone: pip install -e ".[test,publish]" && pytest

maribuild data build specs/data/text.json            # FineWeb-Edu and Wikipedia, about 1.7GB of text
maribuild data report text
maribuild train run specs/training/baseline.json     # set "environment" to the file the build printed
maribuild train evaluate specs/training/baseline.json
maribuild train compare specs/training/baseline.json
maribuild train publish specs/training/baseline.json

maribuild models list
maribuild models inspect
python -m http.server -d docs/models                 # then open http://localhost:8000
```

## Common commands

Every command takes a specification file. `--root` moves a stage's output away from `.cache`.

### Data

```bash
maribuild data build specs/data/text.json         # prints the DataEnvironment file it wrote
maribuild data build specs/data/dev.json          # the same sources at 2% of the caps, for quick checks
maribuild data report                             # every environment under .cache/data
maribuild data report text                        # one, by specification name or file stem
```

A training plan names its environment by file, `.cache/data/<name>-<id>.json`, as printed by `data build`. Builds that share a source share its files, so a new mix of downloaded sources builds in seconds.

### Training

```bash
maribuild train run specs/training/gpt-sizes.json        # every run in the plan; finished runs are skipped
maribuild train evaluate specs/training/gpt-sizes.json   # test-split bits per byte for finished runs
maribuild train compare specs/training/gpt-sizes.json    # table, comparison.csv and curves.csv
```

An interrupted run resumes from its last checkpoint when the same command runs again. A run that has started appears in `compare` marked `(running)`, with its latest validation score.

### Packages and diagrams

```bash
maribuild train publish specs/training/gpt-sizes.json              # every finished run
maribuild train publish specs/training/gpt-sizes.json --run gpt-21m
maribuild models list                                              # architectures with parameter counts
maribuild models inspect                                           # graphs for every model into docs/models
maribuild models inspect Gated --dimensions '{"n_layers": 4}'      # one model, at chosen dimensions
python -m http.server -d docs/models                               # then open http://localhost:8000
```

### Several plans, unattended

```bash
export CUDA_VISIBLE_DEVICES=1                       # choose the GPU
nohup sh -c 'for p in learning-rates gpt-sizes data-mix; do
  maribuild train run specs/training/$p.json && maribuild train evaluate specs/training/$p.json
done' > plans.log 2>&1 &

grep "plan \|step " plans.log | tail                # progress
tail -1 .cache/models/*/*/*/steps.jsonl             # latest step of every run
```

### Where things are written

| Path | Contents |
|---|---|
| `.cache/data/<name>-<id>.json` | A `DataEnvironment` |
| `.cache/data/reports/` | Data reports |
| `.cache/data/raw/`, `.cache/data/sources/` | Fetched records, splits and token files, shared between environments |
| `.cache/models/<environment>/<plan>/<run>-<hash>/` | A run: `specification.json`, `steps.jsonl`, `metrics.jsonl`, `checkpoint.pt`, `run.json`, `eval.json` |
| `.cache/models/<environment>/<plan>/` | `comparison.csv` and `curves.csv` from `compare` |
| `.cache/dist/<environment>/<plan>/<run>-<hash>/` | A package from `publish` |
| `docs/models/` | Graphs and the viewer from `models inspect` |

## Running in a container

Each release also publishes an image, `ghcr.io/bayinfosys/maribuild:<version>` (and `:latest`), built on PyTorch's CUDA runtime image. The image holds code only; specifications and `.cache` are mounted from the host, so data, runs and packages stay on disk between containers and a run resumes in a new container. Running it needs the NVIDIA Container Toolkit on the host.

```bash
IMAGE=ghcr.io/bayinfosys/maribuild:latest
alias maribuild-docker='docker run --rm --gpus all --user $(id -u):$(id -g) \
  -v $PWD/specs:/work/specs:ro -v $PWD/.cache:/work/.cache $IMAGE'
mkdir -p .cache
```

Train one model, from data to package:

```bash
maribuild-docker data build specs/data/text.json
maribuild-docker train run specs/training/baseline.json
maribuild-docker train evaluate specs/training/baseline.json
maribuild-docker train publish specs/training/baseline.json
```

Other ways to run it:

```bash
docker run --rm --gpus '"device=1"' ...                      # a chosen GPU
docker run --rm -e HF_TOKEN ...                              # pass a Hugging Face token to data builds
docker run -d --name gpt-sizes --gpus all ... $IMAGE \
  train run specs/training/gpt-sizes.json                     # in the background; docker logs -f gpt-sizes
-v $HOME/my-specs:/work/specs:ro                              # specifications kept anywhere
docker build --build-arg VERSION=0.1.2 -t maribuild .         # build the image locally from a released version
```

The image sets every cache (Hub downloads, tiktoken encodings, compiled kernels) under the mounted `.cache`, so `torch.compile` reuses its kernels across containers, and `--user` keeps the files owned by you.

## Models

| Model | File | Change from its parent |
|---|---|---|
| `GPT` | `gpt.py` | GPT-2 at reduced size; stands in for GPT-1, GPT-3 and nanoGPT |
| `Transformer2017` | `gpt.py` | Post-norm blocks, as in Vaswani et al. (2017) |
| `MoE` | `moe.py` | Each MLP becomes 8 half-width experts, 2 chosen per token by a noisy router (Shazeer et al., 2017) |
| `UniversalTransformer` | `looped.py` | One block run `n_layers` times, with an embedding per pass (Dehghani et al., 2018) |
| `Looped` | `looped.py` | A prelude, a core run 3 times, and a coda |
| `Gated` | `looped.py` | Each pass starts from the prelude's output; a gate that starts closed admits the previous pass |
| `Inkling2Mini` | `looped.py` | `Gated` over `MoE` blocks |
| `Dory` | `looped.py` | The prelude's output added before each pass; only the final pass receives gradients |
| `ExpertTying` | `shared_experts.py` | Groups of 4 layers share one bank of experts |
| `MoRE` | `shared_experts.py` | Adjacent layers pool their experts and route over the pool |
| `UniPool` | `shared_experts.py` | One global pool early in training, then each expert assigned to one layer |
| `LOOM` | `looped_moe.py` | The whole MoE stack looped, with a router per pass |
| `Foil` | `looped_moe.py` | Half the layers with twice the experts, run twice, with attention per pass |

`Dory`, `UniPool` and `LOOM` are sketches, and their docstrings list what the originals add. Koi's Gated DeltaProduct layers, the Looped Prediction Transformer's shared cache and the generated-weight models (HyperNetworks, HyperMoE, IntBMoE, MoEGen, Doc-to-LoRA, the Infinite-Parameter LLM) are planned.

## Design rules

- **Features are subclasses.** A model's constructor takes only `ModelDimensions` and the vocabulary size. A model changes its block through the `Block` class attribute, the order of its blocks through `layers`, and its training behaviour through `loss`, `trainable`, `schedule`, `stats` and `load_base`. Docstrings say what each class shares with its parent.
- **One loop trains everything.** Pre-training and fine-tuning differ only in where the weights start and which of them train.
- **Every record is a pydantic model serialised to JSON.** Token arrays are the exception, stored as flat binary files read through memory maps, with their hashes in JSON.
- **Rebuilt data forces retraining.** Splits are made by scikit-learn over whole groups (a repository, a book, a site), so new documents upstream move old ones between splits. A rebuilt environment gets a new id, and evaluation refuses a run trained on a different id.
- **Budgets follow compute.** Compute parameters are the non-embedding parameters a token passes through, counted once per use: an MoE layer counts the experts it runs, and a looped core counts once per pass. For a dense model the figure equals its non-embedding parameter count.
- **Packages carry no code.** Weights are safetensors and everything else is JSON or Markdown, so a package from an untrusted source carries no executable content.

## Data

A `DataSpecification` names its sources with their weights and byte caps, the split, and the tokenisers. The build fetches, splits and tokenises, writing JSON Lines for documents and a `DataEnvironment` that records the resolved revision of every source. Sources that share settings share files between environments. The default sources, FineWeb-Edu, English Wikipedia and Common Pile's openly licensed Stack v2, download without credentials. Domain sources (medical guidelines, legal text, financial filings) are opt-in and weightable; each records its licence, and the build warns about non-commercial ones.

Tokenisers share one interface and reserve the same special tokens, including the chat roles, so base and instruct runs share a vocabulary: tiktoken's GPT-2 and GPT-4 encodings, and UTF-8 bytes.

## Training

A `TrainingPlan` holds settings shared by every run and a list of runs, each naming what it changes. Runs write to `.cache/models/<environment>/<plan>/<run>-<hash>/`, and any change to a run's settings gives a new directory. A run logs a row per step to `steps.jsonl` and a row per validation to `metrics.jsonl`, and its checkpoint holds model, optimiser, sampler and random-number state, so an interrupted run resumes to the same weights as one that never stopped. A progress bar appears when the output is a terminal.

## Packages

`maribuild train publish` writes each finished run to `.cache/dist/<environment>/<plan>/<run>-<hash>/`: `config.json`, `model.safetensors`, tokeniser files where the tokeniser has a Hugging Face form, a generated `README.md` model card, `graph.json`, a `provenance/` folder holding the specification, run, evaluation and data records, and a `manifest.json` of file sizes and SHA-256 hashes. The baseline is written as a `GPT2LMHeadModel`, and a test checks that `transformers` reproduces its outputs. Other models load with `maribuild.models.load_package(path)`. A package folder torrents as it stands.

## Model diagrams

`maribuild models inspect` traces each model with `torch.fx` into a data-flow graph: attention, MLPs and norms as nodes, residual additions as nodes with two inputs, loops unrolled with shared weights marked. The viewer in `docs/models` draws the graphs from top to bottom with skip connections round the side, collapses each block call to one node until clicked, and needs no external libraries.

## Tests

`pytest` builds a toy `DataEnvironment` with the real build code and checks every model the registry finds for output shape, causality, a loss that reaches every trainable parameter, the loss mask, parameter counts and tracing. It also checks that splits keep groups together, that an interrupted run resumes exactly, that each model's defining property holds (a gated loop at initialisation equals its unlooped equivalent; UniPool routes each layer only to its own experts), and that packages match their manifests and contain no Python.

## Licence

The code is MIT licensed. Training data keeps its own licences, which the data report and each model card list; several require attribution and Wikipedia's carries share-alike terms. A model card leaves the licence of the weights to whoever publishes them.
