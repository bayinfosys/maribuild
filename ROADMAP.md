# maribuild roadmap: a Qwen3.6-style model, new tasks, and costing

Status: plan, 26 December 2026. Companion to the maribuild repository (https://github.com/bayinfosys/maribuild) and `BACKLOG.md`; items here are candidates for the backlog in workplan format.

The roadmap has one aim: a client can bring data and a budget, and receive a model built from JSON specifications in a pinned container, with every input attested. A Qwen3.6-style model is the far end of that range; a 1B specialist classifier is the near end. Both run on the same pipeline, and the pipeline needs three kinds of change to cover the range: new model modules, new training objectives (with their data and metrics), and systems work for scale.

## The target

Qwen3.6 was released in April 2026 in two open-weight variants under Apache 2.0:

- **Qwen3.6-27B**, dense: 64 layers, 48 Gated DeltaNet (linear attention) layers and 16 gated attention layers with grouped-query attention, in a 3:1 pattern; dense feed-forward blocks; 262,144-token native context (about 1M with YaRN).
- **Qwen3.6-35B-A3B**, sparse: 40 layers in the same 3:1 pattern; mixture of experts with 256 experts, 8 routed plus 1 shared active per token, about 3B active parameters; an optional multi-token prediction (MTP) layer that drafts tokens for the decoder to verify.

Both are vision-language models (`Qwen3_5ForConditionalGeneration` in transformers). The model cards do not disclose the pretraining token count or the post-training methods.

Sources: Raschka, LLM Architecture Gallery (Qwen3.6 27B and 35B-A3B pages); NVIDIA NeMo AutoModel coverage page for Qwen3.6.

## Architecture changes

New model styles are additions. A model in maribuild is a subclass registered by name, built from modules, and a training plan selects it by name with its dimensions. Nothing in the data or training stages changes for a new decoder-only language model. The Qwen3.6 family needs these modules, each small and testable alone:

| Module | Replaces or adds | Notes |
|---|---|---|
| RMSNorm | LayerNorm | A few lines. |
| Rotary positions (RoPE), with YaRN scaling | Learned positions | YaRN only matters for long-context stages. |
| SwiGLU feed-forward | GELU MLP | Three matrices in place of two; hidden width set to keep parameters equal. |
| Grouped-query attention, QK-norm | Full multi-head attention | KV heads become a dimension. |
| Gated attention | Adds an output gate on attention | A sigmoid gate on the attention output, per head. |
| Gated DeltaNet | New linear-attention layer | The one hard module. A plain PyTorch recurrence is correct but slow; training speed needs a chunked kernel (the `flash-linear-attention` Triton kernels are the usual source). |
| Hybrid layer pattern | Uniform stack | A layer list in the dimensions, e.g. three DeltaNet layers then one attention layer. |
| Fine-grained MoE with a shared expert | 8 experts, top-2 | Many narrow experts, top-k routing, one always-on expert; a load-balancing scheme matching the reference implementation. |
| Multi-token prediction head | Adds a second loss | An extra layer predicting the token after next; its loss is weighted into training and the layer can be dropped at export. |
| Qwen tokeniser | GPT-2 and cl100k | Loaded from the published tokenizer files; our specials map onto its chat tokens. |

Two procedures prove the modules, as the GPT-2 equivalence test proved `GPT`:

1. **Logit equivalence.** Build a tiny Qwen3.6 configuration in transformers, copy its weights into our model, and match logits. This proves the architecture, independent of scale.
2. **Small-scale comparison.** Train a `Qwen36` model at 21M and 38M beside `GPT` on the existing environments, at matched compute parameters. This shows whether the modules help at our scale before any money is spent.

Export follows the same path as `GPT`: a model that matches the transformers class exactly can be published in that class's layout, so vLLM and SGLang load it directly.

## Phases

**Phase 1: parity at small scale (local GPUs).** The modules above, the equivalence test, and the 21M/38M comparison. Gated DeltaNet first in plain PyTorch, then with the kernel. No systems changes.

**Phase 2: 1B to 3B on one GPU (AWS credits).** A larger environment (FineWeb-Edu and code at tens of billions of tokens), the container on p5.4xlarge or g6e instances, spot with exact resume. A 1B model at 20 tokens per parameter costs a few hundred dollars (see costing). This phase produces the first model worth publishing and the first measured cost per token on rented hardware.

**Phase 3: one node, several GPUs.** FSDP2 sharding, activation checkpointing, and a distributed sampler that keeps resume exact. Expert parallelism for the MoE variant. Targets 3B to 8B dense, or a small sparse model. Post-training (SFT on conversations, then preference optimisation) joins here, since a base model alone is not a deliverable for most clients.

**Phase 4: several nodes.** Multi-host launch, sharded checkpoints, fault tolerance. Long-context training stages with YaRN. This is the phase at which a 27B dense or 35B-A3B model becomes possible, and also the phase whose cost is set by the client's budget rather than ours.

**Phase 5: vision.** A vision encoder and projector in front of the language model, an image-text data environment, and a two-stage recipe (train the projector with the language model frozen, then train together). Qwen3.6 is a VLM, so parity with it ends here.

## Other architectures

The pipeline today assumes one objective: next-token prediction on text, measured in bits per byte. Each new family below needs a new objective, which brings its own data records and its own metric. The structural change is to make the objective a field of the training specification, with each objective naming the data it accepts and the metrics it reports. Model modules then follow as subclasses, as now.

| Family | Objective | Data records | Metric | Examples |
|---|---|---|---|---|
| Encoder-only language model | Masked language modelling (bidirectional attention) | Text, as now | Masked-token bits per byte | BERT, ModernBERT |
| Sequence classifier | Classification head on an encoder | Text plus label | Accuracy, F1, calibration | Fine-tuned ModernBERT |
| Token labelling (text segmentation, NER, PII) | Per-token classification | Text plus span labels | Span F1 | GLiNER, spaCy pipelines |
| Image segmentation | Per-pixel classification | Image plus mask | IoU, Dice | U-Net, SegFormer |
| Vision-language model | Next-token prediction on text conditioned on images | Image plus text | Bits per byte on text, plus task benchmarks | Qwen3.6, PaliGemma |

The encoder-only language model is the cheapest addition, since it reuses the text environments unchanged: one new attention mask, one new objective and a classification head. It also serves the most client work: classification, routing, PII detection and redaction are encoder tasks, and they are the tasks a private model most often needs. Labelled data then becomes the deliverable's main input, which suits the attestation story, since the labels are the client's own.

Images need a new data environment: image shards with content hashes, split by group as text is, with captions or masks as companion records. That is shared work for both segmentation and VLMs, so it is one backlog item ahead of either.

## Costing and quotation

The training time for a dense model follows from three numbers: parameters, tokens and sustained throughput.

    FLOPs   = 6 x N_active x D          (D = r x N, r tokens per parameter)
    hours   = FLOPs / (peak x MFU) / 3600
    cost    = hours x price per GPU-hour

`N_active` is the compute parameter count maribuild already measures (for MoE, the router plus the active experts). Memory, and therefore the number of GPUs, follows from total parameters: weights, gradients and AdamW states take about 16 bytes per parameter before activations.

At one H100 (989 TFLOP/s dense bf16 peak), 40% model FLOPs utilisation, and the p5.4xlarge on-demand price of $6.88 an hour in us-east-1 (capacity blocks list $4.326):

| Model | r | Tokens | GPU-hours | Cost (on demand) |
|---|---|---|---|---|
| 1B dense | 20 | 20B | 84 | $580 |
| 3B dense | 20 | 60B | 760 | $5,200 |
| 3B dense | 100 | 300B | 3,800 | $26,000 |
| 35B total, 3B active | 20 (on total) | 700B | 8,900 | $61,000 |
| 27B dense | 20 | 540B | 61,000 | $420,000 |
| 27B dense | 1,000 | 27T | 3,070,000 | $21,000,000 |

The table omits attention FLOPs (small at these context lengths), utilisation losses across nodes (lower MFU on several hosts), post-training, evaluation, failed runs and storage. A quote multiplies the training line by an allowance for these, which our own runs will measure.

The 20-tokens-per-parameter row is compute-optimal for a fixed training budget; it is not what a client wants to run. Released models train far past it to make inference cheaper, and a 27B model at r = 20 would be noticeably weaker than Qwen3.6-27B. A quotation therefore states the token budget as the main lever, with its cost beside it.

The data line of a quote follows from the same numbers: D tokens is roughly 4 bytes per token of English text, so 540B tokens is about 2TB of cleaned text, delivered as JSONL documents (an id, the text, a source and a licence per record) or, for post-training, as conversations in our chat format.

Two offers fall out of this, and they differ in what the client can attest:

- **A model trained from scratch** on the client's data plus attested open data. Every training document is known, so contamination and membership checks are possible. Realistic sizes for most budgets are 1B to 3B, or a small sparse model.
- **A fine-tune of Qwen3.6** (Apache 2.0) on the client's data. Far cheaper and far more capable, but the base model's pretraining data is undisclosed, so the attestation covers only the fine-tuning stage. This is the open-weights versus open-training distinction of draft 129, priced.

A `maribuild cost PLAN --gpu h100 --price 6.88` command computes the table from a training plan, using the measured compute parameters and, once runs exist on the hardware, the measured throughput in place of the 40% assumption. Comparing providers (AWS, GCP, vast.ai and others) then needs only a price per GPU-hour per GPU type.

## Backlog candidates

- Qwen-style modules (RMSNorm, RoPE with YaRN, SwiGLU, GQA with QK-norm, gated attention).
- Gated DeltaNet, plain then kernel.
- Hybrid layer patterns.
- Fine-grained MoE with a shared expert; multi-token prediction.
- Qwen tokeniser.
- Transformers equivalence test for Qwen3.6.
- Objectives as a field of the training specification.
- Encoder-only models and masked language modelling.
- Classification and token-labelling objectives with labelled data records.
- Image data environments.
- Image segmentation.
- `maribuild cost`.
- (Existing: multi-GPU, multi-host, post-training, preference optimisation, VLMs, data sources.)
