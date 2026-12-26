# maribuild in a CUDA PyTorch image. The image holds code only: mount specs/
# (read-only) and .cache/ (data, runs, packages) from the host.
#
#   docker run --gpus all --user $(id -u):$(id -g) \
#     -v $PWD/specs:/work/specs:ro -v $PWD/.cache:/work/.cache \
#     ghcr.io/bayinfosys/maribuild:VERSION train run specs/training/baseline.json

ARG BASE=pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime
FROM ${BASE}

ARG VERSION
RUN test -n "$VERSION" || (echo "build with --build-arg VERSION=<maribuild version>" && exit 1) \
 && pip install --break-system-packages --no-cache-dir "bayis-maribuild[publish]==${VERSION}"

# Every cache under the mounted .cache, so downloads and compiled kernels persist
# between containers and files belong to the user given with --user.
ENV HOME=/work \
    HF_HOME=/work/.cache/huggingface \
    HF_HUB_CACHE=/work/.cache/data/hub \
    TIKTOKEN_CACHE_DIR=/work/.cache/tiktoken \
    TORCHINDUCTOR_CACHE_DIR=/work/.cache/compile/inductor \
    TRITON_CACHE_DIR=/work/.cache/compile/triton

WORKDIR /work
ENTRYPOINT ["maribuild"]
CMD ["--help"]
