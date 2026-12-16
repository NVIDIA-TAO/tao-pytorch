# The model container: the operation container (khai.core.cv.container) for the model + data ops —
# the PyTorch base decides which CUDA/PyTorch the packs run on. Built from the repository root
# (make image); the DEFT loop runs on the harness host (khai.harness.cv).
ARG BASE=nvcr.io/nvidia/pytorch:25.09-py3
FROM ${BASE}

# Versions the host checks before any Job (the harness preflight: container and CV contract majors must equal the
# host's); `make image` passes the wheel versions. `khai-op describe` reports the same under
# capabilities.versions. Decision values are not baked in: every Job carries them (khai.op.resolved).
ARG KHAI_MODELS_VERSION=0.1.0.dev0
ARG KHAI_CORE_VERSION=0.1.0.dev3
ARG KHAI_CONTAINER_CONTRACT
ARG KHAI_CV_CONTRACT
LABEL ai.nvidia.khai.container-contract="${KHAI_CONTAINER_CONTRACT}" \
      ai.nvidia.khai.domain="cv" \
      ai.nvidia.khai.stack="model,data" \
      ai.nvidia.khai.entrypoint="khai-op" \
      ai.nvidia.khai.domain.version="${KHAI_MODELS_VERSION}" \
      ai.nvidia.khai.core.version="${KHAI_CORE_VERSION}" \
      ai.nvidia.khai.cv.contract="${KHAI_CV_CONTRACT}"

WORKDIR /opt/khai
COPY dist/*.whl /wheels/
# khai and khai.op install once (their wheels are in dist/); the base's torch satisfies the extras.
RUN pip install --no-cache-dir --find-links /wheels "khai-data-services[ops]" "khai-pytorch[ops]"

# The person detector of the synthetic method's pas-sdg run (zimage_t2i_v2): torchvision's Faster R-CNN v2 COCO
# weights, fetched once here (torch hub checks the digest prefix in the file name), so a generate Job never
# downloads them.
ARG FRCNN_WEIGHTS=fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
RUN python3 -c "import torch; torch.hub.load_state_dict_from_url('https://download.pytorch.org/models/${FRCNN_WEIGHTS}', \
    model_dir='/opt/khai/weights', progress=False, check_hash=True)"
ENV SDG_FRCNN_WEIGHTS=/opt/khai/weights/${FRCNN_WEIGHTS}

ENV KHAI_STACK=model,data

# The mount points (packs.container.roots in khai's defaults) exist and belong to the non-root user, so a Job
# writes its own directory under /khai/jobs without root; the read-only mounts keep the host's ownership.
ARG KHAI_UID=1000
RUN (id -u ${KHAI_UID} >/dev/null 2>&1 || useradd --create-home --uid ${KHAI_UID} khai) \
 && mkdir -p /khai/jobs /khai/data /khai/models /khai/cache /khai/sealed \
 && chown -R ${KHAI_UID} /khai
USER ${KHAI_UID}

ENTRYPOINT ["khai-op"]
CMD ["idle"]
