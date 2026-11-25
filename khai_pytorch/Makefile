# khai-pytorch: the PyTorch part of the model gear — ops/packs for the model container (its rules are khai's).
# tao-core is this repository's tao-core submodule (khai/tao-khai, pinned): TAO_CORE names it; its khai/
# folder is the `khai` project. tao-data-services is a sibling checkout: TAO_DATA_SERVICES names it
# (default ../../tao-data-services); its khai_data_services/ folder is the `khai-data-services` project.
TAO_CORE ?= ../tao-core
TAO_DATA_SERVICES ?= ../../tao-data-services
KHAI = $(TAO_CORE)/khai
DATA = $(TAO_DATA_SERVICES)/khai_data_services
PY ?= python3.12
VERSION_OF = sed -n 's/^version = "\(.*\)"/\1/p'
CONTRACT_OF = sed -n 's/^CONTRACT_VERSION = \([0-9][0-9]*\).*/\1/p'
# `make wheels` builds the wheels in place, from the checkouts, so a package that is a symlink (khai-data-services'
# ops/tmm -> ../../tao_tmm) is packaged as the checkout has it: with uv when it is installed, else with $(PY) and pip
# (UV= forces pip). KHAI_PYTORCH_IMAGE names the image `make image` builds and `make image-check` checks, as in the
# container tests.
UV := $(shell command -v uv 2>/dev/null)
KHAI_PYTORCH_IMAGE ?= khai-pytorch:dev

# The image check: after each stack's register(), every module of the image's stack packages (its khai.stacks entry
# points) and of khai.op imports in the image, as a Job's loads would, so a module the wheels lack fails the build
# instead of a Job.
define IMAGE_CHECK
import importlib, pkgutil, sys
from importlib.metadata import entry_points
from khai.op.plugins import registries
registries()
packages = sorted({entry.value.split(".")[0] for entry in entry_points(group="khai.stacks")} | {"khai.op"})
failed, count = [], 0
for name in packages:
    for module in pkgutil.walk_packages(importlib.import_module(name).__path__, name + ".", onerror=lambda _: None):
        count += 1
        try:
            importlib.import_module(module.name)
        except Exception as error:
            failed.append(f"{module.name}: {type(error).__name__}: {error}")
print(f"image check: {count - len(failed)} of {count} modules of {', '.join(packages)} import")
for line in failed:
    print(f"  {line}", file=sys.stderr)
sys.exit(1 if failed else 0)
endef
export IMAGE_CHECK
CHECK_IMAGE = docker run --rm --network none --entrypoint python3 $(KHAI_PYTORCH_IMAGE) -c "$$IMAGE_CHECK"

.PHONY: dev dev-ops test test-ops lint wheels image image-check
dev:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	@test -d $(DATA) || { echo 'TAO_DATA_SERVICES is not a checkout of tao-data-services (default ../../tao-data-services)'; exit 1; }
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e "$(KHAI)[op]" -e ".[dev]"

dev-ops:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	@test -d $(DATA) || { echo 'TAO_DATA_SERVICES is not a checkout of tao-data-services (default ../../tao-data-services)'; exit 1; }
	uv venv --python 3.12 .venv-ops
	uv pip install --python .venv-ops/bin/python -e "$(KHAI)[op]" -e "$(DATA)[ops]" -e ".[ops]" \
		"pytest>=8,<10" "pytest-cov>=5,<8"

test:
	.venv/bin/python -m pytest tests/gear tests/config tests/test_no_cross_gear_imports.py

test-ops:
	.venv-ops/bin/python -m pytest tests/ops

lint:
	.venv/bin/lint-imports --config pyproject.toml

wheels:
	@rm -f dist/*.whl && mkdir -p dist
ifneq ($(UV),)
	$(UV) build --wheel --out-dir dist .
	$(UV) build --wheel --out-dir dist $(KHAI)
	$(UV) build --wheel --out-dir dist $(DATA)
else
	@echo 'uv is not installed; building the wheels with $(PY) and pip.'
	$(PY) -m pip wheel --no-deps --disable-pip-version-check --wheel-dir dist . $(KHAI) $(DATA)
endif

image: wheels
	docker build --platform linux/$${ARCH:-amd64} -f docker/Dockerfile \
		--build-arg KHAI_MODELS_VERSION=$$($(VERSION_OF) pyproject.toml) \
		--build-arg KHAI_CORE_VERSION=$$(unzip -p dist/khai-*.whl '*/METADATA' | sed -n 's/^Version: //p') \
		--build-arg KHAI_CONTAINER_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/container.py' | $(CONTRACT_OF)) \
		--build-arg KHAI_CV_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/schema/packs.py' | $(CONTRACT_OF)) \
		-t $(KHAI_PYTORCH_IMAGE) .
	$(CHECK_IMAGE)

image-check:
	$(CHECK_IMAGE)
