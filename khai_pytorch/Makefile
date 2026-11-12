# khai-pytorch: the PyTorch part of the model gear — gear rules for the host, ops/packs for the model container.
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

.PHONY: dev dev-ops test test-ops lint wheels image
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
		pytest ">=8,<10" pytest-cov ">=5,<8"

test:
	.venv/bin/python -m pytest tests/gear tests/config tests/test_no_cross_gear_imports.py

test-ops:
	.venv-ops/bin/python -m pytest tests/ops

lint:
	.venv/bin/lint-imports --config pyproject.toml

wheels:
	@mkdir -p dist
	uv build --wheel --out-dir dist .
	uv build --wheel --out-dir dist $(KHAI)
	uv build --wheel --out-dir dist $(DATA)

image: wheels
	docker build --platform linux/$${ARCH:-amd64} -f docker/Dockerfile \
		--build-arg KHAI_MODELS_VERSION=$$($(VERSION_OF) pyproject.toml) \
		--build-arg KHAI_CORE_VERSION=$$(unzip -p dist/khai-*.whl '*/METADATA' | sed -n 's/^Version: //p') \
		--build-arg KHAI_CONTAINER_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/container.py' | $(CONTRACT_OF)) \
		--build-arg KHAI_CV_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/schema/packs.py' | $(CONTRACT_OF)) \
		-t khai-pytorch:dev .
