# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit MGD setup: python -m khai_pytorch.ops.models.mask_grounding_dino.scripts.setup.

Downloads or copies local BERT text assets, optionally writes the host bindings (``.khai/bindings.json``), and
prints the worker selfcheck. Refuses to copy over an existing asset directory or to overwrite existing bindings.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

from huggingface_hub import snapshot_download

from khai.op.loader import load_manifest
from khai.op.cli import selfcheck

PACK = Path(__file__).resolve().parents[1]


def config(workspace):
    """The manifest defaults with the BERT text encoder at ``<workspace>/.khai/models/bert-base-uncased``."""
    value = deepcopy(load_manifest(PACK)['defaults'])
    value['model']['text_encoder_type'] = str(Path(workspace).resolve() / '.khai/models/bert-base-uncased')
    return value


def bindings(workspace):
    """The host bindings: this pack on an H100 with this interpreter, the manifest's requirements and ``config``."""
    manifest = load_manifest(PACK)
    return [{'id': 'mgd-h100', 'name': 'Mask Grounding DINO on H100', 'model': manifest['id'],
             'pack': str(PACK), 'python': sys.executable, 'python_paths': [], 'timeout_seconds': manifest['runtime']['timeout_s'],
             'simulation': False, 'requirements': deepcopy(manifest['requirements']), 'config': config(workspace)}]


def main(argv=None):
    """Copy or download the BERT text assets, write the bindings when asked, and print the worker selfcheck."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    parser.add_argument('--download-text', action='store_true')
    parser.add_argument('--text-source', type=Path, help='Copy local BERT assets instead of downloading')
    parser.add_argument('--write-bindings', action='store_true')
    args = parser.parse_args(argv)
    root = args.workspace.resolve() / '.khai'
    if args.text_source:
        destination = root / 'models/bert-base-uncased'
        if destination.exists():
            raise ValueError('Text asset directory already exists; refusing to overwrite it')
        shutil.copytree(args.text_source, destination, symlinks=False)
    elif args.download_text:
        snapshot_download('google-bert/bert-base-uncased', local_dir=root / 'models/bert-base-uncased',
                          allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt'])
    if args.write_bindings:
        destination = root / 'bindings.json'
        root.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError('Bindings already exist; refusing to overwrite them')
        destination.write_text(json.dumps(bindings(args.workspace), indent=2) + '\n')
        print('Bindings saved: ' + str(destination))
    print(json.dumps(selfcheck(PACK, config(args.workspace)), indent=2))


if __name__ == '__main__':
    main()
