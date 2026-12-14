# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise BOP PLY encodings, optional attributes and prepared-release mesh export."""

import struct
from io import BytesIO

import numpy as np
import pytest
from khai_pytorch.ops.models.foundationpose.dataloader.dataset import _load_mesh
from khai_pytorch.ops.models.foundationpose.dataloader.ply import read_mesh
from khai_pytorch.ops.models.foundationpose.scripts.prepare_release import _model
from PIL import Image


@pytest.mark.parametrize("encoding,order", [("ascii", None), ("binary_little_endian", "<"), ("binary_big_endian", ">")])
def test_textured_face_encodings(tmp_path, encoding, order):
    """Read independent PLY fixtures with extra scalar/list data interleaved among texture and triangle indices."""
    header = (f"ply\nformat {encoding} 1.0\ncomment TextureFile tile blue.png\nobj_info test\n"
              "element vertex 3\nproperty double z\nproperty short extra\nproperty float x\nproperty float y\n"
              "element edge 1\nproperty list uchar ushort neighbors\nproperty int flags\n"
              "element face 1\nproperty list uchar float texcoord\nproperty list uchar int discard\n"
              "property list ushort uint vertex_index\nend_header\n")
    points = [(0, 6, 0, 0), (0, 7, 10, 0), (0, 8, 0, 20)]
    edge = (2, 400, 500, -2)
    face = (6, 0, 0, 1, 0, 0, 1, 2, -5, 9, 3, 2, 0, 1)
    if order:
        body = b''.join(struct.pack(order + 'dhff', *p) for p in points)
        body += struct.pack(order + 'BHHi', *edge) + struct.pack(order + 'B6fB2iH3I', *face)
    else:
        body = ''.join(' '.join(map(str, row)) + '\n' for row in [*points, edge, face]).encode('ascii')
    path = tmp_path / 'obj_000001.ply'
    path.write_bytes(header.encode('ascii') + body)
    color = np.array([[[23, 24, 213]]], dtype=np.uint8)
    Image.fromarray(color).save(tmp_path / 'tile blue.png')
    mesh = _load_mesh(path, {'diameter': 22.36})
    np.testing.assert_array_equal(mesh['texture'], color)
    np.testing.assert_array_equal(mesh['faces'], [[2, 0, 1]])
    np.testing.assert_array_equal(mesh['face_uv'], [[[0, 0], [1, 0], [0, 1]]])
    np.testing.assert_allclose(mesh['center'], [.005, .010, 0], atol=1e-8)


@pytest.mark.parametrize('textured', [False, True])
def test_exported_vertex_attributes(tmp_path, textured):
    """Round-trip scaled release geometry, authored normals, RGB colors and per-vertex UV coordinates."""
    data = {
        "vertices": np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.08, 0]], np.float32),
        "faces": np.array([[1, 2, 0]]),
        "normals": np.array([[0, 0, 1]] * 3, np.float32),
        "colors": np.array([[11, 23, 37], [41, 59, 61], [71, 83, 97]], np.uint8),
    }
    if textured:
        image = BytesIO()
        Image.new('RGB', (1, 1), (9, 19, 29)).save(image, format='PNG')
        data.update(texture=np.frombuffer(image.getvalue(), np.uint8), uv=np.array([[0, 0], [1, 0], [0, 1]], np.float32))
    payload = BytesIO()
    np.savez(payload, **data)
    info = _model(tmp_path, 1, payload.getvalue(), np.array([2, 1, .5], np.float32))
    path = tmp_path / 'obj_000001.ply'
    vertices, faces, names = read_mesh(path)
    np.testing.assert_allclose(vertices['x'], [0, 60, 0], atol=1e-5)
    np.testing.assert_array_equal(faces['vertex_indices'], [[1, 2, 0]])
    mesh = _load_mesh(path, info)
    np.testing.assert_allclose(mesh['center'], [.03, .04, 0], atol=1e-8)
    np.testing.assert_array_equal(mesh['normals'], data['normals'])
    if textured:
        assert names == ['obj_000001.png']
        np.testing.assert_array_equal(mesh['face_uv'], data['uv'][data['faces']])
    else:
        assert not names
        np.testing.assert_allclose(mesh['colors'], data['colors'].astype(np.float32) / 255)


def test_truncated_binary_triangle(tmp_path):
    """A short binary face record must not be accepted as a full triangle."""
    path = tmp_path / 'short.ply'
    header = (b'ply\nformat binary_big_endian 1.0\nelement vertex 0\nproperty float x\n'
              b'element face 1\nproperty list uchar int vertex_indices\nend_header\n')
    path.write_bytes(header + struct.pack('>B2i', 3, 0, 1))
    with pytest.raises(ValueError, match='Truncated'):
        read_mesh(path)
