# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read BOP triangle meshes in ASCII and binary PLY 1.0."""

from pathlib import Path

import numpy as np

_TYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "i2",
    "ushort": "u2",
    "int": "i4",
    "uint": "u4",
    "float": "f4",
    "double": "f8",
}
_TYPES.update({np.dtype(code).name: code for code in _TYPES.values()})
_FORMATS = {"ascii": "=", "binary_little_endian": "<", "binary_big_endian": ">"}
_VERTEX = {
    key: 1
    for key in ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "texture_u", "texture_v", "u", "v", "s", "t"]
}


def _header(stream):
    """Read ordered element declarations, scalar/list types, and texture filenames."""
    if stream.readline().strip() != b"ply":
        raise ValueError("Missing PLY signature")
    version = stream.readline().split()
    if len(version) != 3 or version[0] != b"format" or version[2] != b"1.0":
        raise ValueError("Expected a PLY 1.0 format declaration")
    order = _FORMATS[version[1].decode("ascii")]
    elements, textures = {}, []
    for line in stream:
        line = line.decode("utf-8").strip()
        words = line.split()
        if not words:
            continue
        if words == ["end_header"]:
            return order, elements, textures
        if words[0] == "comment":
            if len(words) > 2 and words[1].lower() == "texturefile":
                textures.append(line.split(None, 2)[2])
        elif words[0] == "obj_info":
            continue
        elif words[0] == "element" and len(words) == 3:
            name, count = words[1], int(words[2])
            if name in elements or count < 0:
                raise ValueError(f"Invalid element declaration: {words}")
            properties = {}
            elements[name] = (count, properties)
        elif words[0] == "property" and elements and (len(words) == 3 or (len(words) == 5 and words[1] == "list")):
            name = words[-1]
            item = np.dtype(order + _TYPES[words[-2]])
            count_type = np.dtype(order + _TYPES[words[2]]) if len(words) == 5 else None
            if name in properties or (count_type is not None and count_type.kind not in "iu"):
                raise ValueError(f"Invalid property declaration: {words}")
            properties[name] = (item, count_type)
        else:
            raise ValueError(f"Unexpected PLY header line: {words}")
    raise ValueError("Missing end_header")


def _binary_records(stream, count, properties, wanted, remaining):
    """Read fixed-width binary elements in bulk, verifying the count prefix on each triangle/UV list."""
    fields, lengths, names = [], {}, {}
    for index, (name, (item, count_type)) in enumerate(properties.items()):
        key = f"p{index}"
        names[name] = key
        if count_type is None:
            fields.append((key, item))
        else:
            length = wanted[name]
            lengths[key] = length
            fields.extend([(key + "_count", count_type), (key, item, (length,))])
    dtype = np.dtype(fields)
    if count * dtype.itemsize > remaining:
        raise ValueError("Truncated PLY binary element")
    if not wanted:
        stream.seek(count * dtype.itemsize, 1)
        return {}
    records = np.fromfile(stream, dtype=dtype, count=count)
    for key, length in lengths.items():
        if np.any(records[key + "_count"] != length):
            raise ValueError(f"Expected a PLY list with {length} values per face")
    return {name: records[names[name]] for name in wanted}


def _read_element(stream, count, properties, selected, order, file_size):
    """Keep requested scalar or fixed-length columns while consuming every declared property."""
    wanted = {key: selected[key] for key in properties if key in selected}
    for name, length in wanted.items():
        if (properties[name][1] is None) != (length == 1):
            raise ValueError(f"Unexpected PLY property type for {name}")
    fixed_width = all(size is None or name in wanted for name, (_, size) in properties.items())
    if properties and order != "=" and fixed_width:
        return _binary_records(stream, count, properties, wanted, file_size - stream.tell())
    if count > file_size - stream.tell():
        raise ValueError("Truncated PLY element")
    columns = {
        key: np.empty((count,) if length == 1 else (count, length), dtype=properties[key][0])
        for key, length in wanted.items()
    }
    for row in range(count):
        tokens = stream.readline().split() if order == "=" else None
        offset = 0
        for name, (item, count_type) in properties.items():
            length = 1
            if count_type is not None:
                if tokens is None:
                    length = int(np.frombuffer(stream.read(count_type.itemsize), count_type, 1)[0])
                else:
                    length = int(tokens[offset])
                    offset += 1
            if length < 0 or (name in wanted and length != wanted[name]):
                raise ValueError(f"Invalid PLY list length for {name}: {length}")
            if tokens is None:
                nbytes = length * item.itemsize
                if nbytes > file_size - stream.tell():
                    raise ValueError("Truncated PLY property")
                if name not in wanted:
                    stream.seek(nbytes, 1)
                    continue
                values = np.frombuffer(stream.read(nbytes), item, length)
            else:
                values = tokens[offset:offset + length]
                offset += length
            if name in wanted:
                columns[name][row] = values[0] if count_type is None else values
        if tokens is not None and offset != len(tokens):
            raise ValueError("Invalid PLY ASCII element row")
    return columns


def read_mesh(path):
    """Return BOP vertex/face columns and TextureFile names for an ASCII or binary PLY mesh."""
    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        try:
            order, elements, textures = _header(stream)
            face = {"vertex_indices": 3, "vertex_index": 3}
            if textures:
                face["texcoord"] = 6
            selected = {"vertex": _VERTEX, "face": face}
            result = {
                name: _read_element(stream, count, props, selected.get(name, {}), order, file_size)
                for name, (count, props) in elements.items()
            }
            if not {"x", "y", "z"} <= result["vertex"].keys():
                raise ValueError("Missing vertex coordinates")
            if not {"vertex_index", "vertex_indices"} & result["face"].keys():
                raise ValueError("Missing triangle indices")
            return result["vertex"], result["face"], textures
        except (ValueError, KeyError, IndexError, OverflowError) as exc:
            raise ValueError(f"{path}: invalid BOP PLY mesh ({exc})") from exc
