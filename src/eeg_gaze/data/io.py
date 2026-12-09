"""Read-only, bounded-memory access to the original numeric NPZ."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def open_npz(path: Path):
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != {'EEG.npy', 'labels.npy'}:
            raise ValueError('Unexpected NPZ members')
        info = archive.getinfo('EEG.npy')
        if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
            raise ValueError('Expected an unencrypted, stored EEG.npy')
        with archive.open('labels.npy') as stream:
            labels = np.load(stream, allow_pickle=False)
    with path.open('rb') as stream:
        stream.seek(info.header_offset)
        header = stream.read(30)
        if header[:4] != b'PK\x03\x04':
            raise ValueError('Invalid local ZIP header')
        name_length, extra_length = struct.unpack_from('<HH', header, 26)
        member_start = info.header_offset + 30 + name_length + extra_length
        stream.seek(member_start)
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported NPY version')
        offset = stream.tell()
    if fortran or dtype.hasobject or len(shape) != 3:
        raise ValueError('Unexpected EEG schema')
    if dtype.str != '<f8':
        raise ValueError('This reproducibility contract requires little-endian float64 EEG')
    if offset - member_start + math.prod(shape) * dtype.itemsize != info.file_size:
        raise ValueError('NPY size mismatch')
    eeg = np.memmap(path, mode='r', offset=offset, dtype=dtype, shape=shape)
    if labels.shape != (shape[0], 3) or shape[1:] != (500, 129):
        raise ValueError('Unexpected sample/label dimensions')
    if not np.isfinite(labels).all():
        raise ValueError('Nonfinite labels')
    return eeg, labels, {'shape': list(shape), 'dtype': dtype.str, 'data_offset': offset}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def emit(event: str, **payload) -> None:
    print(json.dumps({'event': event, **payload}, ensure_ascii=True, allow_nan=False), flush=True)
