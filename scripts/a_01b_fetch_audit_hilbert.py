"""Fetch official Hilbert NPZ and audit only authorized development labels.

Archive hashing/CRC reads opaque bytes. Only numeric NPY headers and labels at
frozen train/validation indices are decoded; no EEG values or held-out targets
are accessed. Index/label equality is necessary alignment evidence, not proof
of the upstream continuous-record feature transform or channel ordering.
"""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import struct
import sys
from urllib.parse import urlencode, urlparse
import zipfile

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from eeg_gaze.development_data import load_development_split
from eeg_gaze.data.io import sha256_file, write_json

DATA_ROOT = ROOT.parent / 'EEGEYENET DATA'
NAME = 'Position_task_with_dots_synchronised_min_hilbert.npz'
ARCHIVE = DATA_ROOT / NAME
RAW = DATA_ROOT / 'Position_task_with_dots_synchronised_min.npz'
SPLIT = ROOT / 'artifacts/a0_20261022'
OUTPUT = ROOT / 'artifacts/part_a_development/hilbert_audit.json'
FILE_ID = '1zGrKyMqvt1l5UutjLS3au3KNo4JUrxYf'
EXPECTED_BYTES = 44_817_296
DOWNLOAD = 'https://drive.usercontent.google.com/download?' + urlencode(
    {'id': FILE_ID, 'export': 'download', 'confirm': 't'})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def emit(event, **values):
    print(json.dumps({'event': event, **values}), flush=True)


def stat_key(path):
    s = path.stat()
    return (s.st_size, s.st_mtime_ns, s.st_ctime_ns)


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.inputs = {}
        self.inside = False

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'form' and values.get('id') == 'download-form':
            self.action = values.get('action')
            self.inside = True
        elif tag == 'input' and self.inside and values.get('name'):
            self.inputs[values['name']] = values.get('value', '')

    def handle_endtag(self, tag):
        if tag == 'form':
            self.inside = False


def fetch():
    require(DATA_ROOT.resolve() in ARCHIVE.resolve().parents, 'Unsafe destination')
    if ARCHIVE.exists():
        require(ARCHIVE.stat().st_size == EXPECTED_BYTES,
                'Existing final archive has unexpected size; refusing overwrite')
        return {'downloaded': False, 'existing_archive_reused': True}
    part = ARCHIVE.with_suffix('.npz.part')
    require(not part.exists(), 'Existing partial file preserved; refusing overwrite')
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    response = session.get(DOWNLOAD, timeout=(20, 60), stream=True)
    response.raise_for_status()
    try:
        if 'text/html' in response.headers.get('content-type', ''):
            html = bytearray()
            for chunk in response.iter_content(65536):
                html.extend(chunk)
                require(len(html) <= 262144, 'Unexpected large confirmation page')
            parser = DownloadForm()
            parser.feed(html.decode('utf-8', errors='replace'))
            response.close()
            require(parser.action and urlparse(parser.action).scheme == 'https'
                    and urlparse(parser.action).hostname == 'drive.usercontent.google.com',
                    'No recognized official Drive download confirmation')
            require(parser.inputs.get('id') == FILE_ID, 'Confirmation file ID changed')
            response = session.get(parser.action, params=parser.inputs,
                                   timeout=(20, 60), stream=True)
            response.raise_for_status()
        require('text/html' not in response.headers.get('content-type', ''),
                'Drive returned HTML instead of the archive')
        length = response.headers.get('content-length')
        if length is not None:
            require(int(length) == EXPECTED_BYTES, 'Unexpected HTTP archive size')
        count = 0
        digest = hashlib.sha256()
        with part.open('xb') as out:
            for chunk in response.iter_content(1024 * 1024):
                if not chunk:
                    continue
                count += len(chunk)
                require(count <= EXPECTED_BYTES, 'Download exceeds declared metadata size')
                if count == len(chunk):
                    require(chunk.startswith(b'PK\x03\x04'), 'Not a ZIP/NPZ download')
                out.write(chunk)
                digest.update(chunk)
            out.flush()
            os.fsync(out.fileno())
        require(count == EXPECTED_BYTES, 'Incomplete archive download; partial preserved')
        with zipfile.ZipFile(part) as archive:
            require(archive.testzip() is None, 'Downloaded archive failed CRC')
        require(not ARCHIVE.exists(), 'Final archive appeared; refusing overwrite')
        # Path.rename on Windows refuses to replace an existing final file.
        part.rename(ARCHIVE)
        return {'downloaded': True, 'bytes': count, 'download_sha256': digest.hexdigest()}
    finally:
        response.close()
        session.close()


def headers_and_crc(path):
    before = stat_key(path)
    require(before[0] == EXPECTED_BYTES, 'Unexpected feature archive size')
    descriptors = {}
    with zipfile.ZipFile(path) as archive, path.open('rb') as stream:
        require(len(archive.infolist()) == 2 and
                set(archive.namelist()) == {'EEG.npy', 'labels.npy'},
                'Unexpected NPZ members')
        require(archive.testzip() is None, 'Archive CRC failed')
        for name in ('EEG.npy', 'labels.npy'):
            info = archive.getinfo(name)
            require(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1,
                    'Read-only offset mapping requires unencrypted stored members')
            stream.seek(info.header_offset)
            local = stream.read(30)
            require(len(local) == 30 and local[:4] == b'PK\x03\x04', 'Invalid ZIP local header')
            names, extra = struct.unpack_from('<HH', local, 26)
            start = info.header_offset + 30 + names + extra
            stream.seek(start)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('Unsupported NPY header version')
            offset = stream.tell()
            require(not fortran and dtype.str == '<f8' and not dtype.hasobject,
                    'Expected C-order little-endian float64 numeric arrays')
            require(offset - start + math.prod(shape) * dtype.itemsize == info.file_size,
                    'NPY header and member size disagree')
            descriptors[name] = {'shape': list(shape), 'dtype': dtype.str,
                                 'offset': offset, 'crc32_hex': f'{info.CRC:08x}',
                                 'bytes': info.file_size, 'compression': 'stored'}
    require(stat_key(path) == before, 'Feature archive changed while auditing')
    require(descriptors['labels.npy']['shape'] == [descriptors['EEG.npy']['shape'][0], 3],
            'Feature label shape differs from expected N x 3')
    return descriptors, before


def audit_alignment(descriptors, original_stat):
    desc = descriptors['labels.npy']
    labels = np.memmap(ARCHIVE, mode='r', dtype=desc['dtype'],
                       offset=desc['offset'], shape=tuple(desc['shape']))
    results = {}
    try:
        for split in ('train', 'validation'):
            emit('loading_frozen_development_split', split=split)
            with load_development_split(RAW, SPLIT, split) as dataset:
                count = 0
                ids_bad, xy_bad = [], []
                nonfinite = 0
                id_groups = {}
                digest = hashlib.sha256()
                index_digest = hashlib.sha256(dataset.indices.tobytes())
                for position in range(len(dataset)):
                    source = dataset.source_index(position)
                    require(source < desc['shape'][0], 'Feature row index out of bounds')
                    # The sole feature-label indexing operation: authorized indices only.
                    row = np.array(labels[source], dtype=np.float64, copy=True)
                    target = dataset.target_xy(position, dtype=np.float64)
                    if row[0] != dataset._stored_ids[position]:
                        ids_bad.append(source)
                    if not np.array_equal(row[1:3], target):
                        xy_bad.append(source)
                    nonfinite += int(not np.isfinite(row).all())
                    if np.isfinite(row[0]):
                        feature_id = str(float(row[0]))
                        group = id_groups.setdefault(feature_id, {
                            'rows': 0, 'physical_subject_ids': set(),
                            'raw_stored_record_ids': set()})
                        group['rows'] += 1
                        group['physical_subject_ids'].add(dataset.subject_id(position))
                        group['raw_stored_record_ids'].add(float(dataset._stored_ids[position]))
                    digest.update(row.tobytes())
                    count += 1
                results[split] = {
                    'rows_checked': count, 'stored_id_mismatch_count': len(ids_bad),
                    'xy_exact_mismatch_count': len(xy_bad), 'nonfinite_label_rows': nonfinite,
                    'first_mismatched_indices': sorted(set(ids_bad + xy_bad))[:20],
                    'selected_labels_sha256': digest.hexdigest(),
                    'selected_indices_sha256': index_digest.hexdigest(),
                    'raw_archive_sha256': dataset.archive_sha256,
                    'exact_by_index': not ids_bad and not xy_bad and nonfinite == 0,
                    'development_only_feature_id_groups': {
                        key: {'rows': group['rows'],
                              'physical_subject_ids': sorted(group['physical_subject_ids']),
                              'raw_stored_record_ids': sorted(group['raw_stored_record_ids'])}
                        for key, group in sorted(id_groups.items(), key=lambda item: float(item[0]))},
                }
                emit('development_alignment_checked', split=split,
                     **{key: value for key, value in results[split].items()
                        if key != 'development_only_feature_id_groups'})
    finally:
        labels._mmap.close()
    require(stat_key(ARCHIVE) == original_stat, 'Feature archive changed during alignment')
    return results


def main():
    report = {
        'schema_version': 1, 'archive': str(ARCHIVE), 'filename': NAME,
        'official_osf_metadata_url': 'https://api.osf.io/v2/files/bmrn9/',
        'drive_file_id': FILE_ID,
        'drive_view_url': f'https://drive.google.com/file/d/{FILE_ID}/view',
        'expected_metadata_size_bytes': EXPECTED_BYTES,
        'test_evaluated': False, 'test_targets_decoded': False,
        'excluded_targets_decoded': False, 'eeg_values_decoded': False,
        'feature_values_decoded': False,
        'opaque_archive_bytes_read_for_hash_and_crc': True,
        'script_sha256': sha256_file(Path(__file__)),
    }
    try:
        report['fetch'] = fetch()
        emit('archive_available', **report['fetch'])
        descriptors, before = headers_and_crc(ARCHIVE)
        report['headers'] = descriptors
        report['sha256'] = sha256_file(ARCHIVE)
        require(stat_key(ARCHIVE) == before, 'Feature archive changed while hashing')
        report['zip_crc_valid'] = True
        report['feature_axis'] = {
            'shape_after_sample_axis': descriptors['EEG.npy']['shape'][1:],
            'phase_amplitude_channel_order_verified': False,
            'Cz_feature_indices_verified': False,
            'note': 'Shape alone does not establish amplitude/phase semantics or channel identities.'}
        report['development_alignment'] = audit_alignment(descriptors, before)
        report['all_development_labels_exact_by_index'] = all(
            r['exact_by_index'] for r in report['development_alignment'].values())
        report['all_development_xy_exact_by_index'] = all(
            r['xy_exact_mismatch_count'] == 0 and r['nonfinite_label_rows'] == 0
            for r in report['development_alignment'].values())
        report['all_development_stored_ids_equal'] = all(
            r['stored_id_mismatch_count'] == 0
            for r in report['development_alignment'].values())
        feature_to_subject = {}
        subject_to_feature = {}
        feature_to_split = {}
        conflicts = []
        for split, details in report['development_alignment'].items():
            for feature_id, group in details['development_only_feature_id_groups'].items():
                subjects = group['physical_subject_ids']
                if len(subjects) != 1:
                    conflicts.append({'feature_id': feature_id, 'subjects': subjects})
                    continue
                subject = subjects[0]
                if feature_id in feature_to_subject and feature_to_subject[feature_id] != subject:
                    conflicts.append({'feature_id': feature_id, 'reason': 'multiple subjects'})
                if subject in subject_to_feature and subject_to_feature[subject] != feature_id:
                    conflicts.append({'subject_id': subject, 'reason': 'multiple feature IDs'})
                if feature_id in feature_to_split and feature_to_split[feature_id] != split:
                    conflicts.append({'feature_id': feature_id, 'reason': 'cross-split ID'})
                feature_to_subject[feature_id] = subject
                subject_to_feature[subject] = feature_id
                feature_to_split[feature_id] = split
        report['development_subject_id_bijection'] = not conflicts
        report['development_subject_id_consistency'] = {
            'observed_unique_feature_ids': len(feature_to_subject),
            'observed_unique_physical_subjects': len(subject_to_feature),
            'feature_id_to_physical_subject': feature_to_subject,
            'feature_id_to_split': feature_to_split,
            'conflicts': conflicts,
            'scope': 'Only frozen train/validation rows; total archive ID count is unknown.'}
        report['feature_pipeline_source_verified'] = False
        report['identity_claim_limit'] = (
            'Exact development XY equality at the same indices and the observed one-to-one mapping '
            'of Hilbert IDs to development subjects are necessary alignment evidence, '
            'not independent proof of the continuous EEG feature pipeline, channel order or every '
            'recording/fixation identity. Test/excluded labels and all EEG/feature values were not decoded.')
        report['status'] = (
            'passed_development_alignment_with_renumbered_ids_feature_pipeline_unverified'
            if report['all_development_xy_exact_by_index'] and report['development_subject_id_bijection']
            else 'failed_development_alignment')
        report['archive_stat_stable'] = stat_key(ARCHIVE) == before
        report['split_validation_sha256'] = sha256_file(SPLIT / 'validation.json')
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_json(OUTPUT, report)
        emit('audit_failed', error=report['error'], artifact=str(OUTPUT))
        raise
    write_json(OUTPUT, report)
    emit('audit_complete', status=report['status'], artifact=str(OUTPUT),
         shape=report['headers']['EEG.npy']['shape'], sha256=report['sha256'])


if __name__ == '__main__':
    main()
