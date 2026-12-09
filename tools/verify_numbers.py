#!/usr/bin/env python3
"""Audit saved JSON metrics only. Standard library; no EEG, model, or CUDA access.

Default: verify the packaged evidence. --root selects a read-only source tree.
--write-evidence DIR creates packaging provenance (not experiment results).
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

PAPER = 'paper/icee2027_manuscript_v5'
FROZEN = 'artifacts/c_icee_frozen_test_v1'
SIGNAL = 'artifacts/c_full_bank_signal_audit_v1/matched_train'
DERIVED = 'reports/full_bank_signal_interpretation_20261130/derived_summary.json'
G8 = 'artifacts/c_generator_g8_training_v1/g8_memory'
BANK = 'artifacts/c_generator_g8_production_v1/g8_memory_epoch_032_euler_100/best_flow'
MODELS = [('pyramidal_cnn', 'Pyramidal CNN'), ('sf_raw', 'SF-Raw'),
          ('tcnet_no_tcn', 'TCNet without TCN'), ('population_readout', 'Population readout')]
PANELS = {'A': ['real_only_r100', 'synthetic_g8_memory_epoch032',
                'g8_memory_epoch032_head5_to_real', 'real_head5_to_real'],
          'B': ['real_only_r10', 'mixed_r10_g8_memory_epoch032',
                'real_only_r20', 'mixed_r20_g8_memory_epoch032']}
SUBJECTS = {'EP88': 588, 'EP93': 703, 'EP94': 721, 'EP97': 767}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, label):
    if a is None or b is None:
        need(a is b, label)
    else:
        need(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10), f'{label}: {a} != {b}')


class Sources:
    def __init__(self, root):
        self.root = root
        self.hashes = {}
        self.jsons = {}

    def digest(self, path):
        if path not in self.hashes:
            self.hashes[path] = hashlib.sha256((self.root / path).read_bytes()).hexdigest()
        return self.hashes[path]

    def read(self, path):
        if path not in self.jsons:
            self.digest(path)
            self.jsons[path] = json.loads((self.root / path).read_text(encoding='utf-8'))
        return self.jsons[path]

    def reference(self, path, pointer=None):
        item = {'path': path, 'sha256': self.digest(path)}
        if pointer is not None:
            item['json_pointer'] = pointer
        return item

    def value(self, path, pointer):
        value = self.read(path)
        for key in pointer.strip('/').split('/'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value


def audit(root):
    s = Sources(root)
    manifest_path = f'{FROZEN}/frozen_manifest.json'
    summary_path = f'{FROZEN}/summary.json'
    frozen = s.read(manifest_path)
    summary = s.read(summary_path)
    frozen_hash = s.digest(manifest_path)
    need(frozen_hash == '84e860dcef01745d7b1c85d9febba77c0ed817af90b7b230cda83c403afdad32',
         'Frozen manifest differs from approved roster')
    need(summary['status'] == 'completed' and summary['completed_evaluations'] == 140,
         'Final test summary is incomplete')
    need(summary['sd_ddof'] == 1, 'Seed SD must use ddof=1')
    need(summary['frozen_manifest_sha256'] == frozen_hash, 'Summary manifest binding')
    jobs = {x['job_id']: x for x in frozen['jobs']}
    paths = sorted(root.glob(f'{FROZEN}/runs/*/record.json'))
    need(len(jobs) == len(paths) == 140, 'Require exactly 140 records and jobs')
    records = {}
    inventory = []
    groups = collections.defaultdict(list)
    for full in paths:
        path = full.relative_to(root).as_posix()
        r = s.read(path)
        j = r['job']
        need(r['status'] == 'completed', path + ': incomplete')
        need(r['frozen_manifest_sha256'] == frozen_hash, path + ': wrong roster')
        need(j == jobs[j['job_id']], path + ': job differs from frozen roster')
        key = (j['predictor'], j['arm'], j['seed'])
        need(key not in records, path + ': duplicate model/arm/seed')
        records[key] = (r, path)
        groups[(j['predictor'], j['arm'])].append((r, path))
        m = r['metrics']
        need(m['sample_count'] == 2779 and m['pixels_per_mm'] == 2.0, path + ': scoring contract')
        need({k: v['sample_count'] for k, v in m['per_subject'].items()} == SUBJECTS,
             path + ': identifier counts')
        close(m['coordinate_rmse_mm'], math.sqrt(m['mse_mm2']), path + ': RMSE identity')
        close(m['coordinate_rmse_mm'], m['coordinate_rmse_px'] / 2, path + ': pixel conversion')
        close(m['mse_mm2'], sum(x['sample_count'] * x['mse_mm2'] for x in m['per_subject'].values()) / 2779,
              path + ': pooled MSE across identifiers')
        need(j['checkpoint_policy'] == ('last' if j['predictor'] == 'pyramidal_cnn' else 'best'),
             path + ': checkpoint policy')
        need(not r['training_performed'] and not r['calibration_performed'], path + ': forbidden evaluation fitting')
        report_path = j['report_path']
        need(s.digest(report_path) == j['report_sha256'] == j['expected_source_report_sha256'],
             report_path + ': source-training-report hash mismatch')
        training_report = s.read(report_path)
        settings = training_report.get('binding', {}).get('settings', {})
        train_count = training_report.get('binding', {}).get('train_count', training_report.get('train_count', ''))
        inventory.append({
            'job_id': j['job_id'], 'group': j['group'], 'predictor': j['predictor'],
            'arm': j['arm'], 'seed': j['seed'], 'coordinate_rmse_mm': m['coordinate_rmse_mm'],
            'sample_count': m['sample_count'], 'checkpoint_policy': j['checkpoint_policy'],
            'selected_epoch': j['selected_epoch'], 'source_kind': j['source_kind'],
            'train_count': train_count, 'effective_batch_size': settings.get('effective_batch_size', ''),
            'scheduled_updates_per_epoch': math.ceil(train_count / settings['effective_batch_size']) if settings else '',
            'learning_rate': settings.get('learning_rate', ''), 'head_learning_rate': settings.get('head_learning_rate', ''),
            'head_epochs': settings.get('head_epochs', ''), 'full_max_epochs': settings.get('full_max_epochs', ''),
            'max_epochs_including_head': settings.get('max_epochs', ''),
            'fixed_full_budget': settings.get('fixed_full_budget', ''),
            'completed_epoch': training_report.get('epoch', ''),
            'optimizer_steps': training_report.get('optimizer_steps', ''),
            'optimizer_steps_skipped_amp': training_report.get('optimizer_steps_skipped_amp', ''),
            'record_path': path,
            'record_file_sha256': s.digest(path), 'frozen_manifest_sha256': frozen_hash,
            'training_report_path': report_path, 'training_report_sha256': j['report_sha256'],
            'external_checkpoint_path': j['checkpoint_path'],
            'external_checkpoint_sha256_recorded': j['checkpoint_sha256'],
            'prediction_sha256_recorded': r['prediction_sha256']})
    need(collections.Counter(x['group'] for x in inventory) == {'main': 132, 'supplemental': 8},
         'Main/supplemental split must be 132/8')
    summary_rows = {(x['predictor'], x['arm']): (x, name, i)
                    for name in ['main', 'supplemental'] for i, x in enumerate(summary[name])}
    need(len(summary_rows) == 52 and set(summary_rows) == set(groups), 'Summary roster mismatch')
    aggregates = {}
    for key, pairs in sorted(groups.items()):
        pairs.sort(key=lambda p: p[0]['job']['seed'])
        values = [r['metrics']['coordinate_rmse_mm'] for r, _ in pairs]
        seeds = [r['job']['seed'] for r, _ in pairs]
        group = pairs[0][0]['job']['group']
        need(seeds == ([11, 22, 33] if group == 'main' else [11]), 'Wrong seeds: ' + str(key))
        mean, sd = statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None
        row, name, index = summary_rows[key]
        need(name == group and row['seeds'] == seeds and row['n_seeds'] == len(values), 'Summary seed metadata')
        close(mean, row['coordinate_rmse_mm_mean'], str(key) + ': mean')
        close(sd, row['coordinate_rmse_mm_sd'], str(key) + ': sample SD')
        for seed, value in zip(seeds, values):
            close(value, row['per_seed'][str(seed)], str(key) + ': per-seed value')
        for subject in SUBJECTS:
            vals = [r['metrics']['per_subject'][subject]['coordinate_rmse_mm'] for r, _ in pairs]
            close(statistics.mean(vals), row['per_subject'][subject]['coordinate_rmse_mm_mean'], str(key) + subject)
            close(statistics.stdev(vals) if len(vals) > 1 else None,
                  row['per_subject'][subject]['coordinate_rmse_mm_sd'], str(key) + subject + ' SD')
        aggregates[key] = {
            'predictor': key[0], 'arm': key[1], 'group': group, 'seeds': seeds, 'n_seeds': len(seeds),
            'mean': mean, 'sample_sd': sd,
            'formula': 'mean(x); sample SD=sqrt(sum((x-mean(x))**2)/(n-1)); undefined SD for n=1',
            'source_values': values,
            'records': [dict(s.reference(path, '/metrics/coordinate_rmse_mm'), seed=r['job']['seed'],
                             value=r['metrics']['coordinate_rmse_mm']) for r, path in pairs],
            'summary': s.reference(summary_path, f'/{name}/{index}')}
    stored = s.read(f'{PAPER}/tables/test_aggregates.json')
    need(stored['progress']['completed'] == 140, 'Manuscript aggregate progress')
    need(len(stored['test_aggregates']) == 52, 'Manuscript aggregate count')
    for row in stored['test_aggregates']:
        key = row['predictor'], row['arm']
        a = aggregates[key]
        close(row['mean'], a['mean'], str(key) + ': paper mean')
        close(row['sample_sd'], a['sample_sd'], str(key) + ': paper SD')
        need(row['seeds'] == a['seeds'] and row['values'] == a['source_values'], 'Paper seed values')
    cells = []
    table_text = (root / PAPER / 'tables/main_results.tex').read_text(encoding='utf-8')
    for panel, arms in PANELS.items():
        for model, label in MODELS:
            tokens = []
            for col, arm in enumerate(arms, 1):
                a = aggregates[model, arm]
                displayed = f"{a['mean']:.2f} \\pm {a['sample_sd']:.2f}"
                tokens.append('$' + displayed + '$')
                cells.append(dict(a, table='I', panel=panel, row=label, column=col, displayed=displayed))
            need(label + ' & ' + ' & '.join(tokens) in table_text, 'Table I row mismatch: ' + panel + label)
    figure = []
    for model, label in MODELS:
        selections = [('real_only_r' + str(x), x, 'real') for x in [10, 20, 30, 50, 100]]
        selections += [('mixed_r' + str(x) + '_g8_memory_epoch032', x, 'mixture') for x in [10, 20, 30]]
        selections += [('synthetic_g8_memory_epoch032', 0, 'synthetic')]
        for arm, x, series in selections:
            figure.append(dict(aggregates[model, arm], figure=2, panel=label, x_real_percent=x, series=series))
    signal_path = f'{SIGNAL}/comparisons/g8_bank_weighted.json'
    signal_report = s.read(signal_path)
    signal_summary = s.read(f'{SIGNAL}/summary.json')
    need(s.digest(signal_path) == signal_summary['artifact_sha256']['comparisons/g8_bank_weighted.json'],
         'Signal report differs from saved audit summary')
    signal = signal_report['report']['global']
    derived = s.read(DERIVED)
    need(derived['comparisons']['g8_bank_weighted']['global_metrics'] == signal,
         'Derived signal summary differs from original report')
    need(signal['real_rows'] == 9656 and signal['compared_rows'] == 13793 and
         signal['real_weight_sum'] == signal['compared_weight_sum'] == 13793, 'Signal weighting counts')
    need(not signal_summary['access_policy']['outer_test'] and not signal_summary['access_policy']['outer_validation'],
         'Signal audit is a training-reference comparison')
    signal_cells = []
    signal_rows = [
        ('Mean RMS', [('features/rms/real_mean', 'Real'), ('features/rms/compared_mean', 'Synthetic')]),
        ('RMS-feature variance (relative)', [(None, 'Real'), ('features/rms/pooled_variance_ratio', 'Synthetic')]),
        ('PSD RMSE (dB)', [('psd_rmse_db', 'Synthetic')]),
        ('Log-band-power mean RMSE (dB)', [('features/bandpower/mean_rmse', 'Synthetic')]),
        ('Channel mean--horizontal gaze $|r|$', [('gaze/mean/x/real_mean_absolute_correlation', 'Real'),
                                                ('gaze/mean/x/compared_mean_absolute_correlation', 'Synthetic')]),
        ('Channel mean--vertical gaze $|r|$', [('gaze/mean/y/real_mean_absolute_correlation', 'Real'),
                                              ('gaze/mean/y/compared_mean_absolute_correlation', 'Synthetic')])]
    main_text = (root / PAPER / 'main.tex').read_text(encoding='utf-8')
    for label, columns in signal_rows:
        displayed = {'Real': '---', 'Synthetic': '---'}
        for pointer, column in columns:
            value = 1.0 if pointer is None else s.value(signal_path, '/report/global/' + pointer)
            formula = ('real variance divided by itself (reference normalization)' if pointer is None else
                       'saved weighted-training signal statistic, rounded to three decimal places')
            if pointer == 'features/rms/pooled_variance_ratio':
                formula = 'mean_over_channels(weighted_window_variance(synthetic_RMS)) / mean_over_channels(weighted_window_variance(real_RMS))'
            elif pointer in ['features/rms/real_mean', 'features/rms/compared_mean']:
                formula = 'mean_over_channels(weighted_mean_over_windows(sqrt(mean_over_time(signal**2))))'
            elif pointer == 'psd_rmse_db':
                formula = 'sqrt(mean_over_channels_and_bins((10*log10(floored_weighted_mean_synthetic_PSD) - 10*log10(floored_weighted_mean_real_PSD))**2))'
            elif pointer == 'features/bandpower/mean_rmse':
                formula = 'sqrt(mean_over_channel_band_features((weighted_mean_synthetic_log10_bandpower_db - weighted_mean_real_log10_bandpower_db)**2))'
            elif pointer and pointer.startswith('gaze/'):
                formula = 'mean_over_valid_channels(abs(weighted_Pearson(channel_mean, gaze_axis))) after within-identifier weighted centering'
            displayed[column] = f'{value:.3f}'
            signal_cells.append({'table': 'II', 'row': label, 'column': column, 'value': value,
                                 'displayed': displayed[column], 'formula': formula, 'source_values': [value],
                                 'source': s.reference(signal_path, '/report/global/' + (pointer or 'features/rms')),
                                 'crosscheck': s.reference(DERIVED, '/comparisons/g8_bank_weighted/global_metrics/' + (pointer or 'features/rms'))})
        need(label + ' & ' + displayed['Real'] + ' & ' + displayed['Synthetic'] in main_text, 'Table II row: ' + label)
    comparisons = []
    for model, label in MODELS:
        for treatment, control, name, single in [
                ('synthetic_g8_memory_epoch032', 'real_only_r100', 'TSTR excess over full real', False),
                ('mixed_r30_g8_memory_epoch032', 'real_only_r30', '30% mixture change', False),
                ('real_plus_g8_memory_epoch032', 'real_only_r100', 'full-real 1:1 supplementation change', True),
                ('mixed_r50_g8_memory_epoch032', 'real_only_r50', '50% mixture change', True)]:
            if single:
                pair = [records[model, arm, 11] for arm in [treatment, control]]
                vals = [p[0]['metrics']['coordinate_rmse_mm'] for p in pair]
                refs = [s.reference(p[1], '/metrics/coordinate_rmse_mm') for p in pair]
            else:
                pair = [aggregates[model, arm] for arm in [treatment, control]]
                vals = [a['mean'] for a in pair]
                refs = [a['records'] for a in pair]
            comparisons.append({'claim': name, 'predictor': model, 'treatment': treatment, 'control': control,
                                'seed_scope': [11] if single else [11, 22, 33], 'formula': 'treatment - control',
                                'source_values': vals, 'value': vals[0] - vals[1],
                                'displayed_signed_mm': f'{vals[0]-vals[1]:+.2f}', 'sources': refs})
    counts = []
    for treatment, control, models, use_subjects, expected in [
            ('mixed_r10_g8_memory_epoch032', 'real_only_r10', [m for m, _ in MODELS], True, 48),
            ('g8_memory_epoch032_head5_to_real', 'real_head5_to_real', ['pyramidal_cnn'], True, 12),
            ('synthetic_g8_memory_epoch032', 'real_only_r10', [m for m, _ in MODELS], False, 12)]:
        pairs = []
        for model in models:
            for seed in [11, 22, 33]:
                t, tp = records[model, treatment, seed]
                c, cp = records[model, control, seed]
                for subject in SUBJECTS if use_subjects else [None]:
                    pointer = '/metrics/' + (f'per_subject/{subject}/' if subject else '') + 'coordinate_rmse_mm'
                    tv, cv = s.value(tp, pointer), s.value(cp, pointer)
                    pairs.append({'predictor': model, 'seed': seed, 'subject': subject, 'treatment': tv, 'control': cv,
                                  'improved': tv < cv, 'sources': [s.reference(tp, pointer), s.reference(cp, pointer)]})
        improved = sum(x['improved'] for x in pairs)
        need(improved == len(pairs) == expected, 'Paired descriptive count mismatch')
        counts.append({'treatment': treatment, 'control': control, 'improved': improved, 'total': len(pairs),
                       'unit': 'identifier-by-seed' if use_subjects else 'model-by-seed', 'pairs': pairs,
                       'warning': 'Repeated fits on four identifiers; not independent participant counts or a significance test.'})
    protocol = []
    def protocol_value(claim, path, pointer, expected=None, divisor=None):
        value = s.value(path, pointer)
        answer = value / divisor if divisor else value
        if expected is not None:
            need(answer == expected if not isinstance(expected, float) else math.isclose(answer, expected), claim)
        protocol.append({'claim': claim, 'value': answer, 'source_value': value,
                         'formula': f'source / {divisor}' if divisor else 'direct metadata value',
                         'source': s.reference(path, pointer)})
    model_path = f'{G8}/model_info.json'
    for key, expected in [('channels', 128), ('time_samples', 500), ('sample_rate', 500), ('patch_size', 25),
                          ('width', 192), ('depth', 6), ('heads', 6), ('gaze_tokens', 6), ('band_every', 2)]:
        protocol_value('Generator ' + key, model_path, '/architecture/' + key, expected)
    for key, expected in [('insert_after', 3), ('memory_tokens', 32), ('memory_width', 128), ('memory_heads', 4), ('process_depth', 1)]:
        protocol_value('Memory ' + key, model_path, '/extension/' + key, expected)
    bands_path = 'src/eeg_gaze/c_generator_g5_response.py'
    bands_tree = ast.parse((root / bands_path).read_text(encoding='utf-8'))
    bands = next(ast.literal_eval(node.value) for node in bands_tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'BANDS' for target in node.targets))
    need(len(bands) == 5, 'Detailed architecture alternative requires five band tokens per channel')
    protocol.append({'claim': 'Detailed architecture alternative spectral band tokens per channel', 'value': len(bands),
                     'source_values': [list(band) for band in bands], 'formula': 'len(BANDS)',
                     'source': dict(s.reference(bands_path), source_symbol='BANDS')})
    protocol_value('Generator parameters', model_path, '/parameters', 8090883)
    protocol_value('G6 initialization epoch', model_path, '/base_epoch', 30)
    result_path = f'{G8}/result.json'
    protocol_value('Selected generator epoch', result_path, '/best_flow_epoch', 32)
    protocol_value('Completed generator epochs', result_path, '/completed_epochs', 40)
    result = s.read(result_path)
    need(min(result['history'], key=lambda row: row['validation_flow_mse'])['epoch'] == 32,
         'Epoch 32 must minimize saved inner-validation flow MSE')
    for key, expected in [('batch_size', 4), ('weight_decay', 0.0001), ('learning_rate', 0.00002),
                          ('extension_learning_rate', 0.0001), ('distribution/every_batches', 16),
                          ('distribution/rollout_steps', 8), ('distribution/ramp_epochs', 5), ('distribution/weight', 0.05)]:
        protocol_value('G8 ' + key, 'configs/c_generator_g8_training_v1.json', '/' + key, expected)
    for key, expected in [('samples_per_model', 13793), ('unique_training_conditions', 9656), ('repeated_conditions', 4137)]:
        protocol_value('Bank ' + key, f'{BANK}/dataset.json', '/' + key, expected)
    protocol_value('Bank active generation hours (4.36 rounded)', f'{BANK}/summary.json', '/bank/generation_seconds', divisor=3600)
    need(f"{protocol[-1]['value']:.2f}" == '4.36', 'Bank generation time')
    for key, expected in [('train', 13793), ('validation', 3009), ('test', 2779)]:
        protocol_value('Outer split ' + key, manifest_path, '/config/expected_counts/' + key, expected)
    protocol_value('Euler steps', manifest_path, '/generator/steps', 100)
    protocol_value('Pixels per millimeter', manifest_path, '/config/pixels_per_mm', 2.0)
    protocol.append({'claim': 'Figure 1 Euler update coefficient', 'value': 1 / frozen['generator']['steps'],
                     'formula': '1 / number_of_Euler_steps', 'source_values': [frozen['generator']['steps']],
                     'source': s.reference(manifest_path, '/generator/steps')})
    architecture = s.read(model_path)['architecture']
    protocol.append({'claim': 'Figure 1 spectral fusion block numbers',
                     'value': list(range(architecture['band_every'], architecture['depth'] + 1, architecture['band_every'])),
                     'formula': 'every band_every blocks, numbered from one through depth',
                     'source_values': [architecture['band_every'], architecture['depth']],
                     'source': s.reference(model_path, '/architecture')})
    for model, _ in MODELS:
        for arm in ['g8_memory_epoch032_head5_to_real', 'real_head5_to_real']:
            for seed in [11, 22, 33]:
                record, _ = records[model, arm, seed]
                path = record['job']['report_path']
                training_report = s.read(path)
                settings = training_report['binding']['settings']
                for key, expected in [('learning_rate', 0.00001), ('head_learning_rate', 0.0001), ('head_epochs', 5)]:
                    need(settings[key] == expected, f'Transfer schedule {model}/{arm}/{seed}/{key}')
                if arm == 'real_head5_to_real':
                    need(settings['fixed_full_budget'], 'Continuation must use matched fixed full budget')
                    synthetic_record, _ = records[model, 'g8_memory_epoch032_head5_to_real', seed]
                    synthetic_report = s.read(synthetic_record['job']['report_path'])
                    need(settings['full_max_epochs'] == synthetic_report['epoch'] - 5,
                         'Real continuation full-epoch budget must match synthetic transfer completed full epochs')
                else:
                    need(settings['full_max_epochs'] == 500 and settings['max_epochs'] == 505,
                         'Synthetic transfer cap is 5 head epochs plus 500 full epochs')
                protocol.append({'claim': 'Actual transfer/continuation settings', 'predictor': model, 'arm': arm, 'seed': seed,
                                 'values': {k: settings.get(k) for k in ['learning_rate', 'head_learning_rate', 'head_epochs',
                                                                       'full_max_epochs', 'max_epochs', 'fixed_full_budget']},
                                 'source': s.reference(path, '/binding/settings'),
                                 'manuscript_caveat': 'Section IV-B generalizes 1e-4 and at most 500 epochs; transfer uses full-stage 1e-5 after 5 head epochs at 1e-4.'})
    for arm, expected in [('real_only_r10', 22), ('real_only_r20', 44), ('mixed_r10_g8_memory_epoch032', 216)]:
        r, _ = records['pyramidal_cnn', arm, 22]
        path = r['job']['report_path']
        report = s.read(path)
        n = report['binding']['train_count']
        batch = report['binding']['settings']['effective_batch_size']
        need(batch == 64 and math.ceil(n / batch) == expected, 'Scheduled updates ' + arm)
        protocol.append({'claim': 'Scheduled optimizer updates per epoch: ' + arm,
                         'value': expected, 'source_values': [n, batch], 'formula': 'ceil(train_count/effective_batch_size)',
                         'sources': [s.reference(path, '/binding/train_count'), s.reference(path, '/binding/settings/effective_batch_size')],
                         'caveat': 'Scheduled count; AMP skipped updates and different epoch totals remain confounded.'})
    need(len(cells) == 32 and len(signal_cells) == 10 and len(figure) == 36, 'Evidence coverage counts')
    evidence = {'schema_version': 1, 'scope': 'Saved artifact aggregation only; no EEG, checkpoint, inference, training, or test evaluation.',
                'approved_manuscript': PAPER, 'counts': {'main_runs': 132, 'supplemental_runs': 8,
                'main_groups': 44, 'supplemental_groups': 8, 'table_I_cells': 32, 'table_II_numeric_cells': 10, 'figure_2_points': 36},
                'authority': [s.reference(manifest_path), s.reference(summary_path)],
                'hash_definition': 'SHA256 of complete original file bytes. Embedded record_sha256 fields are not file hashes.',
                'table_I_cells': cells, 'table_II_cells': signal_cells, 'figure_2_points': figure,
                'all_aggregates': list(aggregates.values()), 'text_comparisons': comparisons,
                'paired_descriptive_counts': counts, 'protocol_and_architecture': protocol,
                'source_files': [{'path': p, 'sha256': h} for p, h in sorted(s.hashes.items())]}
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(inventory[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(inventory)
    return evidence, stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1], help='Read-only source root')
    parser.add_argument('--write-evidence', type=Path, help='Write packaging evidence JSON and inventory CSV into this directory')
    args = parser.parse_args()
    evidence, inventory = audit(args.root.resolve())
    text = json.dumps(evidence, ensure_ascii=False, indent=2) + '\n'
    if args.write_evidence:
        args.write_evidence.mkdir(parents=True, exist_ok=True)
        (args.write_evidence / 'table_evidence.json').write_text(text, encoding='utf-8', newline='\n')
        (args.write_evidence / 'experiment_inventory.csv').write_text(inventory, encoding='utf-8', newline='\n')
    else:
        need(json.loads((args.root / 'provenance/table_evidence.json').read_text(encoding='utf-8')) == evidence,
             'Packaged table evidence differs from independently rebuilt evidence')
        need((args.root / 'provenance/experiment_inventory.csv').read_text(encoding='utf-8') == inventory,
             'Packaged experiment inventory differs from records')
    print(json.dumps({'status': 'passed', **evidence['counts'], 'source_files_sha256_checked': len(evidence['source_files']),
                      'seed_sd_ddof': 1, 'new_test_evaluations': 0, 'new_model_inferences': 0, 'new_eeg_reads': 0}, indent=2))


if __name__ == '__main__':
    main()
