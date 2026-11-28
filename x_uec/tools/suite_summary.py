"""Reduce official language subsets with equal weights and keep splits distinct."""
import csv
from collections import defaultdict
import math
from pathlib import Path

from standalone.storage import write_json

METRICS = ('score100', 'ndcg_at_10', 'recall_at_10', 'recall_at_100', 'map_at_10',
           'mrr_at_10', 'auroc_at_10', 'spearman', 'pearson', 'accuracy', 'macro_f1', 'auroc')


def aggregate_metrics(shards, registry):
    expected = {r['name']: r for r in registry['tasks']}
    grouped = defaultdict(list); seen = set()
    for shard in shards:
        spec = expected[shard['task']]
        if shard['subset'] not in spec['subsets'] or shard['split'] not in spec['eval_splits']:
            raise ValueError('Unknown official subset/split')
        for row in shard['result']['metrics']:
            if any(row.get(k) != shard[k] for k in ['task', 'subset', 'split']):
                raise ValueError('Metric source identity differs from shard')
            identity = (shard['task'], shard['subset'], shard['split'], row['condition'])
            if identity in seen:
                raise ValueError('Duplicate subset metric')
            seen.add(identity)
            grouped[(shard['task'], shard['split'], row['condition'])].append(row)
    result = []
    for (task, split, condition), rows in sorted(grouped.items()):
        record = dict(task=task, split=split, condition=condition, primary_metric=rows[0]['primary_metric'],
                      subset_count=len(rows), expected_subset_count=len(expected[task]['subsets']),
                      subsets_complete=len(rows) == len(expected[task]['subsets']),
                      reducer='equal weight over official language subsets; splits kept separate',
                      metric_defined_subsets={})
        for metric in METRICS:
            values = [r[metric] for r in rows if isinstance(r.get(metric), (int, float))
                      and not isinstance(r[metric], bool) and math.isfinite(r[metric])]
            if values:
                record[metric] = sum(values) / len(values)
                record['metric_defined_subsets'][metric] = len(values)
            if metric in ('score100', record['primary_metric']) and len(values) != len(rows):
                record[metric] = None
                record['metric_defined_subsets'][metric] = len(values)
        result.append(record)
    return result


def write_summary(output, shards, registry, *, complete=False):
    output = Path(output); rows = aggregate_metrics(shards, registry)
    write_json(output / 'summary.json', dict(complete=complete, rows=rows))
    keys = list(dict.fromkeys(k for row in rows for k in row if k != 'metric_defined_subsets'))
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys); writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k in keys} for row in rows)
    conditions = ['native_qwen', 'native_harrier', 'native_gte', 'uniform_gpa', 'uniform_caia', 'uec_gpa', 'uec_caia']
    lookup = {(r['task'], r['split'], r['condition']): r for r in rows}
    lines = ['# UEC 데이터 + 의료 3개 평가', '',
             '공식 언어 subset을 같은 비중으로 평균합니다. validation과 test 결과는 summary.csv에서 따로 제공합니다.',
             '아래 표는 test가 있으면 test, 없으면 공식 평가 split을 사용하며, 모든 해당 subset이 끝난 값만 표시합니다.',
             '모델은 Qwen·Harrier·GTE이며 원본 인코더를 고정하기 위해 채택한 frozen-teacher 곡률 근사를 사용합니다.', '',
             '| 데이터셋 | split | 지표 | Qwen | Harrier | GTE | 균등 GPA | 균등 CAIA | UEC GPA | UEC CAIA |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for spec in registry['tasks']:
        task = spec['name']; split = 'test' if 'test' in spec['eval_splits'] else spec['eval_splits'][-1]
        values, primary = [], ''
        for condition in conditions:
            row = lookup.get((task, split, condition), {})
            primary = row.get('primary_metric', primary)
            if row.get('subsets_complete'):
                values.append(f"{row['score100']:.4f}" if row.get('score100') is not None else '정의 불가')
            else:
                values.append('진행 중')
        lines.append('| ' + ' | '.join([task, split, primary, *values]) + ' |')
    lines.extend(['', '전체 요청 범위 완료: ' + ('예' if complete else '아니요'), ''])
    (output / 'results.md').write_text('\n'.join(lines))
    return rows
