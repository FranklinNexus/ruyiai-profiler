"""Rank elapsed self time for synchronous Buddy CPU runs or Triton host repeats."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Span:
    uid: str
    parent: str | None
    name: str
    kind: str
    start: int
    duration: int


def _require(condition, problem):
    if not condition:
        raise ValueError(problem)


def _rank(spans):
    """A forest of disjoint siblings: subtract each immediate child exactly once."""
    by_id = {s.uid: s for s in spans}
    _require(spans and len(by_id) == len(spans), 'Empty capture or duplicate span ID')
    children = defaultdict(list)
    for s in spans:
        _require(isinstance(s.uid, str) and s.uid and isinstance(s.name, str) and s.name
                 and isinstance(s.kind, str) and s.kind, 'Missing span identity')
        _require(type(s.start) is int and type(s.duration) is int and s.duration > 0,
                 'Expected integer nanoseconds and positive duration')
        _require(s.parent is None or s.parent in by_id, 'Missing parent span')
        children[s.parent].append(s)

    for siblings in children.values():
        siblings.sort(key=lambda s: s.start)
        for a, b in zip(siblings, siblings[1:]):
            _require(a.start + a.duration <= b.start, 'Overlapping siblings or requests')
    totals = {}
    stack = list(children[None])
    visited = 0
    while stack:
        s = stack.pop()
        visited += 1
        own = s.duration
        for child in children[s.uid]:
            _require(s.start <= child.start and child.start + child.duration <= s.start + s.duration,
                     'Span outside parent interval')
            own -= child.duration
            stack.append(child)
        row = totals.setdefault((s.kind, s.name), dict(
            name=s.name, kind=s.kind, calls=0, self_ns=0, inclusive_ns=0))
        row['calls'] += 1
        row['self_ns'] += own
        row['inclusive_ns'] += s.duration
    _require(visited == len(spans), 'Cycle in span tree')
    covered = sum(s.duration for s in children[None])
    ranked = sorted(totals.values(), key=lambda row: (-row['self_ns'], row['name']))
    kinds = {}
    for row in ranked:
        row['self_pct'] = round(100 * row['self_ns'] / covered, 4)
        group = kinds.setdefault(row['kind'], dict(calls=0, self_ns=0))
        group['calls'] += row['calls']
        group['self_ns'] += row['self_ns']
    return dict(requests=len(children[None]), covered_ns=covered, span_count=visited,
                self_by_kind=kinds, hotspots=ranked)


def _buddy(data):
    runs = data['runs']
    grouped = defaultdict(list)
    for event in data['events']:
        grouped[event['run_id']].append(event)
    _require(runs and len(grouped) == len(runs) == len({r['run_id'] for r in runs}),
             'Missing or duplicate run')
    for run in runs:
        events = grouped[run['run_id']]
        _require(run['source_status'] == 'PASS' and run['component_id'] == 'buddy_compiler'
                 and run['execution_model'] == 'synchronous_single_thread'
                 and run['time_unit'] == 'ns' and run['device_id'] == 'host_cpu',
                 'Expected a passing synchronous Buddy CPU capture in ns')
        _require(len(events) == run['event_count'] and
                 len({(e['process_id'], e['thread_id'], e['source_track_id'], e['clock_domain'])
                      for e in events}) == 1, 'Incomplete capture or multiple lanes')
        spans = [Span(e['event_uid'], e['parent_event_uid'], e['name'], e['kind'],
                      e['start_ns'], e['duration_ns']) for e in events]
        yield dict(workload=run['workload_label'], architecture=run['architecture'],
                   run_id=run['run_id'], **_rank(spans))


def _ns(us):
    # Chrome trace X timestamps are in microseconds, including the fractional part.
    n = Decimal(str(us)) * 1000
    _require(n.is_finite() and n == n.to_integral_value(), 'Invalid microsecond timestamp')
    return int(n)


def _triton(data):
    meta = data['metadata']
    _require(meta['status'] == 'pass' and meta['threads'] == 1,
             'Expected a passing single-thread Triton host capture')
    groups = defaultdict(list)
    for e in data['traceEvents']:
        a = e['args']
        if a['provider'] == 'triton-riscv' and a['phase'] == 'repeat':
            _require(e['cat'] == 'triton-riscv.host' and e['ph'] == 'X'
                     and a['scope'] in ('provider_call', 'kernel_call'),
                     'Expected complete synchronous host spans')
            groups[a['case']].append(e)
    cases = meta['cases']
    _require(groups and len(groups) == len(cases) == len({c['case'] for c in cases}),
             'No repeats, missing case or duplicate case')
    for case in cases:
        events = groups[case['case']]
        _require(case['torch_comparison'] == 'pass' and
                 len(events) == 1 + case['kernel_calls']['repeat'] and len(events) > 1 and
                 sum(e['args']['scope'] == 'provider_call' for e in events) == 1 and
                 len({(e['pid'], e['tid'], e['args']['invocation']) for e in events}) == 1,
                 'Expected one checked repeat per case and all its kernel launches')
        spans = []
        for i, e in enumerate(events):
            kind = e['args']['scope']
            root = kind == 'provider_call'
            spans.append(Span('call' if root else str(i), None if root else 'call',
                              e['name'], kind, _ns(e['ts']), _ns(e['dur'])))
        yield dict(workload=meta['benchmark'], architecture=meta['machine'],
                   case=case['case'], phase='repeat', **_rank(spans))


def analyze(data):
    if data.get('data_schema') in ('ruyiai-profiler-unified-v1', 'buddy-hotspot-extract-v1'):
        runs = list(_buddy(data))
        scope = 'Buddy CPU; recorded requests only. Uninstrumented work stays in parent self time.'
    elif 'traceEvents' in data:
        runs = list(_triton(data))
        scope = 'Triton CPU host repeat only; excludes correctness and torch; may include JIT/launch setup.'
    else:
        raise ValueError('Expected Buddy unified dataset or Triton host trace')
    return dict(unit='ns', scope=scope, runs=runs,
                method='Self time excludes direct children. Shares use sum of root durations, excluding gaps. '
                       'Inclusive times overlap. No speedup inferred.')


def _display(report):
    print(report['scope'])
    print(report['method'])
    for r in report['runs']:
        label = ' '.join(filter(None, (r['workload'], r.get('case'))))
        print(f"\n{label} [{r['architecture']}] | "
              f"requests: {r['requests']} | spans: {r['span_count']} | {r['covered_ns'] / 1e6:.6f} ms")
        if len(r['self_by_kind']) > 1:
            print('Self by kind (ms, calls): ' + '; '.join(
                f"{k}: {v['self_ns'] / 1e6:.6f}, {v['calls']}" for k, v in r['self_by_kind'].items()))
        print(' self (%)     self (ms)  inclusive (ms)   calls  name (top 10 by self time)')
        for row in r['hotspots'][:10]:
            print(f"{row['self_pct']:9.3f} {row['self_ns'] / 1e6:13.6f} "
                  f"{row['inclusive_ns'] / 1e6:15.6f} {row['calls']:7}  {row['name']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='Buddy dataset or Triton host trace (.json or .json.gz)')
    parser.add_argument('--json', action='store_true', help='All sites and exact nanoseconds')
    args = parser.parse_args(argv)
    try:
        opener = gzip.open if args.path.suffix == '.gz' else open
        with opener(args.path, 'rt', encoding='utf-8-sig') as stream:
            data = json.load(stream, parse_float=Decimal)
        _require(isinstance(data, dict), 'Expected a JSON object')
        report = analyze(data)
    except (OSError, EOFError, ArithmeticError, KeyError, TypeError, ValueError) as exc:
        parser.error(f'Invalid capture: {exc}')
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        _display(report)


if __name__ == '__main__':
    main()
