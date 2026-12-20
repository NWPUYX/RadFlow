"""Drive validation-gated RadFlow rounds under one existing Watchdog session."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from .column_correction import ARMS, CONDITIONS
from .study import load, run_job, save


def launch_job(root, run, phase, name, command):
    log = run / 'logs' / f'{phase}-{name}.log'
    save(root / 'status.json', {'state': 'running', 'round': run.name, 'stage': phase, 'job': name,
                                'console_log': str(log), 'run_dir': str(root)})
    return load(run_job(run, phase, name, command))


def dispatch(root, run, operation, reference):
    cfg = load(run / 'config.json')
    prefix = ['-m', 'passive_thermal.column_correction']
    if operation == 'fit':
        baseline = launch_job(root, run, 'verification', 'physics', [
            *prefix, 'check', root, '--run', run,
        ])
        results = {}
        for arm in ARMS:
            results[arm] = launch_job(root, run, 'training', arm, [
                *prefix, 'fit', root, '--run', run, '--arm', arm,
            ])
        candidates = []
        comparisons = {}
        for arm, result in results.items():
            outcome = result['best']
            delta = {case: {metric: outcome['cases'][case]['candidate'][metric]
                                    - baseline['cases'][case]['highpass'][metric]
                            for metric in ('psnr', 'ssim')}
                     for case in CONDITIONS}
            clean_mae = outcome['clean_mae']
            if clean_mae <= cfg['max_clean_mae'] and all(all(value > 0 for value in row.values()) for row in delta.values()):
                candidates.append(arm)
            comparisons[arm] = {'clean_mae': clean_mae, 'delta_vs_highpass': delta}
        save(run / 'decision_metrics.json', {
            'round': run.name, 'baseline': baseline, 'arms': results, 'comparisons': comparisons,
            'promotion_candidates': candidates, 'clean_mae_cap': cfg['max_clean_mae'],
        })
    else:
        result = launch_job(root, run, 'test', 'infrared', [
            *prefix, 'test', root, '--run', run, '--reference', reference,
        ])
        save(run / 'official_results.json', result)


def finish(root, rounds, spent, reason, selection):
    suite = load(root / 'policy.json').get('suite')
    if suite == 'gain_fallback':
        from .gain_study import finish_gain
        return finish_gain(root, rounds, spent, reason, selection)
    if suite in ('column_mean', 'scene_reference', 'native_detail'):
        from .column_mean_study import finish_mean
        return finish_mean(root, rounds, spent, reason, selection)
    comparison = []
    if selection:
        result = load(root / 'rounds' / selection / 'official_results.json')
        rf06 = load(Path(load(root / 'data.json')['official_test_manifest']).parents[1] / 'destripe.json')
        for case, rows in result['means'].items():
            reference = (rf06 if case == 'archived' else rf06['generated_script'])['methods']['ascnet_official']
            for arm, value in rows.items():
                comparison.append({'case': case, 'arm': arm, **value,
                                   'psnr_delta_vs_ascnet': value['psnr'] - reference['psnr'],
                                   'ssim_delta_vs_ascnet': value['ssim'] - reference['ssim']})
    summary = {'state': 'complete', 'rounds': rounds, 'gpu_budget_used_conservative_seconds': spent,
               'stop_reason': reason, 'official_round': selection, 'official_comparison': comparison}
    lines = ['# RF07 单帧校正首阶段', '', reason, '', f'- 已完成 {len(rounds)} 轮。', '']
    if comparison:
        lines += ['| 官方集 | 校正方案 | PSNR（dB） | SSIM | 相对 ASCNet（dB） | SSIM 差值 |',
                  '|---|---|---:|---:|---:|---:|']
        for item in comparison:
            lines.append(f'| {item["case"]} | {item["arm"]} | {item["psnr"]:.3f} | {item["ssim"]:.4f} | '
                         f'{item["psnr_delta_vs_ascnet"]:+.3f} | {item["ssim_delta_vs_ascnet"]:+.4f} |')
    tmp = root / 'comparison.md.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(root / 'comparison.md')
    save(root / 'phase_summary.json', summary)
    save(root / 'phase_status.json', summary)
    save(root / 'status.json', {**summary, 'run_dir': str(root), 'summary': str(root / 'phase_summary.json')})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def controller(root, project, workflow_tool):
    policy = load(root / 'policy.json')
    max_rounds, gpu_seconds = policy.get('max_rounds'), policy.get('gpu_seconds')
    phase_file = root / 'phase_status.json'
    prior = load(phase_file) if phase_file.exists() else {}
    if prior.get('state') == 'complete':
        return
    rounds = prior.get('rounds', [])
    spent = prior.get('spent', 0.0)
    number = len(rounds) + 1
    print(f'{root.name} continuing after {len(rounds)} completed rounds', flush=True)
    while True:
        if rounds:
            previous = rounds[-1]
            decision = root / 'decisions' / f'after-{previous}.json'
            save(phase_file, {'state': 'awaiting_main', 'round': previous, 'rounds': rounds, 'spent': spent,
                              'summary': str(root / 'rounds' / previous / 'decision_metrics.json')})
            if policy.get('suite') == 'native_detail':
                save(root / 'status.json', {'state': 'running', 'round': previous, 'stage': 'awaiting_main',
                                            'console_log': str(root / 'logs/controller.log'), 'run_dir': str(root)})
            while not decision.exists():
                print(f'Round {previous} has result and awaits main-agent analysis.', flush=True)
                time.sleep(30)
            go = load(decision)
            if go['action'] in ('finish', 'test'):
                selection = None
                if go['action'] == 'test':
                    selection = go['round']
                    if selection not in rounds:
                        raise ValueError('Cannot evaluate an uncompleted round')
                    promoted = load(root / 'rounds' / selection / 'decision_metrics.json')['promotion_candidates']
                    if not promoted and not policy.get('allow_diagnostic_holdout'):
                        raise ValueError('Official evaluation requires the frozen validation gate')
                    plan = root / 'rounds' / selection / 'workflow-test.json'
                    if gpu_seconds is not None and spent + load(plan)['timeout_seconds'] > gpu_seconds:
                        finish(root, rounds, spent, 'Remaining budget does not cover official evaluation', None)
                        return
                    save(phase_file, {'state': 'testing', 'round': selection, 'rounds': rounds, 'spent': spent})
                    start = time.perf_counter()
                    subprocess.run([sys.executable, '-X', 'utf8', '-B', str(workflow_tool),
                                    'run', str(plan.relative_to(project))], cwd=project, check=True)
                    spent += time.perf_counter() - start
                finish(root, rounds, spent, go['reason'], selection)
                return
            if go['action'] != 'continue':
                raise ValueError('Unknown experiment decision')
        if ((max_rounds is not None and number > max_rounds)
                or (gpu_seconds is not None and spent >= gpu_seconds)):
            finish(root, rounds, spent, 'Local experiment budget exhausted', None)
            return
        name = f'r{number:02d}'
        if not re.fullmatch(r'r(?:0[1-9]|[1-9][0-9]+)', name):
            raise ValueError('Unsupported phase round number')
        plan = root / 'rounds' / name / 'workflow-fit.json'
        if gpu_seconds is not None and spent + load(plan)['timeout_seconds'] > gpu_seconds:
            finish(root, rounds, spent, 'Remaining budget does not cover another complete round', None)
            return
        save(phase_file, {'state': 'running', 'round': name, 'rounds': rounds, 'spent': spent})
        start = time.perf_counter()
        subprocess.run([sys.executable, '-X', 'utf8', '-B', str(workflow_tool),
                        'run', str(plan.relative_to(project))], cwd=project, check=True)
        spent += time.perf_counter() - start
        rounds = [*rounds, name]
        save(phase_file, {'state': 'round_complete', 'round': name, 'rounds': rounds, 'spent': spent,
                          'summary': str(root / 'rounds' / name / 'decision_metrics.json')})
        number += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('controller', 'fit', 'test'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--workflow-tool', type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    try:
        if args.operation == 'controller':
            controller(root, args.project.resolve(), args.workflow_tool.resolve())
        else:
            dispatch(root, args.run.resolve(strict=True), args.operation, args.reference)
    except BaseException:
        status = root / 'status.json'
        prior = load(status) if status.exists() else {}
        save(status, {**prior, 'state': 'failed'})
        raise


if __name__ == '__main__':
    main()
