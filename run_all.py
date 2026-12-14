"""Run public checks or refit the manuscript models from authorized inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--public', action='store_true', help='Verify aggregate results and draw figures. No private data or refitting.')
    mode.add_argument('--audit-only', action='store_true', help='Check archived estimates, selective recalculations and diagnostics.')
    mode.add_argument('--skip-larger', action='store_true', help='Refit primary models without the larger spaCy sensitivity analysis.')
    args = parser.parse_args()
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    for key in ('MPOX_VARIANT', 'MPOX_CLUSTER', 'MPOX_RQ3_OUTPUT', 'PYTHONOPTIMIZE'):
        env.pop(key, None)
    env['MPLBACKEND'] = 'Agg'

    def run(*cmd, larger=False):
        local = env.copy()
        if larger:
            local['MPOX_VARIANT'] = 'larger_density'
        print('Running:', *cmd, flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, env=local, check=True)

    if not args.public:
        full = not (args.skip_larger or args.audit_only)
        needed = ['analysis.csv', 'extra_counts.csv', 'rttr_analysis_input.csv']
        if full:
            needed.append('larger_lexical.csv')
        missing = [name for name in needed if not (ROOT/'inputs'/name).is_file()]
        if missing:
            sys.exit('Missing authorized inputs: '+', '.join(missing)+'. See docs/DATA_ACCESS.md or use python run_all.py --public.')
        run('code/check_inputs.py', *(['--larger'] if full else []))
        if (ROOT/'inputs/monkeypox.csv').is_file():
            run('code/check_raw_sample.py', 'inputs/monkeypox.csv')
        if (ROOT/'inputs/preprocessing/preprocessed_july.csv').is_file():
            run('code/check_preprocessing.py')
        run('code/check_archive.py')
        run('code/run_diagnostics.py')
        if not args.audit_only:
            for larger in ([False, True] if full else [False]):
                run('code/rq1_pipeline_sensitivity.py' if larger else 'code/rq1_linguistic_differences.py')
                run('code/rq2_engagement_models.py', larger=larger)
                for cluster in ('text', 'account'):
                    run('code/rq3_conditional_indirect.py', '--cluster', cluster, larger=larger)
            run('verify_results.py', *(['--larger'] if full else []))
    run('code/check_aggregates.py')
    for i in (1, 2):
        run(f'figures/plot_figure_{i}.py')
    print('Completed. Public figures use frozen estimates, not refits.')

if __name__ == '__main__':
    main()
