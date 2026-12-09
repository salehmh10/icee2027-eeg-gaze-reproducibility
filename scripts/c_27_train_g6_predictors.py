"""G6: four pure-synthetic jobs first, then twelve ratio jobs; no pilot training."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--manual-run',action='store_true')
    action.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--hourly-rest',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
    from eeg_gaze.c_g6_predictor_utility import preflight,run,disk_requirement
    if args.preflight_only:
        c=preflight(root,hourly_rest=args.hourly_rest);disk=disk_requirement(root,c)
        print(json.dumps(dict(status='ready' if disk['sufficient'] else 'needs_disk_space',
            new_jobs=len(c['jobs']),jobs_in_order=c['jobs'],arms=c['arms'],integrity=c['integrity'],
            estimate={k:v for k,v in c['estimate'].items() if k!='jobs'},disk=disk,
            historical_results_reused=len(c['references'])+4,training_steps=0,models_constructed=0,test_arrays_accessed=False),indent=2))
    else:
        run(root,hourly_rest=args.hourly_rest)


if __name__=='__main__':
    from c_14_train_ratios_compatible import subject_metadata_compatibility
    with subject_metadata_compatibility():
        main()
