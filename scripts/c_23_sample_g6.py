"""Sample named G6 checkpoints after training; no training or automatic selection."""
from pathlib import Path
import sys


def main():
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--manual-run',action='store_true')
    action.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--checkpoint',required=True,help='best_flow.pt, terminal.pt or milestone_epoch_NNN.pt')
    parser.add_argument('--mode',choices=('validation','production'),default='validation')
    parser.add_argument('--hourly-rest',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    from eeg_gaze.c_generator_g6_sampling import preflight,run
    call=preflight if args.preflight_only else run
    result=call(root,args.checkpoint,mode=args.mode,hourly_rest=args.hourly_rest)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
