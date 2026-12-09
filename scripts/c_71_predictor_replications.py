"""Explicit prepare/check/run entry points. Importing never starts training."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description='84 predictor replications; C70 Zuna excluded; 60min work / 10min rest')
    parser.add_argument('command',choices=('prepare','check','run'))
    args=parser.parse_args()
    from eeg_gaze import c_replication84 as queue
    result=getattr(queue,args.command)(ROOT)
    if args.command=='run':
        result={k:v for k,v in result.items() if k!='results'}
    elif args.command=='prepare':
        result={k:v for k,v in result.items() if k!='sources'}
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
