"""Score only completed formal outputs, with the existing evaluation env."""
import argparse
from common import ROOT
from generate import configuration
from quality_io import run_identity, score_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    fingerprint = run_identity(configuration(args.run_id), role='score')
    score_folder(ROOT / 'results' / args.run_id, fingerprint)


if __name__ == '__main__':
    main()
