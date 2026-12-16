import argparse
import json

from .doctor import doctor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["doctor"])
    p.parse_args()
    print(json.dumps(doctor(), indent=2))
