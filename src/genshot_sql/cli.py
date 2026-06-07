import argparse
from genshot_sql.generator import init_project


def main():
    parser = argparse.ArgumentParser(prog="genshot_sql")

    subparsers = parser.add_subparsers(dest="command")

    # init command
    subparsers.add_parser("init")

    args = parser.parse_args()

    if args.command == "init":
        init_project()
    else:
        parser.print_help()