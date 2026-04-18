"""
Download SoccerNet-MVFoul dataset.

Requires a password from https://www.soccer-net.org/data
Set it via the SOCCERNET_PASSWORD environment variable or --password flag.

Usage:
    export SOCCERNET_PASSWORD="your_password_here"
    python scripts/download_data.py --output_dir data/raw --resolution 720p
"""

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Download SoccerNet-MVFoul dataset")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/raw",
        help="Local directory to save the dataset",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test", "challenge"],
        choices=["train", "valid", "test", "challenge"],
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="224p",
        choices=["224p", "720p"],
        help="Video resolution (720p is larger but higher quality)",
    )
    parser.add_argument(
        "--password",
        type=str,
        default=None,
        help="SoccerNet dataset password (or set SOCCERNET_PASSWORD env var)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    password = args.password or os.environ.get("SOCCERNET_PASSWORD")
    if not password:
        raise ValueError(
            "SoccerNet password required. "
            "Set SOCCERNET_PASSWORD env var or pass --password."
        )

    from SoccerNet.Downloader import SoccerNetDownloader

    downloader = SoccerNetDownloader(LocalDirectory=args.output_dir)
    downloader.downloadDataTask(
        task="mvfouls",
        split=args.splits,
        password=password,
        version=args.resolution,
    )
    print(f"Download complete -> {args.output_dir}")


if __name__ == "__main__":
    main()
