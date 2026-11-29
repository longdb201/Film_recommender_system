"""Run the background worker in its own process.

Usage:
    python -m scripts.run_worker            # poll forever
    python -m scripts.run_worker --drain    # process pending jobs, then exit
"""

import argparse
import logging

from src.workers.background import Worker, drain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drain", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.drain:
        print(f"Processed {drain()} jobs")
        return
    worker = Worker()
    worker.start()
    try:
        worker.join()
    except KeyboardInterrupt:
        worker.stop()


if __name__ == "__main__":
    main()
