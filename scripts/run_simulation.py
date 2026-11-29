"""Create and execute a simulation run synchronously.

Usage:
    python -m scripts.run_simulation BULK_INTERACTIONS --count 5000
    python -m scripts.run_simulation NEW_USER --count 20
    python -m scripts.run_simulation EXISTING_USER_ADD_INTERACTION --param user_id=42
    python -m scripts.run_simulation NEW_MOVIE --param genre_ids=[1,15]
    python -m scripts.run_simulation --reset          # delete all simulator data
"""

import argparse
import json

from src.core.database import SessionLocal
from src.services.simulation_service import SimulationService
from src.simulation.runner import SCENARIOS, SimulationRunner, reset_simulation_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", nargs="?", choices=sorted(SCENARIOS))
    parser.add_argument("--count", type=int, help="requested_count")
    parser.add_argument("--param", action="append", default=[], help="key=json_value")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        if args.reset:
            print(reset_simulation_data(db))
            return
        if not args.scenario:
            parser.error("scenario is required")
        params = {}
        for item in args.param:
            key, _, raw = item.partition("=")
            try:
                params[key] = json.loads(raw)
            except json.JSONDecodeError:
                params[key] = raw
        run = SimulationService(db).create_run(scenario_type=args.scenario, requested_count=args.count,
                                               parameters=params)
        SimulationRunner(db).run(run.simulation_run_id)
        run = SimulationService(db).get_run(run.simulation_run_id)
        print(json.dumps({"simulation_run_id": run.simulation_run_id, "status": run.status,
                          "inserted_count": run.inserted_count, "result": run.result},
                         indent=2, ensure_ascii=True, default=str))
    finally:
        db.close()


if __name__ == "__main__":
    main()
