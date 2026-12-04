"""Run the API with host/port from config: `python -m mathsolver.api [--reload]`."""
import argparse

import uvicorn

from mathsolver.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    args = ap.parse_args()
    api = get_settings().api
    uvicorn.run("mathsolver.api.app:create_app", factory=True, host=api.host, port=api.port,
                reload=args.reload, log_level="warning")  # requests are logged as JSON by the app


if __name__ == "__main__":
    main()
