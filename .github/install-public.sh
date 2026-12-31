#!/usr/bin/env bash
# The Weav packages need weav-core from a private repository, which CI cannot
# download. DoCode has its own code for every place that uses them, so the tests
# run without them. The Workspaces image is built the same way.
set -euo pipefail
python - <<'PY' > "$RUNNER_TEMP/requirements.txt"
import tomllib

with open("pyproject.toml", "rb") as file:
    project = tomllib.load(file)["project"]
for item in project["dependencies"] + project["optional-dependencies"]["dev"]:
    if "@ git+" not in item:
        print(item)
PY
python -m pip install -r "$RUNNER_TEMP/requirements.txt"
python -m pip install --no-deps -e .
