#!/bin/bash

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

for model in hard-disk lj-fluid lj-cube-fluid
do
  cargo run --quiet --release -p validation --bin "$model" -- populate-workspace "$@"
done
