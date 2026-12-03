#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-night600}" in
  night600) config="configs/Night600/vit_base_ics_mldc_cnl_neighbor.yml" ;;
  nightreid) config="configs/NightReID/vit_base_ics_mldc_cnl_neighbor.yml" ;;
  *) echo "Usage: bash run.sh [night600|nightreid] [CONFIG.KEY VALUE ...]"; exit 2 ;;
esac
if [ "$#" -gt 0 ]; then shift; fi
python train.py --config_file "$config" "$@"
