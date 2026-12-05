#!/usr/bin/env bash
# Run the French Scenery world server on Linux, then start BeamNG.drive from Steam.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

export BNE_EU_ROAD_DETAILS=on BNE_TOWNSIGNS=off BNE_FR_ROADS=on
export BNE_FR_HOUSES=on BNE_FR_HOUSES_INFER=on
regional_dir="$PWD/build/regional-pr505-eb73b0f7"
if [[ -z ${BNE_REGIONAL_DIR:-} && -f "$regional_dir/manifest.json" ]]; then
    export BNE_REGIONAL_DIR="$regional_dir"
fi

launcher_args=()
while (( $# )) && [[ $1 != -- ]]; do
    launcher_args+=("$1")
    shift
done
if (( $# )); then shift; fi

echo "BeamNG.Earth French Scenery Tester"
exec bash ./run_server.sh --french-plate-pack "${launcher_args[@]}" -- --regional-poles europe "$@"
