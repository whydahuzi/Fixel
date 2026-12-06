#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<'EOF'
Usage: ./run_pipeline.sh INPUT_DIR WORK_DIR OUTPUT_DIR

Stages: 1 SAM3, 2 object enhancement, 3 Blender structure,
        4 TRELLIS.2 lifting, 5 layout alignment and GLB export.
Set START_STAGE and END_STAGE to run an inclusive range (default: 1–5).
See pipeline/README.md for setup, optional checkpoints and input conventions.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# != 3 || ! -d $1 ]]; then
    usage >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
input=$(cd -- "$1" && pwd -P)
mkdir -p -- "$2" "$3"
intermediate=$(cd -- "$2" && pwd -P)
output=$(cd -- "$3" && pwd -P)
for directory in "$intermediate" "$output"; do
    if [[ "$directory/" == "$input/"* ]]; then
        echo "Work and output directories must be outside the input directory." >&2
        exit 2
    fi
done

start=${START_STAGE:-1}
end=${END_STAGE:-5}
if [[ ! $start =~ ^[1-5]$ || ! $end =~ ^[1-5]$ ]] || (( start > end )); then
    echo "Expected 1 <= START_STAGE <= END_STAGE <= 5." >&2
    exit 2
fi
sam_python=${SAM_PYTHON:-python}
tools_python=${FIXEL_PYTHON:-python}
trellis_python=${TRELLIS_PYTHON:-python}
blender=${BLENDER_BIN:-blender}
quality=${FIXEL_RENDER_QUALITY:-ultra}

run_scene() {
    local image=$1 scene=$2 result=$3 raw texture mask stem ext
    local -a crops enhanced
    local -a door_args=() lora_args=() iso_args=()
    mkdir -p -- "$scene" "$(dirname -- "$result")" || return 1

    if (( start <= 1 )); then
        echo "[1/5] Segmenting furniture"
        "$sam_python" "$root/pipeline/images/sam.py" --img_path "$image" --generated_dir "$scene" || return 1
        [[ -s "$scene/img_without_masks.png" ]] || return 1
    fi
    if (( start <= 2 && end >= 2 )); then
        echo "[2/5] Enhancing object crops"
        [[ -d "$scene/center_rgb" && -d "$scene/mask" ]] || return 1
        mkdir -p -- "$scene/sr" || return 1
        crops=("$scene"/center_rgb/*.png)
        if (( ${#crops[@]} )); then
            "$tools_python" "$root/pipeline/images/nanobanana_super_resolution.py" \
                --in_dir "$scene/center_rgb" --out_dir "$scene/sr" || return 1
        fi
        for mask in "$scene"/mask/*.png; do
            stem=$(basename -- "${mask%.png}")
            enhanced=("$scene"/sr/"$stem".*)
            if (( ! ${#enhanced[@]} )); then
                echo "Missing enhanced crop for $stem" >&2
                return 1
            fi
        done
    fi
    if (( start <= 3 && end >= 3 )); then
        echo "[3/5] Building room structure"
        raw=$image
        texture="$scene/img_without_masks.png"
        for ext in png jpg jpeg PNG JPG JPEG; do
            if [[ -s "${image%.*}_raw.$ext" ]]; then
                raw="${image%.*}_raw.$ext"
                break
            fi
        done
        for ext in png jpg jpeg PNG JPG JPEG; do
            if [[ -s "$scene/inpaint.$ext" ]]; then
                texture="$scene/inpaint.$ext"
                break
            fi
        done
        if [[ -n ${FIXEL_DOOR_TEXTURE_DIR:-} ]]; then
            door_args=(--door_texture_dir "$FIXEL_DOOR_TEXTURE_DIR")
        fi
        "$blender" --background --python-exit-code 1 --python "$root/pipeline/structure/floor_plan_2_3d_tex.py" -- \
            --input_image "$raw" --output_image "$scene/render.png" --output_glb "$scene/render_base.glb" \
            --floor_texture "$texture" "${door_args[@]}" || return 1
        [[ -s "$scene/render_base.glb" ]] || return 1
    fi
    if (( start <= 4 && end >= 4 )); then
        echo "[4/5] Generating textured furniture meshes"
        [[ -d "$scene/sr" ]] || return 1
        if [[ -n ${FIXEL_LORA_DIR:-} ]]; then
            lora_args=(--lora "$FIXEL_LORA_DIR")
        fi
        if [[ -n ${FIXEL_PARALLEL_CHECKPOINT:-} ]]; then
            iso_args=(--iso_folder "$scene/iso" --parallel_checkpoint "$FIXEL_PARALLEL_CHECKPOINT")
        fi
        local trellis_root=${TRELLIS_ROOT:-"$root/.deps/TRELLIS.2"}
        PYTHONPATH="$trellis_root${PYTHONPATH:+:$PYTHONPATH}" "$trellis_python" "$root/pipeline/lifting/lift_objects.py" \
            --input_folder "$scene/sr" --output_folder "$scene/3dmodel" \
            --model "${TRELLIS_MODEL:-microsoft/TRELLIS.2-4B}" "${lora_args[@]}" "${iso_args[@]}" || return 1
    fi
    if (( end == 5 )); then
        echo "[5/5] Aligning and assembling the scene"
        "$trellis_python" "$root/pipeline/assemble/assemble_scene.py" \
            --glb_dir "$scene/3dmodel" --mask_dir "$scene/mask" --base_glb "$scene/render_base.glb" \
            --out_glb "$result" --placements_json "$scene/placements.json" \
            --build_metadata_json "$scene/build_metadata.json" --render_quality "$quality" \
            --skip_missing_glb false --blender_path "$blender" || return 1
    fi
}

shopt -s nullglob
count=0
failures=0
while IFS= read -r -d '' image; do
    relative=${image#"$input/"}
    stem=${relative%.*}
    [[ "${stem##*/}" == *_raw ]] && continue
    # Reject ambiguous inputs before writing the same output for two images.
    matches=0
    for candidate in "${image%.*}".*; do
        case "$candidate" in
            *.[Pp][Nn][Gg]|*.[Jj][Pp][Gg]|*.[Jj][Pp][Ee][Gg])
                [[ ! -f $candidate ]] || matches=$((matches + 1))
                ;;
        esac
    done
    count=$((count + 1))
    printf '\nProcessing %s\n' "$relative"
    if (( matches > 1 )); then
        echo "Multiple inputs have the same stem: $stem" >&2
        failures=$((failures + 1))
    elif ! run_scene "$image" "$intermediate/$stem" "$output/$stem.glb"; then
        echo "Pipeline failed for $relative" >&2
        failures=$((failures + 1))
    fi
done < <(find "$input" -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) -print0)

if (( count == 0 )); then
    echo "No floor-plan images found in $input." >&2
    exit 1
fi
printf '\nProcessed %d floor plan(s), %d failed.\n' "$count" "$failures"
(( failures == 0 ))
