#!/usr/bin/env bash
# =============================================================
# extract_frames.sh — Extract frames from all raw clips
# Uses ffmpeg: raw/<clip>.mp4 → frames/<clip>/%04d.png
#
# Options (env vars):
#   FPS=30           target frames per second
#   SCALE=640:360    output resolution (WxH)
#   START_SEC=0      trim: start offset in seconds
#   DUR_SEC=         trim: duration in seconds (empty = full)
#   QUALITY=2        PNG compression 0=fastest 9=smallest
# =============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RAW_DIR="$PROJECT_ROOT/data/football_clips/raw"
FRAMES_DIR="$PROJECT_ROOT/data/football_clips/frames"
mkdir -p "$FRAMES_DIR"

# ── Parameters (override via env) ────────────────────────────
FPS="${FPS:-30}"
SCALE="${SCALE:-640:360}"
START_SEC="${START_SEC:-0}"
DUR_SEC="${DUR_SEC:-}"
QUALITY="${QUALITY:-2}"

# ── Scan for clips ───────────────────────────────────────────
shopt -s nullglob
CLIPS=("$RAW_DIR"/*.mp4 "$RAW_DIR"/*.avi "$RAW_DIR"/*.mov "$RAW_DIR"/*.mkv)

if [[ ${#CLIPS[@]} -eq 0 ]]; then
    echo "❌ No clips found in $RAW_DIR"
    echo "   Run scripts/download_clips.sh first, or copy your own MP4s to:"
    echo "   $RAW_DIR"
    exit 1
fi

echo "============================================================"
echo " Frame Extractor"
echo " Input   : $RAW_DIR  (${#CLIPS[@]} clips)"
echo " Output  : $FRAMES_DIR"
echo " FPS     : $FPS"
echo " Scale   : $SCALE"
echo "============================================================"

TOTAL_FRAMES=0; OK=0; FAIL=0

for CLIP_PATH in "${CLIPS[@]}"; do
    CLIP_NAME=$(basename "$CLIP_PATH" | sed 's/\.[^.]*$//')  # strip extension
    OUT_DIR="$FRAMES_DIR/$CLIP_NAME"

    # Skip if already extracted (|| true: find exits 1 when dir missing)
    N_EXISTING=$(find "$OUT_DIR" -name '*.png' 2>/dev/null | wc -l || true)
    if [[ $N_EXISTING -gt 10 ]]; then
        echo "  ⏭  SKIP  $CLIP_NAME  ($N_EXISTING frames already)"
        TOTAL_FRAMES=$((TOTAL_FRAMES + N_EXISTING))
        OK=$((OK + 1))
        continue
    fi

    mkdir -p "$OUT_DIR"
    echo -n "  🎬  $CLIP_NAME ... "

    # Build ffmpeg trim args
    TRIM_ARGS=("-ss" "$START_SEC")
    [[ -n "$DUR_SEC" ]] && TRIM_ARGS+=("-t" "$DUR_SEC")

    # Run ffmpeg
    if ffmpeg -hide_banner -loglevel error \
        "${TRIM_ARGS[@]}" \
        -i "$CLIP_PATH" \
        -vf "fps=$FPS,scale=$SCALE:flags=lanczos" \
        -compression_level "$QUALITY" \
        -vsync vfr \
        "$OUT_DIR/%04d.png" 2>/dev/null; then

        N=$(find "$OUT_DIR" -name '*.png' | wc -l)
        TOTAL_FRAMES=$((TOTAL_FRAMES + N))
        echo "✅  $N frames → $OUT_DIR"
        OK=$((OK + 1))
    else
        echo "❌  FAILED — removing partial output"
        rm -rf "$OUT_DIR"
        FAIL=$((FAIL + 1))
    fi
done

echo ""
echo "============================================================"
echo "  Clips processed : $OK  |  Failed: $FAIL"
echo "  Total frames    : $TOTAL_FRAMES"
echo "  Output dir      : $FRAMES_DIR"
echo "============================================================"
echo ""
echo "Next step:"
echo "  python3 scripts/build_triplets.py"
