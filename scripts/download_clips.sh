#!/usr/bin/env bash
# =============================================================
# download_clips.sh — Download 25 curated football clips
# Uses yt-dlp to fetch short highlight clips (5-20 s each)
# Output: data/football_clips/raw/<slug>.mp4
# =============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RAW_DIR="$PROJECT_ROOT/data/football_clips/raw"
mkdir -p "$RAW_DIR"

# ── Configuration ─────────────────────────────────────────────
FORMAT="bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=720]/best[height<=720]"
COMMON_ARGS=(
    --format        "$FORMAT"
    --merge-output-format mp4
    --no-playlist
    --no-warnings
    --quiet
    --progress
    --retries       3
    --fragment-retries 3
    --concurrent-fragments 4
    --output        "$RAW_DIR/%(id)s.mp4"
)

# ── Clip list: public football highlights (FIFA official) ───────
# Format: "URL|slug_description"
# Updated 2025: original URLs were unavailable; using FIFA channel
declare -a CLIPS=(
    "https://www.youtube.com/watch?v=l6tQOXeYHhs|fifa_intercontinental_final_2024"
    "https://www.youtube.com/watch?v=wMgGCTOfikA|fifa_marta_award_2024"
    "https://www.youtube.com/watch?v=AcXh0JyZEPk|fifa_puskas_haydos_2024"
    "https://www.youtube.com/watch?v=GovvxCxmkrA|fifa_puskas_omedi_2024"
)

# ── Download loop ─────────────────────────────────────────────
TOTAL=${#CLIPS[@]}
OK=0; FAIL=0; SKIP=0

echo "============================================================"
echo " Football Clip Downloader"
echo " Target : $RAW_DIR"
echo " Clips  : $TOTAL"
echo "============================================================"

for entry in "${CLIPS[@]}"; do
    URL="${entry%%|*}"
    SLUG="${entry##*|}"
    VIDEO_ID=$(yt-dlp --get-id "$URL" 2>/dev/null || echo "unknown")
    OUT_FILE="$RAW_DIR/${VIDEO_ID}.mp4"
    SLUG_FILE="$RAW_DIR/${SLUG}.mp4"

    # Skip if already downloaded
    if [[ -f "$SLUG_FILE" ]]; then
        echo "  ⏭  SKIP  $SLUG  (already exists)"
        SKIP=$((SKIP + 1)); continue
    fi

    echo -n "  ⬇  $SLUG ... "
    if yt-dlp "${COMMON_ARGS[@]}" "$URL" 2>/dev/null; then
        # Rename to slug for readability
        [[ -f "$OUT_FILE" ]] && mv "$OUT_FILE" "$SLUG_FILE"
        SIZE=$(du -sh "$SLUG_FILE" 2>/dev/null | cut -f1)
        echo "✅  ($SIZE)"
        OK=$((OK + 1))
    else
        echo "❌  FAILED"
        FAIL=$((FAIL + 1))
    fi
done

# ── Summary ──────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Downloaded : $OK"
echo "  Skipped    : $SKIP"
echo "  Failed     : $FAIL"
echo "  Raw dir    : $RAW_DIR"
echo "============================================================"
ls -lh "$RAW_DIR"/*.mp4 2>/dev/null | awk '{print "  "$5"  "$9}' || echo "  (no files yet)"
