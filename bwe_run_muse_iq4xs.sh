#!/usr/bin/env bash
# BWE engine launcher: Muse-Glimmer-1.5-30B (UD-IQ4_XS) + DFlash2 Q4_K_M on one V100 32 GB.
#
# 524,288-token context, four slots on one unified pool, f16 KV. UD-IQ4_XS weights are 4.25 bpw,
# 14.6 GiB - the same footprint as UD-Q4_K_XL, so the 512K pool fits with ~5.3 GiB spare.
# Volta QPN tensor-core routes and sweeps for the Muse-Glimmer shapes (target and draft),
# Muse-glimmer enabled for the unified-cache window/placement, DFlash2 features kept on the device.
#
# Environment:
#   BWE_MODELS_DIR  model directory        (default: models)
#   BWE_BIN         llama-server binary    (default: build/bin/llama-server)
#   BWE_PORT        HTTP port              (default: 8084)
#   BWE_CTX         context size           (default: 524288)
#   BWE_UB          batch/ubatch size      (default: 2048)
#   BWE_NMAX        draft length           (default: 7)
set -u
cd "$(dirname "$0")" || exit 1

MODELS=${BWE_MODELS_DIR:-models}
TARGET=${BWE_MUSE_TARGET:-"$MODELS/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"}
DRAFT=${BWE_MUSE_DRAFT:-"$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}
BIN=${BWE_BIN:-build/bin/llama-server}
CTX=${BWE_CTX:-524288}
UB=${BWE_UB:-2048}
NMAX=${BWE_NMAX:-7}
PORT=${BWE_PORT:-8084}

for f in "$BIN" "$TARGET" "$DRAFT"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

exec "$BIN" \
  -m "$TARGET" \
  -md "$DRAFT" \
  --spec-type draft-dflash --spec-draft-n-max "$NMAX" --spec-draft-ubatch 512 \
  -c "$CTX" --parallel 4 --kv-unified -fa on -ngl 99 \
  -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 -t 12 -b "$UB" -ub "$UB" \
  --cache-ram 15360 --no-cache-idle-slots --ctx-checkpoints 16 \
  --jinja --metrics -fit off \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --host 0.0.0.0 --port "$PORT" "$@"
