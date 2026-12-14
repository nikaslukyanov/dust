# Source from an sbatch script (after setting $py): every run then also logs to Weights & Biases.
# Sets the array wandb_args for dust.py / baselines/backprop.py and defines wandb_sync_offline.
# Key: read from $WANDB_KEY_FILE (default ~/.dust_wandb_key, chmod 600), never stored in the repo.
# Without the file, W&B stays off and the job runs as before. WANDB_DISABLE=1 turns it off.
# Target: $WANDB_ENTITY / $WANDB_PROJECT (default: the team's dyf2101-columbia-university / dust-hpml).
# Online when the node reaches api.wandb.ai; otherwise offline, and wandb_sync_offline DIR pushes the
# offline runs under DIR at the end (from a node with internet, `wandb sync` them by hand).
wandb_args=()
wandb_key_file=${WANDB_KEY_FILE:-$HOME/.dust_wandb_key}
if [ "${WANDB_DISABLE:-0}" != 1 ] && [ -r "$wandb_key_file" ]; then
    WANDB_API_KEY=$(cat "$wandb_key_file"); export WANDB_API_KEY
    export WANDB_SILENT=true
    : "${WANDB_ENTITY:=dyf2101-columbia-university}" "${WANDB_PROJECT:=dust-hpml}"
    # Ask W&B who the key belongs to (key passed on stdin, not argv): 200 = online; anything else
    # (no network, or a revoked key -> 401, which would crash wandb.init) = offline, sync later.
    wandb_status=$(printf 'user = "api:%s"\n' "$WANDB_API_KEY" | curl -s --max-time 10 -K - \
        -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
        -d '{"query":"{viewer{username}}"}' https://api.wandb.ai/graphql || true)
    if [ "$wandb_status" != 200 ]; then
        export WANDB_MODE=offline
        echo "W&B: key check returned '${wandb_status:-none}' (401 = invalid key); logging offline"
    fi
    wandb_args=(--wandb "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY")
    echo "W&B: $WANDB_ENTITY/$WANDB_PROJECT (${WANDB_MODE:-online})"
else
    echo "W&B: off (no key file at $wandb_key_file)"
fi
wandb_sync_offline() {
    [ "${WANDB_MODE:-}" = offline ] && [ ${#wandb_args[@]} -gt 0 ] || return 0
    find "$1" -maxdepth 4 -type d -path '*/wandb/offline-run-*' | while read -r d; do
        "$py" -m wandb sync "$d" || echo "W&B: sync failed for $d (run wandb sync by hand)"
    done
}
