# Arms of results/exact-credit/PROTOCOL.md, sourced by the exact_credit*.sbatch scripts.
# flags_of ARM prints the flags added to the shared ones; steps_scale ARM prints updates per stock update.
shared=(--fast --reward-baseline running --site-resume)
training_arms=(base head hidden local hubs all all2x b4 all-b4 all2x-b4)
pool_arms=(base pool all all-pool b4 all-pool-b4)
train2_arms=(base head all all2x pool all-pool b4 all-b4 all-pool-b4)
all_exact="--local-credit exact --exact head hidden hubs"
attention="q k v gate ve"
oracle_groups=(head embedding writers hidden attention scalars)
flags_of() {
    case "$1" in
        base) echo "" ;;
        head) echo "--exact head" ;;
        hidden) echo "--exact hidden" ;;
        local) echo "--local-credit exact" ;;
        hubs) echo "--local-credit exact --exact hubs" ;;
        all) echo "$all_exact" ;;
        all2x) echo "$all_exact --direct-scale 2" ;;
        b4) echo "--batch-size 4" ;;
        all-b4) echo "$all_exact --batch-size 4" ;;
        all2x-b4) echo "$all_exact --direct-scale 2 --batch-size 4" ;;
        pool) echo "--pool-stream" ;;
        all-pool) echo "$all_exact --pool-stream" ;;
        all-pool-b4) echo "$all_exact --pool-stream --batch-size 4" ;;
        oracle-all) echo "--oracle head embedding writers hidden $attention scalars" ;;
        oracle-attention) echo "--oracle $attention" ;;
        freeze-attention) echo "--freeze $attention" ;;
        oracle-*) echo "--oracle ${1#oracle-}" ;;
        freeze-*) echo "--freeze ${1#freeze-}" ;;
        *) echo "Unknown arm $1" >&2; return 2 ;;
    esac
}
steps_scale() { case "$1" in *b4) echo 2 ;; *) echo 1 ;; esac; }
