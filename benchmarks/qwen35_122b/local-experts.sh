source "$(dirname "${BASH_SOURCE[0]}")/tuning.sh"
export TPU_DELTA_BENCH_PROFILE=0 TPU_DELTA_BENCH_ROWS=131072
export MILES_SEED=42 MILES_MAX_REQS=64 MILES_NUM_ROLLOUT=26
export MILES_EXTRA_TRAIN_ARGS="--async-max-concurrent-samples 96 --mfu-peak-tflops 1153.5"
