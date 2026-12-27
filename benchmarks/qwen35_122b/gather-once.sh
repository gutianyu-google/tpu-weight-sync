source "$(dirname "${BASH_SOURCE[0]}")/balanced.sh"
export TPU_DELTA_H2D_CHUNK_BYTES=$((12 << 30))
export MILES_EXTRA_TRAIN_ARGS="--async-max-concurrent-samples 112 --mfu-peak-tflops 1153.5 --titan-fsdp-gather-once"
