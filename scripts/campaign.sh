#!/usr/bin/env bash
# Every run of the paper. A step skips what is already there, so a second call goes on where the first one stopped.
#
#     DATA=<data> HUB=<Hugging Face cache>/hub bash scripts/campaign.sh <part> [<model>]
#
#     data                    benchmark files and calibration prompts
#     general <model>         calibration on general prompts, variants, the six benchmarks of lmms-eval (llava15_7b, llavanext_7b)
#     science <model>         calibration on ScienceQA, variants, ScienceQA and SEED-Bench as in LSVD (all five models)
#     ablations-smolvlm       agreement and accuracy on 1,000 ScienceQA questions
#     ablations-llava15       agreement along the original model's own answers, six benchmarks; long answers
#     covers                  LLaVA-1.5 calibrated on prompts that include the mixture's book covers, the six benchmarks
#     encoder                 the same replacements in the vision encoder of SmolVLM
#     latency <model>         prefill, first token, decoding step (after `general`, for smolvlm after `science`)
#     collect                 summaries, tables and figures
#
# HW names the hardware in the names of the runs (a run is compared with the original model on the same hardware).
# On a cluster, submit each part as one job with a GPU; `general` and `science` split well by benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=${PY:-python} HW=${HW:-gpu} DATA=${DATA:-data} HUB=${HUB:-$HOME/.cache/huggingface/hub}
SIX="gqa pope mme mmbench scienceqa textvqa" TWO="ScienceQA_TEST SEEDBench_IMG"

calib() { # model name [options of the moments]
  local m=$1 c=out/calib/$2; shift 2
  [ -f "$c/moments_0of1.pt" ] || $PY scripts/calibrate.py moments --model "$m" --data "$DATA" --out "$c" "$@"
  if compgen -G "$c/tokens_*" > /dev/null; then $PY scripts/calibrate.py salience --out "$c"; fi
  seq 0 3 | OMP_NUM_THREADS=$(($(nproc) / 4)) xargs -P 4 -I{} $PY scripts/calibrate.py solve --out "$c" --num-shards 4 --shard {}
}
build() { # model calibration variant options
  local r=out/runs/$HW-$2-$3; [ -f "$r/variant.pt" ] || $PY scripts/compress.py --model "$1" --calib "out/calib/$2" --run-dir "$r" "${@:4}"; }
evaluate() { # model run batch benchmarks
  $PY scripts/evaluate.py --model "$1" --run-dir "out/runs/$HW-$2" --data "$DATA" --hub "$HUB" --batch "$3" --benchmark "${@:4}"; }
fidelity() { # calibration file options variants
  [ -f "out/fidelity/$2.done" ] || { $PY scripts/fidelity.py --model smolvlm --calib "out/calib/$1" --data "$DATA" --out "out/fidelity/$2.json" "${@:3}" && touch "out/fidelity/$2.done"; }; }
answers() { # calibration file tasks options variants
  $PY scripts/answers.py --model llava15_7b --calib "out/calib/$1" --data "$DATA" --hub "$HUB" --out "out/answers/$2.json" --tasks $3 "${@:4}"; }
batch() { case $1 in llava15_7b) echo 32;; smolvlm | qwen2vl_7b | llavanext_13b) echo 8;; *) echo 16;; esac; }

part=${1:?name a part} m=${2:-}
case $part in
data)
  $PY scripts/fetch_data.py --out "$DATA/lmudata"
  $PY scripts/fetch_calibration.py --out "$DATA/llava665k" ;;
general)
  k=$m-general-s0; calib "$m" "$k" --source general; $PY scripts/width_profile.py "$m" "out/calib/$k"; $PY scripts/rank_profile.py "out/calib/$k"
  evaluate "$m" "dense-$m" "$(batch "$m")" $SIX
  for s in 0.25 0.15 0.1 0.05; do build "$m" "$k" $s --share $s; evaluate "$m" "$k-$s" "$(batch "$m")" $SIX; done
  if [ "$m" = llava15_7b ]; then
    $PY scripts/salience_maps.py --calib "out/calib/$k"
    build "$m" "$k" 0.02 --share 0.02; evaluate "$m" "$k-0.02" 32 $SIX
    for n in 128 64; do build "$m" "$k" drop$n --drop $n; evaluate "$m" "$k-drop$n" 32 $SIX; done
  fi ;;
science)
  k=$m-science-s0; calib "$m" "$k" --source scienceqa --draws 4
  evaluate "$m" "dense-$m" "$(batch "$m")" $TWO
  for s in 0.25 0.15 0.05; do build "$m" "$k" $s --share $s; evaluate "$m" "$k-$s" "$(batch "$m")" $TWO; done ;;
ablations-smolvlm)
  k=smolvlm-science; calib smolvlm $k-s0 --source scienceqa --draws 4; $PY scripts/width_profile.py smolvlm out/calib/$k-s0
  fidelity $k-s0 $k-s0 --variants 0.25 0.15 0.1 0.05 0.02 0.15:w=1:cap=1 0.05:w=1:cap=1 0.15:w=0.2/0.8 0.05:w=0.2/0.8 0.15:token 0.05:token 0.15:attention 0.05:attention
  fidelity $k-s0 $k-s0-b --variants 0.15:skip 0.05:skip 0.15:factors 0.05:factors 0.15:surrogates 0.05:surrogates 0.15:uniform 0.05:uniform 0.15:cap=0.1 0.05:cap=0.1
  $PY scripts/calibrate.py solve --isotropic --model smolvlm --out out/calib/$k-s0; fidelity $k-s0 $k-s0-iso --variants 0.15:isotropic 0.05:isotropic
  for n in 64 16; do calib smolvlm $k$n-s0 --source scienceqa --draws 4 --samples $n; fidelity $k$n-s0 $k$n-s0 --variants 0.25 0.15 0.05; done
  for s in 1 2; do calib smolvlm $k-s$s --source scienceqa --draws 4 --seed $s; fidelity $k-s$s $k-s$s --variants 0.25 0.15 0.05; done
  calib smolvlm ${k}labels-s0 --source scienceqa --draws 0; fidelity ${k}labels-s0 ${k}labels-s0 --variants 0.25 0.15 0.05
  calib smolvlm smolvlm-general-s0 --source general; fidelity smolvlm-general-s0 smolvlm-general-s0 --variants 0.25 0.15 0.05
  calib smolvlm ${k}all-s0 --source scienceqa --draws 4 --tokens all; fidelity ${k}all-s0 ${k}all-s0 --tokens all --variants 0.2901:cap=1 0.2066:cap=1 ;;
ablations-llava15)
  k=llava15_7b-general; calib llava15_7b $k-s0 --source general
  answers $k-s0 $k-s0-1 "$SIX" --variants 0.15 0.05 0.15:w=1:cap=1 0.05:w=1:cap=1 0.15:w=0.2/0.8 0.05:w=0.2/0.8 0.15:token 0.05:token 0.15:attention 0.05:attention
  answers $k-s0 $k-s0-2 "$SIX" --variants 0.15:skip 0.05:skip 0.15:factors 0.05:factors 0.15:surrogates 0.05:surrogates 0.15:uniform 0.05:uniform 0.15:cap=0.1 0.05:cap=0.1
  $PY scripts/calibrate.py solve --isotropic --model llava15_7b --out out/calib/$k-s0; answers $k-s0 $k-s0-iso "$SIX" --variants 0.15:isotropic 0.05:isotropic
  for n in 64 16; do calib llava15_7b $k$n-s0 --source general --samples $n; answers $k$n-s0 $k$n-s0 "$SIX" --variants 0.15 0.05; done
  answers $k-s0 llava15_7b-long-s0 describe --tokens-out 128 --questions 300 --variants 0.25 0.15 0.05 ;;
covers)
  k=llava15_7b-mix-s0; $PY scripts/fetch_calibration.py --covers --discard --out "$DATA/covers/llava665k"
  DATA="$DATA/covers" calib llava15_7b $k --source general
  for s in 0.1 0.05; do build llava15_7b $k $s --share $s; evaluate llava15_7b $k-$s 32 $SIX; done ;;
encoder)
  calib smolvlm smolvlm-scienceenc-s0 --source scienceqa --draws 4 --comps lm enc
  fidelity smolvlm-scienceenc-s0 smolvlm-scienceenc-s0 --variants enc:0.9 enc:0.8 enc:0.5 ;;
latency)
  k=$m-$([ "$m" = smolvlm ] && echo science || echo general)-s0
  for r in dense-$m $k-0.25 $k-0.15 $k-0.05; do $PY scripts/bench.py --model "$m" --run-dir "out/runs/$HW-$r" --data "$DATA" --batch 1 8; done ;;
collect)
  $PY scripts/summarize.py out/runs out/fidelity out/answers; $PY scripts/seed_categories.py --tsv "$DATA/lmudata/SEEDBench_IMG.tsv" out/runs
  $PY scripts/make_tables.py; $PY scripts/make_figures.py ;;
*) echo "unknown part: $part" >&2; exit 2 ;;
esac
