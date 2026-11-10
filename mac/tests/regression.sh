#!/bin/zsh
# Regression test: compares the current source tree with a reference commit on one recording.
#
#   mac/tests/regression.sh <recording> [--ref <git-ref>] [--train] [--work <dir>]
#
#   <recording>   folder with video.mov (and optionally recording.json, motion.json, depth.bin from the iPhone app),
#                 e.g. the capture/ folder of a memory; recordings are not stored in the repository
#   --ref         commit to compare with (default: the tag `regression-baseline` if it exists, otherwise HEAD)
#   --train       also compare training
#   --work        working folder (default: $TMPDIR/livesplat-regression)
#
# Everything the reference build produces for a (reference commit, recording) pair is computed once and cached in the working
# folder: the reference build, the step inputs, the reference outputs and its run-to-run noise. Later runs only run the current
# build. Move the `regression-baseline` tag only when a change is meant to alter results (git tag -f regression-baseline <commit>).
#
# What is checked:
#   1. self-tests (`livesplat test-all`) of the current build must pass;
#   2. every pipeline step runs on identical inputs (prepared by the reference build):
#      - steps with reproducible output (frames, masks, scale, session, depth, split, init) must give the same files as the
#        reference (JSON compared with sorted keys);
#      - colmap and depth-cons are not reproducible between runs (GPU, threads): the reference runs several times to measure that
#        noise; the current build must stay within it (camera poses, `livesplat compare-poses` over 5 reference runs: the mean of the
#        per-pair medians ≤ 1.5× and the largest per-pair maximum ≤ 2× the reference's; depth, `livesplat compare-depth`: mean
#        difference ≤ 1.5×);
#   3. with --train: training metrics of the current build (2 runs) must stay within the reference's spread (2 runs) plus a small
#      tolerance.
# Needs the CoreML models (LIVESPLAT_MODELS, otherwise the app's or ~/Library/Application Support/Memorooms/Models).
set -u
REPO=${0:A:h:h:h}
MAC=$REPO/mac
RECORDING="" REF="" TRAIN=0 WORK=${TMPDIR:-/tmp}/livesplat-regression
while (( $# )); do
  case $1 in
    --ref) REF=$2; shift 2 ;;
    --train) TRAIN=1; shift ;;
    --work) WORK=$2; shift 2 ;;
    -*) echo "unknown option $1"; exit 2 ;;
    *) RECORDING=${1:A}; shift ;;
  esac
done
[[ -f $RECORDING/video.mov ]] || { echo "usage: $0 <recording folder with video.mov> [--ref <git-ref>] [--train] [--work <dir>]"; exit 2 }
if [[ -z $REF ]]; then git -C $REPO rev-parse -q --verify "regression-baseline^{commit}" > /dev/null && REF=regression-baseline || REF=HEAD; fi
mkdir -p $WORK
FAILED=0
fail() { echo "FAIL: $*"; FAILED=1 }

# models
if [[ -z ${LIVESPLAT_MODELS:-} ]]; then
  for m in "$HOME/Library/Containers/com.memorooms.ios/Data/Library/Application Support/Memorooms/Models" \
           "$HOME/Library/Application Support/Memorooms/Models" "$MAC/models"; do
    [[ -d $m/DA3.mlmodelc ]] && { export LIVESPLAT_MODELS=$m; break }
  done
fi
[[ -n ${LIVESPLAT_MODELS:-} ]] || { echo "CoreML models not found: set LIVESPLAT_MODELS"; exit 2 }
export LIVESPLAT_KEEP=1 LIVESPLAT_LIBRARY=$WORK/library
mkdir -p $LIVESPLAT_LIBRARY

# builds: current tree and the reference commit (cached by commit hash)
echo "== building current tree"
(cd $MAC && swift build -c release 2>&1 | grep -E "error:|Build comp") || { echo "build failed"; exit 1 }
CUR=$WORK/current; cp $MAC/.build/release/livesplat $CUR
REF_HASH=$(git -C $REPO rev-parse --short "$REF^{commit}") || exit 2
echo "== reference: $REF ($REF_HASH)"
REFBIN=$WORK/ref-$REF_HASH
if [[ ! -x $REFBIN ]]; then
  echo "== building the reference"
  SRC=$WORK/src-$REF_HASH; rm -rf $SRC
  git -C $REPO worktree add --detach $SRC $REF_HASH > /dev/null 2>&1 || { echo "git worktree failed"; exit 1 }
  (cd $SRC/mac && swift build -c release 2>&1 | grep -E "error:|Build comp")
  cp $SRC/mac/.build/release/livesplat $REFBIN
  git -C $REPO worktree remove --force $SRC
fi

# 1. self-tests
echo "== self-tests"
if $CUR test-all > $WORK/tests.log 2>&1; then echo "ok: $(grep -c '^  ok:' $WORK/tests.log) checks passed"; else fail "self-tests (see $WORK/tests.log)"; tail -5 $WORK/tests.log; fi

# reference cache for this (reference, recording) pair
REC_HASH=$(head -c 50000000 $RECORDING/video.mov | shasum | cut -c1-10)
CACHE=$WORK/cache-$REF_HASH-$REC_HASH
BASE=$CACHE/base                                                      # step inputs: the recording processed up to init
mkdir -p $CACHE
if [[ ! -f $BASE/.done_init ]]; then
  echo "== preparing step inputs with the reference build"
  rm -rf $BASE; mkdir -p $BASE/capture; cp $RECORDING/* $BASE/capture/ 2>/dev/null
  $REFBIN frames $BASE/capture/video.mov $BASE > $CACHE/prep.log 2>&1 && touch $BASE/.done_frames || { echo "preparation failed (frames)"; exit 1 }
  for st in masks colmap scale session depth split depth-cons init; do
    $REFBIN $st $BASE >> $CACHE/prep.log 2>&1 || { echo "preparation failed ($st), see $CACHE/prep.log"; exit 1 }
    touch $BASE/.done_${st//-/_}
  done
fi

# outputs of each step, relative to the place folder
typeset -A OUT; OUT=(
  frames "video.json video" masks "keyframes.json masks" scale "colmap/metric_scale.json"
  session "session/index.json session/world.json session/points.json session/frames session/tex session/masks"
  depth "session/depth/da3p" split "session/split.json session/good_frames.json" init "splat/init.ply"
)
fingerprint() {   # $1 = place folder, rest = outputs; JSON with sorted keys and the folder path replaced
  local d=$1; shift
  for p in $@; do
    if [[ -d $d/$p ]]; then (cd $d/$p && find . -type f | sort | while read f; do echo "$f $(shasum < $f | cut -c1-16)"; done) | shasum | cut -c1-16
    elif [[ $p == *.json ]]; then /usr/bin/python3 -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1])),sort_keys=True).replace(sys.argv[2],'RUN'))" $d/$p $d | shasum | cut -c1-16
    else shasum < $d/$p | cut -c1-16; fi
  done | tr '\n' ' '
}
runstep() {   # $1 = binary, $2 = step, $3 = folder (fresh copy of the inputs)
  rm -rf $3; cp -R $BASE $3
  if [[ $2 == frames ]]; then $1 frames $3/capture/video.mov $3 > $3.log 2>&1; else $1 $2 $3 > $3.log 2>&1; fi
}

# 2a. reproducible steps: identical output
echo "== reproducible steps (must be identical)"
mkdir -p $CACHE/fingerprints
for st in frames masks scale session depth split init; do
  if [[ ! -f $CACHE/fingerprints/$st ]]; then runstep $REFBIN $st $WORK/r && fingerprint $WORK/r ${=OUT[$st]} > $CACHE/fingerprints/$st; fi
  runstep $CUR $st $WORK/c || { fail "$st: current build exited with an error ($WORK/c.log)"; continue }
  [[ $(fingerprint $WORK/c ${=OUT[$st]}) == $(cat $CACHE/fingerprints/$st) ]] && echo "ok: $st identical" || fail "$st output differs"
done

# 2b. colmap and depth-cons: within the reference's run-to-run noise
echo "== non-reproducible steps (must stay within the reference's noise)"
within() {   # $1 = label, $2 = noise, $3 = current, $4 = allowed factor
  /usr/bin/python3 -c "import sys;n,c,f=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]);sys.exit(0 if c<=f*n+1e-6 else 1)" $2 $3 $4 \
    && echo "ok: $1 $3 (reference noise $2, allowed ×$4)" || fail "$1 $3 exceeds $4 × reference noise $2"
}
worst() { /usr/bin/python3 -c "import sys;print(max(float(x) for x in sys.argv[1:]))" $@ }
mean() { /usr/bin/python3 -c "import sys;v=[float(x) for x in sys.argv[1:]];print(round(sum(v)/len(v),5))" $@ }
# camera poses: five cached reference runs (ten pairs give the noise); the current run is compared with each of them.
# Medians of single pairs vary a lot between runs, so their mean over all pairs is compared; maxima use the worst pair.
REFS=(1 2 3 4 5)
for i in $REFS; do
  if [[ ! -d $CACHE/colmap-$i ]]; then runstep $REFBIN colmap $WORK/r && cp -R $WORK/r/colmap/model $CACHE/colmap-$i; fi
done
runstep $CUR colmap $WORK/c || fail "colmap: current build exited with an error"
compare_poses() { $CUR compare-poses $1 $2 2>/dev/null | head -1 }
posmed() { echo $1 | sed -E 's/.*position median ([0-9.]+)%.*/\1/' }
posmax() { echo $1 | sed -E 's/.*position median [0-9.]+% max ([0-9.]+)%.*/\1/' }
rotmed() { echo $1 | sed -E 's/.*rotation median ([0-9.]+)°.*/\1/' }
rotmax() { echo $1 | sed -E 's/.*rotation median [0-9.]+° max ([0-9.]+)°.*/\1/' }
images() { echo $1 | sed -E 's/^poses: ([0-9]+) common.*/\1/' }
if [[ ! -f $CACHE/colmap-noise ]]; then
  for i in $REFS; do for j in $REFS; do (( i < j )) && compare_poses $CACHE/colmap-$i $CACHE/colmap-$j; done; done > $CACHE/colmap-noise
fi
noise=( "${(@f)$(cat $CACHE/colmap-noise)}" )
cur=( "${(@f)$(for i in $REFS; do compare_poses $CACHE/colmap-$i $WORK/c/colmap/model; done)}" )
for l in $cur; do echo "   reference vs current: $l"; done
within "colmap mean of median position %" $(mean $(for l in $noise; do posmed "$l"; done)) $(mean $(for l in $cur; do posmed "$l"; done)) 1.5
within "colmap mean of median rotation °" $(mean $(for l in $noise; do rotmed "$l"; done)) $(mean $(for l in $cur; do rotmed "$l"; done)) 1.5
within "colmap max position %" $(worst $(for l in $noise; do posmax "$l"; done)) $(worst $(for l in $cur; do posmax "$l"; done)) 2
within "colmap max rotation °" $(worst $(for l in $noise; do rotmax "$l"; done)) $(worst $(for l in $cur; do rotmax "$l"; done)) 2
counts=$(for l in $noise $cur; do images "$l"; done | sort -u)
[[ $(echo $counts | wc -w) -eq 1 ]] && echo "ok: colmap registered $counts images in every run" || fail "colmap registered different numbers of images: $counts"
# consistent depth: two cached reference runs give the noise; the current run is compared with the first
for i in 1 2; do
  if [[ ! -d $CACHE/depth-cons-$i ]]; then runstep $REFBIN depth-cons $WORK/r && cp -R $WORK/r/session/depth/da3c $CACHE/depth-cons-$i; fi
done
runstep $CUR depth-cons $WORK/c || fail "depth-cons: current build exited with an error"
noise=$($CUR compare-depth $CACHE/depth-cons-1 $CACHE/depth-cons-2 2>/dev/null | head -1)
cur=$($CUR compare-depth $CACHE/depth-cons-1 $WORK/c/session/depth/da3c 2>/dev/null | head -1)
echo "   reference vs reference: $noise"; echo "   reference vs current:   $cur"
meandiff() { echo $1 | sed -E 's/.*mean \|diff\| ([0-9.]+) mm.*/\1/' }
within "depth-cons mean |diff| mm" $(meandiff "$noise") $(meandiff "$cur") 1.5

# 3. training: two cached reference runs, two current runs
if (( TRAIN )); then
  echo "== training"
  trainrun() {   # $1 = binary; prints "gaussians N, L1 x, SSIM y" of the last progress line
    runstep $1 train $WORK/t; grep "progress: step" $WORK/t.log | tail -1 | grep -oE 'gaussians [0-9]+, L1 [0-9.]+, SSIM [0-9.]+'
  }
  for i in 1 2; do [[ -s $CACHE/train-$i ]] || trainrun $REFBIN > $CACHE/train-$i; done
  current=( "$(trainrun $CUR)" "$(trainrun $CUR)" )
  for i in 1 2; do echo "   reference: $(cat $CACHE/train-$i)"; done; for l in $current; do echo "   current:   $l"; done
  metric() { echo $1 | grep -oE "$2 [0-9.]+" | grep -oE "[0-9.]+$" }
  /usr/bin/python3 - $(metric "$(cat $CACHE/train-1)" L1) $(metric "$(cat $CACHE/train-2)" L1) $(metric "$(cat $CACHE/train-1)" SSIM) \
      $(metric "$(cat $CACHE/train-2)" SSIM) $(metric "$current[1]" L1) $(metric "$current[2]" L1) $(metric "$current[1]" SSIM) $(metric "$current[2]" SSIM) <<'EOF' \
      && echo "ok: training within the reference's spread" || fail "training metrics outside the reference's spread"
import sys
v = [float(x) for x in sys.argv[1:9]]
rL, rS, cL, cS = v[0:2], v[2:4], v[4:6], v[6:8]
okL = all(min(rL) - max(0.0003, max(rL) - min(rL)) <= x <= max(rL) + max(0.0003, max(rL) - min(rL)) for x in cL)
okS = all(min(rS) - max(0.002, max(rS) - min(rS)) <= x <= max(rS) + max(0.002, max(rS) - min(rS)) for x in cS)
sys.exit(0 if okL and okS else 1)
EOF
fi

rm -rf $WORK/r $WORK/c $WORK/t
(( FAILED )) && { echo "== REGRESSION TEST FAILED"; exit 1 } || echo "== REGRESSION TEST PASSED"
