#!/bin/zsh
# Regression test: compares the current source tree with a reference commit on one recording.
#
#   mac/tests/regression.sh <recording> [--ref <git-ref>] [--train] [--work <dir>]
#
#   <recording>   folder with video.mov (and optionally recording.json, motion.json, depth.bin from the iPhone app),
#                 e.g. the capture/ folder of a memory; recordings are not stored in the repository
#   --ref         commit to compare with (default: HEAD, i.e. uncommitted changes are tested)
#   --train       also compare training (slow: 4 training runs)
#   --work        working folder (default: $TMPDIR/livesplat-regression); reference builds and prepared step inputs are cached there
#
# What is checked:
#   1. self-tests (`livesplat test-all`) of the current build must pass;
#   2. every pipeline step is run on identical inputs (prepared once by the reference build) by the reference and the current build:
#      - steps with reproducible output (frames, masks, scale, session, depth, split, init) must give identical files
#        (JSON compared with sorted keys);
#      - colmap and depth-cons are not reproducible between runs (GPU, threads): the reference runs several times to measure that
#        noise; the current build must stay within it (camera poses, `livesplat compare-poses`: median ≤ 1.5×, max ≤ 2× the worst
#        reference pair; depth, `livesplat compare-depth`: mean difference ≤ 1.5×);
#   3. with --train: training (reference ×2, current ×2) must stay within the reference's spread plus a small tolerance.
# Needs the CoreML models (LIVESPLAT_MODELS, otherwise the app's or ~/Library/Application Support/Memorooms/Models).
set -u
REPO=${0:A:h:h:h}
MAC=$REPO/mac
RECORDING="" REF=HEAD TRAIN=0 WORK=${TMPDIR:-/tmp}/livesplat-regression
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
REFBIN=$WORK/ref-$REF_HASH
if [[ ! -x $REFBIN ]]; then
  echo "== building reference $REF ($REF_HASH)"
  SRC=$WORK/src-$REF_HASH; rm -rf $SRC
  git -C $REPO worktree add --detach $SRC $REF_HASH > /dev/null 2>&1 || { echo "git worktree failed"; exit 1 }
  (cd $SRC/mac && swift build -c release 2>&1 | grep -E "error:|Build comp")
  cp $SRC/mac/.build/release/livesplat $REFBIN
  git -C $REPO worktree remove --force $SRC
fi

# 1. self-tests
echo "== self-tests"
if $CUR test-all > $WORK/tests.log 2>&1; then echo "ok: $(grep -c '^  ok:' $WORK/tests.log) checks passed"; else fail "self-tests (see $WORK/tests.log)"; tail -5 $WORK/tests.log; fi

# step inputs: the recording processed by the reference build up to init (cached per reference and recording)
REC_HASH=$(head -c 50000000 $RECORDING/video.mov | shasum | cut -c1-10)
BASE=$WORK/base-$REF_HASH-$REC_HASH
if [[ ! -f $BASE/.done_init ]]; then
  echo "== preparing step inputs with the reference build"
  rm -rf $BASE; mkdir -p $BASE/capture; cp $RECORDING/* $BASE/capture/ 2>/dev/null
  $REFBIN frames $BASE/capture/video.mov $BASE > $BASE.prep.log 2>&1 && touch $BASE/.done_frames || { echo "preparation failed (frames)"; exit 1 }
  for st in masks colmap scale session depth split depth-cons init; do
    $REFBIN $st $BASE >> $BASE.prep.log 2>&1 || { echo "preparation failed ($st), see $BASE.prep.log"; exit 1 }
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
for st in frames masks scale session depth split init; do
  runstep $REFBIN $st $WORK/r; runstep $CUR $st $WORK/c || { fail "$st: current build exited with an error ($WORK/c.log)"; continue }
  a=$(fingerprint $WORK/r ${=OUT[$st]}); b=$(fingerprint $WORK/c ${=OUT[$st]})
  [[ $a == $b ]] && echo "ok: $st identical" || fail "$st output differs"
done

# 2b. colmap and depth-cons: within the reference's run-to-run noise
echo "== non-reproducible steps (must stay within the reference's noise)"
# camera poses: three reference runs give three pairs (noise = worst pair); the current run is compared with each reference run
runstep $REFBIN colmap $WORK/r1; runstep $REFBIN colmap $WORK/r2; runstep $REFBIN colmap $WORK/r3
runstep $CUR colmap $WORK/c1 || fail "colmap: current build exited with an error"
compare_poses() { $CUR compare-poses $1/colmap/model $2/colmap/model 2>/dev/null | head -1 }
posmed() { echo $1 | sed -E 's/.*position median ([0-9.]+)%.*/\1/' }
posmax() { echo $1 | sed -E 's/.*position median [0-9.]+% max ([0-9.]+)%.*/\1/' }
rotmed() { echo $1 | sed -E 's/.*rotation median ([0-9.]+)°.*/\1/' }
rotmax() { echo $1 | sed -E 's/.*rotation median [0-9.]+° max ([0-9.]+)°.*/\1/' }
images() { echo $1 | sed -E 's/^poses: ([0-9]+) common.*/\1/' }
worst() { /usr/bin/python3 -c "import sys;print(max(float(x) for x in sys.argv[1:]))" $@ }
noise=( "$(compare_poses $WORK/r1 $WORK/r2)" "$(compare_poses $WORK/r1 $WORK/r3)" "$(compare_poses $WORK/r2 $WORK/r3)" )
cur=( "$(compare_poses $WORK/r1 $WORK/c1)" "$(compare_poses $WORK/r2 $WORK/c1)" "$(compare_poses $WORK/r3 $WORK/c1)" )
for l in $noise; do echo "   reference vs reference: $l"; done; for l in $cur; do echo "   reference vs current:   $l"; done
within() {   # $1 = label, $2 = noise, $3 = current, $4 = allowed factor
  /usr/bin/python3 -c "import sys;n,c,f=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]);sys.exit(0 if c<=f*n+1e-6 else 1)" $2 $3 $4 \
    && echo "ok: $1 $3 (reference noise $2, allowed ×$4)" || fail "$1 $3 exceeds $4 × reference noise $2"
}
within "colmap median position %" $(worst $(for l in $noise; do posmed "$l"; done)) $(worst $(for l in $cur; do posmed "$l"; done)) 1.5
within "colmap median rotation °" $(worst $(for l in $noise; do rotmed "$l"; done)) $(worst $(for l in $cur; do rotmed "$l"; done)) 1.5
within "colmap max position %" $(worst $(for l in $noise; do posmax "$l"; done)) $(worst $(for l in $cur; do posmax "$l"; done)) 2
within "colmap max rotation °" $(worst $(for l in $noise; do rotmax "$l"; done)) $(worst $(for l in $cur; do rotmax "$l"; done)) 2
counts=$(for l in $noise $cur; do images "$l"; done | sort -u)
[[ $(echo $counts | wc -w) -eq 1 ]] && echo "ok: colmap registered $counts images in every run" || fail "colmap registered different numbers of images: $counts"
runstep $REFBIN depth-cons $WORK/r1; runstep $REFBIN depth-cons $WORK/r2; runstep $CUR depth-cons $WORK/c1 || fail "depth-cons: current build exited with an error"
noise=$($CUR compare-depth $WORK/r1/session/depth/da3c $WORK/r2/session/depth/da3c 2>/dev/null | head -1)
cur=$($CUR compare-depth $WORK/r1/session/depth/da3c $WORK/c1/session/depth/da3c 2>/dev/null | head -1)
echo "   reference vs reference: $noise"; echo "   reference vs current:   $cur"
meandiff() { echo $1 | sed -E 's/.*mean \|diff\| ([0-9.]+) mm.*/\1/' }
within "depth-cons mean |diff| mm" $(meandiff "$noise") $(meandiff "$cur") 1.5

# 3. training
if (( TRAIN )); then
  echo "== training (reference ×2, current ×2)"
  typeset -a refL refS curL curS
  for spec in ref:$REFBIN ref:$REFBIN cur:$CUR cur:$CUR; do
    kind=${spec%%:*} bin=${spec#*:}
    runstep $bin train $WORK/t; line=$(grep "progress: step" $WORK/t.log | tail -1)
    L=$(echo $line | grep -oE "L1 [0-9.]+" | grep -oE "[0-9.]+$"); Sv=$(echo $line | grep -oE "SSIM [0-9.]+" | grep -oE "[0-9.]+$")
    echo "   $kind: $(echo $line | grep -oE 'gaussians [0-9]+, L1 [0-9.]+, SSIM [0-9.]+')"
    if [[ $kind == ref ]]; then refL+=$L; refS+=$Sv; else curL+=$L; curS+=$Sv; fi
  done
  /usr/bin/python3 - ${refL[@]} ${refS[@]} ${curL[@]} ${curS[@]} <<'EOF' && echo "ok: training within the reference's spread" || fail "training metrics outside the reference's spread"
import sys
rL, rS, cL, cS = [float(x) for x in sys.argv[1:3]], [float(x) for x in sys.argv[3:5]], [float(x) for x in sys.argv[5:7]], [float(x) for x in sys.argv[7:9]]
okL = all(min(rL) - max(0.0003, max(rL) - min(rL)) <= x <= max(rL) + max(0.0003, max(rL) - min(rL)) for x in cL)
okS = all(min(rS) - max(0.002, max(rS) - min(rS)) <= x <= max(rS) + max(0.002, max(rS) - min(rS)) for x in cS)
sys.exit(0 if okL and okS else 1)
EOF
fi

rm -rf $WORK/r $WORK/c $WORK/r1 $WORK/r2 $WORK/r3 $WORK/c1 $WORK/t
(( FAILED )) && { echo "== REGRESSION TEST FAILED"; exit 1 } || echo "== REGRESSION TEST PASSED"
