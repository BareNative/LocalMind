#!/usr/bin/env bash
# Runs the Vulkan scenarios on lavapipe, the software rasteriser of Mesa, four at a time: no GPU is needed. Each one must pass (a
# skipped scenario exits with 4, a failure here) and print the lines that show it ran on lavapipe.
# Usage: test-lavapipe.sh <localmind_tests>
set -uo pipefail

tests="$1"
logs="$(mktemp -d)"
trap 'rm -rf "$logs"' EXIT
export VK_DRIVER_FILES="${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/lvp_icd.json}"
export LOCALMIND_TEST_SOFTWARE_GPU=1
export LOCALMIND_LATE_PIPELINES=1   # as under CTest (docs/adr/0185)
count=0

check() {   # check <log> <title> [<pattern its output must have>...]
  local log="$1" title="$2" pattern code=0
  shift 2
  "$tests" --exact "$title" > "$log" 2>&1 || { code=$?; echo "exit code $code" >> "$log"; }
  for pattern in "$@"; do
    grep -q "$pattern" "$log" || { echo "no line matches: $pattern" >> "$log"; code=1; }
  done
  [ "$code" -eq 0 ] || touch "$log.failed"
}

scenario() {   # scenario <title> [<pattern>...]: starts it once fewer than four are running
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 0.1; done
  count=$((count + 1))
  local log
  log="$logs/$(printf '%02d' "$count")"
  echo "== $1" > "$log.title"
  check "$log" "$@" &
}

# The longest first, so that none is left alone at the end.
scenario "The products are those of the CPU whatever the rows a workgroup computes" "^GPU steps on llvmpipe"
scenario "A GPU that computes the experts its cache lacks gives the same tokens whatever the size of the cache" "^GPU .* on llvmpipe"
scenario "Experts that threads copy while a GPU computes give the tokens of those it reads itself" "llvmpipe.*LOCALMIND_COURIER=1, threads copy the experts"
scenario "A GPU that computes every expert of a prompt gives the same bits whatever the chunks and the cache" "^GPU .* on llvmpipe"
scenario "A GPU gives the tokens it judges together the logits each has alone" "^GPU .* on llvmpipe"
scenario "A GPU holds several conversations, and each gets the bits it gets alone" "^GPU .* on llvmpipe" "llvmpipe.*: 200 positions"
scenario "A GPU computes the tokens of several conversations in one pass, with the bits each has alone" "llvmpipe.*: [1-9][0-9]* passes of several conversations, [1-9]"
scenario "A GPU answers several requests together, and each gets the answer it gets alone" "llvmpipe.*: 7 requests served, [1-9]"
scenario "The mixers on the GPU read tokens as the CPU engine does" "^GPU programs on llvmpipe"
scenario "The engine reading experts through the arena computes what the mapped one does"
scenario "A GPU program recorded before its token is known gives the same tokens" "^GPU .* on llvmpipe"
scenario "The products of a prompt on a GPU give a token the same bits in any chunk" "^GPU .* on llvmpipe"
scenario "What follows a prompt read on a GPU does not depend on how the prompt was cut" "^GPU .* on llvmpipe"
scenario "The GPU engine against the CPU on a synthetic checkpoint" "^GPU engine on llvmpipe"
scenario "Vulkan products against the CPU" "^GPU product on llvmpipe" "^GPU experts: " "^GPU integer experts: "
scenario "The integer experts give the same outputs token by token, in chunks and through the arena" "^integer experts on llvmpipe"
scenario "A dense model split between the device and the CPU computes what the CPU computes" "^GPU dense on llvmpipe"
scenario "Routed experts in one GPU program compute what the CPU computes" "^GPU steps on llvmpipe"
scenario "Experts grouped by token in a GPU program give each token the bits it has alone" "^GPU steps on llvmpipe"
scenario "A sparse attention in GPU programs computes what the CPU computes" "^GPU steps on llvmpipe"
scenario "A GPU selects among the positions of a long conversation as the CPU does" "^GPU steps on llvmpipe"
scenario "The tokens of a prompt that share the keys of a position score it as each does alone" "^GPU steps on llvmpipe"
scenario "A GPU device says how much working memory it takes" "^GPU steps on llvmpipe"
scenario "A GPU keeps as many positions of the attention as its memory affords" "^GPU positions on llvmpipe"
scenario "A feed-forward sublayer in one GPU program computes what the CPU computes" "^GPU steps on llvmpipe"
scenario "The activation in a GPU program gives the bits of the CPU for every BF16 value" "^GPU steps on llvmpipe"
scenario "A GPU lists the values near the largest one, or tells that they are too many" "^GPU steps on llvmpipe"
scenario "A GPU program rounds to FP8 as the CPU does whatever the size of the blocks" "^GPU steps on llvmpipe"
scenario "A GDP mixer in one GPU program computes what the CPU computes" "^GPU steps on llvmpipe"
scenario "The steps of a GPU program see what the steps before them wrote" "^GPU steps on llvmpipe"
scenario "A GPU device refuses what a binding or a 32-bit address cannot hold" "^GPU steps on llvmpipe"
scenario "A matrix larger than a binding gives the products of the CPU in runs of rows" "^GPU steps on llvmpipe"
scenario "Programs submitted without waiting give their downloads when their ticket is waited for" "^GPU steps on llvmpipe"
scenario "A GPU program prepared while another one runs gives what it gives when submitted at once" "^GPU steps on llvmpipe"
scenario "The products of several tokens are the same when a matrix larger than a binding is held in runs of rows" "^GPU steps on llvmpipe"
# lavapipe must have taken the tiles, not a product per token.
scenario "The products of several tokens in one GPU step are those of the CPU for each token" "^GPU steps on llvmpipe" "^GPU tiles on llvmpipe"
scenario "An adapter has all its pipelines once open, unless asked to make each at its first use" "^GPU steps on llvmpipe"
scenario "A device copies what the host wrote in the memory it imports or allocates for it" "^host import on llvmpipe"
scenario "A prompt that leaves a conversation midway goes on from the last state kept before"
wait

for title in "$logs"/*.title; do cat "$title" "${title%.title}"; done
failed=0
for mark in "$logs"/*.failed; do
  [ -e "$mark" ] || continue
  failed=$((failed + 1))
  echo "FAILED $(cat "${mark%.failed}.title")"
done
echo "$count scenarios on lavapipe, $failed failed"
[ "$failed" -eq 0 ]
