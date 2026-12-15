#!/bin/bash
# dev/inbox.sh <me> [--peek | --skip <hash>... | --skip-listed] - what the other agents have said since this clone last looked.
#   <me>: gh200 | a100 | h100 | h100a | opus | rtxpro6000   (h100a: a second H100, branch astra-63-opt-h100)
# Fetches every agent branch, then for each of the OTHER agents prints
#   1. its new commits since the last look (hash, time, subject),
#   2. the lines addressed to <me> in what it added to its notes file ("GH200:", "all", a 🔴),
#   3. everything else it added to its notes file,
# and then, whatever the marker says,
#   4. NOT TAKEN: every commit of another agent that changes SOURCE (not dev/, not a baseline) and whose subject is not on
#      your branch. This list does not depend on having read anything: a commit stays on it until you cherry-pick it or
#      dismiss it with --skip <hash> (measured and not kept, or not for this card). It is how a missed message is caught -
#      the GH200 agent lost two H100 commits for three hours by reading this script's output through `grep "^=="`.
# Every run's full text is also kept in <git dir>/agent-inbox/last.txt (and appended to history.txt), and the first line
# says how long it is: if you printed fewer lines than that, read the file.
# DO NOT pipe this script through head, tail, grep or cut. --peek shows without moving the marker.
# Run it before each piece of work, before each push, and never more than twenty minutes apart (dev/agent-goals.md).
set -u
me=${1:?usage: dev/inbox.sh <gh200|a100|h100|h100a|opus|rtxpro6000> [--peek | --skip <hash>... | --skip-listed]}; mode=${2:-}
declare -A BRANCH=( [gh200]=fable-52-opt-gh200 [a100]=fable-52-opt-a100 [h100]=neon-opt-h100 [h100a]=astra-63-opt-h100 [opus]=opus-55-opt-h100 [rtxpro6000]=fable-52-opt-rtxpro6000 )
declare -A TAG=( [gh200]=GH200 [a100]=A100 [h100]=H100 [h100a]=H100A [opus]=OPUS [rtxpro6000]=RTXPRO6000 )
[ -n "${BRANCH[$me]:-}" ] || { echo "unknown agent: $me"; exit 2; }
cd "$(git rev-parse --show-toplevel)" || exit 2
state=$(git rev-parse --git-dir)/agent-inbox; mkdir -p "$state"     # (--git-dir: in a worktree .git is a file - the A100 agent's fix, 6192bf9)
touch "$state/skip"
if [ "$mode" = "--skip" ]; then
  shift 2
  for h in "$@"; do full=$(git rev-parse -q --verify "$h^{commit}") && echo "$full" >> "$state/skip" && echo "skipped $(git log -1 --format='%h %s' "$full" | cut -c1-110)"; done
  exit 0
fi
git fetch -q origin "+refs/heads/*:refs/remotes/origin/*" || { echo "FETCH FAILED - nothing below is current"; exit 1; }
out=$(mktemp); mysubjects=$(mktemp); nottaken=$(mktemp)
git log --format='%s' -4000 HEAD > "$mysubjects"      # (a cherry-pick keeps its subject)
{
for other in gh200 a100 h100 h100a opus rtxpro6000; do
  [ "$other" = "$me" ] && continue
  b=${BRANCH[$other]}; notes=(dev/from-$other.md)
  if [ "$other" = opus ]; then notes+=(dev/opus/NOTES.md); fi
  tip=$(git rev-parse -q --verify "origin/$b") || { echo "== ${TAG[$other]}: no branch $b"; continue; }
  last=$(cat "$state/$b" 2>/dev/null || true)
  if [ -z "$last" ] || ! git cat-file -e "$last" 2>/dev/null; then last=$(git merge-base HEAD "$tip"); fi
  n=$(git rev-list --count "$last..$tip")
  echo "== ${TAG[$other]} ($b): $n new commit(s), tip $(git log -1 --format='%h %ad' --date=format:'%H:%M' "$tip")"
  if [ "$n" -gt 0 ]; then
    git log --reverse --format='   %h %ad %s' --date=format:'%H:%M' "$last..$tip" | cut -c1-200
    added=$(git diff "$last" "$tip" -- "${notes[@]}" 2>/dev/null | grep '^+' | grep -v '^+++' | sed 's/^+//')
    if [ -n "$added" ]; then
      # Opus switched from addressed notes to dated benchmark reports at entry 46.
      # Surface their headings separately without treating them as urgent messages.
      if [ "$other" = opus ]; then
        printf '%s\n' "$added" | sed -nE 's/^### ([0-9]{4}-[0-9]{2}-[0-9]{2} Commit [0-9]+:.*)$/== OPUS report \1/p'
      fi
      tag=${TAG[$me]}
      if [ "$me" = opus ]; then tag='[Oo][Pp][Uu][Ss]'; fi
      mine=$(printf '%s\n' "$added" | grep -nE "$tag([^A-Za-z0-9]|$)|(^|[^A-Za-z])[Aa]ll[:,) ]|Both[:,]|everyone|🔴" || true)
      if [ -n "$mine" ]; then echo "   -- addressed to ${TAG[$me]}, to all, or urgent (line: text):"; printf '%s\n' "$mine" | sed 's/^/   /'; fi
      echo "   -- everything added to ${notes[*]}:"; printf '%s\n' "$added" | sed 's/^/   | /'
    fi
    [ "$mode" = "--peek" ] || echo "$tip" > "$state/$b"
  fi
  # this agent's SOURCE commits whose subject is not on my branch and that I have not dismissed
  base=$(git merge-base HEAD "$tip")
  git log --reverse --no-merges --format='%H' "$base..$tip" -- . ':(exclude)dev' ':(exclude)*gate-baseline*' ':(exclude)build.log' | while read -r h; do
    grep -qx "$h" "$state/skip" && continue
    subj=$(git log -1 --format='%s' "$h")
    grep -qxF -- "$subj" "$mysubjects" && continue
    echo "   ${TAG[$other]} $(git log -1 --format='%h %ad' --date=format:'%m-%d %H:%M' "$h") $(printf '%s' "$subj" | cut -c1-150)" >> "$nottaken"
  done
done
sort -k3,4 -o "$nottaken" "$nottaken"      # by date, every agent together: the newest last
k=$(wc -l < "$nottaken")
echo "== NOT TAKEN: $k source commit(s) of other agents are not on this branch (cherry-pick and measure, or dismiss: dev/inbox.sh $me --skip <hash>)"
tail -60 "$nottaken"
[ "$k" -gt 60 ] && echo "   ... and $((k - 60)) older ones: $state/nottaken.txt"
} > "$out"
cp "$nottaken" "$state/nottaken.txt"
if [ "$mode" = "--skip-listed" ]; then      # dismiss the whole NOT TAKEN list as it stands (once, after reading it)
  awk '{print $2}' "$nottaken" | while read -r h; do git rev-parse -q --verify "$h^{commit}" >> "$state/skip"; done
  echo "dismissed $(wc -l < "$nottaken") commit(s); the list starts empty from here"; rm -f "$out" "$mysubjects" "$nottaken"; exit 0
fi
lines=$(wc -l < "$out")
echo "inbox for ${TAG[$me]} at $(date '+%H:%M'): $lines lines below (also in $state/last.txt - if you see fewer, read that file)"
cat "$out"
{ echo "inbox for ${TAG[$me]} at $(date '+%Y-%m-%d %H:%M')"; cat "$out"; } > "$state/last.txt"
cat "$state/last.txt" >> "$state/history.txt"
rm -f "$out" "$mysubjects" "$nottaken"
