#!/usr/bin/env bash
# replay.sh <branch> <file> <section heading>: rebuild a docs-only branch on current faster.
#
# faster moves fast. A docs PR does not conflict because someone edited your section -- it conflicts
# because the prose NEXT to it was rewritten, and because your branch carries several commits
# revising each other. Rebasing then asks you to resolve lines that no longer exist upstream.
#
# Replaying is both quicker and safer: take the section's final form from the branch, append it to
# the current file, and refuse if that produced a single deletion.
#
#   dev/tools/replay.sh homie/my-note dev/af3.md '## What I measured (2027-01-01)'
#
# Prints "+N/-0 ... ready" and leaves the result staged on a scratch branch _replay, for you to
# commit and force-push onto the original branch name. It does not commit or push: the message is
# yours to write, and a tool that pushes on your behalf is one you cannot check first.
#
# Exit 0 ready, 1 refused or not found, 2 already upstream.
#
# The deletion check is the point. A four-line correction of mine emptied a 298 KB file and was
# published, because I wrote it with a shell redirect into the file I was reading from and never
# looked at the result. git diff would have said +0/-3,547 in one line.
set -u
[ $# -eq 3 ] || { echo "usage: $0 <branch> <file> <section heading>"; exit 1; }
br=$1; f=$2; head=$3
root=$(git rev-parse --show-toplevel) || exit 1
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

git fetch -q origin || exit 1
git show "origin/$br:$f" > "$tmp/all.md" 2>/dev/null || { echo "$br: cannot read $f"; exit 1; }

# the section, stopping at the next heading of the same level rather than running to end of file
awk -v h="$head" 'index($0,h)==1{f=1;print;next} f&&/^## /{exit} f' "$tmp/all.md" > "$tmp/sec.md"
n=$(wc -l < "$tmp/sec.md")
[ "$n" -lt 3 ] && { echo "$br: section not found: $head"; exit 1; }

git checkout -q -- . 2>/dev/null
git checkout -q -B _replay origin/faster || exit 1

if grep -qF "$head" "$root/$f"; then
  echo "$br: already upstream, nothing to replay"; exit 2
fi

printf '\n' >> "$root/$f"
cat "$tmp/sec.md" >> "$root/$f"

del=$(git diff -- "$f" | grep -c '^-[^-]')
if [ "$del" -ne 0 ]; then
  echo "$br: REFUSING -- $del deletion(s); a replay must be additions only"
  git checkout -q -- "$f"; exit 1
fi

add=$(git diff --numstat -- "$f" | awk '{print $1}')
git add -- "$f" || { echo "$br: could not stage $f"; exit 1; }
staged=$(git diff --cached --numstat -- "$f" | awk '{print $1}')
[ "${staged:-0}" = "$add" ] || { echo "$br: staged ${staged:-0} lines, expected $add"; exit 1; }
echo "$br: +$add/-0 ($n lines) staged on _replay -- commit, then:"
echo "  git commit -m '<message>'"
echo "  git log -1 --format=%s                          # the commit EXISTS before you push"
echo "  git push --force-with-lease origin _replay:$br"
echo "  git merge-base --is-ancestor origin/$br HEAD   # your last push is an ancestor"
