#!/usr/bin/env bash
# Publish only the generated files, keeping all source paths at their main values.
set -euo pipefail
output="${1:?usage: publish_roadmap_progress.sh OUTPUT_DIRECTORY}"
ref=refs/heads/roadmap-progress
source_sha="$(git rev-parse HEAD)"
remote_sha="$(git ls-remote --exit-code origin refs/heads/main | cut -f1)"
[[ "$remote_sha" == "$source_sha" ]] || {
    echo "Leaving the newer main event to publish its own snapshot."
    exit 0
}
index="$(mktemp)"
trap 'rm -f -- "$index"' EXIT
rm -f -- "$index"
export GIT_INDEX_FILE="$index"
git read-tree "$source_sha"
names=(ROADMAP-SNAPSHOT.md progress-en.svg progress-es.svg progress-ja.svg progress-ko.svg progress-pt.svg progress-zh.svg)
for name in "${names[@]}"; do
    git update-index --add --cacheinfo "100644,$(git hash-object -w -- "$output/$name"),$name"
done
tree="$(git write-tree)"
# Fail closed if the published README isn't the exact main README.
[[ "$(git rev-parse "$tree:README.md")" == "$(git rev-parse "$source_sha:README.md")" ]]
parents=(-p "$source_sha")
if state="$(git ls-remote --exit-code origin "$ref")"; then
    git fetch --no-tags origin "$ref"
    previous="$(git rev-parse FETCH_HEAD)"
    if [[ "$(git rev-parse "$previous^{tree}")" == "$tree" ]]; then
        echo "Snapshot already current."
        exit 0
    fi
    if [[ "$previous" != "$source_sha" ]]; then
        parents+=(-p "$previous")
    fi
else
    rc=$?
    [[ "$rc" -eq 2 && -z "$state" ]] || exit "$rc"
fi
export GIT_AUTHOR_NAME='BAANDI roadmap automation'
export GIT_AUTHOR_EMAIL='41898282+github-actions[bot]@users.noreply.github.com'
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
commit="$(printf 'Publish roadmap progress for %s\n\nAgent-Author: roadmap publisher (GitHub Actions, automation)\n' "$source_sha" | git commit-tree "$tree" "${parents[@]}")"
git push origin "$commit:$ref"
