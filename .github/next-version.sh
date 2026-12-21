#!/bin/sh
# Print the next version, counted from the newest v* tag, in the form GitHub Actions reads.
set -eu
last=$(git tag --list 'v[0-9]*.[0-9]*.[0-9]*' --sort=-version:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -n 1 || true)
if [ -z "$last" ]; then
  major=0 minor=1 patch=0
else
  IFS=. read -r major minor patch <<EOF
${last#v}
EOF
  case "$1" in
    major) major=$((major + 1)) minor=0 patch=0 ;;
    minor) minor=$((minor + 1)) patch=0 ;;
    patch) patch=$((patch + 1)) ;;
    *) echo "unknown bump: $1" >&2; exit 1 ;;
  esac
fi
echo "version=$major.$minor.$patch"
echo "minor=$major.$minor"
