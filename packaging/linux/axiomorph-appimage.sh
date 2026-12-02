#!/usr/bin/env bash
# Independent Linux preview packaging; never publish or download tooling.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../env.sh"
: "${APPIMAGETOOL:?Set APPIMAGETOOL to a trusted local executable}"
[[ -x "$APPIMAGETOOL" ]] || { echo "appimagetool is not executable" >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "Linux x86_64 preview only" >&2; exit 2; }
[[ -z "${GRIDCRAFT_BUILD_CHANNEL:-}" || "$GRIDCRAFT_BUILD_CHANNEL" == stable ]] || { echo "Nightly build not supported" >&2; exit 2; }
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-][A-Za-z0-9.]+)?$ ]] || { echo "Invalid version" >&2; exit 2; }
[[ "$VERSION" != *nightly* ]] || { echo "Nightly version not supported" >&2; exit 2; }
(cd "$ROOT" && cargo build --locked --release -p gridcraft)
tmp="$(mktemp -d "$DIST/.axiomorph-package.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
stage="$tmp/Axiomorph.AppDir"
id=io.github.lipinle.axiomorph
install -Dm755 "$CARGO_TARGET_DIR/release/gridcraft" "$stage/usr/bin/axiomorph"
install -Dm644 "$HERE/$id.desktop" "$stage/$id.desktop"
install -Dm644 "$HERE/$id.svg" "$stage/$id.svg"
ln -s "$id.svg" "$stage/.DirIcon"
mkdir -p "$stage/usr/share/doc/axiomorph"
copy_docs "$stage/usr/share/doc/axiomorph"
cat >"$stage/AppRun" <<'LAUNCHER'
#!/bin/sh
set -eu
here="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec "$here/usr/bin/axiomorph" "$@"
LAUNCHER
chmod 755 "$stage/AppRun"
if command -v desktop-file-validate >/dev/null; then desktop-file-validate "$stage/$id.desktop"; fi
[[ "$("$stage/usr/bin/axiomorph" --version)" == Axiomorph\ * ]] || { echo "Incorrect runtime identity" >&2; exit 1; }
out="$DIST/Axiomorph-$VERSION-linux-x86_64.AppImage"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 1; }
ARCH=x86_64 "$APPIMAGETOOL" "$stage" "$tmp/Axiomorph.AppImage"
[[ -s "$tmp/Axiomorph.AppImage" ]] || { echo "Missing AppImage" >&2; exit 1; }
chmod 755 "$tmp/Axiomorph.AppImage"
ln -- "$tmp/Axiomorph.AppImage" "$out"
printf '%s  %s\n' "$(sha256 "$out")" "$(basename "$out")"
