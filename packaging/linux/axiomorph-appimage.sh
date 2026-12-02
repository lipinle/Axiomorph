#!/usr/bin/env bash
# Independent Linux preview packaging; never publish or download tooling.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../env.sh"
: "${APPIMAGETOOL:?Set APPIMAGETOOL to a trusted local executable}"
: "${APPIMAGE_RUNTIME:?Set APPIMAGE_RUNTIME to a trusted local runtime}"
[[ "$APPIMAGE_RUNTIME" == /* && -f "$APPIMAGE_RUNTIME" && -r "$APPIMAGE_RUNTIME" ]] || { echo "AppImage runtime must be a trusted absolute file path" >&2; exit 2; }
[[ "$APPIMAGETOOL" == /* && -f "$APPIMAGETOOL" && -x "$APPIMAGETOOL" ]] || { echo "appimagetool must be an absolute path to a trusted executable" >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "Linux x86_64 preview only" >&2; exit 2; }
[[ -z "${GRIDCRAFT_BUILD_CHANNEL:-}" || "$GRIDCRAFT_BUILD_CHANNEL" == stable ]] || { echo "Nightly build not supported" >&2; exit 2; }
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-][A-Za-z0-9.]+)?$ ]] || { echo "Invalid version" >&2; exit 2; }
[[ "$VERSION" != *nightly* && "$VERSION" == "$(workspace_version)" ]] || { echo "Package version must match the compiled stable workspace version" >&2; exit 2; }
[[ "$CARGO_TARGET_DIR" == /* && "$DIST" == /* ]] || { echo "Use absolute build and output paths" >&2; exit 2; }
[[ -z "${CARGO_BUILD_TARGET:-}" ]] || { echo "Cross compilation is not supported by this preview packager" >&2; exit 2; }
out="$DIST/Axiomorph-$VERSION-linux-x86_64.AppImage"
[[ ! -e "$out" && ! -L "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 1; }
(cd "$ROOT" && cargo build --locked --release -p gridcraft --bin gridcraft)
tmp="$(mktemp -d "$DIST/.axiomorph-package.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
stage="$tmp/Axiomorph.AppDir"
id=io.github.lipinle.axiomorph
install -Dm755 "$CARGO_TARGET_DIR/release/gridcraft" "$stage/usr/bin/axiomorph"
install -Dm644 "$HERE/$id.desktop" "$stage/$id.desktop"
install -Dm644 "$ROOT/assets/app-icon/axiomorph.png" "$stage/$id.png"
install -Dm644 "$HERE/$id.svg" "$stage/usr/share/icons/hicolor/scalable/apps/$id.svg"
install -Dm644 "$ROOT/assets/app-icon/axiomorph.png" "$stage/usr/share/icons/hicolor/128x128/apps/$id.png"
install -Dm644 "$HERE/$id.desktop" "$stage/usr/share/applications/$id.desktop"
ln -s "$id.png" "$stage/.DirIcon"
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
[[ "$("$stage/usr/bin/axiomorph" --version)" == "Axiomorph $VERSION" ]] || { echo "Incorrect runtime identity" >&2; exit 1; }
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" --no-appstream --runtime-file "$APPIMAGE_RUNTIME" "$stage" "$tmp/Axiomorph.AppImage"
[[ -s "$tmp/Axiomorph.AppImage" ]] || { echo "Missing AppImage" >&2; exit 1; }
chmod 755 "$tmp/Axiomorph.AppImage"
# Extract without FUSE, then verify the actual packaged launcher and identity.
(cd "$tmp" && ./Axiomorph.AppImage --appimage-extract >/dev/null)
[[ "$("$tmp/squashfs-root/AppRun" --version)" == "Axiomorph $VERSION" ]] || { echo "Packaged launcher smoke test failed" >&2; exit 1; }
ln -T -- "$tmp/Axiomorph.AppImage" "$out"
printf '%s  %s\n' "$(sha256 "$out")" "$(basename "$out")"
