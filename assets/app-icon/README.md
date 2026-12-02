# Axiomorph application artwork

The independent [canonical SVG](../../packaging/linux/io.github.lipinle.axiomorph.svg) and existing runtime `axiomorph.png` define the Linux preview identity. All legacy compatibility icons now use its geometric Axiomorph logo; Nightly only deepens the tile background. The old filenames and hicolor app ID are retained for build compatibility, not for independent release identity. ICO frames are 16–256 px, ICNS 16–1024 px, hicolor 16–512 px. Original license notices and [historical attribution](../../docs/removed-artwork-attribution.md) are retained.

Regenerate the compatibility assets with `packaging/icons.sh` (resvg or headless Chrome), then `python3 packaging/nightly-icons.py --check`. The first migrated binary assets were rendered individually by a one-time supersampled SVG-subset renderer; standard vector renderers may produce different antialiasing and hashes. Non-Linux packaging identity and actual platform rendering are not certified.
