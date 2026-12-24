#!/usr/bin/env bash
# Build the npm package into pkg/: a Node.js build (CommonJS, node/) and a
# web build (ES module, web/, for browsers and bundlers), from one release
# build of the WebAssembly module. Needs the wasm32-unknown-unknown target
# and wasm-bindgen-cli at the version pinned in Cargo.toml.
set -euo pipefail
cd "$(dirname "$0")"
TARGET_DIR="${CARGO_TARGET_DIR:-target}"
cargo build --release --target wasm32-unknown-unknown
WASM="$TARGET_DIR/wasm32-unknown-unknown/release/oxidane_js.wasm"
rm -rf pkg
wasm-bindgen --target nodejs --out-dir pkg/node --out-name oxidane "$WASM"
wasm-bindgen --target web --out-dir pkg/web --out-name oxidane "$WASM"
# The web build is ES modules; tell Node so when it loads them directly.
echo '{ "type": "module" }' > pkg/web/package.json
# The former name of MolecularGeometry, deprecated, is the same class.
echo 'exports.Molecule3D = exports.MolecularGeometry;' >> pkg/node/oxidane.js
echo 'export { MolecularGeometry as Molecule3D };' >> pkg/web/oxidane.js
for types in pkg/node/oxidane.d.ts pkg/web/oxidane.d.ts; do
  printf '%s\n' '/** @deprecated Renamed to MolecularGeometry. */' \
    'export { MolecularGeometry as Molecule3D };' >> "$types"
done
cp package.json README.md pkg/
cp ../../LICENSE ../../THIRD_PARTY.md pkg/
du -sh pkg/node/oxidane_bg.wasm
