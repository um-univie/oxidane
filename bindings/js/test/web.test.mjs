// The web build (ES module), loaded in Node from the module's bytes.
import test from 'node:test';
import assert from 'node:assert';
import { readFileSync } from 'node:fs';
import { initSync, Molecule, MolecularGeometry, canonicalSmiles } from '../pkg/web/oxidane.js';

initSync({ module: readFileSync(new URL('../pkg/web/oxidane_bg.wasm', import.meta.url)) });

test('the web build reads, canonicalizes and embeds', () => {
  assert.strictEqual(canonicalSmiles('C(O)C'), 'OCC');
  assert.strictEqual(new Molecule('Oc1ccccn1').tautomerKey(), new Molecule('O=c1[nH]cccc1').tautomerKey());
  const conformer = new Molecule('CCO').embed(1);
  assert.strictEqual(conformer.numAtoms(), 9);
  assert.strictEqual(MolecularGeometry.fromXyz(conformer.toXyz())[0].toCanonicalSmiles(), 'OCC');
});
