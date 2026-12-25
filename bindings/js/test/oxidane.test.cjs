// Run with `node --test test/` against the Node.js build in ../pkg.
const test = require('node:test');
const assert = require('node:assert');
const ox = require('../pkg/node/oxidane.js');

test('canonical SMILES do not depend on the writing', () => {
  assert.strictEqual(new ox.Molecule('OCC').toCanonicalSmiles(), new ox.Molecule('C(O)C').toCanonicalSmiles());
  assert.strictEqual(ox.canonicalSmiles('c1ccccc1O'), ox.canonicalSmiles('Oc1ccccc1'));
});

test('tautomers share a key, normalized tautomers are one structure', () => {
  const a = new ox.Molecule('Oc1ccccn1'), b = new ox.Molecule('O=c1[nH]cccc1');
  assert.strictEqual(a.tautomerKey(), b.tautomerKey());
  assert.strictEqual(a.normalizedTautomer().toCanonicalSmiles(), b.normalizedTautomer().toCanonicalSmiles());
});

test('InChI and MOL blocks read', () => {
  assert.strictEqual(ox.Molecule.fromInchi('InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3').toCanonicalSmiles(), 'OCC');
  const block = 'ethanol\n\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n' +
    '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n' +
    '    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n' +
    '    2.5981    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n' +
    '  1  2  1  0\n  2  3  1  0\nM  END\n';
  assert.strictEqual(ox.Molecule.fromMolblock(block).toCanonicalSmiles(), 'OCC');
});

test('parent compound strips the counterion', () => {
  assert.strictEqual(new ox.Molecule('CC(=O)[O-].[Na+]').parent().toCanonicalSmiles(), new ox.Molecule('CC(=O)O').toCanonicalSmiles());
});

test('formula, masses and descriptors', () => {
  const m = new ox.Molecule('CC(=O)Nc1ccc(O)cc1');
  assert.strictEqual(m.molecularFormula(), 'C8H9NO2');
  assert.ok(Math.abs(m.monoisotopicMass() - 151.063329) < 1e-5);
  assert.strictEqual(m.numHDonors(), 2);
  assert.strictEqual(m.ringCount(), 1);
  assert.ok(Math.abs(m.tpsa() - 49.33) < 0.01);
});

test('fingerprints and similarity', () => {
  const fp = new ox.Molecule('CCO').morganFingerprint();
  assert.strictEqual(fp.length, 256);
  assert.strictEqual(ox.tanimoto(fp, new ox.Molecule('OCC').morganFingerprint()), 1);
  assert.strictEqual(new ox.Molecule('c1ccccc1').maccsKeys().length, 21);
});

test('substructure search', () => {
  const m = new ox.Molecule('CC(=O)Nc1ccc(O)cc1');
  assert.ok(m.contains('c[OH]'));
  assert.ok(!new ox.Molecule('CCO').contains('c[OH]'));
  assert.deepStrictEqual(m.findMatches('[CX3](=O)[NX3]').map((a) => Array.from(a)), [[1, 2, 3]]);
});

test('depiction', () => {
  assert.ok(new ox.Molecule('c1ccccc1O').toSvg().startsWith('<svg'));
});

test('conformers and force fields', () => {
  const m = new ox.Molecule('CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O');
  const c = m.embed(1);
  assert.strictEqual(c.numAtoms(), 33);
  assert.strictEqual(c.coordinates().length, 99);
  assert.strictEqual(c.forceField(), 'MMFF94');
  const before = c.energy();
  assert.ok(c.minimize() <= before + 1e-6);
  assert.strictEqual(m.conformers(4, 7).length, 4);
  assert.strictEqual(c.toCanonicalSmiles(), m.toCanonicalSmiles());
});

test('XYZ and SDF read, with bond orders from the geometry', () => {
  const xyz = '3\ncarbon dioxide\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n';
  assert.strictEqual(ox.MolecularGeometry.fromXyz(xyz)[0].toCanonicalSmiles(), 'O=C=O');
  const ion = '4\n\nN 0 0 0.37\nH 0 0.94 0\nH 0.81 -0.47 0\nH -0.81 -0.47 0\n';
  assert.strictEqual(ox.MolecularGeometry.fromXyz(ion, 1)[0].toCanonicalSmiles(), '[NH3+]');
  const c = new ox.Molecule('CCO').embed(3);
  assert.strictEqual(ox.MolecularGeometry.fromSdf(c.toMolblock('ethanol'))[0].toCanonicalSmiles(), 'OCC');
});

test('the former name Molecule3D is the same class', () => {
  assert.strictEqual(ox.Molecule3D, ox.MolecularGeometry);
  const xyz = '3\ncarbon dioxide\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n';
  assert.ok(ox.Molecule3D.fromXyz(xyz)[0] instanceof ox.MolecularGeometry);
  const c = new ox.Molecule('CCO').embed(3);
  assert.strictEqual(ox.Molecule3D.fromSdf(c.toMolblock('ethanol'))[0].toCanonicalSmiles(), 'OCC');
});

test('bad input raises an exception', () => {
  assert.throws(() => new ox.Molecule('C1CC'));
  assert.throws(() => new ox.Molecule('C').contains('[C'));
});
