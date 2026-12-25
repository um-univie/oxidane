use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::draw::{
    ItsAtomRole, ItsBondChange, ItsBondOrder, ItsGraph, ReactionDrawMode, ReactionDrawOptions,
    reaction_to_svg,
};
use oxidane::molecule::reaction::ReactionSmarts;
use oxidane::prelude::*;

fn mol(s: &str) -> MolecularGraph {
    MolecularGraph::from_smiles_single(s).unwrap()
}

#[test]
fn diels_alder_rule_scheme_and_its() {
    let rxn = ReactionSmarts::parse(
        "[C:1]=[C:2]-[C:3]=[C:4].[C:5]=[C:6]>>[C:1]1-[C:2]=[C:3]-[C:4]-[C:5]-[C:6]-1",
    )
    .unwrap();

    let its = rxn.to_its_graph();
    assert_eq!(its.atoms().len(), 6);
    assert_eq!(its.bonds().len(), 6);
    let formed = its
        .bonds()
        .iter()
        .filter(|b| matches!(b.change, ItsBondChange::Formed(_)))
        .count();
    let changed = its
        .bonds()
        .iter()
        .filter(|b| matches!(b.change, ItsBondChange::Changed { .. }))
        .count();
    assert_eq!(formed, 2);
    assert_eq!(changed, 4);

    let scheme_svg = rxn.to_svg();
    assert!(scheme_svg.starts_with("<svg"));
    assert!(scheme_svg.contains("data-reaction-mode=\"scheme\""));
    assert!(scheme_svg.contains("data-reaction-arrow=\"true\""));
    assert!(scheme_svg.contains(">+<"));
    assert!(!scheme_svg.contains("NaN") && !scheme_svg.contains("inf"));

    let its_svg = rxn.to_its_svg();
    assert!(its_svg.starts_with("<svg"));
    assert!(its_svg.contains("data-reaction-mode=\"its\""));
    assert_eq!(its_svg.matches("data-its-change=\"formed\"").count(), 2);
    assert_eq!(its_svg.matches("data-its-change=\"changed\"").count(), 4);
    assert!(its_svg.contains("data-its-legend=\"true\""));
    assert!(!its_svg.contains("NaN") && !its_svg.contains("inf"));
}

#[test]
fn dpo_enolization_keeps_transferring_hydrogen_visible() {
    let rxn =
        ReactionSmarts::parse_dpo("[C:1](-[H:4])-[C:2]=[O:3]>>[C:1]=[C:2]-[O:3]-[H:4]").unwrap();
    let its = rxn.to_its_graph();
    assert_eq!(its.atoms().len(), 4);
    assert!(its.atoms().iter().all(|a| a.keep_visible));
    assert_eq!(
        its.bonds()
            .iter()
            .filter(|b| matches!(b.change, ItsBondChange::Formed(_)))
            .count(),
        1
    );
    assert_eq!(
        its.bonds()
            .iter()
            .filter(|b| matches!(b.change, ItsBondChange::Broken(_)))
            .count(),
        1
    );
    assert_eq!(
        its.bonds()
            .iter()
            .filter(|b| matches!(b.change, ItsBondChange::Changed { .. }))
            .count(),
        2
    );

    let mut opts = ReactionDrawOptions::its();
    opts.show_bond_labels = true;
    opts.show_atom_maps = Some(true);
    let svg = rxn.to_its_svg_with_options(&opts);
    assert!(svg.contains("data-its-bond-labels=\"true\""));
    assert!(svg.contains("0→1"));
    assert!(svg.contains("1→0"));
    assert!(svg.contains("1→2"));
    assert!(svg.contains("2→1"));
    assert!(svg.contains(">H<"));
}

#[test]
fn concrete_applied_its_and_scheme() {
    let aldol =
        ReactionSmarts::parse("[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]>>[C:2](=[O:3])-[C:1]-[C:4]-[O:5]")
            .unwrap();
    let gly = mol("OCC=O");
    let hcho = mol("C=O");
    let graphs = aldol.apply_to_its(&[&gly, &hcho]);
    assert!(!graphs.is_empty());

    // Formed C-C bond and 2->1 carbonyl C=O change are both present.
    assert!(
        graphs[0]
            .bonds()
            .iter()
            .any(|b| matches!(b.change, ItsBondChange::Formed(_)))
    );
    assert!(graphs[0].bonds().iter().any(|b| matches!(
        b.change,
        ItsBondChange::Changed {
            from: ItsBondOrder::Known(BondOrder::Double),
            to: ItsBondOrder::Known(BondOrder::Single)
        }
    )));

    let scheme_svg = aldol.apply_to_svg(&[&gly, &hcho], &ReactionDrawOptions::scheme());
    assert!(scheme_svg.contains("data-reaction-mode=\"scheme\""));
    assert!(scheme_svg.contains("data-highlights=\"true\""));

    let its_svg = aldol.apply_to_svg(&[&gly, &hcho], &ReactionDrawOptions::its());
    assert!(its_svg.contains("data-reaction-mode=\"its\""));
    assert!(its_svg.contains("data-its-change=\"formed\""));
}

#[test]
fn charge_change_and_empty_sides() {
    let deprot = ReactionSmarts::parse("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]").unwrap();
    let its = deprot.to_its_graph();
    assert!(its.atoms().iter().any(|a| a.role == ItsAtomRole::Modified));
    let svg = deprot.to_its_svg();
    assert!(svg.contains("0→−"));

    let a = mol("CCO");
    let b = mol("CC=O");
    let empty_r = reaction_to_svg::<MolecularGraph>(&[], &[&b], &ReactionDrawOptions::scheme());
    assert!(empty_r.contains("∅"));
    let empty_p = reaction_to_svg::<MolecularGraph>(&[&a], &[], &ReactionDrawOptions::scheme());
    assert!(empty_p.contains("∅"));

    let mut mapped_r = mol("[C:1]-[O:2]");
    mapped_r.atom_classes = Some(vec![1, 2, 0, 0, 0, 0]);
    let mut mapped_p = mol("[C:1]=[O:2]");
    mapped_p.atom_classes = Some(vec![1, 2, 0, 0]);
    let mapped_its = ItsGraph::from_mapped_molecules(&[&mapped_r], &[&mapped_p]);
    let mut opts = ReactionDrawOptions::its();
    opts.mode = ReactionDrawMode::Its;
    let mapped_svg = mapped_its.to_svg_with_options(&opts);
    assert!(mapped_svg.contains("data-its-change=\"changed\""));
}

#[test]
fn visual_previews_render() {
    // The previews are written for inspection only when this names a directory.
    let out_dir = std::env::var_os("OXIDANE_PREVIEW_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &out_dir {
        std::fs::create_dir_all(dir).unwrap();
    }

    let write_svg = |name: &str, svg: String| {
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>"), "{name}");
        let Some(out_dir) = &out_dir else {
            return;
        };
        // Add white background so PNG conversion is crisp on dark/light viewers.
        let with_bg = svg.replacen(
            "</title>",
            "</title><rect width=\"100%\" height=\"100%\" fill=\"white\"/>",
            1,
        );
        std::fs::write(out_dir.join(format!("{name}.svg")), with_bg).unwrap();
    };

    // 1. Diels-Alder rule (Scheme + ITS + ITS with bond labels)
    let da = ReactionSmarts::parse(
        "[C:1]=[C:2]-[C:3]=[C:4].[C:5]=[C:6]>>[C:1]1-[C:2]=[C:3]-[C:4]-[C:5]-[C:6]-1",
    )
    .unwrap();
    let mut s_opts = ReactionDrawOptions::scheme();
    s_opts.title = Some("Diels-Alder (rule scheme)".into());
    write_svg("01_diels_alder_scheme", da.to_svg_with_options(&s_opts));

    let mut i_opts = ReactionDrawOptions::its();
    i_opts.title = Some("Diels-Alder (rule ITS)".into());
    i_opts.show_atom_maps = Some(true);
    i_opts.show_bond_labels = true;
    write_svg("02_diels_alder_its", da.to_its_svg_with_options(&i_opts));

    // 2. DPO Keto-Enol (explicit H transfer)
    let enol =
        ReactionSmarts::parse_dpo("[C:1](-[H:4])-[C:2]=[O:3]>>[C:1]=[C:2]-[O:3]-[H:4]").unwrap();
    let mut e_s = ReactionDrawOptions::scheme();
    e_s.title = Some("Keto-enol DPO (scheme)".into());
    write_svg("03_enol_dpo_scheme", enol.to_svg_with_options(&e_s));

    let mut e_i = ReactionDrawOptions::its();
    e_i.title = Some("Keto-enol DPO (ITS)".into());
    e_i.show_atom_maps = Some(true);
    write_svg("04_enol_dpo_its", enol.to_its_svg_with_options(&e_i));

    // 3. Concrete Aldol addition: glycolaldehyde + formaldehyde
    let aldol =
        ReactionSmarts::parse("[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]>>[C:2](=[O:3])-[C:1]-[C:4]-[O:5]")
            .unwrap();
    let gly = mol("OCC=O");
    let hcho = mol("C=O");
    let mut a_s = ReactionDrawOptions::scheme();
    a_s.title = Some("Aldol: glycolaldehyde + formaldehyde".into());
    write_svg(
        "05_aldol_concrete_scheme",
        aldol.apply_to_svg(&[&gly, &hcho], &a_s),
    );

    let mut a_i = ReactionDrawOptions::its();
    a_i.title = Some("Aldol ITS: glycolaldehyde + formaldehyde".into());
    a_i.show_bond_labels = true;
    write_svg(
        "06_aldol_concrete_its",
        aldol.apply_to_svg(&[&gly, &hcho], &a_i),
    );

    // 4. Concrete Amide coupling: benzoic acid + methylamine
    let amide =
        ReactionSmarts::parse("[C:1](=[O:2])[O;H1:3].[N;H2:4]>>[C:1](=[O:2])[N:4].[O:3]").unwrap();
    let acid = mol("c1ccccc1C(=O)O");
    let amine = mol("CN");
    let mut m_s = ReactionDrawOptions::scheme();
    m_s.title = Some("Amide coupling (scheme)".into());
    write_svg(
        "07_amide_concrete_scheme",
        amide.apply_to_svg(&[&acid, &amine], &m_s),
    );

    let mut m_i = ReactionDrawOptions::its();
    m_i.title = Some("Amide coupling (ITS)".into());
    write_svg(
        "08_amide_concrete_its",
        amide.apply_to_svg(&[&acid, &amine], &m_i),
    );

    // 5. Deprotonation (charge change)
    let deprot = ReactionSmarts::parse("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]").unwrap();
    let acetic = mol("CC(=O)O");
    let mut d_i = ReactionDrawOptions::its();
    d_i.title = Some("Acetic acid deprotonation (ITS)".into());
    write_svg(
        "09_deprot_concrete_its",
        deprot.apply_to_svg(&[&acetic], &d_i),
    );
}

/// The scheme of `molecule >> water`.
fn scheme(molecule: &MolecularGraph) -> String {
    reaction_to_svg(&[molecule], &[&mol("O")], &ReactionDrawOptions::scheme())
}

#[test]
fn schemes_tell_stereoisomers_apart() {
    for (one, other) in [
        ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),
        ("C/C=C/C", "C/C=C\\C"),
    ] {
        assert_ne!(scheme(&mol(one)), scheme(&mol(other)), "{one} and {other}");
        assert_eq!(scheme(&mol(one)), scheme(&mol(one)));
    }
}

#[test]
fn applied_schemes_keep_the_stereochemistry_of_spectators() {
    let oxidation = ReactionSmarts::parse("[CH2:1][OH:2]>>[C:1]=[O:2]").unwrap();
    let draw = |smiles| oxidation.apply_to_svg(&[&mol(smiles)], &ReactionDrawOptions::scheme());
    assert_ne!(draw("C[C@H](N)CO"), draw("C[C@@H](N)CO"));
}

/// Broken, formed and otherwise changed bonds of a mapped reaction.
fn changes(reactant: &str, product: &str) -> (usize, usize, usize) {
    let its = ItsGraph::from_mapped_molecules(&[&mol(reactant)], &[&mol(product)]);
    let count =
        |test: fn(&ItsBondChange) -> bool| its.bonds().iter().filter(|b| test(&b.change)).count();
    (
        count(|c| matches!(c, ItsBondChange::Broken(_))),
        count(|c| matches!(c, ItsBondChange::Formed(_))),
        count(|c| matches!(c, ItsBondChange::Changed { .. })),
    )
}

#[test]
fn hydrogens_of_mapped_atoms_change_only_by_their_number() {
    assert_eq!(changes("[CH3:1][CH3:2]", "[CH3:1][CH3:2]"), (0, 0, 0));
    assert_eq!(
        changes("[CH3:1][CH2:2][Br:3]", "[CH3:1][CH2:2][Cl:4]"),
        (1, 1, 0)
    );
    // Methanol to formaldehyde loses one hydrogen on each atom.
    assert_eq!(changes("[CH3:1][OH:2]", "[CH2:1]=[O:2]"), (2, 0, 1));
    // A deuterium is not a hydrogen.
    assert_eq!(changes("[CH3:1][OH:2]", "[CH2:1]([2H])[OH:2]"), (1, 1, 0));
}

#[test]
fn atoms_with_more_bonds_than_a_molecule_allows_are_drawn() {
    // Six broken and six formed bonds at one sulfur.
    let sulfur = mol("F[S:1](F)(F)(F)(F)F");
    let its = ItsGraph::from_mapped_molecules(&[&sulfur], &[&sulfur]);
    assert_eq!(its.bonds().len(), 12);
    let svg = its.to_svg();
    assert_eq!(svg.matches("data-its-change=\"broken\"").count(), 6);
    assert_eq!(svg.matches("data-its-change=\"formed\"").count(), 6);
    assert!(!svg.contains("NaN") && !svg.contains("inf"));

    let crowded = format!(
        "[U:1]{}[F:12]",
        (2..12).map(|i| format!("([F:{i}])")).collect::<String>()
    );
    let rule = ReactionSmarts::parse(&format!("{crowded}>>{crowded}")).unwrap();
    assert!(rule.to_its_svg().starts_with("<svg"));
    assert!(rule.to_svg().contains("more than 10 neighbours"));
}

fn rule(smarts: &str) -> ReactionSmarts {
    ReactionSmarts::parse(smarts).unwrap()
}

/// What a product template leaves unstated is what the reactant had, as when
/// the rule is applied.
#[test]
fn rule_products_show_what_applying_the_rule_leaves() {
    let after = |smarts| {
        let its = rule(smarts).to_its_graph();
        let atom = &its.atoms()[0];
        let state = atom.after.clone().unwrap();
        (state.atomic_number, state.charge, state.isotope, atom.role)
    };
    use ItsAtomRole::{Context, Modified};
    assert_eq!(after("[N+:1]>>[N:1]"), (7, 1, None, Context));
    assert_eq!(after("[N+:1]>>[N+0:1]"), (7, 0, None, Modified));
    assert_eq!(after("[13C:1]>>[C:1]"), (6, 0, Some(13), Context));
    assert_eq!(after("[C:1]>>[*:1]"), (6, 0, None, Context));
    assert_eq!(after("[O-:1]>>[S:1]"), (16, 0, None, Modified));

    let methoxide = mol("C[O-]");
    let kept = rule("[C:1][O:2]>>[C:1][O:2]").apply(&methoxide);
    assert_eq!(kept[0].charges(), methoxide.charges());
    let scheme = rule("[N+:1]>>[N:1]").to_svg();
    assert_eq!(scheme.matches(">+</tspan>").count(), 2, "{scheme}");
}

#[test]
fn open_bond_orders_are_not_drawn_as_single_bonds() {
    const DOTS: &str = "stroke-dasharray=\"0.1 4\"";
    let change = |smarts| rule(smarts).to_its_graph().bonds()[0].change;
    let single = ItsBondOrder::Known(BondOrder::Single);
    let any = ItsBondOrder::Any;
    let sets_it = "[C:1]~[C:2]>>[C:1]-[C:2]";
    assert_eq!(
        change(sets_it),
        ItsBondChange::Changed {
            from: any,
            to: single
        }
    );
    assert_eq!(
        change("[C:1]~[C:2]>>[C:1]~[C:2]"),
        ItsBondChange::Unchanged(any)
    );
    assert_eq!(
        change("[C:1]-,=[C:2]>>[C:1].[C:2]"),
        ItsBondChange::Broken(any)
    );
    assert_eq!(
        change("[C:1][C:2]>>[C:1][C:2]"),
        ItsBondChange::Unchanged(single)
    );
    // An unwritten new bond is single, also between aromatic atoms.
    assert_eq!(
        change("[c:1].[c:2]>>[c:1][c:2]"),
        ItsBondChange::Formed(single)
    );
    let mut options = ReactionDrawOptions::scheme();
    assert_eq!(rule(sets_it).to_svg().matches(DOTS).count(), 1);
    options.show_legend = Some(true);
    let with_legend = rule(sets_it).to_svg_with_options(&options);
    assert_eq!(with_legend.matches(DOTS).count(), 2);
    assert!(with_legend.contains("any order"));
    let mut its = ReactionDrawOptions::its();
    its.show_bond_labels = true;
    let its = rule(sets_it).to_its_svg_with_options(&its);
    assert!(its.contains("~→1") && its.contains("order set"), "{its}");
}

/// Texts drawn beside atoms as atom maps.
fn notes(svg: &str) -> Vec<&str> {
    svg.split("data-atom-note=\"")
        .skip(1)
        .map(|part| part.split(['>', '<']).nth(1).unwrap())
        .collect()
}

#[test]
fn schemes_of_applied_rules_show_the_maps_of_the_molecule() {
    let mut ethanol = mol("CCO");
    let mut classes = vec![0; ethanol.len()];
    classes[1] = 70;
    classes[2] = 80;
    ethanol.atom_classes = Some(classes);
    let oxidation = rule("[C:1][O:2]>>[C:1]=[O:2]");
    let mut options = ReactionDrawOptions::scheme();
    options.show_atom_maps = Some(true);
    let svg = oxidation.apply_to_svg(&[&ethanol], &options);
    let mut shown = notes(&svg);
    shown.sort_unstable();
    assert_eq!(shown, ["70", "70", "80", "80"]);
    assert!(svg.contains("data-highlight-bond"));

    ethanol.atom_classes = None;
    let svg = oxidation.apply_to_svg(&[&ethanol], &options);
    assert!(notes(&svg).is_empty());
}

/// All x coordinates a drawing uses, from `x`, `cx`, `x1`, `x2` and paths.
fn x_coordinates(svg: &str) -> Vec<f64> {
    let attribute = |name: &str| -> Vec<f64> {
        svg.split(&format!(" {name}=\""))
            .skip(1)
            .map(|part| part.split('"').next().unwrap().parse().unwrap())
            .collect()
    };
    let mut xs: Vec<f64> = ["x", "cx", "x1", "x2"]
        .into_iter()
        .flat_map(attribute)
        .collect();
    for path in svg.split(" d=\"").skip(1) {
        let path = path.split('"').next().unwrap();
        let numbers: Vec<f64> = path
            .split_whitespace()
            .filter_map(|token| token.parse().ok())
            .collect();
        xs.extend(numbers.iter().step_by(2));
    }
    xs
}

#[test]
fn schemes_stay_on_narrow_canvases() {
    let amide = rule("[C:1](=[O:2])[OH:3].[N:4]>>[C:1](=[O:2])[N:4].[O:3]");
    for width in [1, 40, 100, 160, 800] {
        for height in [1, 20, 260] {
            let mut options = ReactionDrawOptions::scheme();
            options.draw.width = width;
            options.draw.height = height;
            options.show_legend = Some(true);
            let svg = amide.to_svg_with_options(&options);
            let title_free = x_coordinates(&svg);
            assert!(title_free.len() > 10);
            assert!(
                title_free
                    .iter()
                    .all(|&x| (0.0..=f64::from(width)).contains(&x)),
                "{width}x{height}: {title_free:?}"
            );
        }
    }
}

#[test]
fn outcomes_are_stacked_without_overflow() {
    let mut options = ReactionDrawOptions::scheme();
    options.draw.height = u32::MAX;
    let svg = rule("[C:1][O:2]>>[C:1]=[O:2]").apply_to_svg(&[&mol("OCCCO")], &options);
    assert!(svg.contains(&format!("translate(0,{})", u32::MAX)));
    assert!(svg.contains(&format!("height=\"{}\"", 2 * u64::from(u32::MAX))));
}

fn mapped(smiles: &str) -> MolecularGraph {
    let mut molecule = mol(smiles);
    let heavy = molecule
        .atomic_numbers()
        .iter()
        .filter(|&&z| z != 1)
        .count();
    let hydrogens = molecule.len() - heavy;
    molecule.atom_classes = Some((1..=heavy).chain(vec![0; hydrogens]).collect());
    molecule
}

fn changed_centres(before: &str, after: &str) -> Vec<Option<usize>> {
    let its = ItsGraph::from_mapped_molecules(&[&mapped(before)], &[&mapped(after)]);
    its.atoms()
        .iter()
        .filter(|atom| atom.configuration_changed)
        .map(|atom| {
            assert_eq!(atom.role, ItsAtomRole::Modified);
            atom.map_index
        })
        .collect()
}

#[test]
fn its_graphs_flag_changed_configurations() {
    let ends = [Some(2), Some(3)];
    assert_eq!(changed_centres("C/C=C/C", "C/C=C\\C"), ends);
    assert_eq!(changed_centres("C/C=C/C", "C/C=C/C"), []);
    assert_eq!(changed_centres("C/C=C/C", "CC=CC"), []);
    assert_eq!(
        changed_centres("F/C(Cl)=C/C", "F\\C(Cl)=C/C"),
        [Some(2), Some(4)]
    );
    assert_eq!(changed_centres("C[C@H](O)F", "C[C@@H](O)F"), [Some(2)]);
    assert_eq!(changed_centres("C[C@H](O)F", "C[C@H](O)F"), []);
    assert_eq!(changed_centres("C[C@H](O)F", "C[CH](O)F"), []);
}

#[test]
fn exchanged_neighbours_count_as_standing_in_the_same_place() {
    // Atoms 1 to 4 are C, C, O and the leaving Cl, atom 5 is the new Br.
    let product = |tag: &str| {
        let mut molecule = mol(&format!("C[C{tag}H](O)Br"));
        let mut classes = vec![0; molecule.len()];
        classes[..4].copy_from_slice(&[1, 2, 3, 5]);
        molecule.atom_classes = Some(classes);
        molecule
    };
    let reactant = mapped("C[C@H](O)Cl");
    for (tag, changed) in [("@", 0), ("@@", 1)] {
        let its = ItsGraph::from_mapped_molecules(&[&reactant], &[&product(tag)]);
        let count = its
            .atoms()
            .iter()
            .filter(|atom| atom.configuration_changed)
            .count();
        assert_eq!(count, changed, "{tag}");
    }
}

/// A long label ends at the bond, with the element symbol next to it.
#[test]
fn symbols_stay_next_to_their_bond() {
    let its = rule("[O:1]=[C:2]=[O:3]>>[O-:1]-[C+:2]=[O:3]").to_its_svg();
    let label = its
        .split("<text data-atom=\"0\"")
        .nth(1)
        .and_then(|rest| rest.split("</text>").next())
        .unwrap();
    assert!(
        label.ends_with("</tspan>O") || label.contains(">O<tspan"),
        "{label}"
    );
    let x = |atom: usize| -> f64 {
        let rest = its
            .split(&format!("<text data-atom=\"{atom}\""))
            .nth(1)
            .unwrap();
        rest.split(" x=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    // The label lies on the far side of its atom, seen from the carbon.
    assert_eq!(label.ends_with(">O"), x(0) < x(1), "{label}");
}

#[test]
fn schemes_fold_hydrogens_of_stereocentres_on_request() {
    let alanine = mol("C[C@H](N)C(=O)O");
    let hydrogens = |fold| {
        let mut options = ReactionDrawOptions::scheme();
        options.draw.fold_stereo_hydrogens = fold;
        let svg = reaction_to_svg(&[&alanine], &[&alanine], &options);
        svg.matches(">H</text>").count()
    };
    assert_eq!([false, true].map(hydrogens), [2, 0]);
}
