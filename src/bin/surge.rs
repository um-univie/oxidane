// SPDX-License-Identifier: Apache-2.0
//
// Command-line front end of the surge port, following surge 2.0's main().
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

use oxidane::surge::{
    AromaticDedup, CountRange, ElementDefinition, IsomerGenerator, IsomerOptions,
};
use std::io::{BufWriter, Write};
use std::ops::ControlFlow;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str =
    "[-oFILE] [-jTHREADS] [-A|-S|-F] [-T] [-P] [-e#|-e#:#] [-R|-r] [-d#] [-c#] formula";

const HELP: &str = "Make chemical graphs from a formula. Port of surge 2.0.
  Known elements are C,B,N,P,O,S,H,Cl,F,Br,I,Si at their lowest valences.
  Higher valences can be selected using Nx (Nitrogen/5), Sx,Sy (Sulfur 4/6)
   Px (Phosphorus/5).

  formula = a formula like C8H6N2

  -u    Just count, don't write molecules (default)
  -S    Output in SMILES format
  -F    Output in SDfile format
  -A    Output in alphabetical format
  -e# -e#:#  Limit the number of distinct non-H bonds
  -t# -t#:#  Limit the number of cycles of length 3
  -f# -f#:#  Limit the number of cycles of length 4
  -p# -p#:#  Limit the number of cycles of length 5
  -h# -h#:#  Limit the number of cycles of length 6
  -C# -C#:#  Limit the number of chord-free cycles 6 carbon atoms
  -b    Only rings of even length (same as only cycles of even length)
  -T    Disallow triple bonds
  -P    Require planarity
  -d#   Maximum degree not counting bond multiplicity or hydrogens (default 4)
  -c#   Maximum coordination number (default 4)
  -B#,...,# Specify sets of substructures to avoid (details in the surge manual)
  -R    Enable aromaticity detection (filters duplicate Kekule structures)
  -r    Like -R, but by oxidane's aromaticity perception (the model of
         OXIDANE_AROMATICITY): heteroaromatic and fused rings too
  -v    Write more information to stderr
  -j#   Worker threads (default 1; 0 = one per core). Output order is the
         same for any number of threads.
  -oFILE Write the output to the given file rather than to stdout.
  -E..  Define a new element (see the surge manual)
";

/// nauty's SWRANGE: `#`, `#:#`, `#:` or `:#`, with `:` or `-` between.
fn parse_range(text: &str) -> Option<(CountRange, &str)> {
    let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    let d = digits(text);
    let lo: Option<usize> = (d > 0).then(|| text[..d].parse().ok()).flatten();
    let rest = &text[d..];
    if let Some(after) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('-')) {
        let d2 = digits(after);
        let hi = (d2 > 0).then(|| after[..d2].parse().ok()).flatten();
        if lo.is_none() && hi.is_none() {
            return None;
        }
        Some(((lo.unwrap_or(0), hi), &after[d2..]))
    } else {
        let lo = lo?;
        Some(((lo, Some(lo)), rest))
    }
}
fn parse_int(text: &str) -> Option<(usize, &str)> {
    let d = text.bytes().take_while(u8::is_ascii_digit).count();
    Some((text[..d].parse().ok()?, &text[d..]))
}

enum Format {
    Count,
    Smiles,
    Sdf,
    Alphabetic,
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-help") {
        eprintln!("Usage: surge {USAGE}\n\n{HELP}");
        return Ok(());
    }
    let bad = || format!("Usage: surge {USAGE}");
    let mut options = IsomerOptions::default();
    let (mut count, mut smiles, mut sdf, mut alpha, mut verbose) =
        (false, false, false, false, false);
    let mut output: Option<String> = None;
    let mut threads = 1;
    let mut formula: Option<String> = None;
    for arg in &args {
        let Some(mut rest) = arg.strip_prefix('-').filter(|r| !r.is_empty()) else {
            if formula.replace(arg.clone()).is_some() {
                return Err(bad());
            }
            continue;
        };
        while let Some(sw) = rest.chars().next() {
            rest = &rest[1..];
            match sw {
                'o' => {
                    output = Some(rest.to_string());
                    rest = "";
                }
                'u' => count = true,
                'v' => verbose = true,
                'T' => options.no_triple_bonds = true,
                'S' => smiles = true,
                'F' => sdf = true,
                'A' => alpha = true,
                'b' => options.even_cycles_only = true,
                'P' => options.planar = true,
                'R' => options.aromatic_dedup = AromaticDedup::CarbonRings,
                'r' => options.aromatic_dedup = AromaticDedup::Perceived,
                'j' => {
                    let (v, r) = parse_int(rest).ok_or_else(bad)?;
                    threads = v;
                    rest = r;
                }
                'c' | 'd' => {
                    let (v, r) = parse_int(rest).ok_or_else(bad)?;
                    if sw == 'c' {
                        options.max_coordination = v;
                    } else {
                        options.max_degree = v;
                    }
                    rest = r;
                }
                'e' | 't' | 'f' | 'p' | 'h' | 'C' => {
                    let (v, r) = parse_range(rest).ok_or_else(bad)?;
                    *match sw {
                        'e' => &mut options.edges,
                        't' => &mut options.three_cycles,
                        'f' => &mut options.four_cycles,
                        'p' => &mut options.five_cycles,
                        'h' => &mut options.six_cycles,
                        _ => &mut options.carbon_six_rings,
                    } = Some(v);
                    rest = r;
                }
                'B' => loop {
                    let (v, r) = parse_int(rest).ok_or_else(bad)?;
                    options
                        .forbidden
                        .push(u8::try_from(v).map_err(|_| "invalid bad list number")?);
                    rest = r;
                    match rest.strip_prefix(',') {
                        Some(r) => rest = r,
                        None => break,
                    }
                },
                'E' => {
                    let (def, r) =
                        ElementDefinition::parse_prefix(rest).map_err(|e| e.to_string())?;
                    options.extra_elements.push(def);
                    rest = r;
                }
                'm' | 'G' | 'z' | 'O' | 'x' => {
                    return Err(format!("-{sw} is not supported by this port"));
                }
                _ => return Err(bad()),
            }
        }
    }
    let formula = formula.ok_or_else(bad)?;
    let format = match (count, smiles, sdf, alpha) {
        (_, false, false, false) => Format::Count,
        (false, true, false, false) => Format::Smiles,
        (false, false, true, false) => Format::Sdf,
        (false, false, false, true) => Format::Alphabetic,
        _ => return Err("-A,-S,-F,-u are incompatible".into()),
    };
    let mut surge =
        IsomerGenerator::from_surge_formula(&formula, &options).map_err(|e| e.to_string())?;
    eprintln!("{}", surge.summary());
    let sink: Box<dyn Write> = match output.as_deref() {
        None | Some("-") => Box::new(std::io::stdout().lock()),
        Some(path) => Box::new(
            std::fs::File::create(path).map_err(|e| format!("can't open output file: {e}"))?,
        ),
    };
    let mut out = BufWriter::with_capacity(1 << 16, sink);
    let mut line = Vec::new();
    let mut io_error = None;
    let start = Instant::now();
    let write = |m: &oxidane::surge::Isomer<'_>, line: &mut Vec<u8>| match format {
        Format::Count => {}
        Format::Smiles => {
            m.write_smiles(line);
            line.push(b'\n');
        }
        Format::Sdf => m.write_sdf(line),
        Format::Alphabetic => {
            m.write_alphabetic(line);
            line.push(b'\n');
        }
    };
    let mut emit = |bytes: &[u8]| match out.write_all(bytes) {
        Ok(()) => ControlFlow::Continue(()),
        Err(e) => {
            io_error = Some(e);
            ControlFlow::Break(())
        }
    };
    let stats = if threads == 1 {
        surge.generate(|m| {
            line.clear();
            write(m, &mut line);
            emit(&line)
        })
    } else {
        surge.generate_parallel(threads, write, |batch: Vec<u8>| emit(&batch))
    }
    .map_err(|e| e.to_string())?;
    if let Some(e) = io_error {
        return Err(format!("output error: {e}"));
    }
    out.flush().map_err(|e| format!("output error: {e}"))?;
    let secs = start.elapsed().as_secs_f64();
    if verbose {
        eprintln!(
            ">G enumeration made {} graphs, {} accepted",
            stats.graphs, stats.graphs_accepted
        );
    }
    let verb = if matches!(format, Format::Count) {
        "generated"
    } else {
        "wrote"
    };
    if options.aromatic_dedup != AromaticDedup::Off {
        eprintln!(
            ">Z {verb} {} -> {} -> {} -> {} in {secs:.2} sec",
            stats.graphs, stats.coloured_graphs, stats.molecules_before_aromatic, stats.molecules
        );
    } else {
        eprintln!(
            ">Z {verb} {} -> {} -> {} in {secs:.2} sec",
            stats.graphs, stats.coloured_graphs, stats.molecules
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!(">E surge : {e}");
            ExitCode::FAILURE
        }
    }
}
