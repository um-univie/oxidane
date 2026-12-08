# Checks

The repository is public, so GitHub's standard runners cost no Actions
minutes. Tests therefore run on every platform for every change; only the
wheels, which take the longest, wait for a label or a release:

| when | runs on GitHub |
|---|---|
| every pull request, push to `main` and `v*` tag | Rust tests on Linux (x86-64 and ARM64), macOS and Windows; clippy and rustdoc with warnings as errors; a check with the default features and one with the `rust-version` of `Cargo.toml`; Python tests on Linux (3.9, 3.14 and ARM64), macOS and Windows |
| changes to Markdown, `docs/`, `assets/` or `LICENSE` only | nothing |
| pull request labelled `full-ci`, a `v*` tag, or "Run workflow" on the Actions tab | also the wheels for all eight platforms |

A newer push to a pull request cancels the run still going for the older one.
Add the `full-ci` label to a pull request that changes the build of the Python
package, and before a release.

## Running the checks locally

`scripts/ci-local.sh` runs the same checks on your own machine, at no cost:

```sh
scripts/ci-local.sh                        # this checkout, uncommitted changes included
scripts/ci-local.sh rust                   # one stage: rust, python or wheels
scripts/ci-local.sh --pr 12 --report       # a pull request, result posted to GitHub
scripts/ci-local.sh --ref main --repo your-name/oxidane
```

- **rust:** clippy of every target and rustdoc, both with warnings as errors,
  `cargo check` with the default features, and `cargo test` with every
  feature.
- **python:** the binding tests on Python 3.9 and 3.14.
- **wheels:** cross-builds the abi3 wheels for Linux (glibc and musl, x86-64
  and ARM64), macOS (Intel and Apple silicon) and Windows x64, then installs and
  runs the Linux x86-64 one. The other wheels are only built, because they
  cannot run here. Windows ARM64 is only built by the GitHub workflow: the
  `psm` crate's ARM64 assembly needs Microsoft's assembler.

`--pr` and `--ref` fetch from GitHub with the GitHub CLI's login, so a private
fork works too. Set `OXIDANE_CI_REPO=your-name/oxidane` once instead of
passing `--repo` every time; without either, the repository of the `origin`
remote is used. `--report` posts each stage as a commit status named
`local/rust`, `local/python` or `local/wheels`, which the pull request shows
next to the GitHub checks.

Needed: Rust through rustup, [uv](https://docs.astral.sh/uv/), the GitHub CLI
for `--pr`, `--ref` and `--report`, and for the Windows wheel either `clang-cl`
and `lld-link` or [pixi](https://pixi.sh), which fetches them. zig comes
through uv. Work files and the reused build cache go to `$OXIDANE_CI_DIR`, by
default `/scr/<host>/$USER/oxidane-ci` when that directory exists and
`~/.cache/oxidane-ci` otherwise. One run at a time per directory.
