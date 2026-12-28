# Releasing

For the maintainer. A release publishes `myopenfund-quant-lab` to PyPI, then creates the tag `vX.Y.Z` and the
GitHub Release. The workflow is [release.yml](../.github/workflows/release.yml); its header says why it is built
this way.

## Once

1. **PyPI**: add a trusted publisher for the project `myopenfund-quant-lab` (a *pending* one before the first
   release): owner `MyOpenFund`, repository `quant-lab`, workflow `release.yml`, environment `pypi`.
2. **GitHub**, *Settings → Environments*: create `pypi` with *Required reviewers* saved, administrators not allowed
   to bypass, and deployments limited to `main` and the tags `v*`. The workflow stops when no reviewer is set.
3. **GitHub**, *Settings → Secrets and variables → Actions*: the secret `RELEASE_TOKEN`, a fine-grained token with
   *Contents* and *Workflows* read and write on this repository. The workflow stops before publishing without it.

## Each release

1. A pull request changes `__version__` in `src/quant_lab/__init__.py` (the only place the version is written) and
   turns the changelog's `(unreleased)` heading into `## X.Y.Z (YYYY-MM-DD)`. Only a pull request meant to be
   released at once changes the version.
   If `search.SIGNAL_CHANGED_IN` gained a version since the last release, it is this one: correct it if the number
   changed on the way, or the ledger would not tell the two releases apart.
   The version must be above `search.LAST_VERSION_WITHOUT_COUNT` (0.1.1), which never changes: at or below it, a deleted
   draw file of the new release would pass for an old run's. A test checks it.
2. After the merge: *Actions → release → Run workflow*, branch `main`, target `pypi`.
3. `build` runs every guard: the reviewer and the token, no git dependency, `twine check --strict`, what the wheel
   and the source distribution hold, the README's quick start from a fresh install, a dated changelog heading for
   the version, a tag that does not exist yet.
4. `publish` waits for the reviewer's approval, then uploads.
5. `github-release` creates the tag and the GitHub Release. The tag starts a second run where only
   the first job, `trigger`, does anything: that is expected.

The target `testpypi` is a rehearsal: no tag, no release. It needs its own environment (with a reviewer) and its
own trusted publisher on TestPyPI.

**If it stops half-way.** Published but no tag: re-run the failed job. Run the workflow again only if `main` has not moved:
PyPI keeps the files it has, and the tag would go on the newer commit. Tag but no GitHub Release: re-run only the failed `github-release` job.

## Check it locally

```bash
python -m build . --outdir dist && twine check --strict dist/*
python scripts/check_distributions.py dist
python -m venv /tmp/fresh && /tmp/fresh/bin/pip install dist/*.whl
python scripts/readme_quick_start.py --python /tmp/fresh/bin/python
```
