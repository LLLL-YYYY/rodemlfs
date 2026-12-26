# RoDeMLFS — public reproducibility release (2026-12-26)

This release extends the earlier frozen core code and matched CV records in this repository without changing the proposed Exact-MM algorithm. It contains the final paper's formal public-data protocols, comparison implementations, metric records, numerical checks and source manifests. No source dataset binaries, original text documents, third-party authored BSHG source, or private manuscript are redistributed. BSHG is fetched from the recorded upstream commit. DRM-distinct and DRM-all are independent equation-based variations of the bandwidth convention in Wang et al. (KBS 351, 116654, 2026), not the original authors' code or published table. RLBMLFS is the recorded local notebook-equation comparator.

## Files

- [Archive manifest](ARCHIVE_MANIFEST.json): archive byte counts, member counts and SHA-256, with file-level checksums inside each archive.
- [Exact-MM solver](rodemlfs_exact.py) and [fixed-surrogate certificate](solver_certificates.py), also included with their dependencies in the reproduction workspace.
- `drm_initial.zip`, `drm_expanded.zip`, `drm_yahoo.zip`: early matched and sensitivity protocols, source manifests, formal records and comparator code.
- `drm_nonyahoo.zip`: 13 capped sources (eight primary and five known sensitivity sources), all formal comparator outcomes including non-completion; separate prior 3-source records. The formal-only public runner excludes two unpromoted development algorithms. It preserves the original formal code branches, scores and 32-test family.
- `drm_full.zip`: all 200 original uncapped attempt records, including unsuccessful/time-limited entries. `drm_extended.zip`: 20 separately budgeted, completed Yeast/Cal500 DRM retries, fixed comparison records and verified algebraic implementation. Do not treat the budget extension as a common-budget speed comparison.
- `formal_code_and_protocols.zip`, `formal_results.zip`: fresh capped DRM, paired solver timing, direct geometry ablation/replication, duplication, finite-run, calibration, full Health replay, external image-feature panel, exact-system and KL verification.
- `independent_text.zip`: all 100 scheduled source/split/method records (98 successes, two recorded RLB nonfinite fits), pinned original-source acquisition and eligibility hashes, frozen code, primary and sensitivity statistics. Its negative external-representation result is retained. No raw texts or vocabularies are included.
- Convenient readable CSVs: [13-source paired statistics](current13_sensitivity_paired_statistics.csv), [seven-source uncapped means](full_seven_means.csv), [solver ratios](solver_speed_comparison.csv), [geometry replication](geometry_replication_statistics.csv), [independent text primary statistics](independent_text_primary_statistics.csv).

## Verify and reproduce

From a clone of the fixed repository revision:

```sh
python reproduction_2026/unpack.py --destination ../rodemlfs_reproduction
cd ../rodemlfs_reproduction
python -m pip install -r 03_Source_Code/requirements_revised.txt
python -m pip install pyarrow==25.0.1 h5py==3.16.0 mpmath
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python 03_Source_Code/restore_raw_logs.py
python 03_Source_Code/exact_mm_oracle.py
python 21_Affine_and_Certificates/exact_mm_KL_independent_oracle.py 03_Source_Code
python 21_Affine_and_Certificates/verify_solver_cert.py
python 21_Affine_and_Certificates/summarize_round6.py
python 21_Affine_and_Certificates/combine_full_extension.py
python drm_nonyahoo/summarize_independent.py
(cd independent_text && sha256sum -c PROTOCOL_SHA256.txt && sha256sum -c FROZEN_CODE_SHA256.txt && python run_round7.py --smoke && python summarize_round7.py)
```

These audit existing records and run independent numerical/synthetic checks; they do not rerun every training split. Use Python 3.12 on Linux. See each panel's README and protocol for the fixed seeds, row/feature caps, manifests and separate raw-data fetch. The main core runs with the original repository's documented scripts; do not overwrite existing formal records. For a fresh run, move result files into a separate backup (the runners resume completed keys). For the full datasets use `09_Datasets/download_datasets.py` and the panel-specific `fetch_data.py` / `fetch_extended.py`. For the fresh capped DRM panel use `19_Cross_Risk_Study/fetch_formal_sources.py`; run `19_Cross_Risk_Study/run_fresh_drm.py NAME` for the named sources, and `03_Source_Code/run_real_solver_audit.py NAME` for the documented paired solver sources. For additional formal studies run the corresponding `03_Source_Code/run_*.py NAME` following the `21_Affine_and_Certificates/LOCKED_*.md` settings. For external image features, the pinned original URLs and file hashes are in `external_*_manifest.json`; download the archives to `09_Datasets/new_image_source/` then run `03_Source_Code/run_external_image.py NAME`. For the text panel, in that directory run `fetch_frozen_inputs.py`, check the protocol and code hashes, move existing records to a backup, and execute `run_round7.py` then `summarize_round7.py`. All source terms and licenses remain with upstream owners.

The public packaging uses relative paths, a formal-only shared helper and formal-only statistical runner; purely local workspace prefixes in error strings are redacted. No formal numeric result is changed. Raw data acquisition failures, timeouts and adverse comparisons are retained. Development-only candidates and private notes are not part of this public release.
