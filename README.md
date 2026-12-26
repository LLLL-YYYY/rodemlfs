# RoDeMLFS: exact two-sided spectral majorization--minimization
Code and experimental records for the validated author-review version. This repository contains no unpublished manuscript, third-party raw dataset, or third-party upstream BSHG source. All public data have source checksums. BSHG is retrieved from the authors' pinned upstream repo; RLBMLFS notebook equations are a local float32 matched reimplementation, not original published table values. 
## Reproduce
Install the pinned versions in 03_Source_Code/requirements_revised.txt; use Python 3.12, Git and curl. Run python 03_Source_Code/run_revised.py. This downloads public datasets, checks hashes, runs the original tier of validated experiments, checks exact linear solves, and regenerates aggregated tables/statistics. Existing JSONLs contain completed work; to start from scratch move them to a separate backup directory. 
## Scope
17 matched public multi-label data sources, five folds, five ratios; three classifiers (Ridge and Logistic Regression on ten sources); 85 additional public BSHG author function fits; 180 ablations; 18 official Health corruption fits; 20 uncapped langlog fits; independent numerical verification and four exact gradient traces. 
The proposed method leads the two 2026 controls on six mean metrics in the local protocol. The legacy solver is a separate numerical control; full graph effect and robustness are not universally dominant. No comparison with unverified DRM-MLFS numerical results is claimed.

Large raw logs are stored losslessly as gzip; run python 03_Source_Code/restore_raw_logs.py to restore and verify original SHA-256. For a real fresh rerun, move the restored result JSONLs and gzip manifest/compressed archives to a separate backup after restoration, then run the experiments manually or omit the restoration step. The public raw metrics and stats can be independently regenerated.

## Updated reproducibility release (2026-12-26)
The final formal public-data comparisons, numerical certificates, source manifests and independent validation records are indexed in [reproduction_2026/README.md](reproduction_2026/README.md). The previous core release remains preserved in Git history. Use the dated release's unpack and verification instructions to reproduce the later panels; the main Exact-MM solver is unchanged.
