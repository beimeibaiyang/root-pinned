# Root-Pinned CapGuard

Root-Pinned CapGuard: Mitigating High-Fanout Buffering Cliffs in Timing-Driven 3D Placement  
Jiahao Jin and Jie Feng, Zhejiang Sci-Tech University  
https://github.com/beimeibaiyang/root-pinned

## Reproduce the reported analysis

Run from the repository root in a clean Python 3.10 environment. The tested versions are pinned below. The analysis uses the CPU only. No TeX installation is required for the analysis.

    sha256sum -c SHA256SUMS
    python -m pip install numpy==1.26.4 matplotlib==3.8.4
    python src/g3.py
    python reproduce/build.py

The guard test verifies 85 archived admissions from original receiver loads and library limits. The build recomputes all scalar bindings and checks them against the shipped values. It runs figures.py internally. Inspect generated/values.tex, generated/t1.tex through t7.tex, generated/f3.pdf through f5.pdf and generated/numbers_truth.json. The numeric table files t1, t2, t7, t3, t4, t6 and t5 correspond to manuscript Tables 2 through 8 in that order. Table 1 and Figures 1 and 2 are conceptual and typeset in the manuscript. Figure files may differ in creation metadata.

## Data and scope

- data/numbers_truth.json contains the portable inputs for the analysis, including the extracted metrics, control experiments, paired data, plot inputs and reference scalar values. The CSVs expose the corresponding records for independent checks. Original host paths are omitted.
- m0_a3_rp_24pairs_full.csv contains per-seed measurements and times. M0 denotes wirelength placement, A3 classical net weighting and RP the proposed method. Seed 1000 includes macro placement. Seeds 1001 and 1002 hold macros fixed. In comparisons.csv, slack gains are 100 times the difference divided by the absolute reference. Cost ratios use geometric means. A win is a strictly positive slack change relative to the stated reference.
- high_fanout_231.csv uses A3 as the reference on 146 exploration records and M0 on 85 unseen records. A withdrawal requires positive reference buffers and zero RP buffers. Missing receiver counts are unavailable. a3_unseen4_hf85_audit.csv gives the detailed unseen audit. Slew above 198.535 ps is a physical diagnostic.
- drt15_4designs_signoff.csv and drt15_4designs_curves.csv contain extended routing results and iteration histories. Residual violations remain. The raw other count includes single-signal spacing, which Table 8 separates. sta_warnings_consistency.csv compares matched warnings and SDC hashes.
- config/full.json holds the frozen parameters. src/g3.py implements the admission rule. src/pass2_B.py is the original bp_quad seed-1000 second-pass research code for inspection. Running that module requires the instrumented Open3DBench placement stack, CUDA, the matching first-pass checkpoint, design files, timing tracks, budget checks and root list. Those dependencies and physical databases are outside this lightweight release. Run only the analysis commands above for reproduction from published measurements.

## Algorithm sources

1. Timing demand (Section 3.1) — src/wp.cpp implements the OpenSTA Tcl extension for winning-predecessor propagation and original-net mapping. The graph traversal takes O(V + E).
2. Net weighting (Section 3.2) — src/pass2_B.py computes the dual-track scores and capped weight budget using config/full.json.
3. High-fanout attraction (Section 3.3) — src/pair_export.cpp traces original receivers across inserted buffers. src/g3.py checks the original pin load against the driver-family limit. The placement driver builds the screened pair objective.
4. Root projection (Section 3.4, Eq. 30) — src/pass2_B.py registers the pin projection. src/nesterov_root_pin.patch inserts root_pin_project(u_kp1) at both optimizer updates before momentum extrapolation.

The C++ sources require matching OpenSTA and Tcl headers and runtime libraries. For inspection, the patch uses paths relative to the Open3DBench Place-3D directory. Check applicability there with git apply --check followed by the patch filename. The original optimizer SHA256 is 907b97a3b59912d1e54ed84b82d05f6a8e0204a903c95f604075c7ebc27e7c3b. The patched SHA256 is 9a390ee09b79b0c7175aa0d80ebfa05d6295badcdfbd2645cd950f65a80c8537. Neither compiling the extensions nor applying the patch is required to reproduce the tables and figures.

## Integrity

SHA256SUMS covers the distributed files except itself. The frozen Phase 4d experiment manifest has SHA256 2b2a41f1cb4bba118ce81a1d8a1392b5962d72f4280194529a1d463c88a3992d. The sanitized exports have their own checksums.

