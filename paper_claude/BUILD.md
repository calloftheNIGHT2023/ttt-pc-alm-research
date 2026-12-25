# Build and verification for the six requirements

Use the existing ICLR style files. Build the paper in this directory with `tectonic --only-cached main.tex` when the TeX bundle is cached. The included figures and table are sufficient for compilation.

For a portable check, extract `supplementary_code_anonymized.zip` to a fresh directory and work from its `supplementary_code` folder with Python 3.10+, NumPy, SciPy and Matplotlib.

```text
python geometry_credit/verify.py
python geometry_credit/audit_routes.py
python geometry_credit/check_requirements.py
python -B geometry_credit/observation_scale/audit.py
python -B geometry_credit/posterior_credit/audit.py
python -B geometry_credit/selection_geometry/audit.py
python scripts/make_table_real.py
python scripts/make_figures_claude.py
python scripts/make_geometry_credit.py
```

The first two figures include analytical panels derived from Sections 2 and 3. The exact norm and projection curves replace two Monte Carlo reference fields. The measured points remain unchanged. The other panels read saved experimental data. Historical scripts and unused figure files remain for provenance. The image batch summaries are sufficient for the reported plot, not a fresh training reproduction. See the opening section of claim-evidence-ledger.md for scope and limitations.

The third check recomputes the controlled diagnostics, averages the held-out attribute scores and verifies the hashes of the five additional source tables or summaries. The supplement includes PCA and ResNet-50 task scores and DCT per-configuration summaries. The exact checks and archived values do not constitute a fresh end-to-end training replication. Historical identifiers are mapped in [the exhibit index](story-and-exhibits.md).

The next three audits cover Appendix E. The first recomputes paired contrasts from task scores and stored scale swaps. The second reselects validation checkpoints and recomputes all test predictions and exact posterior risks. The third replays the ten fits and every routing decision from paired features. These checks do not require training, raw images or downloads. Original preparation needs the local base data and further dependencies. The archive contains 714 files. The SHA256 of this verified build is dca5e5c319d27a333ec6d180cc6143508b9dde6b02bc7a0b2dc13e7290ee4460.

### Comparing the paper with the research repository

From the research checkout, run `python -B geometry_credit/check_paper_sync.py "path/to/paper_claude"` after compilation. This optional read-only check needs pypdf. It compares the displayed values in Tables 1, 4, 5 and 6 against the saved metrics, checks the archived files and follows the internal PDF links. The paired audits above separately recompute the underlying scores. See [the exhibit index](story-and-exhibits.md) for the three different loss definitions.

The research repository contains geometry_credit/collect.py for local batch re-aggregation and geometry_credit/build.py for a checked rebuild. The build script uses the pre-existing archive for historical data and checks its table values before installation. The author must check the mathematical claims, authorship disclosure and archive before submission.
