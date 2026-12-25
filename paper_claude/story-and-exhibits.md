# Six decisions in test-time self-iteration

The opening example admits two answers from the same evidence. A second example admits a unique answer up to a sign, yet an iteration can preserve a wrong fit. These cases motivate the distinction between uncertainty about the answer and an error in computing it.

| Requirement | Derivation | Evidence and interpretation |
|---|---|---|
| R1 Observation consistency | Section 2.1 and Appendix A.1 | Figure 1c tests scale. Figure 2a tests inversion starting at truth. The clean image target and externally corrupted support have another noise law. |
| R2 Dual relaxation | Sections 2.2 and 3, Appendix A.2 | Figure 1d/f, Figure 2b/f and Figure 3b separate the fixed-point identity, assignment changes and the frozen paths. The trained history contrast uses its own dynamic proximal rule. |
| R3 Noise estimation | Section 2.3 and Appendix A.3 | Figure 2c compares with an independently estimated amplitude residual at truth. Adaptive signs leave a gap. |
| R4 Posterior mixture | Section 2.4 and Appendix A.4 | Figure 1b concerns information. Figure 2d separates search and averaging in q1. Section 4 gives the q3 check separately. Figure 3c and DCT coding show why the readout matters. |
| R5 Regime selection | Section 2.5 and Appendix A.5 | Table 1 and Figure 4 show held-out members as well as the selected pipeline. Four-fold selection has a different cost and validation dependence from the bound. |
| R6 Representation | Section 2.6 and Appendix A.6 | Figure 1a tests the analytic floor. Figure 2e perturbs solver knobs. Figure 3a changes the metric. Appendix D contrasts controlled targets and real binary labels on one pretrained encoder. |

Appendix B treats a separate cubic feature-span result. Appendix C gives the original solver, budget and sampling details. Appendix D supplies the retrained controls. Historical identifiers retain their original numbering.

## Paired evidence in Appendix E

| Location | Question and comparison | What the data establish | Audit in the extracted supplement |
|---|---|---|---|
| E.1, Eq. 13, Table 4 | How does cross-fitting change variance estimation and prediction at a fixed observation law? | High beats DF on both measures for 192 folded supports. At 72, screening worsens variance MAE. The memory and readout swap is post hoc. | `geometry_credit/observation_scale/audit.py` |
| E.2, Eq. 14, Table 5 | Can history improve the candidate pool, and can averaging help within that pool? | At eight supports Adaptive does not clear both Fixed and Dynamic. On Adaptive's fixed, refitted branches, Mix lowers excess risk by 39.58% over Best. | `geometry_credit/posterior_credit/audit.py` |
| E.3, Eq. 15, Table 6 | Does the support decision survive a change of coordinates? | Scaling changes 35, 48 and 44 choices. Compensating both metrics recovers all 384 original choices. On the original coordinates the support mean beats selection for all three attributes. | `geometry_credit/selection_geometry/audit.py` |

Table 4 uses excess over the teacher's conditional mean. Table 5 uses excess over the posterior predictor. Table 6 divides query MSE by the mean squared support magnitude. Their numerical values are on different scales.

## Earlier exhibit plans and retired scope

### Representation geometry at inference time

The signed ridge fit is conditional on the assigned signs. The minimum margin is a function of the entire ridge smoother. The hard solver imposes a threshold on that margin. Matching the regression exactly exposes a residual recurrence and yields a strict two-step separation on a specified task. A changing penalty schedule and a quadratic interpolation provide counterexamples to broader necessity.

| Evidence | Question |
|---|---|
| Figure 1 | Does the hard model predict the oracle, the fitted weights and the two-step query risk? |
| Figure 2 | How do noise, leakage, chain count and the number of updates affect the relevant quantities? |
| Figure 3 | What changes under fixed geometric and credit interventions, then on fresh measurement tasks? |
| Table 1 and Figure 4 | How does the selected pipeline compare with each member on held-out tasks? |

## Archived exhibit proposal

# Story and exhibit plan

## Working title

**When Does Local Credit Matter? Multiplier Dynamics versus Branch Search**

## Five-sentence story

1. Test-time learning can update a deep internal model from a few support observations, but a better query prediction may come from the credit signal, the branch-search procedure, the readout, or simply more computation.
2. Existing end metrics do not identify which component mattered, and a local-credit method can have a genuine dynamical effect without beating a matched global optimizer.
3. We make the distinction testable on a controlled compositional regression family by combining an exact block-stationary escape certificate with sealed unseen-query evaluation and same-enhancement controls.
4. Accumulated multipliers provably escape a class of exact shared-parameter traps, and the frozen candidate beats 21 of 25 preregistered controls over 8192 new tasks, but it does not separate from four same-start Adam continuations.
5. A later branch-frontier improvement is reproduced bitwise by residual-only credit, showing that multiplier mechanism, search coverage, and predictive advantage are three different claims.

## Exhibit plan

| Exhibit | Reviewer question | Evidence | Main takeaway | Placement |
|---|---|---|---|---|
| Fig. 1: mechanism witness | Can multipliers change the primal branch rather than merely add state? | Exact rational witness and query integration | Yes, conditionally: the multiplier changes relative branch energy and causes a finite-step escape. | Main text |
| Table 1: frozen confirmation | Does the candidate improve unseen-query error under a sealed protocol? | 8192 tasks, 27 methods, 221184 predictions | It improves over many controls but not matched same-start Adam. | Main text |
| Fig. 2: preregistered contrasts | Which comparisons pass the fixed criterion? | Independent risk and bootstrap audit | 21/25 pass; all four Adam contrasts remain unresolved. | Main text |
| Fig. 3: frontier risk and cost | Does better search coverage establish multiplier-specific benefit? | 32-task concurrent online evaluation | No: scheduling helps, but residual or zero credit reproduces or slightly improves the result. | Main text |
| Appendix Table A1 | Can every claim be traced to a decisive test? | Release manifests and audits | Separates proof, confirmation, development evidence, and negative controls. | Appendix opening |

## Draft order

1. Controlled task and information boundary.
2. Exact multiplier escape theorem and witness.
3. Frozen confirmation and same-start optimizer controls.
4. Branch-search frontier and attribution controls.
5. Introduction, related work, abstract, conclusion.
