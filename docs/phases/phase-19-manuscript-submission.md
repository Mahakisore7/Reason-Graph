# Phase 19 — Manuscript & Submission

Part of the [journal plan](journal-plan.md). Needs: Phase 18 frozen; N5 answered (or the prompt
fallback below done); N6 (venue, authorship). Closes P7, P10, P12.

## Overview

Rewrite the draft (`Improvements/Reason-Graph — Journal Paper Draft.pdf`) around what the frozen
results actually support. Choose the framing from plan §7 *after* reading the results, not before.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-19/paper` | LaTeX source under `paper/` (journal template), figures copied from `docs/figures/` by script |
| `phase-19/release` | Public artifact release, README "Reproducing the paper" section, `CITATION.cff`, tag `v1.0.0` |

## Step by step

### 19.1 Framing and venue

- Pick the outcome row in plan §7 that the frozen results support. Record it as D62.
- Re-read the venue's official author guidelines (scope, length, structure, data/code policy,
  APC) the week of writing; record the version consulted.

### 19.2 Structure

1. Title, abstract, keywords — claims only from frozen tables.
2. Introduction — problem, research questions (plan §2), contributions stated at their actual
   strength.
3. Related work — single-query confidence; sampling/consistency (SelfCheckGPT, semantic entropy,
   SeSE, FactSelfCheck, semantic-entropy probes); structured reasoning (Maieutic prompting,
   BTProp); graph-based detection (FreeGuard, semantic-graph uncertainty arXiv 2501.02020,
   GraphCheck, knowledge-graph methods); supervised probes (state that they need labels);
   efficiency (FaStFact, lightweight detectors). Recheck for 2026 work the month of submission.
4. Preliminaries — factor graphs, BP, loopy BP, semantic entropy, notation.
5. Method — trees, compatibility link factors, relation calibration, fitted strengths, (SE
   observation), (adaptive routing), (claim links). Supervision table: which module uses human
   labels, which uses LLM scores, which uses nothing.
6. Experimental setup — datasets and roles, verifiers, baselines, protocol (cite the commit that
   locked it), metrics, statistics.
7. Results — main table, ablations, OOD, cost, diagnostics.
8. Discussion — when propagation helps, when it hurts (link precision, redundancy, cycles),
   limitations, threats to validity (FELM-Science second look, small held-out sets, ChatGPT-
   generated answers only, closed-book only, NLI dependence, English only).
9. Conclusion.
10. Declarations — data availability (store revision, licences), code availability (repo +
    tag), CRediT contributions, funding, competing interests, use of AI tools if the venue asks.

### 19.3 Prompt licence

If the BTProp authors granted permission: credit them and cite the repository. If not, or no
answer: rewrite the prompts in our own words (`PIPELINE_VERSION` bumped), rerun FELM-Science
development scoring, show results within noise of the original prompts, and release only our
prompts.

### 19.4 Release

- Public: code at tag `v1.0.0`, frozen results, split files, annotation CSVs, shards where
  licences allow (FELM is CC BY-NC-SA 4.0; derived artifacts inherit it).
- `CITATION.cff`; README section "Reproducing the paper" with exact commands.

### 19.5 Before submitting

- [ ] Every number in the paper traced to a frozen file (checklist in the PR)
- [ ] Every claim of novelty checked against the related-work table
- [ ] Clean rerun by a coauthor who did not write the code
- [ ] Internal review by all authors and the mentor; comments resolved in the PR
- [ ] Journal formatting, reference style, figure resolution, supplementary material
- [ ] Cover letter states contributions and why the venue

## Definition of Done

- [ ] Paper merged in `paper/`; PDF builds in CI or by documented command
- [ ] Artifacts released; `v1.0.0` tagged
- [ ] Submitted; submission ID recorded in D63
- [ ] Tag `phase-19-complete`

## Common pitfalls

- Writing the abstract before Phase 18 finishes.
- Claiming "state of the art" from one dataset or one metric.
- Hiding the FELM-Science second look; disclose it as D28 already does.
