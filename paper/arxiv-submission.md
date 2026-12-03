# arXiv submission materials

[Download the source archive](guardrail-search-arxiv.tar.gz) · [Read the compiled PDF](guardrail-search-arxiv.pdf) · [View the LaTeX source](arxiv/main.tex)

Upload the source archive and compare arXiv’s generated preview with the PDF above. The archive was compiled with pdfLaTeX on TeX Live 2025. It contains the manuscript with its inline bibliography, the original figure, and the arXiv compiler settings. [arXiv TeX guidelines](https://info.arxiv.org/help/submit_tex.html)

## Submission fields

**Title**

Learning from Guardrail Failures Under a Fixed Search Budget

**Author**

Zelalem Abahana

**Affiliation and correspondence**

Doctor of Engineering Candidate at Penn State University · zga5029@psu.edu

**Abstract**

When an automated researcher can afford only one new guardrail trial, can failures on a previous benchmark help it choose a better model? I evaluated a case-based agent that retrieves earlier experiments, predicts the change in two error rates, and selects one of seven interventions. Its primary test transferred evidence from PKU-SafeRLHF model responses to 1,918 previously unused HateXplain posts. Both the agent and a fixed feature rule evaluated two candidates at 101 thresholds per candidate on each of twelve development splits. The agent proposed word-only features on every split. Relative to the fixed rule, it passed 0.42 percentage points fewer flagged posts (paired 95% confidence interval [CI], -1.93 to +1.18 for agent minus fixed) and blocked 1.82 points more normal posts (95% CI, +0.58 to +3.28). The agent anticipated both directions on average. Only the false-block increase was distinguishable from zero. Prior experiments on XSTest and ToxicChat show how easily a threshold can exchange one error for the other. The results support a research workflow in which proposals can be checked against their predictions, while leaving an advantage over fixed search unestablished.

**Comments**

7 pages, 1 figure, 3 tables. Code and results at https://github.com/zabahana/learning-from-guardrail-failures

## Classification and license

**Machine Learning (cs.LG)** is the suggested primary category. The main experiment tests how a research agent allocates a limited model-search budget. **Computation and Language (cs.CL)** is a possible cross-list for readers studying text moderation. [arXiv category descriptions](https://arxiv.org/category_taxonomy)

The author selects the distribution license and approves the final preview in the arXiv submission form. [arXiv license options](https://info.arxiv.org/help/license/index.html)
