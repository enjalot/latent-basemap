# Round-one execution wording clarification

The independent reviewer closed R1–R7 at design level. This note leaves every frozen round-one artifact unchanged and clarifies the phrase “actual returned B after map ties” in round1-revised.md.

For scoring, B means the **registered integer candidate budget, clipped only by the eligible population size, with fractional credit at the boundary tie**. Ties never increase the scoring budget. If the implementation physically fetches all tied records, their extra materialization is reported as loading/work; it does not enlarge B or grant extra recall credit. The six registered budgets remain fixed15/250/2000 and .01%/.1%/1% of the full reference population, not of the selected window.

No fit, score or numerical corpus work was added. Continuous-flow work remains unfunded in the minimum card.
