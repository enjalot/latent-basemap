# R4: map task study, protocol and materials

**Status:** materials ready, not run. It needs people. Prepared November 9, 2026 under `plan-basemap-ruler-and-reference-layer-20261109.md`.

**Materials:** `gsv:/data2/latent-basemap-research/ruler-20261109/r4/`. Open `index.html?p=N` (N from 1 to 12) from any static server in that folder. Generator: `gsv:~/code/latent-basemap/experiments/ruler_20261109/r4_prepare.py`.

## What the study asks

Does adding a local relayout of the view help a person use the overview? Each person does 24 tasks on the OpenAlex map (`UC_W2048_D2`), half in each condition.

| Condition | What the person sees |
| --- | --- |
| O, overview only | 100,000 sampled references plus the 3,000 map-nearest references around the task, with pan, zoom and hover titles |
| L, overview with local relayout | the same, plus a linked t-SNE layout of those 3,000 references computed from their 768-number vectors |

## Tasks

| Kind | Count | Instruction | Scoring rule, no judgment needed |
| --- | --- | --- | --- |
| A, find five | 8 | A paper is marked. Click five closely related papers. | Share of the five clicks inside the paper's true top-1,000 cosine neighbors among the 2M references. Secondary: share with the paper's OpenAlex topic. |
| B, re-find | 8 | Study a marked paper for 20 seconds. 2M more points appear and the mark goes away. Click it again. | 1 if the clicked point is the exact target, else 0. Secondary: rank of the clicked point by map distance to the target. |
| C, name a region | 8 | Pick what a boxed region is about from 8 subjects. | 1 if the choice is the most common OpenAlex subfield of the labeled references in the box, else 0. That subfield holds 43 to 55% of each box. |

Answer keys are in `key.json`. Do not open them during a session.

## Design

- 12 participants, 24 tasks each. `schedule.json` rotates task order within each kind and alternates condition by position, so each task is seen in both conditions across participants.
- Record per task: answer, seconds, condition. The page saves to browser storage and offers a JSON download at the end.
- Analysis: paired by participant, mean score and median time per condition and kind, with a participant-level bootstrap. Twelve people will only detect large effects, so treat this as a pilot.

## Data rules

Targets for kind A are development queries (the first 4,096 of the query pack). Everything else is drawn from the clean references. No confirmation sets, sealed test queries or 255K-panel rows are used.

## Limits

- A click only registers on one of the 3,000 local points, not on the 100,000 sampled overview points. Kind A cannot score picks outside that set.
- Local points are the 3,000 nearest on the map. A paper whose true neighbors the map scattered will have fewer of them available, which is part of what the study measures.
- In condition L the yellow mark in the relayout panel is the local point nearest the target on the map, because queries are not part of the relayout.
- The page was checked in headless Chromium for loading, drawing and advancing tasks. No person has used it, and clicks on real points were not exercised in that check.
