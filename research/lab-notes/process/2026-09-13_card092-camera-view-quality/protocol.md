# Card092: 3D neighborhood quality versus orthographic view quality

Prospective CPU-only descriptive follow-up, September13 2026. No promotion gate,
new training, new queries or GPU allocation. Card091 projection stays untouched.

Use the exact audited Card090 per-query archive, including its original1800
panel HD vectors, IDs and five saved 3D coordinate arrays. Evaluate original,
ranked43,uniform43,ranked44,uniform44. Recompute native3D multiscale overlap and
require agreement with its stored audited baseline before reporting any views.

Choose twelve directions before outcomes by PCG64 seed92092, independent standard
normal3-vectors normalized to unit length. For each normal, cross with the least
aligned coordinate axis to construct an orthonormal plane basis. All five heads
use exactly these directions; center each head and multiply by the basis inFP64.
No view selection, alignment optimization, perspective, occlusion or pixel bins.
Save normals/bases and every mapped view. Directions sample camera orientation,
not training uncertainty or the actual viewer's camera policy.

Primary descriptive quantity: expected exact-tie Q_NX(15), equal15-neighbor sets
among1799 other panel rows, compared with each own native3D score. Secondary:
inverse-K R_NX AUC and rank-weighted Trustworthiness/Continuity at15 from the
unchanged Card058 helper. Report every view, source breakdown and min/median/max;
no confidence interval across cameras and no historical gate changes. These are
neither B250 on250K references nor full-corpus/pixel/semantic quality.

Controls: orthonormal bases; squared projected distance equals3D squared distance
minus squared normal component; exact collapse viewed along a line returns chance
overlap; planar in-plane view preserves distances; baseline matches audited090.
Independent audit uses direct strict/tied ranks from FP64 distance vectors for
12 fixed rows per head/view and recomputes Q15,T15,C15 without the production
metric helper. Independently reproduce full unique-rank AUC where no exact ties
exist; any ties require explicit audit extension, never silent omission. Recheck
source/input hashes before and after. Preserve partial outputs on any failure.

Resource limit: one CPU-only8GiB/no-swap service, two math threads, total600s
including scorer/audit/controller, hard owner deadline23:50:55Z. It may overlap
Card091's32GiB GPU service (total40GiB); if091 CPU scoring begins after its GPU
ends, the two CPU caps total24GiB, below the48GiB research envelope. No GPU work
or debit; record CPU elapsed separately. The exposed panel and limited cameras
make this a diagnostic, not fresh confirmation or proof of a band's cause.
