"""Campaign-level questions, decision criteria and staged numerical gates."""
from .common import *


def main():
    path=ROOT/'registrations/research-questions-v1.json'
    immutable(path,dict(status='registered',name='Scale, Explained',campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),questions=[
            dict(number=1,question='Do the selected methods transfer to untouched query families and remain useful when the actual4M map initialization changes?',
                actions=['Reserve fresh4096 plus reserve4096 using the complete retained identity inventory.',
                    'Freeze methods and metrics before fresh numerical evaluation.',
                    'Audit seed influence; use explicitly labelled initialization perturbations if random_state is ineffective.',
                    'Evaluate the exact actual4M-support/direct512/cold1000/4M-reference map and conditional repeats.'],
                controls=['coarse neural map','reference fit plus four-start search','halving8to4 search','crossfit195 router','worst195 router'],
                gate='Fresh primary contrast halving8to4 versus four-start: B15 gain>=0.001 and paired95% lower>0; other five recall-budget lower bounds>=-0.002. Keep failures and distinguish conditional sensitivity from independent upstream-teacher replication.'),
            dict(number=2,question='How much of the hard-query tail can better tile selection recover at the same requests and payload?',
                actions=['Exact cost-matched oracle diagnostic with full mandatory query owner.',
                         'Use source-only features to predict useful fine cells if meaningful headroom remains.',
                         'Select on development identities; freeze before fresh confirmation.'],
                gate='Primary coverage oracle gap on fixed hard5% cohort>0.05 with paired95% lower>0 prioritizes prediction. Deployable candidate must preserve per-query bulk12 payload cap, max8 hierarchy requests, mean request ratio<=2, and all six recall-budget lower bounds>=-0.002; hard-tail gains do not rescue an all-query failure.'),
            dict(number=3,question='Does the pinned UMAP scale regression come from negative-window fraction, optimization exposure, or insertion?',
                datasets=['openalex-denseon','jina-fineweb-en'],
                actions=['Bind exact UMAP0.6 code and SciPy/BLAS environment.',
                         'Compare fixed200k and fixed10%-of-support negative windows at2M/4M; register any additional5% controls.',
                         'Hold graph and initialization fixed within support and save initialization witnesses.',
                         'Measure positive activations and negative attempts; isolate completed-schedule budget from common-schedule continuation.',
                         'Score fitted-support and independent-insertion panels separately.'],
                gate='Require paired improvement on the fixed heldout panel without hiding fitted-versus-inserted disagreement. A window explanation needs a reproducible controlled effect at4M and a second-dataset check; descriptive defaults alone do not establish causality.'),
            dict(number=4,question='Do density adjustment, selective query search and routing retain their individual benefits when combined, including total cost?',
                actions=['Start from the existing linear-radius-density actual4M map and run halving8to4 placement on its transformed coordinates.',
                         'Rebuild coordinate-dependent fine cells and routing indexes; old membership cannot be reused silently after moving references.',
                         'Evaluate density, all six recall budgets, source excess, inverse-budget tails, geometry and ownership together.',
                         'Measure training/index construction, source lookup, placement, routing, ranking and payload separately; report cached and uncached components.',
                         'Only admit3D after the2D composition is qualified and a specific remaining geometric limitation justifies it.'],
                gate='Ownership violations=0; six paired recall-budget lower bounds>=-0.002 against the undeformed pipeline; mean density-correlation gain>=0.005 with owner-bootstrap uncertainty reported. A density interval spanning zero is inconclusive. Maintain routing request/payload guards. Justify3D using an explicit quality-versus-memory/latency comparison; no automatic larger run.'),
        ],cross_cutting=bind(ROOT/'registrations/support-update-factorial-v1.json'),
        common_rules=['No fresh-data tuning','Failure receipts and partial costs retained','No historical artifact mutation',
                      'Conditional query intervals do not quantify seed variation','Each numerical experiment receives bound inputs and its own frozen spec before launch'],
        completed_definition='All four questions receive executed, evidence-linked analyses, including negative/inconclusive findings, the update-budget factorial, and a justified3D decision. A queued job is not a completed result.'))
    print(path)


if __name__=='__main__':main()
