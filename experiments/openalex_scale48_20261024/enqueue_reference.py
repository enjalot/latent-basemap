"""Independent insertion and exact retrieval stages for a frozen reference map."""
from .common import *
from .jobs import spec
from .queue import enqueue
import sys


def run(name, prefix, score_module="reference_score"):
    fp = ROOT/'fits'/name/'fit.json'
    prep = ROOT/'data/reference-only-queries'/name/'complete.json'
    def add(suffix, module, args, output, dependencies, gpu=False, seconds=180, memory=10):
        p = spec(prefix+'-'+suffix, MODULE+'.'+module, args, gpu=gpu, seconds=seconds,
            threads=4, memory=memory, disk=.05, outputs=[output])
        enqueue(p, dependencies=dependencies, priority=15 if gpu else 30)
    add('prepare','reference_queries',['prepare',name],prep,[fp],seconds=300,memory=16)
    placements = {}
    for method in ['micro_source10','queryfermi_source10','querygeometry_source15_r1']:
        output = ROOT/'placements'/name/method/'dev_queries.00000000-4096.json'
        placements[method] = output
        if method == 'querygeometry_source15_r1':
            add('geometry','reference_geometry',[name],output,
                [prep,placements['micro_source10'],placements['queryfermi_source10']],seconds=300,memory=16)
        else:
            add(method,'reference_queries',[method,name],output,[prep],gpu=method.startswith('queryfermi'))
        # Fit determines the exact panel; the universally present summary receipt
        # is verified by the scorer itself, while the controller verifies success.
        p=spec(prefix+'-score-'+method,MODULE+'.'+score_module,[name,method],gpu=True,
            seconds=300,threads=4,memory=16,disk=.06)
        enqueue(p,dependencies=[output],priority=20)


if __name__ == '__main__':
    run(*sys.argv[1:])
