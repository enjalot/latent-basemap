"""Run the already-qualified scale graph workflow on nested1M contexts."""
import time
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now
import monet_scale_graphs as graph

graph.OUT = H/'monet-scale-graphs1m-v1'
graph.PLAN = H/'monet-scale-graph1m-intent-v1.json'


def run():
    dependency = H/'openalex-local-search-v1'
    while not (dependency/'terminal.json').exists():
        graph.check()
        write(graph.OUT/'progress.json', {'status': 'waiting_for_OpenAlex_query_search_GPU_exit', 'utc': now()})
        time.sleep(5)
    assert read(dependency/'terminal.json')['status'] == 'complete'
    assert read(H/'monet-scale-graphs200k-v1/summary.json')['all_graphs_qualified']
    graph.run()


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
