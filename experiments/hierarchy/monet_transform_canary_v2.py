import numba
from threadpoolctl import threadpool_limits
from hierarchy_common import H
import monet_transform_canary as canary

canary.OUT = H / 'monet-transform-canary-v2'
canary.INTENT = H / 'monet-transform-canary-intent-v2.json'

if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): canary.run()
