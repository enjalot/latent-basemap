"""The LAN server's range handler (~/.local/bin/moonshine_range_server.py, imported read-only) with Nagle's algorithm
disabled, serving one folder read-only: rangeserve.py <dir> <port>. Keep-alive range requests to the stock server stall
~40 ms each (Nagle on the server's split header/body writes against the client's delayed ACK)."""
import importlib.util, sys
from functools import partial
from http.server import ThreadingHTTPServer
spec = importlib.util.spec_from_file_location('mrs', '/home/enjalot/.local/bin/moonshine_range_server.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
class H(m.RangeHandler):
    disable_nagle_algorithm = True
    def log_message(self, *a):
        pass
ThreadingHTTPServer(('0.0.0.0', int(sys.argv[2])), partial(H, directory=sys.argv[1])).serve_forever()
