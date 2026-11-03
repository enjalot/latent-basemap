"""Compatibility entrypoint for restore commands in frozen archive receipts."""
from .archive import restore
import sys


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1]=='restore', 'Usage: checkpoint_archive restore FIT_NAME'
    restore(sys.argv[2])
