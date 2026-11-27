"""Prospective operational amendment; original scientific contracts stay immutable."""
from .common import *
CONTRACT=ROOT/'operational-contract-v2.json'
def contract():
    c=read(CONTRACT)
    checked(c['original_contract'])
    return c
