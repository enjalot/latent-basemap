"""Stable-identity uniform-volume control inside a three-dimensional unit ball."""
import numpy as np


def random_ball3(ids):
    def mix(x):
        x = x+np.uint64(0x9E3779B97F4A7C15)
        x = (x^(x >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x = (x^(x >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        return x^(x >> np.uint64(31))
    a = mix(np.asarray(ids, np.uint64)^np.uint64(42))
    b = mix(a)
    c = mix(b)
    angle = 2*np.pi*(a >> np.uint64(11)).astype(np.float64)/2**53
    z = 2*(b >> np.uint64(11)).astype(np.float64)/2**53-1
    radius = ((c >> np.uint64(11)).astype(np.float64)/2**53)**(1/3)
    radial = np.sqrt(np.maximum(0, 1-z*z))
    return radius[:, None]*np.column_stack((radial*np.cos(angle), radial*np.sin(angle), z))
