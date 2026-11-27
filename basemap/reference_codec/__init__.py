"""Experimental, explicit reference-only codec; no default registration."""
from .codec_lens import ReferenceCodecLens
from .reference_codec import (EncodedReferences, encode_references, decode_references,
                              save_references, load_references, array_identity)

__all__ = ["ReferenceCodecLens", "EncodedReferences", "encode_references",
           "decode_references", "save_references", "load_references", "array_identity"]
