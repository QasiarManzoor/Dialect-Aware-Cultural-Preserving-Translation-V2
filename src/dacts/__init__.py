"""DACTS: Dialect-Aware Cultural-preserving Translation via Selective fusion."""
from .framework import (DACTS, DialectIdentifier, LexicalTransferTable,
                        FuzzyMemoryRetriever, SelectiveFusionGate, CULTURAL_MARKERS)
from .lm import NgramLM
from .data import load_train, load_dev, load_test, normalize, DIALECTS, NREF

__version__ = "1.0.0"
__all__ = ["DACTS", "DialectIdentifier", "LexicalTransferTable", "FuzzyMemoryRetriever",
           "SelectiveFusionGate", "CULTURAL_MARKERS", "NgramLM",
           "load_train", "load_dev", "load_test", "normalize", "DIALECTS", "NREF"]
