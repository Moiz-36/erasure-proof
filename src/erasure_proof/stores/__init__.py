"""Store adapters: one plug-in per place where a person's data can live."""

from erasure_proof.stores.base import Store
from erasure_proof.stores.qdrant import QdrantStore

__all__ = ["QdrantStore", "Store"]
