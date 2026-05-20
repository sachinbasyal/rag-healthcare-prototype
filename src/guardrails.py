from __future__ import annotations
from typing import List, Dict, Any


def should_abstain(hits: List[Dict[str, Any]], min_score: float = 0.35, min_hits: int = 1) -> tuple[bool, str]:
  if len(hits) < min_hits:
      return True, "No sufficient retrieved sources."
  top = hits[0]["score"] if hits else 0.0
  if top < min_score:
      return True, f"Top retrieval score too low ({top:.3f} < {min_score})."
  return False, ""
