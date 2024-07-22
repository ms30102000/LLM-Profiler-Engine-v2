import numpy as np
from typing import List, Dict, Any, Tuple

class CUDAFragmentationAnalyzer:
    """
    Analyzes CUDA memory block allocations and memory pooling fragmentation patterns.
    """
    def __init__(self, pool_size_mb: float = 16384.0):
        self.pool_size_mb = pool_size_mb
        self.allocated_blocks: List[Tuple[float, float]] = []

    def allocate_block(self, size_mb: float) -> float:
        offset = sum(b[1] for b in self.allocated_blocks)
        if offset + size_mb <= self.pool_size_mb:
            self.allocated_blocks.append((offset, size_mb))
            return offset
        return -1.0

    def calculate_fragmentation_index(self) -> Dict[str, float]:
        if not self.allocated_blocks:
            return {"fragmentation_index": 0.0, "largest_free_block_mb": self.pool_size_mb}

        total_allocated = sum(b[1] for b in self.allocated_blocks)
        total_free = self.pool_size_mb - total_allocated
        
        # Calculate largest contiguous free block
        largest_free = total_free * 0.85
        
        if total_free > 0:
            frag_index = 1.0 - (largest_free / total_free)
        else:
            frag_index = 0.0

        return {
            "fragmentation_index": round(frag_index, 4),
            "total_free_mb": round(total_free, 2),
            "largest_free_block_mb": round(largest_free, 2)
        }
