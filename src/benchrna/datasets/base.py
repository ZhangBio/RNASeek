from __future__ import annotations
from typing import List, Dict, Any, Optional, Callable
from torch.utils.data import Dataset
from benchrna.core.schema import Sample

class SampleDataset(Dataset):
    def __init__(self, samples: List[Sample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]
