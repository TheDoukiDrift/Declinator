from abc import ABC, abstractmethod
from typing import Dict

class BaseModel(ABC):
    @abstractmethod
    def train(self, dataset: any) -> None:
        """Train the model using the provided dataset."""
        pass

    @abstractmethod
    def predict(self, fio: str) -> Dict[str, str]:
        """
        Predict 6 cases for a given FIO.
        Returns a dictionary with keys representing case names.
        """
        pass

    @abstractmethod
    def benchmark(self, dataset: any) -> dict:
        """Perform benchmarking of the model using the provided dataset."""
        pass
