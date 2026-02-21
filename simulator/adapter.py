from abc import ABC, abstractmethod
from typing import List

WORLD_FRAME = -1


class SimulatorAdapter(ABC):
    """Abstract interface for simulator backends (CoppeliaSim, Unity, etc.)."""

    # --- Connection lifecycle ---

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    # --- Simulation state ---

    @abstractmethod
    def get_simulation_time(self) -> float:
        ...

    # --- Object query ---

    @abstractmethod
    def get_object(self, path: str) -> int:
        ...

    @abstractmethod
    def get_object_position(self, handle: int, reference: int) -> List[float]:
        ...

    @abstractmethod
    def get_object_alias(self, handle: int, index: int) -> str:
        ...

    # --- Object manipulation ---

    @abstractmethod
    def set_object_position(self, handle: int, reference: int,
                            position: List[float]) -> None:
        ...

    @abstractmethod
    def set_object_orientation(self, handle: int, reference: int,
                               orientation: List[float]) -> None:
        ...

    @abstractmethod
    def set_object_alias(self, handle: int, alias: str) -> None:
        ...

    @abstractmethod
    def set_object_parent(self, child: int, parent: int,
                          maintain_pose: bool) -> None:
        ...

    @abstractmethod
    def scale_object(self, handle: int, sx: float, sy: float,
                     sz: float) -> None:
        ...

    # --- Object creation / deletion ---

    @abstractmethod
    def create_dummy(self, size: float) -> int:
        ...

    @abstractmethod
    def import_shape(self, flags: int, path: str,
                     sx: float, sy: float, sz: float) -> int:
        ...

    @abstractmethod
    def remove_object(self, handle: int) -> None:
        ...

    # --- Joint control ---

    @abstractmethod
    def set_joint_target_position(self, handle: int, angle: float) -> None:
        ...

    @abstractmethod
    def get_joint_position(self, handle: int) -> float:
        ...
