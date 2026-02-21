from typing import List

from simulator.adapter import SimulatorAdapter


class CoppeliaSimAdapter(SimulatorAdapter):

    def __init__(self, host: str = "localhost", port: int = 23000):
        self._host = host
        self._port = port
        self._client = None
        self._sim = None

    def connect(self) -> None:
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient
        self._client = RemoteAPIClient(host=self._host, port=self._port)
        self._sim = self._client.getObject("sim")

    def disconnect(self) -> None:
        self._client = None
        self._sim = None

    # --- Simulation state ---

    def get_simulation_time(self) -> float:
        return self._sim.getSimulationTime()

    # --- Object query ---

    def get_object(self, path: str) -> int:
        return self._sim.getObject(path)

    def get_object_position(self, handle: int, reference: int) -> List[float]:
        return self._sim.getObjectPosition(handle, reference)

    def get_object_alias(self, handle: int, index: int) -> str:
        return self._sim.getObjectAlias(handle, index)

    # --- Object manipulation ---

    def set_object_position(self, handle: int, reference: int,
                            position: List[float]) -> None:
        self._sim.setObjectPosition(handle, reference, position)

    def set_object_orientation(self, handle: int, reference: int,
                               orientation: List[float]) -> None:
        self._sim.setObjectOrientation(handle, reference, orientation)

    def set_object_alias(self, handle: int, alias: str) -> None:
        self._sim.setObjectAlias(handle, alias)

    def set_object_parent(self, child: int, parent: int,
                          maintain_pose: bool) -> None:
        self._sim.setObjectParent(child, parent, maintain_pose)

    def scale_object(self, handle: int, sx: float, sy: float,
                     sz: float) -> None:
        self._sim.scaleObject(handle, sx, sy, sz)

    # --- Object creation / deletion ---

    def create_dummy(self, size: float) -> int:
        return self._sim.createDummy(size)

    def import_shape(self, flags: int, path: str,
                     sx: float, sy: float, sz: float) -> int:
        return self._sim.importShape(flags, path, sx, sy, sz)

    def remove_object(self, handle: int) -> None:
        self._sim.removeObject(handle)

    # --- Joint control ---

    def set_joint_target_position(self, handle: int, angle: float) -> None:
        self._sim.setJointTargetPosition(handle, angle)

    def get_joint_position(self, handle: int) -> float:
        return self._sim.getJointPosition(handle)
