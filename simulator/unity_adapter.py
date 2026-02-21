from typing import List

import grpc

from proto import simulator_pb2, simulator_pb2_grpc
from simulator.adapter import SimulatorAdapter


class UnityAdapter(SimulatorAdapter):

    def __init__(self, host: str = "localhost", port: int = 50051):
        self._host = host
        self._port = port
        self._channel = None
        self._stub = None

    def connect(self) -> None:
        self._channel = grpc.insecure_channel(f"{self._host}:{self._port}")
        self._stub = simulator_pb2_grpc.SimulatorServiceStub(self._channel)

    def disconnect(self) -> None:
        if self._channel:
            self._channel.close()
        self._channel = None
        self._stub = None

    # --- Simulation state ---

    def get_simulation_time(self) -> float:
        resp = self._stub.GetSimulationTime(simulator_pb2.Empty())
        return resp.value

    # --- Object query ---

    def get_object(self, path: str) -> int:
        req = simulator_pb2.GetObjectRequest(path=path)
        resp = self._stub.GetObject(req)
        return resp.handle

    def get_object_position(self, handle: int, reference: int) -> List[float]:
        req = simulator_pb2.GetObjectPositionRequest(
            handle=handle, reference=reference)
        resp = self._stub.GetObjectPosition(req)
        return [resp.position.x, resp.position.y, resp.position.z]

    def get_object_alias(self, handle: int, index: int) -> str:
        req = simulator_pb2.GetObjectAliasRequest(handle=handle, index=index)
        resp = self._stub.GetObjectAlias(req)
        return resp.value

    # --- Object manipulation ---

    def set_object_position(self, handle: int, reference: int,
                            position: List[float]) -> None:
        req = simulator_pb2.SetObjectPositionRequest(
            handle=handle,
            reference=reference,
            position=simulator_pb2.Vector3(
                x=position[0], y=position[1], z=position[2]))
        self._stub.SetObjectPosition(req)

    def set_object_orientation(self, handle: int, reference: int,
                               orientation: List[float]) -> None:
        req = simulator_pb2.SetObjectOrientationRequest(
            handle=handle,
            reference=reference,
            orientation=simulator_pb2.Vector3(
                x=orientation[0], y=orientation[1], z=orientation[2]))
        self._stub.SetObjectOrientation(req)

    def set_object_alias(self, handle: int, alias: str) -> None:
        req = simulator_pb2.SetObjectAliasRequest(handle=handle, alias=alias)
        self._stub.SetObjectAlias(req)

    def set_object_parent(self, child: int, parent: int,
                          maintain_pose: bool) -> None:
        req = simulator_pb2.SetObjectParentRequest(
            child=child, parent=parent, maintain_pose=maintain_pose)
        self._stub.SetObjectParent(req)

    def scale_object(self, handle: int, sx: float, sy: float,
                     sz: float) -> None:
        req = simulator_pb2.ScaleObjectRequest(
            handle=handle, sx=sx, sy=sy, sz=sz)
        self._stub.ScaleObject(req)

    # --- Object creation / deletion ---

    def create_dummy(self, size: float) -> int:
        req = simulator_pb2.CreateDummyRequest(size=size)
        resp = self._stub.CreateDummy(req)
        return resp.handle

    def import_shape(self, flags: int, path: str,
                     sx: float, sy: float, sz: float) -> int:
        req = simulator_pb2.ImportShapeRequest(
            flags=flags, path=path, sx=sx, sy=sy, sz=sz)
        resp = self._stub.ImportShape(req)
        return resp.handle

    def remove_object(self, handle: int) -> None:
        req = simulator_pb2.RemoveObjectRequest(handle=handle)
        self._stub.RemoveObject(req)

    # --- Joint control ---

    def set_joint_target_position(self, handle: int, angle: float) -> None:
        req = simulator_pb2.SetJointTargetPositionRequest(
            handle=handle, angle=angle)
        self._stub.SetJointTargetPosition(req)

    def get_joint_position(self, handle: int) -> float:
        req = simulator_pb2.GetJointPositionRequest(handle=handle)
        resp = self._stub.GetJointPosition(req)
        return resp.value
