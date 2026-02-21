import os

from simulator.adapter import SimulatorAdapter


def create_simulator(backend: str = None, **kwargs) -> SimulatorAdapter:
    """Create and connect a simulator adapter.

    Args:
        backend: "coppeliasim" or "unity". Falls back to SIMULATOR_BACKEND
                 env var, then defaults to "coppeliasim".
        **kwargs: Passed to the adapter constructor (e.g. host, port).
    """
    if backend is None:
        backend = os.environ.get("SIMULATOR_BACKEND", "coppeliasim")

    backend = backend.lower()

    if backend == "coppeliasim":
        from simulator.coppeliasim_adapter import CoppeliaSimAdapter
        adapter = CoppeliaSimAdapter(**kwargs)
    elif backend == "unity":
        from simulator.unity_adapter import UnityAdapter
        adapter = UnityAdapter(**kwargs)
    else:
        raise ValueError(f"Unknown simulator backend: {backend}")

    adapter.connect()
    return adapter
