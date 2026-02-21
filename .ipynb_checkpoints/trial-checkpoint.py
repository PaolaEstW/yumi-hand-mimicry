from coppeliasim_zmqremoteapi_client import RemoteAPIClient

def connect_to_coppelia():
    print("🔌 Intentando conectar a CoppeliaSim (ZeroMQ Remote API)...")
    client = RemoteAPIClient()
    sim = client.require('sim')  # ver nota abajo
    print("🦾 Conectado a CoppeliaSim (ZeroMQ Remote API)")
    return sim
sim = connect_to_coppelia()
print("🦾 Connected to CoppeliaSim. Sim time:", sim.getSimulationTime())