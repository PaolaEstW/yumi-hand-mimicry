from zmqRemoteApi import RemoteAPIClient
import numpy as np
import os

class ObjectManager:
    def __init__(self):
        client = RemoteAPIClient()
        self.sim = client.getObject('sim')
        self.loaded_objects = {}  # Diccionario {nombre: handle}

    def load_object(self, stl_name, position=[0,0,0], orientation=[0,0,0]):
        """
        Importa un modelo STL a la escena si no está cargado y lo guarda en loaded_objects.
        """
        if stl_name in self.loaded_objects:
            print(f"⚠️ {stl_name} ya cargado")
            return self.loaded_objects[stl_name]

        # Ruta absoluta del STL
        stl_path = stl_name if os.path.exists(stl_name) else os.path.join(os.getcwd(), stl_name)
        if not os.path.exists(stl_path):
            print(f"❌ STL no encontrado: {stl_path}")
            return None

        # Importar el objeto en la escena
        scale = 0.001  # porque tus STL están en centímetros
        handle = self.sim.importShape(0, stl_path, 0, 0, 0)

        if handle != -1:
            self.sim.scaleObject(handle, scale, scale, scale)
            self.sim.setObjectPosition(handle, -1, position)
            self.sim.setObjectOrientation(handle, -1, orientation)
            self.loaded_objects[stl_name] = handle
            print(f"✅ Cargado {stl_name} en {position}")
            return handle
        else:
            print(f"⚠️ Error al cargar {stl_name}")
            return None

    def move_object(self, stl_name, position, orientation=None):
        """
        Mueve un objeto ya cargado en la escena.
        Si orientation es None, mantiene la orientación actual.
        """
        if stl_name not in self.loaded_objects:
            print(f"⚠️ {stl_name} no cargado todavía, cargando ahora...")
            self.load_object(stl_name, position, orientation if orientation else [0,0,0])
            return

        handle = self.loaded_objects[stl_name]
        self.sim.setObjectPosition(handle, -1, position)
        if orientation is not None:
            self.sim.setObjectOrientation(handle, -1, orientation)
        print(f"➡️ Movido {stl_name} a {position}")

    def get_object_position(self, stl_name):
        """
        Devuelve la posición actual del objeto en la simulación.
        """
        if stl_name in self.loaded_objects:
            handle = self.loaded_objects[stl_name]
            return np.array(self.sim.getObjectPosition(handle, -1))
        else:
            print(f"⚠️ {stl_name} no cargado")
            return None

    def remove_object(self, stl_name):
        """
        Elimina un objeto de la escena.
        """
        if stl_name in self.loaded_objects:
            handle = self.loaded_objects[stl_name]
            self.sim.removeObject(handle)
            del self.loaded_objects[stl_name]
            print(f"🗑️ Eliminado {stl_name}")
        else:
            print(f"⚠️ {stl_name} no cargado")

    def add_target_and_dummy(self, base_path="/YuMi", is_left=True):
        """
        Crea y vincula un dummy y un target a la base del brazo especificado.
        """
        suffix = "l" if is_left else "r"
        dummy_name = f"{base_path}/yumi_{suffix}_dummy"
        target_name = f"{base_path}/yumi_{suffix}_target"

        dummy = self.sim.createDummy(0.01)
        self.sim.setObjectAlias(dummy, dummy_name)

        target = self.sim.createDummy(0.01)
        self.sim.setObjectAlias(target, target_name)

        self.sim.setObjectParent(dummy, self.sim.getObject(base_path), True)
        self.sim.setObjectParent(target, dummy, True)

        print(f"🎯 Dummies creados: {dummy_name}, {target_name}")
        return dummy, target