from models.v_1_0_0.model_v_1_0_0 import get_registration_infos as get_registration_infos_v_1_0_0
from models.v_1_1_0.model_v_1_1_0 import get_registration_infos as get_registration_infos_v_1_1_0

class Models_Registery:
    def __init__(self):
        self.models : list = []

        self.register_models()

    def register_model(self, infos : dict):
        self.models.append(infos)

    def register_models(self):
        self.register_model(get_registration_infos_v_1_0_0())
        self.register_model(get_registration_infos_v_1_1_0())

models_registery = Models_Registery()
