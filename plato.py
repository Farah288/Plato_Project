"""
Starting point for a Plato federated learning training session.
"""

import os
import sys

from plato.servers import registry as server_registry

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

#--- ADD THIS BLOCK ---
from plato.trainers import registry as trainers_registry
from plato.algorithms import registry as algorithms_registry
from plato.servers import registry as servers_registry

# Import your custom classes directly
from DR.dr_trainer import DRTrainer
from DR.dr_fedavg import DRFedAvg, Server as DRServer

# Force the registry to return YOUR classes when asked
# This overrides whatever the TOML file or default logic tries to load
trainers_registry.registered_trainers["DR.dr_trainer.DRTrainer"] = DRTrainer
algorithms_registry.registered_algorithms["DR.dr_fedavg.DRFedAvg"] = DRFedAvg
servers_registry.registered_servers["DR.dr_fedavg.Server"] = DRServer

# Also override the defaults to be safe
trainers_registry.registered_trainers["fedavg"] = DRTrainer
algorithms_registry.registered_algorithms["fedavg"] = DRFedAvg
servers_registry.registered_servers["fedavg"] = DRServer
# ----------------------


def main():
    server = server_registry.get()
    server.run()


if __name__ == "__main__":
    main()
