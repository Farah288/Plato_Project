"""
MaskCrypt: Federated Learning with Selective Homomorphic Encryption.
"""

import sys
import os

import maskcrypt_client
import maskcrypt_server
import maskcrypt_trainer
from maskcrypt_callbacks import MaskCryptCallback

#To find DR folder 
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from plato.datasources import registry as datasources_registry
from plato.datasources import dr_datasource

datasources_registry.registered_datasources["DRDataSource"] = dr_datasource


def main():
    """A Plato federated learning training session using selective homomorphic encryption."""
    trainer = maskcrypt_trainer.Trainer
    client = maskcrypt_client.create_client(
        trainer=trainer, callbacks=[MaskCryptCallback]
    )
    server = maskcrypt_server.Server(trainer=trainer)

    server.run(client)


if __name__ == "__main__":
    main()
