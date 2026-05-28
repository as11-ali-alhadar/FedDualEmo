# src/federated/__init__.py
"""Federated learning components."""
from src.federated.client import FederatedClient
from src.federated.fedavg import FedAvgServer
from src.federated.feddualemo_server import FedDualEmoServer
from src.federated.fedprox import FedProxServer
from src.federated.server import BaseServer

__all__ = [
    "BaseServer",
    "FederatedClient",
    "FedAvgServer",
    "FedProxServer",
    "FedDualEmoServer",
]
