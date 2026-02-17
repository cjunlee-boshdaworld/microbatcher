import os
import torch

# Shared Config between MLP and CNN
DEVICE = os.getenv("DEVICE", "cpu")
DTYPE = torch.float32
REQUEST_TIMEOUT_MS = 5000
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_BATCH_EVENTS = True

# MLP
MLP_INPUT_DIM = # Some number
MLP_NUM_CLASSES = # Some number
MLP_MAX_BATCH_SIZE = 32
MLP_MAX_WAIT_MS = 5

# CNN
CNN_IMAGE_H = 28
CNN_IMAGE_W = 28
CNN_CHANNELS = 1
CNN_NUM_CLASSES = 10
CNN_MAX_BATCH_SIZE = 16
CNN_MAX_WAIT_MS = 10

# Health/Metrics settings
ENABLE_HEALTH_ENDPOINT = True
ENABLE_METRICS = True