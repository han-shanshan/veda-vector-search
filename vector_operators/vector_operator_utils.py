import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class SingletonSentenceTransformer:
    _instance = None

    @staticmethod
    def get_instance():
        if SingletonSentenceTransformer._instance is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"device = {torch.cuda.is_available()}-{device}")
            # print(f"Using device for SentenceTransformer: {device}")
            SingletonSentenceTransformer._instance = SentenceTransformer("all-MiniLM-L6-v2", device=device)
        return SingletonSentenceTransformer._instance


class Encoder:
    def __init__(self):
        self.encoder = SingletonSentenceTransformer.get_instance()

    def generate_vectors(self, data_list, batch_size=1):
        return self.encoder.encode(data_list, batch_size=batch_size,
                                   convert_to_numpy=True, truncate=True).astype(np.float32)
