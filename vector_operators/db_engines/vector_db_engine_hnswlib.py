import os
import pandas as pd
import torch
from constants import DEFAULT_EF_SEARCH
from vector_operators.db_engines.base_vector_db_engine import BaseVectorDBEngine
from sklearn.preprocessing import normalize
import hnswlib_custom as hnswlib


class VectorDBEngineHNSWLIB(BaseVectorDBEngine):
    def __init__(self, gpu_id=0):
        super().__init__()
        self.efConstruction = 100  # for HNSW build
        self.M = 16  # HNSW parameter (controls graph connectivity)
        self.max_elements = 1000000  # upper bound, can be tuned
        if not torch.cuda.is_available():
            self.batch_size = 50
            self.device = "cpu"
        else:
            self.batch_size = 4096
            self.device = f"cuda:{gpu_id}"

    def store_data_to_hnsw_index(self, idx_file_path, data_list, is_plaintext_data, data_ids=None):
        directory = os.path.dirname(idx_file_path)
        if not os.path.exists(directory):
            os.makedirs(directory)
        index = None
        labels_counter = 0
        for i in range(0, len(data_list), self.batch_size):
            end_pos = min(i + self.batch_size, len(data_list))
            batch = data_list[i:end_pos]
            batch_data_ids = data_ids[i:end_pos]
            if is_plaintext_data:
                vectors = self.encoder.generate_vectors(batch, batch_size=self.batch_size)
            else:
                vectors = batch
            # Normalize (same as FAISS normalize_L2)
            vectors = normalize(vectors, norm="l2")
            if index is None:  # Initialize index
                vector_dimension = vectors.shape[1]
                index = hnswlib.Index(space="l2", dim=vector_dimension)
                index.init_index(max_elements=self.max_elements, ef_construction=self.efConstruction, M=self.M)
            index.add_items(vectors, batch_data_ids)
            labels_counter += len(vectors)
        index.save_index(idx_file_path)
        del index

    @staticmethod
    def read_an_hnsw_index(idx_path):
        dim = 384   # default: all-MiniLM-L6-v2
        index = hnswlib.Index(space="l2", dim=dim)
        index.load_index(idx_path)
        return index

    def hnsw_search(self, search_content, index, plaintext_data, is_vector, k=10, efSearch=DEFAULT_EF_SEARCH):
        index.set_ef(efSearch)  # efSearch is query-time tradeoff
        results = self.search_on_a_hnswlib_index(search_content, index, k, is_vector)
        return pd.merge(results, plaintext_data, left_on="ann", right_index=True)

    def search_on_a_hnswlib_index(self, search_content, index, k, is_vector):
        if is_vector:
            search_vector = search_content
        else:
            search_vector = self.encoder.generate_vectors(search_content, batch_size=self.batch_size)
        search_vector = normalize([search_vector], norm="l2")
        labels, distances = index.knn_query(search_vector, k=k)
        return pd.DataFrame({"distances": distances[0], "ann": labels[0]})
