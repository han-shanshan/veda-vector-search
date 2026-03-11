import os
import faiss
import pandas as pd
import torch
from constants import DEFAULT_EF_SEARCH
from vector_operators.db_engines.base_vector_db_engine import BaseVectorDBEngine


class VectorDBEngineFaiss(BaseVectorDBEngine):
    def __init__(self, gpu_id=0):
        super().__init__()
        self.efConstruction = 100  # for HNSW
        self.M = 16  # for HNSW
        if not torch.cuda.is_available():
            self.batch_size = 100  # for cpu
            self.device = "cpu"
        else:
            self.batch_size = 4096  # 4096  # 32000
            self.device = f"cuda:{gpu_id}"

    def store_data_to_hnsw_index(self, idx_file_path, data_list, is_plaintext_data, data_ids=None):
        directory = os.path.dirname(idx_file_path)
        if not os.path.exists(directory):
            os.makedirs(directory)
        index = None
        for i in range(0, len(data_list), self.batch_size):
            # if (i + 1) % (10 * self.batch_size) == 0:
            #     print(f"#{i} batch")
            end_pos = min(i + self.batch_size, len(data_list))
            batch = data_list[i:end_pos]
            if is_plaintext_data:
                vectors = self.encoder.generate_vectors(batch, batch_size=self.batch_size)
            else:
                vectors = batch
            # For text retrieval in RAG, normalizing the vectors is generally recommended when using HNSW or any
            # other FAISS index.
            if index is None:  # Initialize index with the first batch's dimension
                vector_dimension = vectors.shape[1]
                index = faiss.IndexHNSWFlat(vector_dimension, self.M)  # L2 distance
                index.hnsw.efConstruction = self.efConstruction  # efConstruction  # Tune for build time/accuracy
            faiss.normalize_L2(vectors)  # Normalize and add to index
            index.add(vectors)  # Ensure correct dtype
            # index.add(vectors.astype(np.float32))  # Ensure correct dtype
            # print(f"batch {i} finished")
            del vectors
        faiss.write_index(index, idx_file_path)
        del index

    @staticmethod
    def read_an_hnsw_index(idx_path):
        return faiss.read_index(idx_path)

    def hnsw_search(self, search_content, index, plaintext_data, is_vector, k=10, efSearch=DEFAULT_EF_SEARCH):
        # print(f"    hnsw index size: {index.ntotal}|{idx_path}")
        if k <= int(efSearch / 2):
            index.hnsw.efSearch = efSearch
        else:
            index.hnsw.efSearch = 2 * k
        results = self.search_on_a_faiss_index(search_content, index, k, is_vector)
        return pd.merge(results, plaintext_data, left_on='ann', right_index=True)  # join by: df1.ann == data.index
