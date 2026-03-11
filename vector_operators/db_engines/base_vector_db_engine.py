import os
from abc import ABC, abstractmethod
import faiss
import numpy as np
import pandas as pd
from constants import DEFAULT_EF_SEARCH, IDX_TYPE_HNSW, IDX_TYPE_FLAT
from vector_operators.vector_operator_utils import Encoder


class BaseVectorDBEngine(ABC):
    def __init__(self):
        self.encoder = Encoder()
        self.batch_size = -1

    @abstractmethod
    def store_data_to_hnsw_index(self, idx_file_path, data_list, is_plaintext_data, data_ids=None):
        pass

    @staticmethod
    def read_an_hnsw_index(idx_path):
        pass

    @staticmethod
    def read_a_leftover_index(idx_path):
        return faiss.read_index(idx_path)

    @abstractmethod
    def hnsw_search(self, search_content, index, plaintext_data, is_vector, k=10, efSearch=DEFAULT_EF_SEARCH):
        pass

    def store_leftover_data_as_vectors(self, idx_file_path, data_list, is_plaintext_data):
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
                index = faiss.IndexFlatL2(vector_dimension)
            faiss.normalize_L2(vectors)  # Normalize and add to index
            index.add(vectors)  # Ensure correct dtype
            # index.add(vectors.astype(np.float32))  # Ensure correct dtype
            # print(f"batch {i} finished")
            del vectors
        faiss.write_index(index, idx_file_path)
        del index

    def leftover_search(self, search_content, index, plaintext_data_df, is_vector, k=10):  # index.ntotal
        results = self.search_on_a_faiss_index(search_content, index, k, is_vector, batch_size=self.batch_size)
        # join by: df1.ann == data.index
        return pd.merge(results, plaintext_data_df, left_on='ann', right_index=True)

    def search_on_a_faiss_index(self, search_content, index, k, is_vector, batch_size):
        if is_vector:
            search_vector = search_content
        else:
            search_vector = self.encoder.generate_vectors(search_content, batch_size=batch_size)
        _vector = np.array([search_vector])
        faiss.normalize_L2(_vector)
        distances, ann = index.search(_vector, k=k)  # search for k nearest neighbours
        # distances, indices = index.search(query_vector, k)
        return pd.DataFrame({'distances': distances[0], 'ann': ann[0]})