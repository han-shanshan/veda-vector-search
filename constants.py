import math

ABS_AREAS_FILE = 'abs-areas'
INDIVIDUAL_AC_AREAS_FILE = 'individual-ac-areas'
ID_TO_AC_POLICIES_FILE = 'id-to-ac-policies'
LEFTOVER_DATA_FILE = 'leftover-data'
POLICY_DATA_ID_DICT_FILE = 'policy-data-ids'
MOVIE_LENS_DATASET_NAMES = ['ml-1m', 'ml-10M100K', 'ml-32m', 'ml-latest-small', 'test-movie']
AMAZON_BOOK_REVIEW_DATA_NAMES = ["amazon-books-reviews", "amazon-books-reviews-10x", "test-amazon-books-reviews"]
IDX_TYPE_FLAT = "flat"
IDX_TYPE_HNSW = "hnsw"
HNSW_ENGINE_TYPE_HNSWLIB = "hnswlib"
HNSW_ENGINE_TYPE_FAISS = "faiss"
DEFAULT_EF_SEARCH = 100
CONSTANT_IN_COST_FUNCTION = DEFAULT_EF_SEARCH * math.log2(DEFAULT_EF_SEARCH)
M_FOR_LOG_D = 1

LATTICE_CREATION_ORIGINAL = "original_lattice_creation"
LATTICE_WITH_BOUNDED_INTERSECTION_SIZE = "node_size_bounded"
LATTICE_CREATION_WITH_FIXED_NUMBER_OF_LAYERS = "fixed_num_of_layers"


WITH_ALPHA_STRATEGIES = [50, 51, 55, 56, 57, 59,  ]
