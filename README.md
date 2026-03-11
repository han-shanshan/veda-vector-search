# access_control_benchmark


Datasets:

MovieLens: https://grouplens.org/datasets/movielens/

Amazon book reviews: https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews
 - 3M book reviews for 212404 unique books
 - Create user-group mapping based on Book_rating: users that reviewed a specific type of books for over x times are funs of that type of books
 - Create ``areas`` based on categories of books
 - Searching: use searching tokens to match title|description|author|category|review_summary|review_text


Yelp open dataset: https://business.yelp.com/data/resources/open-dataset/
Amazon Review Data (2018): https://nijianmo.github.io/amazon/index.html

Access control dataset (respai-lab/orgaccess): 
https://huggingface.co/datasets/respai-lab/orgaccess
https://arxiv.org/pdf/2505.19165

# Build environment

conda create -n veda python=3.11       
conda activate veda               
pip install -r requirements_cpu.txt


/third_party/hnswlib_custom     
pip install --no-build-isolation -e .

  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_PYTHON=ON \
  -DBUILD_TESTING=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$FAISS_PREFIX" \
  -DPython_EXECUTABLE="$(which python)"

#### 3) build (actually compile everything)
cmake --build build -j"$(nproc)"

# 4) install (copies headers & libs into $FAISS_PREFIX)
cmake --install build
