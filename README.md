# VEDA Access Control Benchmark

This repository explores datasets and evaluation workflows for access-controlled information retrieval. It combines public vector datasets with realistic role-based access-control policies.

## Environment Setup

Create and activate a Python 3.11 Conda environment, then install the CPU dependencies:

```bash
conda create --name veda python=3.11
conda activate veda
pip install -r requirements_cpu.txt
```

Install the customized `hnswlib` package in editable mode:

```bash
cd third_party/hnswlib_custom
pip install --no-build-isolation --editable .
```

## Datasets

### [SIFT-1M](http://corpus-texmex.irisa.fr/)

SIFT-1M is an approximate-nearest-neighbor benchmark containing one million 128-dimensional SIFT image descriptors, 10,000 query vectors, and 100,000 learning vectors. The vectors are stored in `fvecs` format. Its published ground truth gives the 100 nearest base vectors for every query, ordered by squared Euclidean distance.

### PAPER

PAPER comes from the experiments for the [NHQ hybrid-query framework](https://github.com/YujianFu97/NHQ). It contains 2,029,997 200-dimensional embeddings extracted from an academic-paper corpus and 10,000 query vectors. The source corpus also provides affiliation, topic, and publication attributes, although VEDA replaces those attributes with its own access-control workload.

### [Amazon Books Reviews (AMZN)](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews)

AMZN contains approximately three million Amazon reviews covering 212,404 unique books. It is distributed as `books_data.csv`, which includes metadata such as titles, descriptions, authors, publishers, publication dates, and categories, and `Books_rating.csv`, which includes user profiles, ratings, helpfulness votes, review summaries, and review text. VEDA represents each book as a 384-dimensional text embedding.

### OrgAccess

[OrgAccess](https://huggingface.co/datasets/respai-lab/orgaccess) is a synthetic benchmark for evaluating role-based access control in organization-scale LLM systems. Its 70,503 examples span Easy, Medium, and Hard splits and define 40 types of permissions across organizational roles and levels. Each example contains a user role, a structured permission policy, a natural-language request, an expected access decision (`full`, `partial`, or `rejected`), and a rationale. Policies can include departments, access levels, allowed actions, time limits, location restrictions, automation restrictions, and collaboration rights.

## Data Creation

Because the three vector datasets do not include realistic access-control policies, VEDA augments them with role and department permissions derived from OrgAccess. Each role receives access to the union of its assigned departments. We cluster roles in the Easy split to reach the target role count, while leaving the Medium and Hard role sets unmodified.

Block sizes follow a shifted Zipf distribution `(i + s)^(-ζ)`, and the number of blocks assigned to department `j` follows `(j + s′)^(-ζ′)`. Higher skew means that a few departments are associated with substantially more data than the rest.

We use the followiung settings for the datasets.

| Dataset | Data size | Dim. | Type | AC rules | Roles | Permissions | Permission dist. `(s′, ζ′)` | Block dist. `(s, ζ)` | SA w/ oracle idx |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [SIFT-1M](http://corpus-texmex.irisa.fr/) | 1,000,000 | 128 | Image | Medium | 82 | 757 | (2, 1.5) | (1, 1.5) | 11.423 |
| [PAPER](https://github.com/YujianFu97/NHQ) | 2,029,997 | 200 | Text | Hard | 87 | 676 | (2, 1.5) | (1, 2) | 5.255 |
| [AMZN](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) | 212,404 | 384 | Text | Easy | 64 | 641 | (1, 1.5) | (1, 2) | 15.084 |
