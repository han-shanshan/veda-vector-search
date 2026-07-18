# VEDA Access Control Benchmark

This repository explores datasets and evaluation workflows for access-controlled
information retrieval. It combines public vector datasets with realistic
role-based access-control policies.

## Environment Setup

Create and activate a Python 3.11 Conda environment, then install the CPU
dependencies:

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

| Dataset | Data size | Dim. | Type | AC rules | Roles | Permissions | Permission dist. `(s′, ζ′)` | Block dist. `(s, ζ)` | SA w/ oracle idx |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [SIFT-1M](http://corpus-texmex.irisa.fr/) | 1,000,000 | 128 | Image | Medium | 82 | 757 | (2, 1.5) | (1, 1.5) | 11.423 |
| [PAPER](https://github.com/YujianFu97/NHQ) | 2,029,997 | 200 | Text | Hard | 87 | 676 | (2, 1.5) | (1, 2) | 5.255 |
| [Amazon Books Reviews (AMZN)](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews) | 212,404 | 384 | Text | Easy | 64 | 641 | (1, 1.5) | (1, 2) | 15.084 |

Because no public dataset combines vectors with realistic access-control policies, each dataset is augmented with policies from [OrgAccess](https://huggingface.co/datasets/respai-lab/orgaccess). Each role is granted the union of a set of departments. We use the Easy subset with roles clustered to a target count, while Medium and Hard are unmodified. Block sizes follow a shifted Zipf distribution `(i + s)^(-ζ)`, and the number of blocks assigned to department `j` follows `(j + s′)^(-ζ′)`. Higher skew means that a few departments are associated with substantially more data than the rest.

## Environment Setup

## Datasets

### Amazon Books Reviews

- [Amazon Books Reviews on Kaggle](https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews)
- Contains approximately 3 million reviews for 212,404 unique books.
- User-to-group mappings can be derived from `Book_rating` activity. For
  example, users who review books in a category more than a configurable
  threshold can be treated as members of that category's interest group.
- Access-control areas can be defined using book categories.
- Search tokens can be matched against the following fields:
  `title`, `description`, `author`, `category`, `review_summary`, and
  `review_text`.

### Additional Review Datasets

- [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html)

### OrgAccess

- [OrgAccess dataset on Hugging Face](https://huggingface.co/datasets/respai-lab/orgaccess)
- [OrgAccess paper](https://arxiv.org/pdf/2505.19165)
