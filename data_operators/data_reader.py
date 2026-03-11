import os
import pandas as pd
from constants import MOVIE_LENS_DATASET_NAMES, AMAZON_BOOK_REVIEW_DATA_NAMES
import re


class DataReader:
    def __init__(self):
        pass

    def read_category_ids_data(self, data_type, data_subset_type):
        data = self.read_raw_data(data_type, data_subset_type)
        if data_type in MOVIE_LENS_DATASET_NAMES:
            return self.process_movie_data(data)
        if data_type in AMAZON_BOOK_REVIEW_DATA_NAMES:
            return self.process_book_review_data(data)

    @staticmethod
    def read_raw_data(data_type, data_subset_type):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = f"{current_dir}/../data/{data_type}/{data_subset_type}"
        if os.path.exists(f'{data_path}.csv'):
            data = pd.read_csv(f'{data_path}.csv')
        elif os.path.exists(f'{data_path}.dat'):
            if data_subset_type == "movies":
                data = pd.read_csv(f'{data_path}.dat', delimiter="::", engine='python',
                                   encoding='ISO-8859-1', names=['movieId', 'title', 'genres'])
            elif data_subset_type == "tags":
                data = pd.read_csv(f'{data_path}.dat', delimiter="::", engine='python',
                                   encoding='ISO-8859-1', names=['userId', 'movieId', 'tag', 'timestamp'])
            else:
                raise ValueError(f"wong data subset type: {data_subset_type}")
        else:
            raise ValueError(f"File not found: {data_path}.csv or {data_path}.dat")
        if data_type in AMAZON_BOOK_REVIEW_DATA_NAMES:
            data['book_id'] = range(1, len(data) + 1)
        return data

    @staticmethod
    def process_movie_data(data):
        data['genres'] = data['genres'].str.split('|')  # Split genres into separate rows
        movies_expanded = data.explode('genres')
        genre_groups = movies_expanded.groupby('genres')['movieId'].apply(list).reset_index()
        genre_groups['num'] = genre_groups['movieId'].apply(len)
        return genre_groups

    @staticmethod
    def process_book_review_data(data):
        def process_categories(category_str):
            category_str = category_str.lower()
            category_str = re.sub(r'\([^)]*\)', '', category_str)
            category_str = category_str.strip("[]'")
            category_str = category_str.replace('.', '').replace(' & ', '|').replace(', ', '|').replace('\"', '')
            categories = [category.strip() for category in category_str.split('|')]
            # Filter out categories that consist only of numbers and '-'
            # categories = [category for category in categories if not re.match(r'^[\d-]+$', category)]
            # for i in range(len(categories)):
            #     idx = categories[i].find("'s ")
            #     if idx >= 0:
            #         categories[i] = categories[i][:idx]
            #     idx = categories[i].find("s' ")
            #     if idx >= 0:
            #         categories[i] = categories[i][:idx]
            return categories

        data = data.dropna(subset=['categories'])
        data.loc[:, 'categories'] = data['categories'].apply(process_categories)
        data = data[data['categories'].apply(len) > 0]  # Keep only rows with non-empty categories
        book_data_expanded = data.explode('categories')
        category_groups = book_data_expanded.groupby('categories')['book_id'].apply(list).reset_index()
        category_groups['num'] = category_groups['book_id'].apply(len)
        # category_groups = category_groups[category_groups['num'] > 5]
        # df = category_groups.sort_values(by='num', ascending=False)
        # print(df)
        return category_groups

    ################## below: to double check #############################
    def read_data_from_file(self, file_path, retrieved_col_name="all"):  # "all": retrieve all column
        file_type = file_path.split(".")[-1].lower()
        if file_type.lower() == "txt":
            return self.read_data_from_txt_file(file_path=file_path, retrieved_col_name=retrieved_col_name)
        if file_type.lower() == "csv" or file_type.lower() == "data":
            df = pd.read_csv(file_path)
        elif file_type.lower() == "xlsx":
            df = pd.read_excel(file_path)
        else:
            raise TypeError(f"file type {file_type} does not exist. ")
        if retrieved_col_name == "all":
            return df
        column_name_exist_flag = False
        for column in df.columns.tolist():
            if retrieved_col_name.lower() in column.lower():
                column_name_exist_flag = True
                if retrieved_col_name != column:
                    retrieved_col_name = column
                break
        if not column_name_exist_flag:
            raise ValueError(f"Column name {retrieved_col_name} does not exist. ")
        return [word for word in list(set(df[retrieved_col_name])) if type(word) is str]

    def read_data_from_txt_file(self, file_path, retrieved_col_name=""):
        # the txt file only contain values in the knowledge column;
        # the file is created by copying the knowledge column from the original data file
        raw_data = self.read_data_file(file_path)
        data_list = raw_data.split("\"\n\"")
        if len(retrieved_col_name) > 0 and retrieved_col_name.lower() == data_list[0].lower():
            data_list = data_list[1:]
        if data_list[0].startswith("\""):
            data_list[0] = data_list[0][1:]
        if data_list[-1].endswith("\""):
            data_list[-1] = data_list[-1][:-1]
        return data_list

    @staticmethod
    def read_data_file(file_path):
        with open(file_path, 'r') as file:
            content = file.read()
        return content
