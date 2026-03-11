import json
import os
import pandas as pd
import ast
import pickle


def store_tuple_set_dictionary(file_path, dictionary):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as file:
        pickle.dump(dictionary, file)  # overwrite if exists


def write_a_dictionary_to_file(file_path, dictionary: dict):
    # print(f"file path = {file_path}")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as file:
        file.write(json.dumps(dictionary, indent=4))


def write_str_set_dict_to_file(file_path, dictionary):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    # Convert set values to lists for JSON compatibility
    dict_to_save = {key: list(value) for key, value in dictionary.items()}
    with open(file_path, 'w') as f:
        json.dump(dict_to_save, f, indent=4)  # Pretty format with indentation


def read_str_set_dict_from_file(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    # Convert lists back to sets
    return {key: set(value) for key, value in data.items()}


def read_a_dictionary_from_file(file_path):
    """
    Read a dictionary from a file in JSON format.

    :param file_path: The path to the file containing the dictionary.
    :return: The dictionary loaded from the file, or None if an error occurs.
    """
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            data = file.read()  # Read the JSON string from the file
            dictionary = json.loads(data)  # Deserialize JSON string to dictionary
        return dictionary
    return {}


def save_tuple_dict_dictionay_to_file(file_path: str, dictionary: dict):
    serializable_dict = {str(key): list(value) for key, value in dictionary.items()}
    write_a_dictionary_to_file(file_path, serializable_dict)


def load_a_list(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        lines = file.readlines()
    return [line.strip() for line in lines]  # Strip newline characters and store the list


def load_tupe_dict_dictionay_from_file(file_path):
    with open(file_path, 'r') as file:
        serializable_dict = json.load(file)
    return {
        ast.literal_eval(key): tuple(tuple(item) if isinstance(item, list) else item for item in value)
        for key, value in serializable_dict.items()
    }


def write_a_tuple_list_to_file(tuple_list: list, file_path):
    with open(file_path, 'w') as file:
        json.dump(tuple_list, file)


def load_a_tuple_list_from_file(file_path: str) -> list:
    with open(file_path, 'r') as file:
        tuple_list = json.load(file)
    return tuple_list


def save_tuple_int_dictionay_to_file(file_path: str, dictionary: dict):
    serializable_dict = {str(key): value for key, value in dictionary.items()}
    write_a_dictionary_to_file(file_path, serializable_dict)


def load_tupe_int_dictionay_from_file(file_path):
    with open(file_path, 'r') as file:
        serializable_dict = json.load(file)
    return {
        ast.literal_eval(key): int(value)
        for key, value in serializable_dict.items()
    }


def write_a_list_to_csv_with_panda(data, file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    if type(data) in [list, set]:
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
    else:
        data.to_csv(file_path, index=False)


def write_a_df_to_csv_with_panda(df, file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    df.to_csv(file_path, index=False)

