# File: /metagenome-bin-annotator/metagenome-bin-annotator/src/metabin_annotator/parsers.py

import pandas as pd

def parse_binset_file(file_path):
    """
    解析binset文件并返回DataFrame格式的数据。
    
    参数:
    file_path (str): binset文件的路径。
    
    返回:
    pd.DataFrame: 解析后的数据。
    """
    try:
        data = pd.read_csv(file_path, sep='\t', header=0)
        return data
    except Exception as e:
        raise ValueError(f"无法解析文件 {file_path}: {e}")

def parse_annotation_file(file_path):
    """
    解析注释文件并返回DataFrame格式的数据。
    
    参数:
    file_path (str): 注释文件的路径。
    
    返回:
    pd.DataFrame: 解析后的注释数据。
    """
    try:
        data = pd.read_csv(file_path, sep='\t', header=0)
        return data
    except Exception as e:
        raise ValueError(f"无法解析文件 {file_path}: {e}")

def validate_data(data):
    """
    验证解析后的数据是否符合预期格式。
    
    参数:
    data (pd.DataFrame): 需要验证的数据。
    
    返回:
    bool: 如果数据有效则返回True，否则返回False。
    """
    required_columns = ['bin_id', 'gene_id', 'function']
    if all(col in data.columns for col in required_columns):
        return True
    return False