def read_binset(file_path):
    """Read binset data from a file."""
    with open(file_path, 'r') as file:
        binset_data = file.readlines()
    return [line.strip() for line in binset_data if line.strip()]

def write_annotation(output_path, annotations):
    """Write annotation results to a file."""
    with open(output_path, 'w') as file:
        for annotation in annotations:
            file.write(f"{annotation}\n")

def read_annotations(file_path):
    """Read annotations from a file."""
    with open(file_path, 'r') as file:
        annotations = file.readlines()
    return [line.strip() for line in annotations if line.strip()]


# Compatibility wrapper functions (expected by CLI and other modules)
def read_binsets(file_path):
    return read_binset(file_path)


def write_annotations(output_path, annotations):
    # write list of dicts or simple lines
    with open(output_path, 'w') as fh:
        if isinstance(annotations, (list,)) and annotations and isinstance(annotations[0], dict):
            # write TSV header
            keys = list(annotations[0].keys())
            fh.write('\t'.join(keys) + '\n')
            for row in annotations:
                fh.write('\t'.join(str(row.get(k, '')) for k in keys) + '\n')
        else:
            for a in annotations:
                fh.write(str(a) + '\n')