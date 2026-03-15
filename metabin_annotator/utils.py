def load_config(config_file):
    import json
    with open(config_file, 'r') as file:
        config = json.load(file)
    return config

def save_results(results, output_file):
    import json
    with open(output_file, 'w') as file:
        json.dump(results, file, indent=4)

def validate_binset(binset):
    if not isinstance(binset, dict):
        raise ValueError("Binset must be a dictionary.")
    required_keys = ['id', 'sequence', 'annotations']
    for key in required_keys:
        if key not in binset:
            raise ValueError(f"Missing required key: {key} in binset.")

def format_annotation(annotation):
    return f"Annotation: {annotation['type']} - {annotation['description']}"