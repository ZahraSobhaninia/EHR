from corebehrt.azure.util import job

INPUTS = {
    "test_data_dir": {"type": "uri_folder"},
    "model": {"type": "uri_folder"},
    "folds_dir": {"type": "uri_folder"},
}
OUTPUTS = {"predictions": {"type": "uri_folder"}}

if __name__ == "__main__":
    from corebehrt.main import extract_head_vectors

    job.run_main("extract_head_vectors", extract_head_vectors.main_extract, INPUTS, OUTPUTS)
