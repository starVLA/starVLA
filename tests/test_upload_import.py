import runpy
from unittest.mock import patch


def test_import_does_not_contact_the_hub():
    with patch("huggingface_hub.create_repo") as create, patch("huggingface_hub.HfApi") as api:
        runpy.run_module("deployment.upload.push_model_to_hf")
        create.assert_not_called()
        api.assert_not_called()


def test_running_upload_script_still_publishes_to_created_repo():
    with patch("huggingface_hub.create_repo") as create, patch("huggingface_hub.HfApi") as api:
        runpy.run_module("deployment.upload.push_model_to_hf", run_name="__main__")
        create.assert_called_once()
        upload = api.return_value.upload_large_folder
        upload.assert_called_once()
        assert upload.call_args.kwargs["repo_id"] == create.call_args.args[0]
