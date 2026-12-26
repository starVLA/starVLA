from huggingface_hub import HfApi, create_repo


def main() -> None:
    # 1. create repository
    hf_name = "StarVLA/WM4A-Wan2d2-OFT-LIBERO-4in1"
    create_repo(hf_name, repo_type="model", exist_ok=True)

    # 2. initialize API
    api = HfApi()

    # 3. upload large folder
    folder_path = "./results/Checkpoints/0415_libero4in1_WanOFT"
    api.upload_large_folder(folder_path=folder_path, repo_id=hf_name, repo_type="model")


if __name__ == "__main__":
    main()
