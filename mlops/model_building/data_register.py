from pathlib import Path

from huggingface_hub.utils import RepositoryNotFoundError, HfHubHTTPError
from huggingface_hub import HfApi, create_repo
import os


repo_id = "Harshverma09/Bank_Customer_Churn"
repo_type = "dataset"

# Initialize API client
api = HfApi(token=os.getenv("HF_TOKEN"))

# Step 1: Check if the space exists
try:
    api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(f"Space '{repo_id}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Space '{repo_id}' not found. Creating new space...")
    create_repo(repo_id=repo_id, repo_type=repo_type, private=False)
    print(f"Space '{repo_id}' created.")

data_dir_candidates = [
    Path(__file__).resolve().parents[1] / "data",
    Path.cwd() / "mlops" / "data",
    Path.cwd() / "data",
]
data_dir = next((path for path in data_dir_candidates if path.is_dir()), None)

if data_dir is None:
    raise FileNotFoundError(
        "Could not find dataset directory. Tried: "
        + ", ".join(str(path) for path in data_dir_candidates)
    )

api.upload_folder(
    folder_path=str(data_dir),
    repo_id=repo_id,
    repo_type=repo_type,
)
