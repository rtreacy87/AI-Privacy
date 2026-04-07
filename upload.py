import requests

BASE_URL = "http://154.57.164.65:30142"

with open("dp_model.safetensors", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/validate",
        files={"model": ("dp_model.safetensors", f, "application/octet-stream")}
    )
print(response.json())