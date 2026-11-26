#!/usr/bin/env python3
"""
Lightweight Kaggle Client supporting Bearer Token Auth.
"""
import sys
import json
import base64
import urllib.request
import urllib.error

TOKEN = "KGAT_7b984f131602c65bc8e183b90280e99e"
USERNAME = "surazy"
BASE_URL = "https://www.kaggle.com/api/v1"

def req(endpoint, method="GET", data=None):
    url = f"{BASE_URL}/{endpoint}"
    payload = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(url, data=payload, method=method)
    request.add_header("Authorization", f"Bearer {TOKEN}")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

def list_kernels(user=USERNAME):
    code, res = req(f"kernels/list?user={user}")
    return res

def pull_kernel(slug, user=USERNAME):
    code, res = req(f"kernels/pull?userName={user}&kernelSlug={slug}")
    return res

def push_kernel(new_kernel_dict):
    code, res = req("kernels/push", method="POST", data=new_kernel_dict)
    return res

def get_status(slug, user=USERNAME):
    code, res = req(f"kernels/status?userName={user}&kernelSlug={slug}")
    return res

def get_output(slug, user=USERNAME):
    code, res = req(f"kernels/output?userName={user}&kernelSlug={slug}")
    return res

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "list":
        kernels = list_kernels()
        print(f"Notebooks for {USERNAME}:")
        for k in kernels:
            print(f"- {k.get('ref')} | Title: {k.get('title')}")
    elif sys.argv[1] == "pull" and len(sys.argv) > 2:
        slug = sys.argv[2]
        res = pull_kernel(slug)
        print("Metadata:", res.get("metadata"))
