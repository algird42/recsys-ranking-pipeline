import os
from pathlib import Path

import uvicorn

if "RELEASE_DIR" not in os.environ:
    (demo,) = Path("/app/demo").iterdir()
    os.environ["RELEASE_DIR"] = str(demo)
uvicorn.run(
    "recsys.api:create", factory=True, host="0.0.0.0", port=8000, access_log=False
)
