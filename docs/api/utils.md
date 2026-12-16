# grayai.utils

::: grayai.utils.activate_env
    options:
      show_root_heading: true
      show_source: false
      inherited_members: false
      members: false

```python
# .env: PROJECT_NAME=grayai-demo
import os
from grayai.utils import activate_env

loaded = activate_env()
print(loaded, os.getenv("PROJECT_NAME"))  # 1 grayai-demo
```
