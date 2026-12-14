# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""List the task IDs accepted by the Retail worker."""

import argparse

from .session import load_retail_language


def main() -> None:
    """Print task IDs for one supported Retail language."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True, choices=("en", "zh"))
    args = parser.parse_args()
    for task in load_retail_language(args.language).tasks:
        print(task.id)


if __name__ == "__main__":
    main()
