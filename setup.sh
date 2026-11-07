#!/usr/bin/env bash
# Fetch the competition starter kit (simulator + development scenarios) and install everything.
set -e
KIT_URL=https://github.com/smart-buildings-2026/starter-kit.git
KIT_COMMIT=23a4560
if [ ! -d starter-kit ]; then
  git clone "$KIT_URL" starter-kit
  git -C starter-kit checkout "$KIT_COMMIT"
fi
pip install -e starter-kit
pip install -r requirements.txt
