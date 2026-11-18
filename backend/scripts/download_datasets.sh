#!/usr/bin/env bash
# Download the three benchmarks from their authors' pages into backend/data/.
#   UCSD Anomaly Detection Dataset (Ped1 + Ped2)  ~0.7 GB   http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
#   CUHK Avenue + ground-truth masks              ~0.8 GB   https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
# About 4 GB of free disk is needed while the archives are unpacked.
# Check each dataset's terms of use before redistributing anything.
set -euo pipefail

DATA="$(cd "$(dirname "$0")/.." && pwd)/data"
TMP="$DATA/_dl"
mkdir -p "$TMP"

UCSD_URL="http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"
AVENUE_URL="https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip"
AVENUE_GT_URL="https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip"

if [ ! -d "$DATA/ucsd/UCSDped2/Train" ]; then
  echo "Downloading UCSD Ped1/Ped2 ..."
  curl -L --fail -C - -o "$TMP/ucsd.tar.gz" "$UCSD_URL"
  tar -xzf "$TMP/ucsd.tar.gz" -C "$TMP"
  rm -rf "$DATA/ucsd"
  mv "$TMP/UCSD_Anomaly_Dataset.v1p2" "$DATA/ucsd"
  find "$DATA/ucsd" \( -name '._*' -o -name '.DS_Store' -o -name '*.m~' \) -delete
  rm -f "$TMP/ucsd.tar.gz"
fi

if [ ! -d "$DATA/avenue/testing_videos" ]; then
  echo "Downloading CUHK Avenue ..."
  curl -L --fail -C - -o "$TMP/avenue.zip" "$AVENUE_URL"
  curl -L --fail -o "$TMP/avenue_gt.zip" "$AVENUE_GT_URL"
  unzip -q -o "$TMP/avenue.zip" -d "$TMP/avenue"
  unzip -q -o "$TMP/avenue_gt.zip" -d "$TMP/avenue_gt"
  mkdir -p "$DATA/avenue"
  mv "$(find "$TMP/avenue" -type d -name training_videos | head -1)" "$DATA/avenue/training_videos"
  mv "$(find "$TMP/avenue" -type d -name testing_videos | head -1)" "$DATA/avenue/testing_videos"
  mv "$(find "$TMP/avenue_gt" -type d -name testing_label_mask | head -1)" "$DATA/avenue/testing_label_mask"
  rm -rf "$TMP/avenue" "$TMP/avenue_gt" "$TMP/avenue.zip" "$TMP/avenue_gt.zip"
fi

rmdir "$TMP" 2>/dev/null || true
echo "Datasets ready in $DATA"
