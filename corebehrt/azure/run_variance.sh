#!/bin/bash
set -e

# ---- تنظیمات ----
BASE_CONFIG="myconfigs/OOT/Pipeline_XGB"
PREPARED="researcher_data:Zahra/052026/CoreBehrt_OOT/MDPS/2_Finetune/PRI/Data/Finetunedata"
TEST_DATA="researcher_data:Zahra/052026/CoreBehrt_OOT/MDPS/3_Holdout/PRI/Data/HeldoutData"
SEEDS=(42 7 123 2024 999)   # 5 seed مختلف برای سنجش واریانس

for idx in 0 1 2 3 4; do
  i=$(printf "%02d" $((idx+1)))     # 01, 02, 03, 04, 05
  SEED=${SEEDS[$idx]}
  RUN_DIR="${BASE_CONFIG}_${i}"

  echo ">>> Building $RUN_DIR (seed=$SEED)"
  rm -rf "$RUN_DIR"
  cp -r "$BASE_CONFIG" "$RUN_DIR"

  # 1) مسیر خروجی مدل: Train/01 -> Train/0X
  sed -i "s#Train/01#Train/${i}#g" "$RUN_DIR/xgboost_cv.yaml"

  # 2) seed مدل
  sed -i "s/^\(\s*seed:\s*\).*/\1${SEED}/" "$RUN_DIR/xgboost_cv.yaml"

  # 3) مسیر خروجی predictions: Evalutation/01 -> Evalutation/0X
  sed -i "s#Evalutation/01#Evalutation/${i}#g" "$RUN_DIR/evaluate_xgboost.yaml"

  # چک سریع
  echo "  model path: $(grep -A0 'model:' "$RUN_DIR/xgboost_cv.yaml" | grep Train)"
  echo "  seed:       $(grep 'seed:' "$RUN_DIR/xgboost_cv.yaml")"
  echo "  eval path:  $(grep 'predictions:' "$RUN_DIR/evaluate_xgboost.yaml")"

  # ---- اجرای واقعی پایپ‌لاین ----
  python -m corebehrt.azure pipeline xgb_train_eval \
    --experiment "xgb-PRI-MDPS-OOT-seed${SEED}" \
    --prepared_data "$PREPARED" \
    --test_data_dir "$TEST_DATA" \
    -cp xgboost_cv=GPU-A100-small \
    -cp evaluate_xgboost=GPU-A100-small \
    BigStorageCPU \
    "$RUN_DIR"

  echo ">>> Submitted run $i (seed=$SEED)"
  echo ""
done

echo "All 5 runs submitted."