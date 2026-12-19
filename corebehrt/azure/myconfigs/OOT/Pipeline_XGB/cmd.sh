python -m corebehrt.azure pipeline xgb_train_eval \
  --experiment "xgb-CAR-MDPS-OOT-02" \
  --prepared_data "researcher_data:Zahra/112026/CoreBehrt_OOT/MDPS/2_Finetune/CAR/Data/Finetunedata" \
  --test_data_dir "researcher_data:Zahra/112026/CoreBehrt_OOT/MDPS/3_Holdout/CAR/Data/Holdout_Data" \
  -cp xgboost_cv=GPU-A100-small   \
  -cp evaluate_xgboost=GPU-A100-small \
  BigStorageCPU \
  /mnt/batch/tasks/shared/LS_root/mounts/clusters/zahracpu/code/Users/zahra.sobhaninia/MODELS/Corebehrt_Integragted/corebehrt/azure/myconfigs/CV/Pipeline_XGB