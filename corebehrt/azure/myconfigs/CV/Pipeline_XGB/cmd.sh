python -m corebehrt.azure pipeline xgb_train_eval \
  --experiment "xgb-STROKE-OOT_01" \
  --prepared_data "researcher_data:Zahra/112026/CoreBehrt_OOT/MDPS/2_Finetune/STROKE/Data/Finetunedata" \
  --test_data_dir "researcher_data:Zahra/112026/CoreBehrt_OOT/MDPS/3_Holdout/STROKE/Data/Holdout_Data" \
  -cp xgboost_cv=BigStorageCPU   \
  -cp evaluate_xgboost=BigStorageCPU \
  BigStorageCPU \
  /mnt/batch/tasks/shared/LS_root/mounts/clusters/zahracpu/code/Users/zahra.sobhaninia/MODELS/Corebehrt_Integragted/corebehrt/azure/myconfigs/CV/Pipeline_XGB
