---
dataset_info:
- config_name: libero_10_failure
  features:
  - name: id
    dtype: string
  - name: task
    dtype: string
  - name: lang_vector
    list: float32
  - name: data_source
    dtype: string
  - name: frames
    dtype: string
  - name: is_robot
    dtype: bool
  - name: quality_label
    dtype: string
  - name: preference_group_id
    dtype: string
  - name: preference_rank
    dtype: int32
  splits:
  - name: train
    num_bytes: 865856
    num_examples: 498
  download_size: 65275
  dataset_size: 865856
- config_name: libero_90_failure
  features:
  - name: id
    dtype: string
  - name: task
    dtype: string
  - name: lang_vector
    list: float32
  - name: data_source
    dtype: string
  - name: frames
    dtype: string
  - name: is_robot
    dtype: bool
  - name: quality_label
    dtype: string
  - name: preference_group_id
    dtype: string
  - name: preference_rank
    dtype: int32
  splits:
  - name: train
    num_bytes: 7435870
    num_examples: 4312
  download_size: 581796
  dataset_size: 7435870
- config_name: libero_goal_failure
  features:
  - name: id
    dtype: string
  - name: task
    dtype: string
  - name: lang_vector
    list: float32
  - name: data_source
    dtype: string
  - name: frames
    dtype: string
  - name: is_robot
    dtype: bool
  - name: quality_label
    dtype: string
  - name: partial_success
    dtype: float32
  splits:
  - name: train
    num_bytes: 779485
    num_examples: 456
  download_size: 63426
  dataset_size: 779485
- config_name: libero_object_failure
  features:
  - name: id
    dtype: string
  - name: task
    dtype: string
  - name: lang_vector
    list: float32
  - name: data_source
    dtype: string
  - name: frames
    dtype: string
  - name: is_robot
    dtype: bool
  - name: quality_label
    dtype: string
  - name: partial_success
    dtype: float32
  splits:
  - name: train
    num_bytes: 847622
    num_examples: 490
  download_size: 67443
  dataset_size: 847622
- config_name: libero_spatial_failure
  features:
  - name: id
    dtype: string
  - name: task
    dtype: string
  - name: lang_vector
    list: float32
  - name: data_source
    dtype: string
  - name: frames
    dtype: string
  - name: is_robot
    dtype: bool
  - name: quality_label
    dtype: string
  - name: partial_success
    dtype: float32
  splits:
  - name: train
    num_bytes: 851678
    num_examples: 486
  download_size: 65074
  dataset_size: 851678
configs:
- config_name: libero_10_failure
  data_files:
  - split: train
    path: libero_10_failure/train-*
- config_name: libero_90_failure
  data_files:
  - split: train
    path: libero_90_failure/train-*
- config_name: libero_goal_failure
  data_files:
  - split: train
    path: libero_goal_failure/train-*
- config_name: libero_object_failure
  data_files:
  - split: train
    path: libero_object_failure/train-*
- config_name: libero_spatial_failure
  data_files:
  - split: train
    path: libero_spatial_failure/train-*
---
