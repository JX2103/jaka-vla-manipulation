export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}src:packages/openpi-client/src"

repo_id="llly/vga_0120"
policy="pi0remote_tavla"
episode_index="[1]"
use_effort_history=True
effort_num_frames=32
effort_interval=1
task_name="vga_0120"

# 1. For act policy trained on joints
# python3 open_loop_eval.py  --dataset_repo_id=llly/usbinsert_v2_10_25_joints  --policy=act --episode_index="[0,1,2]" --ckpt_path=outputs/train/act_usb_insert_10_26/checkpoints/100000/pretrained_model

# 2. For snotvla policy trained on joints
# python3 open_loop_eval.py  --dataset_repo_id=llly/usbinsert_v2_10_25_joints  --policy=smolvla --episode_index="[0,1,2]" --ckpt_path=outputs/train/smolvla/usb_insert_real_10_26/checkpoints/08000/pretrained_model --batch_size=8

# # 3. For original pi0 policy
# python3 open_loop_eval.py  --dataset_repo_id=llly/gear_1228  --policy=pi0remote --episode_index="[5]"  --batch_size=1 --interval=5 --save_analysis_dir=analyse

# 4. For ta-vla policy
python3 open_loop_eval.py  --dataset_repo_id=$repo_id  --policy=$policy --episode_index=$episode_index  --batch_size=1 --interval=5 --use_effort_history=$use_effort_history --effort_num_frames=$effort_num_frames --effort_interval=$effort_interval --task_name=$task_name --n_action_step=8


# 5. For Wall-Oss policy
# python3 open_loop_eval.py  --dataset_repo_id=llly/usbinsert_v2_10_28  --policy=wallxremote --episode_index="[0]"  --batch_size=2 --interval=5 --n_action_step=30
 
