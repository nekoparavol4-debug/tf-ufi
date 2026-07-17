# TF-UFI

Training-Free Utensil–Food Interaction verification prototype.

本仓库是 TF-UFI 的 training-free 餐具—食物交互验证原型。当前先固定
`InteractionPlan -> 结果验证 -> 失败类型路由` 协议，再接入冻结的扩散模型后端。计划
同时保存 source prompt 和 target prompt，保证每个候选都能追溯到同一条编辑指令：

- 接触区域是否覆盖食物区域；
- 食物动作区域是否发生变化；
- 编辑区域外的背景是否发生漂移；
- 输出失败类型，供后续局部修复使用；
- 可选验证餐具功能端点是否接近食物；
- 可用 JSON 计划统一描述不同模型的输入、输出和 mask。
- 可把失败类型路由为下一次局部修复动作。

当前版本使用显式 mask 验证规则，后续再接入自动检测/分割模型。验证器不更新
任何模型参数，因此可作为 frozen diffusion backend 的 training-free best-of-N
筛选器。

## Run the example

需要 Python 3、Pillow 和 NumPy：

```bash
python3 ufi_contact_verifier.py \
  --source examples/chopsticks_ramen/source.png \
  --result examples/chopsticks_ramen/result_gated.png \
  --contact-mask examples/chopsticks_ramen/contact_mask.png \
  --food-mask examples/chopsticks_ramen/food_mask.png \
  --effect-mask examples/chopsticks_ramen/effect_mask.png \
  --edit-mask examples/chopsticks_ramen/edit_mask.png \
  --json-out /tmp/tf_ufi_verification.json \
  --overlay-out /tmp/tf_ufi_overlay.png
```

推荐使用统一计划：

```bash
python3 ufi_contact_verifier.py \
  --plan examples/chopsticks_ramen/plan.example.json \
  --json-out /tmp/tf_ufi_verification.json \
  --overlay-out /tmp/tf_ufi_overlay.png
```

对多个冻结模型候选进行排序并生成修复建议：

```bash
python3 ufi_controller.py \
  --reports candidates.json \
  --json-out ranked_candidates.json
```

接入一个冻结后端时，实现 `ufi_backend.py` 中的 `FrozenEditBackend`，然后运行：

```bash
python3 ufi_candidate_runner.py \
  --plan examples/chopsticks_ramen/plan.example.json \
  --backend my_flux_backend:create_backend \
  --seeds 0 1 2 3 \
  --output-dir outputs/flux_candidates \
  --json-out outputs/flux_candidates.json
```

预期结果：接触重叠约 `0.7144`，动作区域变化约 `0.0612`，背景变化约 `0.0001`。

## ChordEdit/SD-Turbo frozen adapter

The existing ChordEdit reproduction can be connected to the candidate runner
with local paths on the remote server:

```bash
export CHORDEDIT_SOURCE=/home/yanai-lab/guo-z/ufi_paper_repro/official_sources_clean/ChordEdit-Reproduction
export CHORDEDIT_MODEL_ROOT=/host/space0/guo-z/chordedit_repro/models/sd-turbo-fp16-prepared
python3 ufi_candidate_runner.py \
  --plan examples/chopsticks_ramen/custom_ufi_20260716_qwen/plan.json \
  --backend ufi_chord_backend:create_backend \
  --seeds 42 43 44 \
  --output-dir outputs/custom_ufi_20260716_chord \
  --json-out outputs/custom_ufi_20260716_chord.json
```

The adapter is inference-only: it keeps the reproduced model in eval mode and
does not update or save model parameters. The custom ramen input is a protocol
validation sample, not an official paper benchmark pair.

## Staged editing

The staged path first edits the food region, then applies deterministic geometric
motion to the chopsticks and a small carried-noodle region. Frozen ChordEdit is
used only to repair the source hole and the target contact seam; the moved
chopsticks and carried-noodle core are hard-composited back after repair.
The repair mask also contains an explicit hanging corridor from the lifted tips
back toward the bowl, so the intended result is a continuous suspended noodle
bundle rather than a translated blob.

```bash
python3 ufi_staged_edit.py \
  --plan examples/chopsticks_ramen/custom_ufi_20260716_qwen/plan.json \
  --output-dir outputs/staged_ufi \
  --seed 42 \
  --steps 1 \
  --lift-px 60 \
  --carried-radius 60
```

This is training-free and uses no paid API, but it still consumes GPU time and
depends on the local model license. Independent text-to-image generation is not
used; every stage keeps the previous image as its reference.

## Background repair

When the verifier reports `background_drift`, the source trajectory can be
restored outside the explicit edit mask without training:

```bash
python3 ufi_repair.py \
  --source source.png \
  --candidate candidate.png \
  --edit-mask edit.png \
  --output repaired.png \
  --feather 3
```

The repaired image must be verified again; the post-process is not allowed to
turn an otherwise invalid interaction into an unreported success.

## Verification scope

当前验证器是 mask-based prototype。它可以验证交互计划与结果图的视觉变化是否一致，
但还不能从无标注图片中自动提取筷子尖端。下一阶段将加入自动检测、实例分割、功能端
提取以及叉子/勺子的专属 contact primitive。

## Repository layout

## Current geometry-first status

The current implementation makes the motion layer deterministic before any
frozen diffusion repair:

- `ufi_trajectory.py` plans chopstick translation and motion masks.
- `ufi_chopstick_reconstruct.py` reconstructs two thin chopstick instances
  from fragmented masks and fails closed when the geometry is ambiguous.
- `ufi_noodle_deform.py` makes the carried noodle region follow the contact
  endpoint while keeping bowl anchors fixed.
- `ufi_projection.py` hard-locks moved chopsticks, preserves the original
  background outside the repair mask, and only accepts generated pixels in
  the local repair region.
- `ufi_staged_edit.py` refuses to invoke diffusion when chopstick geometry is
  invalid, preventing a visually plausible but physically incorrect result.

The current sample is intentionally rejected because its chopstick mask is
fragmented. Diagnostic outputs are saved under
`outputs/chopstick_reconstruction_sample/`. This is a fail-closed milestone,
not a claim that the final ramen edit is already visually solved.

Run the regression suite with:

```bash
python -m unittest discover -s tests -q
```

The repository currently passes 21 tests.

```text
ufi_plan.py                             # InteractionPlan 数据协议
ufi_backend.py                          # 冻结模型后端接口
ufi_contact_verifier.py                 # 核心验证器
ufi_controller.py                       # 失败路由与 best-of-N 排序
ufi_candidate_runner.py                 # 多 seed 生成、验证和排序
tests/test_ufi_contact_verifier.py      # 无模型单元测试
tests/test_ufi_controller.py            # 控制器单元测试
tests/test_ufi_candidate_runner.py      # 后端接口闭环测试
examples/chopsticks_ramen/              # 完整输入协议和样例计划
```
