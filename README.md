# TF-UFI

Training-Free Utensil–Food Interaction verification prototype.

本仓库是 TF-UFI 的第一版可运行原型，先实现餐具—食物交互结果的视觉一致性验证：

- 接触区域是否覆盖食物区域；
- 食物动作区域是否发生变化；
- 编辑区域外的背景是否发生漂移；
- 输出失败类型，供后续局部修复使用。

当前版本使用显式 mask 验证规则，后续再接入自动检测/分割模型。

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

预期结果：接触重叠约 `0.7144`，动作区域变化约 `0.0612`，背景变化约 `0.0001`。

## Verification scope

当前验证器是 mask-based prototype。它可以验证交互计划与结果图的视觉变化是否一致，但还不能从无标注图片中自动提取筷子尖端。下一阶段将加入自动检测、实例分割、功能端提取以及叉子/勺子的专属 contact primitive。

## Repository layout

```text
ufi_contact_verifier.py                 # 核心验证器
examples/chopsticks_ramen/              # 可复现实验样例
```
