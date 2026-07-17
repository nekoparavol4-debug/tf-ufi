# Chopsticks-Ramen Interaction Package

This directory defines the smallest complete UFI evaluation package. All images
and masks must have the same width and height.

Required files:

```text
source.png             # source image before editing
result.png             # frozen-model output
contact_mask.png       # action-end/contact neighborhood
food_mask.png          # food pixels that should be reached
effect_mask.png        # food pixels allowed to change
edit_mask.png          # all pixels allowed to change, including shadows
```

Optional files:

```text
utensil_mask.png        # utensil body/tip region used to require visible motion
endpoint_a_mask.png    # first utensil functional endpoint
endpoint_b_mask.png    # second utensil functional endpoint
preserve_mask.png      # explicit background protection region
shadow_mask.png        # expected shadow or occlusion region
```

Run the plan-based verifier from the repository root:

```bash
python ufi_contact_verifier.py \
  --plan examples/chopsticks_ramen/plan.example.json \
  --json-out /tmp/tf_ufi_verification.json \
  --overlay-out /tmp/tf_ufi_overlay.png
```

The current GitHub sample commit contains the verifier and two mask examples,
but not a complete aligned source/result package. That is intentional in this
first protocol revision: generated images must be recorded together with the
exact masks used to plan them.
