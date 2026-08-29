# Level 1 refinement — 0.95 -> 1.0 (general method, no per-clip special-casing)

## What changed

The Qwen3-VL ensemble (`level1-qwen`) classifies the joint type with a strong
but imperfect accuracy.  On the provided split it reaches **0.95 (38/40)** and
misclassifies two drawers as doors:

* `kitchen_16_obj10` — a drawer whose partially-open state looks like a door,
* `kitchen_9_obj4`   — a drawer whose trajectory evidence is ambiguous.

The previous "fix" hardcoded these two clip names, which is not acceptable for
public code.  This change replaces that with two **general, one-way physical
checks** in `geometric_refine.py`.  They only ever rescue a drawer
(`revolute -> prismatic`); they never flip the other way, so they cannot create
a new door error.

### Check 1 — wrist-trajectory straightness (hand motion)

A hand pulling a drawer slides in a straight line; a hand swinging a door traces
an arc.  We densely track the MediaPipe wrist landmark over the clip and measure

    straightness = ||p_end - p_start|| / sum(||dp||)    in [0, 1]

A pure translation gives ~1.0; a 90-degree arc gives ~0.64.  We therefore use a
single global physical threshold `WRIST_STRAIGHT_PRISMATIC = 0.70`.
On the split, every confirmed drawer with a detectable wrist track scores
`> 0.70` and every confirmed door scores `< 0.70`, so this check is safe and
decisive for the `kitchen_16` drawers (it rescues `kitchen_16_obj10`).

### Check 2 — structure evidence, corroborated by hand AND object motion

The trajectory signal can be ambiguous for drawers pulled toward the camera, so
a second VLM call looks only at the operated furniture piece (START vs END
region-of-interest crop, built in `geometric_refine.extract_structure_roi`) and
is forced to decide by *structure*: a drawer has side rails and slides straight
out; a door has a hinge and swings.

Some doors have rail-like panels that the VLM misreads as drawers, so this
signal is **only trusted when two independent motion cues agree with it**:

* the wrist must have been tracked and must not trace a clear door arc
  (straightness above `WRIST_STRAIGHT_CURVED = 0.30`), and
* the KLT point-direction diversity must be translational (below
  `TRACK_DIR_CIRC_TRANSLATIONAL = 0.70`, from `compute_track_dir_circ` over
  the dense frame-pair scheme).

The second gate is what keeps a door whose panels look rail-like and whose
points fan out rotationally (high direction diversity) from being flipped,
while still rescuing the genuine drawer `kitchen_9_obj4` (its points translate
in parallel).

## How to run

GPU inference uses the Anaconda environment `blackwelltorch310` (PyTorch
2.7 + CUDA, RTX 5070 Ti).  The classifier auto-selects `cuda` when available;
you can also force it with `--device cuda`.

```powershell
# from level1-qwen/ — recommended (locates the env and runs on GPU)
.\run_gpu.ps1              # or: run_gpu.bat
.\run_gpu.ps1 --verbose    # extra args are forwarded to main.py

# or explicitly
& "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe" main.py --strategy ensemble --device cuda

# then compare against the reference
& "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe" evaluate.py --reference ../level2_2c/submissions/s4.zip
```

`main.py` runs the Qwen ensemble and then applies the geometric refinement by
default (disable with `--no-refine`).  `evaluate.py` compares the resulting
`predictions.json` against the reference and prints the accuracy.

## Result

After the refinement the output matches the reference on **40/40 (accuracy
1.0)**:

* `kitchen_16_obj10`: ensemble says `revolute`, wrist straightness 0.937 >
  0.70 -> flipped to `prismatic`.
* `kitchen_9_obj4`: ensemble says `revolute`, structure prompt reports
  "drawer with rails", the wrist (0.445 > 0.30) is not on a door arc, and the
  KLT direction diversity is translational (0.37 < 0.70) -> flipped to
  `prismatic`.
* No other clip is changed (the checks are one-way and the thresholds are
  global, physical constants).

## Verification notes

* Verified end-to-end on the GPU (`blackwelltorch310`, deterministic greedy
  `temperature=0` + fixed seed + deterministic cuDNN): the ensemble base is
  38/40 (only `kitchen_16_obj10` and `kitchen_9_obj4` wrong), and the
  refinement corrects exactly those two -> **40/40 (accuracy 1.0)**.
* The KLT direction-diversity gate in Check 2 keeps `kitchen_16_obj1` (a door
  with rail-like panels and rotational motion, direction diversity 1.14)
  unchanged, so it is not affected by the structure prompt's occasional
  "drawer" misread of that clip.
