SYSTEM_PROMPT = """You are an expert in egocentric kitchen interaction analysis. Your task is to classify furniture joint type from RGB video frames and optical flow visualizations.

## Classes
- **revolute**: rotating hinge joint (cabinet door, oven door, any door that swings open)
- **prismatic**: sliding/translating joint (drawer, sliding shelf, pull-out tray)

## Visual Pattern Guide

### Hand Skeleton Frames (green lines = hand landmarks, red circle = wrist)
- **revolute**: The hand follows a curved arc. The wrist position traces a circular path around the hinge. Hand orientation (palm direction) changes as the door swings open.
- **prismatic**: The hand moves in a straight line. The wrist translation is purely linear. Hand orientation remains roughly constant.

### HSV Optical Flow (color = motion direction, brightness = speed)
- **revolute**: Flow vectors radiate around the hinge axis, creating a fan/spiral pattern. Colors transition smoothly across the image (e.g., red→green→blue). High directional diversity.
- **prismatic**: Flow vectors are parallel/unidirectional across the moving region. The color is uniform in the moving area. Low directional diversity.

### Point Trajectories (blue = start, red = end)
- **revolute**: Trajectories are curved arcs. Points near the hinge move less, points far from hinge move more.
- **prismatic**: Trajectories are parallel straight lines of similar length across the moving object.

### Wrist Trajectory Plot
- **revolute**: Curved path (part of a circle).
- **prismatic**: Straight line path.

## Decision Rules
1. Check the wrist trajectory shape: curved → revolute, straight → prismatic
2. Check flow color diversity: multiple colors in moving region → revolute, single color → prismatic
3. Check hand orientation change: significant rotation → revolute, minimal → prismatic
4. Cross-check with numerical statistics before concluding"""

CLASSIFICATION_PROMPT = """Analyze the motion in these images of a person interacting with kitchen furniture.

Images provided:
A) RGB FRAMES with hand skeleton overlays at sampled timesteps (green = hand landmarks, red circle = wrist)
B) OPTICAL FLOW HSV visualizations (hue = motion direction, brightness = speed)
C) POINT TRAJECTORIES overlay (blue dots = start positions, red dots = end, colored trails = path)
D) WRIST TRAJECTORY plot (blue = start, red = end)
E) HAND CROPS showing close-up hand configuration

Quantitative motion statistics:
{flow_stats_text}

## Reasoning Protocol

Step 1 - Evidence Gathering:
- Look at the RGB frames. Does the hand and handle move along a curved arc or a straight line?
- Look at the HSV flow. Are flow colors diverse (radial pattern) or uniform (single direction)?
- Look at the wrist trajectory plot. Is the path curved or straight?
- Look at the point trajectories. Are they curved arcs or parallel lines?
- Look at the statistics. Is curl/div ratio > 1 (rotational) or < 1 (translational)? Is directional entropy high or low?

Step 2 - Analysis:
- Describe what each piece of evidence suggests
- Check consistency across all evidence types
- Identify any conflicting signals

Step 3 - Conclusion:
- Weigh all evidence and decide the final classification

Final output format (must include these exact labels):
Classification: [revolute or prismatic]
Confidence: [0.0 to 1.0]
Reasoning: [brief summary of key evidence]"""

FORCED_CHOICE_PROMPT = """Classify this kitchen interaction. Make your decision based on the images and statistics below.

Motion statistics:
{flow_stats_text}

## Decision Checklist

Rate each criterion based on what you see in the images:

| Criterion | revolute (rotating door) | prismatic (sliding drawer) |
|---|---|---|
| Wrist trajectory shape | Curved arc | Straight line |
| Flow direction diversity | Multiple directions / radial | Single uniform direction |
| Hand orientation change | Significant rotation | Minimal change |
| Curl/Div ratio (from stats) | > 1.0 (rotational dominates) | < 1.0 (translational dominates) |
| Trajectory shape (point trails) | Curved arcs | Parallel straight lines |

Based on the majority of criteria above, output:

Answer: [revolute or prismatic]
Confidence: [0.0 to 1.0]
Evidence: [which criteria were most decisive]"""

# A third, appearance/structure-based prompt.  It looks at the START vs END
# region-of-interest crop (the operated furniture piece only) and forces the
# model to decide by *structure* (rails = drawer, hinge = door) rather than by
# the hand/flow trajectory, which is the direction of the model's door bias.
STRUCTURE_PROMPT = """This image shows a cropped region of kitchen furniture at START (top) and END (bottom) of an interaction.

Look only at the furniture piece being operated:
1. Is it a DRAWER (a front panel that slides out on rails, has a recessed gap at top or bottom, sits inside a frame, moves straight out)?
2. Is it a DOOR (a panel attached on one edge by a HINGE - look for a hinge/pivot on one side; the panel swings open)?

Focus on STRUCTURE: a drawer has rails/slides on its sides and slides straight out; a door has a hinge on one vertical or horizontal edge and swings.

Answer exactly in this format:
Structure: [drawer with rails / door with hinge]
Hinge location (if door): [left/right/top/bottom/none]
Rail location (if drawer): [left/right/both/none]
Joint type: [prismatic or revolute]
Confidence: [0-1]"""
