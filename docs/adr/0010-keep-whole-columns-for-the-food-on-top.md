# Keep whole columns for the food on top

ADR 0007 saw leafy bases undercounted and foods on top overcounted, even on sensor depth. It blamed the rule that gives each column of the height grid to the Food Item seen on top. A layered rule was built to test this, as commit ecbce1e on branch `experiment/layered-volume`.

The layered rule worked as follows:

- A Food Item rests on another when that food fills at least half of a 1 cm ring around it and stands lower where the two meet.
- The upper food then keeps only the part of its columns above a plane fitted through the lower food's visible surface in the ring. The plane is lowered wherever side Views see the upper food reach further down.
- The rest of each column goes to the lower food, so the Dish's total volume does not change.

Each rule was scored with calibration refitted on the fit split. Group split is the share of mass placed in the wrong food group.

| Geometry | Group split, fit | Group split, validation | Mass and energy |
|---|---|---|---|
| Depth sensor, Top-down View | 0.336 to 0.337 | 0.357 to 0.358 | Validation +1.4 g (95% CI 0.3 to 2.9) and +3.7 kcal (0.3 to 8.8) |
| VGGT-Omega, nine Views | 0.299 to 0.304 (+0.005, 95% CI 0.003 to 0.008) | 0.329 to 0.326, not a clear difference | Fit +1.4 g (0.6 to 2.1) and +2.9 kcal (0.8 to 5.1); validation unchanged |

A stricter rule, requiring the lower food to fill 65% of the ring, changed nothing measurable.

On VGGT-Omega the rule moved more than 2% of a Dish's volume in 26% of Dishes. The moves were right for real stacks: pepperoni onto pizza, croutons onto lettuce, shredded carrot or chicken onto spinach, and pork onto rice. Many others moved volume between foods that are mixed rather than stacked, which segmentation splits into patches with different names. Examples are lettuce, spinach and arugula, or two kinds of berries; a patch that sits slightly higher then looks like a layer.

The pattern behind the idea also changed once the support was fixed (ADR 0008). On VGGT-Omega, chicken and beef now reach 0.92 and 0.87 of their true mass, so they are no longer overcounted. Greens stay at 0.4 to 0.6, a gap that comes from segmentation and the density of loose leaves rather than from stacking.

So each column still goes to the food seen on top. Per-food accuracy is limited by segmentation and naming, and that is where work goes. A layered rule may pay off once segmentation keeps mixed foods together, or on dishes with more real stacking, such as rice under a topping.
