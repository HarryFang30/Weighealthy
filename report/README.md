# Report

Parts of the final report, written to paste into the CVPR template.

- [related_work.tex](related_work.tex) is the Related Work section, about 230 words.
- [references.bib](references.bib) holds its references, and three more the slides table cites (MiDaS, Fang et al., Vinod and Zhu). BibTeX prints only the cited ones.

## Related methods compared

The section above is short for the page limit. This table holds what it is drawn from, for the slides.

| Line of work | Examples | Strengths | Weaknesses | What we take or change |
|---|---|---|---|---|
| Geometric food volume | Im2Calories (ICCV 2015), Dehais et al. two-view (TMM 2017) | Volume per food that a person can check; physical model with no dish-level training | Needs a scale reference, a density per food and a careful capture; older reconstruction is fragile on plates | We keep the measurement but reconstruct with feed-forward models and scale with a Rig or an MCard |
| Learned dish regression | Fang et al. (ICIP 2018), Nutrition5k (CVPR 2021), MFP3D (2024), OmniFood8K (CVPR 2026) | Accurate in the domain it was trained on; one forward pass | Needs thousands of weighed dishes; usually totals only; does not carry over to new cameras, plates or cuisines | We fit only a small calibration on training Dishes, and transfer to OmniFood8K with one factor per total |
| Monocular depth | MiDaS (TPAMI 2022), Depth Anything (CVPR 2024), Depth Pro (ICLR 2025) | One photo; generalizes across scenes | The hidden side of the food and the absolute scale stay ambiguous | VGGT-1B on the Top-down View only, as the single-view configuration and the comparison point |
| Multi-view reconstruction | COLMAP SfM (CVPR 2016), DUSt3R (CVPR 2024), VGGT (CVPR 2025), π³ (ICLR 2026), Depth Anything 3 (ICLR 2026), VGGT-Ω (CVPR 2026) | Cameras and dense points from a few photos in one pass; feed-forward models handle few, textureless views | Benchmarked on rooms and streets; millimeter errors, which make up food height, are not measured; scale is still unknown | We benchmark four of them on Nutrition5k's depth sensor (ADR 0001) and pick VGGT-Ω for several Views |
| VLM direct estimate | FoodLMM (TMM 2025), GPT-4o on Nutrition5k (Tanabe and Yanai, Nutrients 2025), Claude and ChatGPT | No food-specific training; knows typical portions and recipes; easy to use | Guesses size from appearance; no per-food measurement; answers change between model versions | Qwen3.5-4B's Direct Estimate is fused with the measured totals, and Claude and ChatGPT are the baselines |

### Our position

Weighealthy is a geometric method built from foundation models used without food-specific training: Qwen3.5 names the foods, SAM 3 outlines them, and VGGT-Ω reconstructs them. A Rig or an MCard fixes the scale. It outputs each food's outline, mass and energy, which neither learned regressors nor chat models give, and it fuses the measured totals with a vision-language model's guess instead of choosing one.

What it costs: it needs a scale reference, several photos for its best result, and a density for each food. On Nutrition5k the Fused Estimate is the most accurate method we ran on mass. On the 50 baseline Dishes, Claude Opus 5.5 with nine photos is level with it (ADR 0017, in the chat-baselines PR).
