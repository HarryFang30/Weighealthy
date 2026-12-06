# Report figures

## Method figure

`method_figure.pdf` is the pipeline overview for the report's Method section, drawn at the CVPR text width of 6.875 in by 2.5 in. Its fonts are embedded: text in Avenir and Avenir Heavy, formulas in Times New Roman. `method_figure.tex` places it as a `figure*` with a draft caption, and `method_figure.png` is a 600 dpi copy for slides. `method_figure.pptx` is the editable source.

Every panel shows real output for validation Dish `dish_1563308428`: the nine input photos, the food names Qwen3.5-4B gave, the SAM 3 Food Masks, VGGT-Omega's depth, the metric points of the top-down View over the Support Surface, and the 2 mm height columns, coloured by the food that owns each column. The output table holds that Dish's Calibrated Estimate per food, its measured and Direct totals, the Fused Estimate of 343 g and 370 kcal, and the true 329 g and 406 kcal. The fusion corrects only the Dish totals, so the foods add up to the measured total of 439 g, not the fused one.

`dump_figure_intermediates.py` reruns that Dish stage by stage on the GPU server and saves those outputs. The matplotlib and pptxgenjs scripts that turned them into the panels and the slide were not kept, so change the figure in `method_figure.pptx`.

## Slides

The presentation deck is [docs/EECS442.pptx](../../docs/EECS442.pptx). Slides 3 to 8 build up the Method figure, and slide 9 holds the results and the main ablation. The pipeline's numbers on slide 9 are in [docs/results.md](../../docs/results.md), and the GPT-6 Astra row joins them with PR #30. The Cal AI row and the Opus 5.5 results on OmniFood8K and the phone captures have no record in the repository yet.
