# Photographing a Dish

These steps give `weighealthy estimate` what it measures from: a card of known size, the camera's focal length, and Views it can reconstruct. Each step says what goes wrong without it.

## You need

- The food on its Vessel, on a flat table.
- An MCard: any card of the ISO/IEC 7810 ID-1 size, 85.60 by 53.98 mm, such as a bank card, an ID card or a transit card.
- A phone, and a kitchen scale if the Dish will be scored.

## The card

- Lay it flat on the table, 2 to 5 cm from the Vessel, with nothing on it or over it. A card resting on a rim or leaning against the Vessel is not flat, and the scale comes out wrong.
- Keep the whole card in every photo, away from the frame's edge. The anchor needs all four sides.
- Use one card. Segmentation keeps the strongest card it finds in each View.
- Turn a glossy card to its matte side, or move it out of glare. A reflection breaks its outline.

## The camera

- Use the main camera at 1x, in photo mode, without zoom, portrait mode or macro mode.
- Keep the original files. The photo's EXIF focal length corrects the reconstruction's proportions, and screenshots, edits and most chat apps remove it. On an iPhone, Settings > Camera > Formats > Most Compatible saves JPEG directly. Copy the files by cable or AirDrop.
- Do not crop the photos afterwards.

## The photos

- **Top-down View**, saved as `top.jpg`: hold the phone level, directly above the Vessel, 30 to 40 cm up, so that the Vessel and the card fill most of the frame.
- **Side Views**, saved in `views/`: 8 photos taken from about 45 degrees above the table, one every 45 degrees around the Dish, each showing the whole Vessel. Keep the card in them where you can. `capture_mcard.yaml` reconstructs from all of them; `capture_mcard_single.yaml` uses `top.jpg` alone. Take the Side Views when the mass is checked on a scale: on pasted cards, the nine-photo mass error was a third of the single photo's (26.4 against 81.5 g). The first real captures took four Side Views, one from each side, and were 36.7 g off where the Top-down View alone was 102.0 g.

Diffuse light without hard shadows works best. Avoid dark plates on a dark table, since segmentation must tell the Vessel from the table.

## Labels

To score Dishes, weigh the food without the Vessel: tare the scale with the empty Vessel first, or weigh the Vessel afterwards and subtract. Write the grams to `captures/labels.csv`, with energy if it is known:

```
dish_id,mass_g,energy_kcal
lunch,412,
```

To fit densities for your own foods, weigh each food on its own before it goes on the Vessel, and write one row per food to `captures/foods.csv`:

```
dish_id,food,grams,names
lunch,rice,51.1,
lunch,fries,75.3,french fries
```

`names` holds the names the food is given under, separated by semicolons, and can be left empty when `food` is the name. Weigh each food as three or more Servings, each a new portion on its own Dish or on a plate with other foods. The same portion photographed again adds little, and it is left out together with its first photo set when a Dish is scored. Serve the food as it will be served later: a density fitted on a pile of fries does not hold for fries laid flat, and a filling inside a bun cannot be measured at all.

## Layout and commands

```
captures/labels.csv
captures/lunch/top.jpg
captures/lunch/views/*.jpg
```

```bash
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch
```

To estimate many Dishes without reloading the models, or from a phone's browser, run `weighealthy serve` instead; see [demo.md](demo.md).

With `captures/foods.csv` written, fit the densities and use them:

```bash
weighealthy fit-densities --config configs/capture_mcard.yaml --captures captures --output densities.json
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch \
    --food rice --food "french fries" --densities densities.json
```

Open `out/lunch/breakdown.png` to check that each food is outlined and named correctly. If the command stops because it cannot measure the card, check that the card is flat, whole and away from glare.

The command also prints each food's Food Volume, the density it took and its mass. A food shown as `name -> entry` was matched to that Vocabulary entry, whose density it took. If a food is misnamed, or you already know the foods, name them yourself:

```bash
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch \
    --food "white rice" --food "scrambled eggs"
```

Each name decides a density, so name the food in English as it sits on the Vessel: "scrambled eggs" rather than "eggs", "mashed potatoes" rather than "potatoes". A name that matches no Vocabulary entry gets a typical density, and the output says so.
