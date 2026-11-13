# The demo service

`weighealthy estimate` loads the models on every run. `weighealthy serve` loads them once and estimates each upload on them, behind a web page that works on a laptop and on a phone.

- [Start it](#start-it)
- [The page](#the-page)
- [What is kept](#what-is-kept)
- [Time and memory](#time-and-memory)
- [Use a GPU machine from a laptop](#use-a-gpu-machine-from-a-laptop)
- [The HTTP interface](#the-http-interface)

## Start it

```bash
pip install -r requirements-demo.txt
weighealthy serve --config configs/capture_mcard.yaml --output runs/demo
```

Then open `http://127.0.0.1:8000`.

| Option | Effect |
|---|---|
| `--config` | The pipeline configuration. `configs/capture_mcard.yaml` takes the photo from above and the side photos; `configs/capture_mcard_single.yaml` takes the photo from above alone. |
| `--output` | The directory that keeps every upload and its result. |
| `--densities densities.json` | Weighs with densities fitted on your own foods; see the [README](../README.md#fit-densities-for-your-own-foods). |
| `--no-recognize` | Leaves out the vision-language model. Every Dish's foods must then be named. |
| `--fallback-metric` | Uses a metric model's own scale when the card cannot be measured, which is rough at this distance. |
| `--host`, `--port` | The address and port to listen on, `127.0.0.1` and `8000` unless given. |

Photograph each Dish as [capture.md](capture.md) describes: an MCard flat beside the Vessel, one photo from above and the side photos.

## The page

The page works in two steps and then shows the result.

1. **Add the photos.** Choose the photo from above and the side photos, or drop or paste all of them on the page at once: the first by name becomes the photo from above, and any side photo can be made the one from above. A photo the browser cannot read, such as a HEIC file outside Safari, is marked before anything is sent.
2. **Name the foods.** Type each food and pick it from the Vocabulary's suggestions, or leave the field empty to have the foods recognized. A name outside the Vocabulary is marked, since it takes a similar food's density. The names of earlier Dishes are offered again.
3. **The result.** The Dish's mass, then each food with its Food Volume, density and mass, numbered and colored like its marker on the overlay. From there, change the foods and weigh the same photos again, or start another Dish. If the Dish could not be measured, the page says what to change in the photos.

Naming the foods is faster and more accurate than recognition: on the first real captures, recognition named a filled bun a burger, which takes more than three times a bun's density; see [ADR 0015](adr/0015-keep-every-point-of-a-captured-photo.md).

The page follows the system's light or dark mode.

## What is kept

Each upload is kept under the output directory as a capture folder that `weighealthy estimate --capture` can read again:

```
runs/demo/20261112-141503-a1b2c3/top.jpg
runs/demo/20261112-141503-a1b2c3/views/01.jpg ...
runs/demo/20261112-141503-a1b2c3/estimate.json
runs/demo/20261112-141503-a1b2c3/breakdown.jpg
```

Photos are saved upright and no longer than 2048 px, the size the first real captures were measured at, and the page shrinks them to that as they are chosen. With a configuration that reads the EXIF focal length, the page sends the original files instead.

## Time and memory

Measured on the first real captures and one RTX 4090:

| | |
|---|---|
| A Dish with its foods named | about 5 s |
| A Dish whose foods are recognized | 8 to 9 s |
| Loading the models | about 25 s |
| GPU memory | 23 GB, or 10 GB with `--no-recognize` |

The first Dish after starting takes longer. The service measures one Dish at a time, so uploads that arrive together wait their turn. On a GPU that another job was using in full, a Dish took 8.4 s where it had taken 5 s.

## Use a GPU machine from a laptop

The service listens on its own machine only, and nothing asks who is uploading. To use a GPU machine from a laptop or a phone, forward a port over SSH instead of opening the service to a network:

```bash
ssh -L 8000:127.0.0.1:8000 gpu-host
```

## The HTTP interface

A program can send the photos itself and read the same answer as JSON.

| Request | Answer |
|---|---|
| `GET /` | The page. |
| `GET /info` | Whether the service recognizes foods and takes side photos, the Vocabulary, and the size the page may shrink photos to. |
| `POST /estimate` | Estimates one Dish. |
| `GET /captures/{capture_id}/breakdown.jpg` | The overlay of a finished capture. |

`POST /estimate` takes a multipart form:

| Field | Value |
|---|---|
| `top` | The photo from above. |
| `sides` | The side photos, repeated, at most 16. |
| `foods` | The food names, separated by commas or new lines. Empty to have them recognized. |

```bash
curl -F top=@captures/lunch/top.jpg -F sides=@captures/lunch/views/01.jpg \
    -F sides=@captures/lunch/views/02.jpg -F "foods=white rice, scrambled eggs" \
    http://127.0.0.1:8000/estimate
```

```json
{
  "capture_id": "20261112-141503-a1b2c3",
  "mass_g": 115.2,
  "energy_kcal": 171.4,
  "foods": [
    {
      "name": "white rice",
      "entry": "white rice",
      "volume_ml": 98.6,
      "density_g_per_ml": 0.53,
      "mass_g": 52.3,
      "energy_kcal": 68.0,
      "color": "#ff9830",
      "ink": "#1d1d1f"
    },
    {
      "name": "scrambled eggs",
      "entry": "scrambled eggs",
      "volume_ml": 92.5,
      "density_g_per_ml": 0.68,
      "mass_g": 62.9,
      "energy_kcal": 103.4,
      "color": "#a4d95f",
      "ink": "#1d1d1f"
    }
  ],
  "notes": [],
  "seconds": 5.1,
  "breakdown": "/captures/20261112-141503-a1b2c3/breakdown.jpg"
}
```

The numbers are shortened here. `entry` is the Vocabulary entry whose density the food took, and `color` and `ink` are its marker on the overlay. `notes` names foods that got no Food Volume and names that matched no Vocabulary entry.

A Dish that cannot be estimated answers 422 with the reason in `detail`, such as a card that could not be measured or a file that is not a photo. A photo larger than 64 MB answers 413.
