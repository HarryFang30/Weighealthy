# The demo service

`weighealthy estimate` loads the models on every run. `weighealthy serve` loads them once and estimates each upload on them, behind a web page that works on a laptop and on a phone, and a stage page for presenting live.

- [Start it](#start-it)
- [The page](#the-page)
- [Present it live](#present-it-live)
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
| `--warm-up DIR` | Runs the models once on a capture folder before serving, so the first Dish is not the slowest. |
| `--host`, `--port` | The address and port to listen on, `127.0.0.1` and `8000` unless given. |

Photograph each Dish as [capture.md](capture.md) describes: an MCard flat beside the Vessel, one photo from above and the side photos.

## The page

The page works in two steps and then shows the result.

1. **Add the photos.** Choose the photo from above and the side photos, or drop or paste all of them on the page at once: the first by name becomes the photo from above, and any side photo can be made the one from above. A photo the browser cannot read, such as a HEIC file outside Safari, is marked before anything is sent.
2. **Name the foods.** Type each food and pick it from the Vocabulary's suggestions, or leave the field empty to have the foods recognized. A name outside the Vocabulary is marked, since it takes a similar food's density. The names of earlier Dishes are offered again.
3. **The result.** The Dish's mass, then each food with its Food Volume, density and mass, numbered and colored like its marker on the overlay. From there, change the foods and weigh the same photos again, or start another Dish. If the Dish could not be measured, the page says what to change in the photos.

Naming the foods is faster and more accurate than recognition: on the first real captures, recognition named a filled bun a burger, which takes more than three times a bun's density; see [ADR 0015](adr/0015-keep-every-point-of-a-captured-photo.md).

The page follows the system's light or dark mode.

## Present it live

`http://127.0.0.1:8000/stage` is a page for a projector. A camera on the presenting computer shows the plate live, each photo is taken with a key or a presentation clicker, and the grams appear a few seconds after the last photo.

### What you need

- Chrome on the presenting computer, which reaches the service as `localhost`, directly or [over SSH](#use-a-gpu-machine-from-a-laptop). Browsers give a page the camera only on `localhost` or HTTPS.
- A camera the computer sees: a USB webcam, or a gimbal camera such as a DJI Osmo Pocket 3 connected by USB in webcam mode. A cable of 2 m lets you walk around the plate. On macOS, allow Chrome to use the camera in System Settings > Privacy & Security > Camera.
- The plate on a flat table with an MCard beside it, as [capture.md](capture.md) describes, and a kitchen scale.
- The service with the foods named and your own densities:

```bash
weighealthy serve --config configs/capture_mcard.yaml --output runs/demo --no-recognize \
    --densities densities.json --warm-up captures/lunch
```

### On stage

1. Before the talk, open the page and name the foods on the plate in the settings (S). The page keeps them, the camera and the number of side photos in the browser.
2. Press F for full screen.
3. Take the photo from above, then the side photos, with Space or the clicker's Next. The page guides each one: where to stand, and an outline for the plate and the card. ⌫ (or the clicker's Back) takes the last photo again.
4. Each photo is segmented as soon as it arrives. Its slot then shows the photo with each food tinted in its color, whether the card can be measured, and how many of the foods it shows.
5. After the last photo, the page measures by itself. M measures with the photos taken so far.
6. The result is the photo from above with each food numbered and weighed, the total, and each food's Food Volume times its density. Type the kitchen scale's reading to show the difference.
7. N starts a new plate.

| Key | Action |
|---|---|
| Space, Return, →, Page Down | Take the next photo |
| ⌫, ←, Page Up | Take the last photo again |
| M | Measure with the photos so far |
| N | Start a new plate |
| L | Show the rehearsal plate |
| S | Settings |
| F | Full screen |

### Why it is fast

Segmentation takes about a second per photo and is most of a Dish's time. The stage page sends each photo as it is taken, and the service segments it while the next one is taken. A photo goes no larger than the service measures at, 2048 px on its long side, as JPEG: about 0.5 MB for a 1920 by 1080 camera frame and under 1 MB for a 4K frame or a phone photo. A camera's own resolution therefore does not slow the upload, and only the last photo's upload is waited for. After the last photo only that photo's segmentation, the reconstruction and the measurement remain. The result is drawn on the photo from above as the service already returned it during the capture, with markers placed by the page, so no overlay is downloaded at the end. The overlay is still kept with the capture.

Measured with a plate of the first real captures shown to the page as a 1920 by 1080 camera, one photo every 3 s, through an SSH tunnel with a 0.3 s round trip to an RTX 4090 that another job was using in full: the grams appeared 2.5 s after the last photo, and 15 s after the first.

### If something goes wrong

- **A photo shows no card.** Its slot says so. Take it again with ⌫ if no other photo shows the card.
- **The server does not answer.** Unsent photos are marked, and they are sent again when the server answers. L shows the last plate measured in this browser, marked as a rehearsal, so the talk can go on.
- **No camera.** Drop the photos on the page, or choose them. A file named `top` becomes the photo from above, and the others fill the side slots in name order. The page turns each one upright and shrinks it like a camera frame before sending it: a 48-megapixel photo of 7.7 MB went as 0.8 MB.

## What is kept

Each upload is kept under the output directory as a capture folder that `weighealthy estimate --capture` can read again:

```
runs/demo/20261112-141503-a1b2c3/top.jpg
runs/demo/20261112-141503-a1b2c3/views/01.jpg ...
runs/demo/20261112-141503-a1b2c3/estimate.json
runs/demo/20261112-141503-a1b2c3/breakdown.jpg
```

Photos are saved upright and no longer than 2048 px, the size the first real captures were measured at, and the page shrinks them to that as they are chosen. With a configuration that reads the EXIF focal length, the page sends the original files instead.

A live capture from the stage page also keeps each photo's check under `checks/`, named by its View.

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

For a talk, keep the tunnel up on its own: this reconnects within seconds when the network drops it, and the page sends its unanswered photos again.

```bash
while true; do
  ssh -N -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
      -L 8000:127.0.0.1:8000 gpu-host
  sleep 1
done
```

## The HTTP interface

A program can send the photos itself and read the same answer as JSON.

| Request | Answer |
|---|---|
| `GET /` | The page. |
| `GET /stage` | The stage page. |
| `GET /info` | The configuration's name, whether the service recognizes foods and takes side photos, the Vocabulary, and the size the page may shrink photos to. |
| `POST /estimate` | Estimates one Dish. |
| `GET /captures/{capture_id}/breakdown.jpg` | The overlay of a finished capture. |
| `POST /live` | Opens a live capture for the foods named in the form field `foods`. |
| `POST /live/{capture_id}/photos/{slot}` | Stores the form field `photo` in a slot, `top` or a side photo's number from 1 to 16, and segments it. A second photo in a slot replaces the first. |
| `GET /live/{capture_id}/photos/{slot}/check.jpg` | That photo with its foods and card drawn: 1280 px for the photo from above, 640 px for a side photo. |
| `POST /live/{capture_id}/measure` | Estimates the live capture from its photos so far. |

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

The numbers are shortened here, and each food also has `at`, where its marker sits as shares of the overlay's width and height. `entry` is the Vocabulary entry whose density the food took, and `color` and `ink` are its marker on the overlay. `notes` names foods that got no Food Volume and names that matched no Vocabulary entry.

`POST /live` answers with the capture's ID and each food's name and color. `POST /live/{capture_id}/photos/{slot}` answers with the photo's View, whether its card has four corners that can be measured, each food's share of the photo, the seconds segmentation took, and the check's address:

```json
{
  "slot": "top",
  "view": "top",
  "card": true,
  "foods": [{"name": "white rice", "share": 0.061, "color": "#ff9830"}],
  "seconds": 1.1,
  "check": "/live/20261112-141503-a1b2c3/photos/top/check.jpg"
}
```

`POST /live/{capture_id}/measure` answers like `POST /estimate`. Photos already segmented are not segmented again, and the overlay is kept after the answer. A live capture that is no longer open answers 404: the service keeps the latest four.

A Dish that cannot be estimated answers 422 with the reason in `detail`, such as a card that could not be measured, a file that is not a photo, or a live capture without the photo from above. A photo larger than 64 MB answers 413.
