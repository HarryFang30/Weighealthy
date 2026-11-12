# Weighealthy

Weighealthy estimates the mass and calories of each visible food on a dish from one or more photographs, by recognizing the foods, reconstructing their geometry, and converting volume to mass and energy.

## Language

### The meal

**Dish**:
One meal as it was scanned or photographed; the unit of evaluation.
_Avoid_: Plate (as a synonym for the meal), sample, meal

**Vessel**:
The physical container holding a Dish, such as a plate, bowl, or glass.
_Avoid_: Plate (when the shape is not known), container

**Food Item**:
One named kind of visible food on a Dish, including all of its separate regions, such as all of the tomato wherever it lies.
_Avoid_: Category, class, instance, component

**Ingredient**:
A component listed in the Nutrition5k ground truth with its measured grams, which may be invisible, such as salt or oil.
_Avoid_: Food (for ground-truth entries)

**Serving**:
One portion of a food, weighed on its own. It can sit on several Dishes when it is photographed again with other food beside it.
_Avoid_: Portion, sample

### Reference data

**Food Table**:
The lookup from a Vocabulary entry to its density and energy per gram.
_Avoid_: Knowledge base, nutrition database

**Vocabulary**:
The canonical set of food names that every Food Item is mapped to.
_Avoid_: Label set, class list

**Menu**:
The list of foods a recognizer may choose from for a Dish, such as a canteen's dishes, so that every name it gives has a density.
_Avoid_: Label set, class list

**Menu Item**:
One food a Menu offers by name: a Vocabulary entry, several near-identical entries that share one Effective Density, or a prepared dish such as an OmniFood8K one.
_Avoid_: Class, category

**Literature Density**:
A published mass per unit volume for a food.

**Effective Density**:
Mass per unit of reconstructed Food Volume for a food as it actually sits on a Dish, air gaps included.
_Avoid_: Density (when the empirical value is meant)

### Views and geometry

**View**:
One RGB image of a Dish.
_Avoid_: Frame (outside video decoding), picture

**Top-down View**:
A View taken from directly above the Dish.
_Avoid_: Overhead photo, bird's-eye view

**Side View**:
A View taken at an oblique angle from around the Dish.
_Avoid_: Side-angle frame

**View Set**:
The Views of one Dish that are processed together.
_Avoid_: Image batch

**Food Mask**:
The pixels of one Food Item in one View.
_Avoid_: Segmentation, instance mask

**Split**:
How the food region of a View is divided among the Food Items' Food Masks. Its error is the share of a Dish's mass placed on the wrong food.
_Avoid_: Allocation, partition

**Reconstruction**:
The camera poses and per-View depth recovered from a View Set, possibly without absolute scale.
_Avoid_: Point cloud (when poses and depth are meant)

**Scale Anchor**:
Anything in the capture of known physical size or distance that fixes a Reconstruction's absolute scale.
_Avoid_: Reference object, calibration object

**MCard**:
A credit-card-sized ID card placed flat beside the Vessel as a Scale Anchor.
_Avoid_: Reference card

**Rig**:
The fixed Nutrition5k capture frame whose cameras sweep around a stationary Dish.
_Avoid_: Scanner, setup

**Support Surface**:
The surface that food rests on inside a Vessel, from which food height is measured.
_Avoid_: Plate plane, ground plane

**Food Volume**:
The space occupied by a Food Item between its visible top and the Support Surface.

### Evaluation

**Estimate**:
The predicted mass and calories of a Food Item or Dish.
_Avoid_: Prediction, result

**Raw Estimate**:
An Estimate that uses only published reference values.

**Calibrated Estimate**:
An Estimate that also uses values fitted on training Dishes.

**Direct Estimate**:
The totals of a Dish as a vision-language model states them from the Views, with no geometry.
_Avoid_: Guess, VLM estimate

**Fused Estimate**:
A Calibrated Estimate that weighs the measured totals of a Dish against its Direct Estimate.

**Scan Chain**:
The Dishes produced by adding items one at a time to the same physical Vessel during Nutrition5k's incremental scanning.
_Avoid_: Sequence, session
