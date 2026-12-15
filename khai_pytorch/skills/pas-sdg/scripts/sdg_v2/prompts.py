# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generator wording for SDG v2: CCTV scene families, camera pitch, lighting, unambiguous garments, accessories."""

# Six CCTV scene families (variants keep backgrounds from repeating).
SCENES = {
    "sidewalk": ["an outdoor city sidewalk lined with shop fronts", "a downtown sidewalk beside an office building",
                 "a residential street sidewalk with parked cars at the curb"],
    "mall": ["a shopping mall corridor with store windows on both sides", "an indoor shopping center walkway near "
             "an escalator", "a shopping mall atrium with polished tiled floor"],
    "parking": ["an outdoor parking lot with parked cars and painted lines", "an indoor multi-storey parking garage "
                "with concrete pillars", "an underground parking garage with low ceiling lights"],
    "crosswalk": ["a zebra crosswalk at a street intersection", "a pedestrian crossing at a busy road junction "
                  "with traffic lights", "a crosswalk in front of a row of shops"],
    "lobby": ["an office building lobby with a reception desk in the background", "a building entrance lobby "
              "with glass doors", "a hotel lobby with stone floor tiles"],
    "transit": ["a train station platform next to the tracks", "a subway station platform with tiled walls",
                "a bus terminal concourse"],
}
INDOOR = {"mall", "lobby"}
LIGHT_OUT = ["overcast daylight with soft, mild shadows", "late afternoon sun with long mild shadows",
             "slight backlight from the low sun behind the person", "bright daylight with mild shadows",
             "early evening light with street lamps switched on"]
LIGHT_IN = ["overhead fluorescent ceiling lights with mild shadows", "mixed daylight from windows and ceiling lights",
            "slight backlight from a bright glass entrance behind the person", "warm overhead downlights"]
LIGHT_MIXED = {"parking": ["overhead fluorescent lights in a garage, mild shadows", "overcast daylight"],
               "transit": ["overhead platform lights with mild shadows", "daylight under a station canopy"]}


def pitch_text(deg):
    if deg < 22:
        return f"slightly elevated, looking down at a shallow angle of about {deg} degrees"
    if deg < 29:
        return f"elevated, looking down at about {deg} degrees"
    return f"mounted high, looking steeply down at about {deg} degrees"


VIEW = {"front view": "walking toward the camera, facing it",
        "back view": "walking away from the camera, seen from behind with the back toward the camera",
        "side view": "walking across the frame, seen from the side in profile"}

# Garments. Slot-A targets carry extra cues so they stay unambiguous at 160-256 px.
TOP = {  # str, or a list of styles to choose from
    "shirt": "collared button-up shirt with a clearly visible pointed collar and a vertical row of buttons down the "
             "front, not a t-shirt and not a jacket",
    "sweater": "knit pullover sweater with visible knitted texture, ribbed cuffs and ribbed hem, no hood, "
               "no zipper, not a t-shirt and not a jacket",
    "sweater_cardigan": "knit cardigan sweater buttoned closed, with visible knitted texture and ribbed cuffs, "
                        "not a jacket",
    # v2 fix 1: the pilot's "puffer / bomber / denim / leather" cue came out hooded and read as hoodie (36%).
    "cropped jacket": ["waist-length denim jacket with a turned-down collar and no hood",
                       "waist-length leather jacket with a collar and no hood",
                       "waist-length bomber jacket with a collar and no hood"],
    "t shirt": "crew-neck t-shirt with no collar and no buttons",
    "hoodie": "hoodie with a hood",
    "knee length coat": "long coat reaching the knees",
    "vest": "sleeveless vest top",
    "camisole": "camisole top with thin spaghetti straps",
    "robe": "long loose robe",
}
BOTTOM = {"pants": "trousers", "jeans": "denim jeans", "shorts": "shorts", "skirt": "knee-length skirt",
          "leggings": "tight leggings"}
DRESS = ("one-piece knee-length dress: a single garment covering the torso and the legs, with no separate top, "
         "no skirt seam at the waist, and no jacket or cardigan over it")
# v2 fix 6: light grey shoes washed out to "white" below ~350 px; ask for mid/dark greys.
# final: "dark charcoal grey" read as black (4/8) -> dropped; slate held best (5/6).
GREY_SHOE_SHADES = {"slate grey": 0.7, "medium grey": 0.3}
SHOE = {"sneakers": "{c} sneakers", "sandals": "{c} strappy open-toe sandals with bare toes visible",
        "boots": "{c} ankle boots that cover the ankle", "high heels": "{c} high-heeled shoes",
        "flip flops": "{c} flip-flops"}

# Accessories (D slot): several styles per item so the bags do not all look the same.
BAG_STYLES = ["carries a {c} handbag held in one hand at hip height", "carries a {c} shoulder bag hanging from one "
              "shoulder", "carries a {c} tote bag over the shoulder", "wears a {c} crossbody bag with the strap "
              "across the chest"]
BACKPACK = "wears a {c} backpack on the back, clearly visible"
GLASSES = "wears black-framed eyeglasses"
HAT_STYLES = ["wears a black baseball cap", "wears a black bucket hat", "wears a black knitted beanie"]
NO_ACCESSORY = "Nothing is in the person's hands and nothing is carried on the back or over the shoulders."
# v2 fix 3: no "slightly soft focus" (pilot crops were softer than real CCTV at the sharp end).
STYLE = ("Realistic security-camera image with muted natural colors and mild sensor noise. "
         "Not a studio photo, no fashion pose, no bokeh, no text or timestamp overlay; the camera itself is not "
         "visible.")


def a(word):
    return "an" if word[:1].lower() in "aeiou" else "a"
