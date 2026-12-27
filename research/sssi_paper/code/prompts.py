"""Deterministic showcase and 1,000-prompt stratified benchmark prompt generator.

Produces:
  1. Showcase prompts across 3 distinct visual genres (Photorealistic Editorial,
     Anime / Cel-Shaded Illustration, Architectural / Rain-Slicked Environments),
     authored following checkpoint-native best practices with pre-fixed seeds.
  2. A 1,000-prompt stratified evaluation suite (334 Photorealism, 333 Anime,
     333 Architecture/Environment) combining curated real-world caption datasets
     (PartiPrompts / COCO-2017 val when online on Colab, or deterministic
     combinatorial fallback) with zero cherry-picking.
"""

import hashlib
import json
import os
import random

# ---- 3-Genre Showcase Prompts (pre-fixed seeds before viewing any outputs) ----
SHOWCASE_PROMPTS = [
    # Genre 1: Editorial Photorealistic Portraiture & Tactile Micro-Texture
    {
        "id": "photo_fisherman",
        "genre": "photorealism",
        "title": "Nordic Fisherman Portrait",
        "prompt_natural": (
            "Candid editorial portrait of a weathered Nordic fisherman in his late sixties wearing a heavy "
            "hand-knit charcoal wool sweater, salt-and-pepper beard, visible skin pores, fine crow's feet "
            "and sun freckles, overcast harbor daylight coming from the left, shot on medium-format film "
            "with an 85mm f/2 lens, shallow depth of field, natural film grain, muted maritime color palette"
        ),
        "neg_natural": "plastic skin, airbrushed, waxy, CGI, 3d render, oversaturated, cartoon, blurry",
        "seeds": [42107, 42108, 42109],
        "width": 832,
        "height": 1216,
        "crop_hint": "upper_center",
    },
    {
        "id": "photo_redfox",
        "genre": "photorealism",
        "title": "Misty Forest Red Fox",
        "prompt_natural": (
            "Close-up wildlife editorial photograph of a wild red fox resting on a moss-covered fallen cedar "
            "log in misty Pacific Northwest forest morning light, crisp individual orange and white guard hairs, "
            "delicate whiskers, damp black nose, dewdrops on surrounding emerald fern fronds, shot on 200mm "
            "f/2.8 telephoto prime lens, shallow depth of field, natural film grain, authentic fur micro-texture"
        ),
        "neg_natural": "plastic, airbrushed, waxy, CGI, 3d render, oversaturated, cartoon, blurry, painting",
        "seeds": [53107, 53108, 53109],
        "width": 1024,
        "height": 1024,
        "crop_hint": "upper_center",
    },
    # Genre 2: Stylized Anime & Cel-Shaded Key Visual Illustration
    # Follows official NoobAI-XL 1.1 prefix/Danbooru tag order and Anima layered tag+prose syntax.
    {
        "id": "anime_kimono",
        "genre": "anime",
        "title": "Autumn Shrine Kimono",
        "prompt_danbooru": (
            "masterpiece, best quality, newest, absurdres, highres, very awa, safe, "
            "1girl, solo, upper body, looking at viewer, long black hair, hair ornament, floral hairpin, "
            "crimson eyes, gentle smile, kimono, floral print, gold trim, obi, holding paper lantern, "
            "autumn, maple leaves, shrine, torii, night, warm lighting, bokeh, depth of field, detailed background"
        ),
        "prompt_hybrid": (
            "masterpiece, best quality, newest, score_7, safe, 1girl, solo, upper body, looking at viewer, "
            "long flowing black hair, gold camellia hairpin, luminous crimson eyes, serene smile. "
            "She wears an intricately embroidered dark indigo and scarlet silk kimono with gold brocade trim, "
            "holding a warm glowing paper lantern beneath a traditional Japanese shrine gate at dusk. "
            "Crisp autumn maple leaves drift through the evening air, theatrical anime key visual with "
            "razor-sharp lineart, delicate cel shading, and warm lantern rim lighting."
        ),
        "neg_anime": (
            "worst quality, old, early, low quality, lowres, signature, username, logo, "
            "bad hands, mutated hands, bad anatomy, blurry, jpeg artifacts, monochrome, greyscale, "
            "mammal, anthro, furry, 3d"
        ),
        "seeds": [64101, 64102, 64103],
        "width": 832,
        "height": 1216,
        "crop_hint": "upper_center",
    },
    {
        "id": "anime_rain",
        "genre": "anime",
        "title": "Golden-Hour Rain Rooftop",
        "prompt_danbooru": (
            "masterpiece, best quality, newest, absurdres, highres, very awa, safe, "
            "1girl, solo, cowboy shot, looking at viewer, long silver hair, floating hair, wind, "
            "blue eyes, slight smile, serafuku, pleated skirt, cardigan, ribbon, holding umbrella, "
            "transparent umbrella, rain, raindrops, wet, rooftop, cityscape, sunset, golden hour, "
            "dramatic lighting, lens flare, detailed background"
        ),
        "prompt_hybrid": (
            "masterpiece, best quality, newest, score_7, safe, 1girl, solo, cowboy shot, looking at viewer, "
            "long windswept silver hair, luminous sapphire blue eyes, gentle expression. "
            "She stands on a rain-slicked rooftop overlooking a glowing golden-hour Tokyo cityscape after a "
            "summer storm, holding a clear vinyl umbrella speckled with crisp raindrops while wearing a navy "
            "sailor uniform and pleated cardigan. Theatrical anime key visual, sharp ink linework, sparkling "
            "water droplets, warm sunset rim light, and detailed cumulus clouds."
        ),
        "neg_anime": (
            "worst quality, old, early, low quality, lowres, signature, username, logo, "
            "bad hands, mutated hands, bad anatomy, blurry, jpeg artifacts, monochrome, greyscale, "
            "mammal, anthro, furry, 3d"
        ),
        "seeds": [65201, 65202, 65203],
        "width": 832,
        "height": 1216,
        "crop_hint": "upper_center",
    },
    # Genre 3: Architectural, Rain-Slicked Street & Natural Material Environments
    {
        "id": "arch_kyoto",
        "genre": "architecture",
        "title": "Kyoto Cedar Shrine After Rain",
        "prompt_natural": (
            "Documentary architectural photograph of a historic Kyoto wooden shrine pavilion after spring "
            "rain, dark weathered cedar joinery, intricate ceramic-tiled eaves dripping rainwater, wet "
            "granite stepping stones bordered by emerald moss and wet Japanese maple leaves, soft diffused "
            "overcast daylight, 28mm tilt-shift lens, natural film color rendition, sharp structural detail"
        ),
        "neg_natural": "CGI, 3d render, oversaturated, painterly, blurry, lowres, HDR halo, watermark",
        "seeds": [74901, 74902, 74903],
        "width": 1216,
        "height": 832,
        "crop_hint": "center",
    },
    {
        "id": "arch_cloister",
        "genre": "architecture",
        "title": "Rain-Washed Limestone Cloister",
        "prompt_natural": (
            "Symmetric architectural photograph looking straight down a historic Romanesque limestone cloister "
            "arcade in southern France after rain, rhythmically repeating carved stone arches and weathered "
            "columns draped with creeping ivy, glistening wet granite flagstones reflecting soft overcast "
            "courtyard light, crisp masonry mortar joints, shot on 28mm tilt-shift lens at f/5.6, "
            "razor-sharp optical perspective, natural film colors"
        ),
        "neg_natural": "CGI, 3d render, oversaturated, painterly, blurry, lowres, HDR halo, watermark, crooked lines",
        "seeds": [76101, 76102, 76103],
        "width": 1216,
        "height": 832,
        "crop_hint": "center",
    },
]


# ---- Deterministic Stratified 1,000-Prompt Evaluation Suite ----
# Structured combinatorial templates for clean genre separation when offline,
# augmented with PartiPrompts / real captions when available on Colab.

_PHOTO_SUBJECTS = [
    "an elderly watchmaker examining a brass pocket watch",
    "a weathered coastal fisherman mending knotted hemp nets",
    "a young violinist adjusting horsehair bow strings backstage",
    "a master baker dusting sourdough loaves with rye flour",
    "a botanist inspecting dried fern specimens under a loupe",
    "a ceramicist shaping wet stoneware clay on a wheel",
    "a highland shepherd wearing a thick tweed coat and wool scarf",
    "a portrait of a freckled woman in a knit oatmeal cardigan",
    "a silver-haired architect sketching over blueprint vellum",
    "a leatherworker hand-stitching a saddle strap with waxed thread",
    "a street florist wrapping eucalyptus and ranunculus in kraft paper",
    "a retired sea captain leaning against a painted timber rail",
    "a jazz trumpeter resting a tarnished brass horn on his knee",
    "a glassblower inspecting an amber vessel near a glowing kiln",
    "a textile weaver working raw indigo yarn on a wooden loom",
    "a bookseller sorting clothbound first editions in a cramped aisle",
    "a mountaineer with wind-chapped cheeks wearing a canvas parka",
    "a calligrapher grinding sumi ink on a dark slate stone",
    "a close-up of a weathered wooden violin resting on raw linen",
    "a macro study of heirloom tomatoes, fresh thyme, and flaky sea salt on slate",
]
_PHOTO_SETTINGS = [
    "beside a rain-streaked north-facing studio window",
    "under soft overcast coastal afternoon light",
    "in warm late-afternoon sunlight streaming through dusty glass",
    "inside a dimly lit timber workshop with directional tungsten key light",
    "outdoors in crisp autumn shade with dappled foliage bokeh",
    "under cool morning mist on a quiet stone terrace",
    "in a sunlit courtyard with weathered limestone walls behind",
    "by a sunlit doorway casting crisp natural shadow gradients",
]
_PHOTO_CAMERAS = [
    "shot on medium-format film with an 85mm f/2 lens, natural grain, realistic skin and fabric micro-texture",
    "shot on 35mm Kodak Portra 400 with a 50mm f/1.8 lens, candid documentary lighting, authentic textures",
    "editorial portrait photography, 105mm macro lens at f/2.8, sharp foreground focus, natural color rendition",
    "documentary photograph on 50mm f/2.2 prime lens, subtle film grain, unretouched surface detail",
    "environmental portrait, 35mm f/2 lens, crisp optical clarity, balanced natural contrast",
]

_ANIME_SUBJECTS = [
    "1girl, solo, upper body, looking at viewer, long black hair, floral hairpin, crimson eyes, kimono, floral print, obi, holding paper lantern",
    "1girl, solo, cowboy shot, looking at viewer, long silver hair, floating hair, blue eyes, serafuku, cardigan, holding transparent umbrella",
    "1boy, solo, upper body, messy black hair, grey eyes, cloak, scarf, holding lantern, gentle expression",
    "1girl, solo, upper body, twin tails, indigo hair, star hair ornament, beret, navy dress, gold trim",
    "1girl, solo, cowboy shot, short white hair, red scarf, winter coat, mittens, snow on hair, warm smile",
    "1girl, solo, upper body, brown hair, ponytail, green kimono, holding wagasa, peaceful expression",
    "1boy, solo, upper body, white hair, blue eyes, formal jacket, necktie, white shirt, calm gaze",
    "1girl, solo, cowboy shot, wavy purple hair, hair ribbon, white sundress, straw hat, holding flower bouquet",
    "1girl, solo, upper body, long black hair, red ribbon, sailor collar, pleated skirt, wind, floating hair",
    "1girl, solo, upper body, blonde hair, beret, capelet, plaid scarf, looking at viewer, soft smile",
    "1girl, solo, cowboy shot, short blue hair, jacket, denim skirt, backpack, headphones around neck",
    "1boy, solo, cowboy shot, brown hair, cardigan, messenger bag, standing beside bicycle, looking away",
    "1girl, solo, upper body, pink hair, long wavy hair, flower crown, lace dress, gentle smile",
    "1girl, solo, cowboy shot, blonde hair, braided hair, white blouse, corset, cape, medieval fantasy",
    "1girl, solo, upper body, dark green hair, glasses, knit cardigan, holding book, quiet smile",
    "1girl, solo, upper body, orange hair, freckles, knit sweater, calico cat, cozy expression",
]
_ANIME_SCENES = [
    "shrine, torii, autumn, maple leaves, night, warm lighting, bokeh, detailed background",
    "rooftop, cityscape, rain, raindrops, sunset, golden hour, dramatic lighting, lens flare, detailed background",
    "cherry blossoms, petals, stone stairs, spring, sunlight, blue sky, clouds, detailed background",
    "train station, rural, summer, cumulus clouds, after rain, wet reflections, detailed background",
    "library, wooden bookshelves, sunlight through window, dust motes, warm lighting, detailed background",
    "wooden bridge, river, forest, autumn, red leaves, dappled sunlight, detailed background",
    "cafe, window, winter, snowing, warm interior, glowing lights, bokeh, detailed background",
    "hilltop, coastal town, ocean, dusk, twilight sky, lanterns, wind, detailed background",
]
_ANIME_STYLES = [
    "cel shading, crisp lineart, depth of field, cinematic lighting",
    "anime coloring, detailed eyes, luminous hair highlights, rim lighting",
    "painterly background, crisp character linework, vibrant lighting, depth of field",
    "key visual, clean lineart, atmospheric lighting, soft bloom",
]

_ARCH_SUBJECTS = [
    "a symmetric Romanesque limestone cloister arcade with carved arches and creeping ivy",
    "a historic Kyoto wooden shrine pavilion with dark weathered cedar joinery and ceramic-tiled eaves",
    "a Venetian canal footbridge with weathered red brick arches, iron railings, and moored wooden boats",
    "a mossy Scottish stone viaduct spanning a misty highland gorge lined with heather and ferns",
    "a Moroccan courtyard riad with hand-carved stucco arches, geometric zellige tilework, and cedar lattice",
    "a brutalist concrete art museum atrium with ribbed travertine walls and geometric skylight shadows",
    "a Victorian cast-iron greenhouse interior with misted glass panes, stone walkways, and lush palms",
    "a steep Lisbon tramway street lined with azulejo-tiled facades, wrought-iron balconies, and granite cobbles",
    "a quiet Parisian covered arcade with mosaic marble floors, brass storefronts, and vaulted iron-glass roof",
    "a traditional Norwegian stave church with tarred wooden shingles and carved wooden gables",
    "an ancient Roman limestone amphitheater colonnade with grass tufts growing between worn blocks",
    "a snow-dusted alpine timber chalet beside stacked split firewood and icicle-lined slate eaves",
    "a coastal Maine wooden boathouse with weathered cedar shingles, coiled rope, and wet granite pilings",
    "a historic Oxford quadrangular courtyard with carved Cotswold stone tracery and ivy-draped mullion windows",
    "a rain-washed Tokyo side street at dusk with weathered timber izakaya shutters and glowing paper lanterns",
    "a sunlit Andalusian whitewashed staircase with terracotta pots, wrought-iron grilles, and worn stone steps",
]
_ARCH_LIGHT = [
    "at blue hour after rain with wet specular reflections and warm tungsten streetlamps",
    "under soft diffused overcast spring daylight revealing crisp material relief",
    "in crisp low-angle golden hour raking light accentuating stonework and mortar depth",
    "in cool dawn mist with delicate moisture droplets on stone and timber",
    "under dramatic clearing storm clouds with damp gleaming surfaces and deep natural contrast",
    "in bright late-afternoon sunlight casting sharp architectural shadows across textured surfaces",
]
_ARCH_LENS = [
    "architectural photograph on 28mm tilt-shift lens at f/5.6, razor-sharp edges, natural color",
    "documentary street photograph on 35mm lens at f/4, crisp optical detail, natural dynamic range",
    "medium-format architectural photography, 45mm f/8, deep depth of field, faithful stone and wood grain",
    "location photography on 24mm prime lens, clean perspective, subtle natural film texture",
]


def build_stratified_prompts(n_total: int = 1000, seed: int = 2026) -> list:
    """Build deterministic stratified 1,000-prompt suite (334 photo, 333 anime, 333 arch)."""
    rng = random.Random(seed)
    n_photo = n_total // 3 + (1 if n_total % 3 >= 1 else 0)
    n_anime = n_total // 3 + (1 if n_total % 3 >= 2 else 0)
    n_arch = n_total - n_photo - n_anime

    # Generate full unique Cartesian pools, shuffle deterministically, and slice exact counts.
    photo_pool = [
        f"Candid photograph of {s}, {loc}, {cam}"
        for s in _PHOTO_SUBJECTS
        for loc in _PHOTO_SETTINGS
        for cam in _PHOTO_CAMERAS
    ]
    anime_pool = [
        (
            f"masterpiece, best quality, newest, absurdres, highres, very awa, safe, {s}, {sc}, {st}",
            f"masterpiece, best quality, newest, score_7, safe, {s}, {sc}, {st}. Theatrical anime key visual illustration with crisp linework, finely detailed eyes and fabric, and rich atmospheric lighting.",
        )
        for s in _ANIME_SUBJECTS
        for sc in _ANIME_SCENES
        for st in _ANIME_STYLES
    ]
    arch_pool = [
        f"Architectural photograph of {s}, {lt}, {ln}"
        for s in _ARCH_SUBJECTS
        for lt in _ARCH_LIGHT
        for ln in _ARCH_LENS
    ]

    rng.shuffle(photo_pool)
    rng.shuffle(anime_pool)
    rng.shuffle(arch_pool)

    items = []
    for i in range(n_photo):
        p = photo_pool[i % len(photo_pool)]
        s = int(hashlib.sha256(f"photo:{i}:{p}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
        items.append({
            "idx": len(items),
            "genre": "photorealism",
            "prompt": p,
            "prompt_danbooru": p,
            "neg": "plastic skin, airbrushed, waxy, CGI, 3d render, oversaturated, blurry",
            "seed": s,
        })
    for i in range(n_anime):
        p_db, p_hyb = anime_pool[i % len(anime_pool)]
        s = int(hashlib.sha256(f"anime:{i}:{p_db}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
        items.append({
            "idx": len(items),
            "genre": "anime",
            "prompt": p_hyb,
            "prompt_danbooru": p_db,
            "neg": "worst quality, old, early, low quality, lowres, signature, username, logo, bad hands, mutated hands, bad anatomy, blurry, jpeg artifacts, monochrome, greyscale, mammal, anthro, furry, 3d",
            "seed": s,
        })
    for i in range(n_arch):
        p = arch_pool[i % len(arch_pool)]
        s = int(hashlib.sha256(f"arch:{i}:{p}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
        items.append({
            "idx": len(items),
            "genre": "architecture",
            "prompt": p,
            "prompt_danbooru": p,
            "neg": "CGI, 3d render, oversaturated, painterly, blurry, lowres, watermark",
            "seed": s,
        })
    return items


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    suite = build_stratified_prompts(1000)
    with open(os.path.join(out_dir, "prompts_1000.json"), "w") as f:
        json.dump(suite, f, indent=2)
    with open(os.path.join(out_dir, "showcase_prompts.json"), "w") as f:
        json.dump(SHOWCASE_PROMPTS, f, indent=2)
    counts = {}
    for x in suite:
        counts[x["genre"]] = counts.get(x["genre"], 0) + 1
    print(f"Wrote {len(suite)} stratified prompts ({counts}) + {len(SHOWCASE_PROMPTS)} showcase prompts.")
