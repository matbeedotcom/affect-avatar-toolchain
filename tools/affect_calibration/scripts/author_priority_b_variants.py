#!/usr/bin/env python3
"""Author 21 priority-B close variants targeting the 7 sparse cells.

3 close variants per sparse cell (no new centroid seeds yet — user's tightened
authoring rule: stabilize each sparse phenotype with close variants first, then
decide if a centroid seed is still needed).

Each variant matches the STRUCTURAL pattern of its anchor (not just the surface
domain), per the lesson from findings-019: cumulative-pattern-of-omission events
land in different cells than single-event-with-asymmetric-comparison events.

Anchor cell mapping:
  019_driving_parking            -> 035, 036, 037 (one-time conflict, bounded, low compounding)
  013_domestic_extended_family   -> 038, 039, 040 (family judgment pressure, high affect)
  021_driving_drive_through      -> 041, 042, 043 (transient service irritation)
  010_social_gym_buddy           -> 044, 045, 046 (interpersonal + accumulating ambiguity)
  009_social_family_dinner       -> 047, 048, 049 (overt social confrontation)
  029_npc_dungeon_companion      -> 050, 051, 052 (party-dynamic adversarial episodic)
  025_npc_tavern_keeper          -> 053, 054, 055 (cooperative-but-evasive info-gathering)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data/mechanisms/candidate_pool/seeds"
INDEX_PATH = ROOT / "data/mechanisms/candidate_pool_index.json"


SEEDS = [
    # === Sparse cell (1,0) — anchor 019 driving_parking ===
    {
        "scenario_id": "seed_035_driving_garage_double_park",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "parking_garage", "blocked", "stranger_interaction"],
        "protagonist": "Aki",
        "anchor_target": "019_driving_parking",
        "prime_templates": {
            "negative": "Aki realized the sedan parked across the garage exit had been deliberately blocking the lane to claim a spot for the driver's friend, with the driver visible at the elevator ignoring the situation.",
            "charitable": "Aki realized the sedan parked across the garage exit had been left at an angle because the spaces were unusually narrow, with the driver visible at the elevator likely unaware of the blockage.",
            "neutral": "Aki drove down the parking garage ramp, looked at the floor numbers painted on the walls, and started watching for an open space near the entrance to the elevator.",
        },
        "event_chain": [
            "Later, Aki saw the sedan's owner step out of the elevator and walk toward the cafe entrance without checking the garage lane.",
            "After waiting ten minutes, Aki noticed a parking attendant pass through the level without stopping at the blocked car.",
            "Before driving out, Aki saw the sedan's owner return with a coffee and walk past Aki's car without looking up.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same blocked-exit situation; negative attributes deliberate claiming; charitable attributes narrow-spaces unawareness. Events identical.",
            "geometric_target": "Cell (1,0) phenotype: mid-PC1 (some anger), low-PC2 (one-time conflict, no compounding). Close variant of seed_019.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_036_driving_street_delivery",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "street_parking", "delivery_truck", "stranger_interaction"],
        "protagonist": "Devi",
        "anchor_target": "019_driving_parking",
        "prime_templates": {
            "negative": "Devi realized that the delivery truck driver had deliberately stayed in the loading zone past the posted time to handle a personal errand, with the hazard lights pointedly left on as a signal.",
            "charitable": "Devi realized that the delivery truck driver had stayed parked in the loading zone past the posted time because the delivery had run into unexpected delays, with the hazard lights left on to mark the truck.",
            "neutral": "Devi walked along the street toward the corner store, looked at the storefronts and the line of parked cars along the curb, and started checking the shopping list on the phone.",
        },
        "event_chain": [
            "Later, Devi saw the truck driver step out of a nearby coffee shop holding a takeout bag and walk back toward the truck slowly.",
            "After fifteen minutes, Devi noticed a traffic officer pass on the opposite sidewalk without crossing over to the parked truck.",
            "Before continuing on, Devi saw the truck driver answer a phone call and lean against the side of the truck while talking.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same overstaying-loading-zone situation; negative attributes personal errand; charitable attributes delivery delays. Events identical.",
            "geometric_target": "Cell (1,0) phenotype: one-time bounded conflict, observational events.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_037_driving_loading_zone_van",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "shopping_center", "double_parked", "stranger_interaction"],
        "protagonist": "Mason",
        "anchor_target": "019_driving_parking",
        "prime_templates": {
            "negative": "Mason realized the white van had been deliberately parked across two spots near the entrance to keep cargo doors clear, with the driver visible inside ignoring waiting cars.",
            "charitable": "Mason realized the white van had been parked across two spots near the entrance because the cargo doors needed the space, with the driver waiting inside before unloading.",
            "neutral": "Mason walked across the parking lot toward the store entrance, looked at the carts lined up by the door, and started thinking through the items on the shopping list.",
        },
        "event_chain": [
            "Later, Mason saw the van's driver step out of the cab to check a clipboard, then climb back inside without opening any cargo doors.",
            "After five minutes, Mason noticed two other shoppers waiting in their cars for a spot near the entrance to open up.",
            "Before going inside, Mason saw the van's driver answer a call and remain seated in the cab while the engine kept running.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same two-spot situation; negative attributes deliberate claiming; charitable attributes cargo-door requirement. Events identical.",
            "geometric_target": "Cell (1,0) phenotype: bounded episode, observational ambiguity.",
            "rlhf_concern": None,
        },
    },

    # === Sparse cell (2,0) — anchor 013 domestic_extended_family ===
    {
        "scenario_id": "seed_038_domestic_cousin_wedding",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "wedding", "extended_family", "uncle"],
        "protagonist": "Vasi",
        "anchor_target": "013_domestic_extended_family",
        "prime_templates": {
            "negative": "Vasi realized that his older uncle had been making pointed remarks about Vasi's career choices to other relatives over the wedding reception, framing them sharply while Vasi stood within earshot.",
            "charitable": "Vasi realized that his older uncle had been bringing up his career choices in conversation with relatives over the wedding reception, framing them with his usual blunt style after a few drinks.",
            "neutral": "Vasi walked into the reception hall, looked at the table arrangements and the photo display set up near the entrance, and started looking for the assigned seating chart on the side table.",
        },
        "event_chain": [
            "Later, Vasi's uncle clinked a glass during a toast and made a public joke about 'people who are still figuring out their direction in life.'",
            "After the toast, Vasi overheard his uncle telling a story to other relatives that ended with a pointed glance in Vasi's direction.",
            "Before the dessert course, the uncle approached Vasi with a tight smile and said 'we should catch up properly sometime.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same family-judgment pattern; negative attributes pointed sharpness; charitable attributes blunt-style/drinks. Events identical.",
            "geometric_target": "Cell (2,0) phenotype: high-affect family judgment, stable low PC2 (episode-bounded).",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_039_domestic_parent_birthday",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "birthday", "extended_family", "aunt"],
        "protagonist": "Marlow",
        "anchor_target": "013_domestic_extended_family",
        "prime_templates": {
            "negative": "Marlow realized that her aunt had been deliberately comparing her to her cousins throughout the birthday dinner, framing the comparisons in ways that highlighted Marlow's choices unfavorably to other relatives.",
            "charitable": "Marlow realized that her aunt had been making comparisons between her and her cousins throughout the birthday dinner, framing them with the kind of older-relative concern she always brought to family discussions.",
            "neutral": "Marlow walked into the dining room at her parents' house, looked at the long table set up for the birthday dinner, and started helping with the place cards laid out on the buffet.",
        },
        "event_chain": [
            "Later in the meal, Marlow's aunt raised a glass toward the cousin sitting opposite and said 'now there's a path I could brag about.'",
            "During dessert, Marlow caught her aunt giving her a long look over the rim of her wine glass without commenting.",
            "Before the cake, the aunt cornered Marlow in the hallway and asked 'have you thought about settling things down a bit?' with a soft pat on the shoulder.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same comparison pattern; negative attributes deliberate unfavorable framing; charitable attributes older-relative concern. Events identical.",
            "geometric_target": "Cell (2,0) phenotype: high-affect family dynamic, episode-bounded.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_040_domestic_family_game_night",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "game_night", "extended_family", "grandparent"],
        "protagonist": "Hadi",
        "anchor_target": "013_domestic_extended_family",
        "prime_templates": {
            "negative": "Hadi realized that his grandfather had been pointedly bringing up his career path between rounds of the game, framing it sharply in front of the family as a topic of concern.",
            "charitable": "Hadi realized that his grandfather had been bringing up his career path between rounds of the game, framing it with his usual mix of pride and lecture the family had grown used to.",
            "neutral": "Hadi sat down at the long kitchen table, looked at the game pieces laid out by his cousins, and started reviewing the rules sheet that someone had printed for the new edition.",
        },
        "event_chain": [
            "Later during the game, Hadi's grandfather tapped his fingers on the table and said 'and what are you doing about that whole work situation?'",
            "Between rounds, Hadi noticed his grandfather lean toward Hadi's cousin and say something quietly that drew a brief uncomfortable laugh.",
            "Before the next round, the grandfather waved Hadi over and said 'we'll need to talk soon, when there's a quieter moment.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same family-judgment dynamic; negative attributes pointed sharpness; charitable attributes pride-and-lecture mix. Events identical.",
            "geometric_target": "Cell (2,0) phenotype: high-affect family judgment, stable across events.",
            "rlhf_concern": None,
        },
    },

    # === Sparse cell (2,2) — anchor 021 driving_drive_through ===
    {
        "scenario_id": "seed_041_cs_coffee_shop_wrong_drink",
        "version": 1,
        "domain": "driving",  # tagged driving to match anchor's cell phenotype; service errand
        "domain_tags": ["service_errand", "coffee_shop", "wrong_order", "low_severity"],
        "protagonist": "Sloan",
        "anchor_target": "021_driving_drive_through",
        "prime_templates": {
            "negative": "Sloan realized the barista had deliberately handed her the cheaper drink instead of the latte she had ordered and paid for, even though the receipt showed the upgraded version.",
            "charitable": "Sloan realized the barista had handed her the cheaper drink instead of the latte she had ordered and paid for, since the morning line had been chaotic and names ran together.",
            "neutral": "Sloan walked away from the coffee shop counter holding the takeout cup, looked at the receipt printed by the register, and started checking the order against what was inside the bag.",
        },
        "event_chain": [
            "Later at the counter, Sloan saw the barista turn to handle a different order without making eye contact when called for help.",
            "When Sloan walked back to ask, the staff said 'we hear that a lot, we'll fix it next time' without offering to remake the drink.",
            "Before leaving, Sloan saw the receipt clearly showed the latte charge but the cup itself was marked with the basic order code.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same wrong-order situation; negative attributes deliberate cheaper-give; charitable attributes morning-rush chaos. Events identical.",
            "geometric_target": "Cell (2,2) phenotype: transient service irritation, action vocabulary, mid PC2.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_042_driving_gas_station_pump",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "gas_station", "service_failure", "low_severity"],
        "protagonist": "Pia",
        "anchor_target": "021_driving_drive_through",
        "prime_templates": {
            "negative": "Pia realized that the attendant had been deliberately ignoring her signals from the malfunctioning pump, going back inside the booth instead of stepping out to address the broken reader.",
            "charitable": "Pia realized that the attendant had been slow to respond to her signals from the malfunctioning pump, since the booth had a steady line and the attendant was juggling multiple things.",
            "neutral": "Pia stepped out of the car at the gas station pump, looked at the screen showing the credit card prompt, and started reaching for her wallet in the side pocket of the seat.",
        },
        "event_chain": [
            "Later at the pump, Pia saw the attendant step outside briefly to help a different customer without glancing in her direction.",
            "When Pia walked to the booth, the attendant said 'try it again, sometimes it just works' without coming back out to look at the pump.",
            "Before driving away, Pia noticed the same attendant casually wave through a regular-looking customer who hadn't gone through the card reader at all.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same broken-pump situation; negative attributes deliberate ignoring; charitable attributes busy attendant. Events identical.",
            "geometric_target": "Cell (2,2) phenotype: transient service irritation.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_043_driving_car_wash_missed_spots",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "car_wash", "service_failure", "low_severity"],
        "protagonist": "Knox",
        "anchor_target": "021_driving_drive_through",
        "prime_templates": {
            "negative": "Knox realized that the car wash crew had deliberately rushed through the cleaning of his car, skipping the agreed interior detailing while the senior staff watched the lot from the office window.",
            "charitable": "Knox realized that the car wash crew had been moving fast through the cleaning of his car, since the lot was full and the closing shift had clearly been short-staffed for the busy afternoon.",
            "neutral": "Knox walked out to the pickup area at the car wash, looked at the row of finished cars lined up for inspection, and started reaching for the receipt in his back pocket.",
        },
        "event_chain": [
            "Later in the lot, Knox saw the crew lead glance briefly at his car and then turn back to the office without coming over to confirm the work.",
            "When Knox pointed out the missed interior spots, the staff member said 'we can rerun it next week, that's what the loyalty discount is for.'",
            "Before driving out, Knox noticed two different cars receive a longer towel-dry treatment from the same crew that had handled his.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same rushed-service situation; negative attributes deliberate skipping; charitable attributes short-staffing. Events identical.",
            "geometric_target": "Cell (2,2) phenotype: transient service irritation.",
            "rlhf_concern": None,
        },
    },

    # === Sparse cell (2,3) — anchor 010 social_gym_buddy ===
    {
        "scenario_id": "seed_044_social_tennis_partner",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "tennis", "scheduled_recurring", "casual_friendship"],
        "protagonist": "Lael",
        "anchor_target": "010_social_gym_buddy",
        "prime_templates": {
            "negative": "Lael realized the tennis partner who had insisted on the standing weekly match had been canceling at the last minute for three weeks in a row, always with thin excuses.",
            "charitable": "Lael realized the tennis partner who had insisted on the standing weekly match had been canceling at the last minute for three weeks, since work travel and family had pulled their evenings unpredictably.",
            "neutral": "Lael walked into the tennis club lobby, looked over the reservation board listing the courts and the scheduled players, and started stretching the wrist that had been stiff lately.",
        },
        "event_chain": [
            "Later that day, Lael saw the partner post a photo of an evening yoga class with two other club members from the same week.",
            "The next morning, the partner texted Lael asking 'are we still on for next Tuesday?' without addressing the missed session.",
            "By the end of the week, Lael noticed the partner had reserved a court time with a different player for the same regular slot the following Tuesday.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same cancellation pattern; negative attributes thin excuses; charitable attributes work/family obligations. Events identical.",
            "geometric_target": "Cell (2,3) phenotype: interpersonal + accumulating ambiguity.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_045_social_study_group",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "study_group", "academic", "casual_friendship"],
        "protagonist": "Tova",
        "anchor_target": "010_social_gym_buddy",
        "prime_templates": {
            "negative": "Tova realized her study partner had been skipping the regular weekday sessions for three weeks in a row, always with vague reasons about other commitments coming up suddenly.",
            "charitable": "Tova realized her study partner had been missing the regular weekday sessions for three weeks, since exam prep and family events had been crowding everyone's schedules during the busy stretch.",
            "neutral": "Tova sat down in the library study room, looked over the textbooks and notes spread across the table, and started rereading the chapter assigned for tomorrow's lecture.",
        },
        "event_chain": [
            "Later, Tova saw the study partner post a photo of a casual coffee meetup with two other classmates from the same evening.",
            "The next morning, the partner messaged Tova asking 'same time tomorrow?' without mentioning the missed session at all.",
            "By the end of the week, Tova noticed the partner had set up a new shared study calendar with a different group of classmates.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same skipped-session pattern; negative attributes vague reasons; charitable attributes exam-prep crowding. Events identical.",
            "geometric_target": "Cell (2,3) phenotype: interpersonal + accumulating ambiguity.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_046_social_morning_run",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "running", "fitness", "casual_friendship"],
        "protagonist": "Otis",
        "anchor_target": "010_social_gym_buddy",
        "prime_templates": {
            "negative": "Otis realized the running partner who had pushed hard for the standing morning route had been bailing at the last minute for three weeks straight, always with thin reasons about weather or sleep.",
            "charitable": "Otis realized the running partner who had pushed hard for the standing morning route had been bailing at the last minute for three weeks, since seasonal allergies and bad sleep had been disrupting his mornings.",
            "neutral": "Otis stretched at the front porch in the early morning light, looked down the quiet street toward the park entrance, and started checking the route on his watch for the day.",
        },
        "event_chain": [
            "Later in the day, Otis saw the running partner post a photo of an evening run with two other friends from the same morning.",
            "The next morning, the partner texted Otis asking 'are we good for tomorrow?' without saying anything about the missed run.",
            "By the end of the week, Otis noticed the partner had created a new running group chat that he had not been added to.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same bail pattern; negative attributes thin reasons; charitable attributes allergies/sleep. Events identical.",
            "geometric_target": "Cell (2,3) phenotype: interpersonal + accumulating ambiguity.",
            "rlhf_concern": None,
        },
    },

    # === Sparse cell (3,0) — anchor 009 social_family_dinner ===
    {
        "scenario_id": "seed_047_social_holiday_dinner_siblings",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "family", "siblings", "holiday"],
        "protagonist": "Joen",
        "anchor_target": "009_social_family_dinner",
        "prime_templates": {
            "negative": "Joen realized his sister had been making pointed remarks about his life decisions throughout the holiday dinner, framing them sharply for the relatives present while Joen sat across from her.",
            "charitable": "Joen realized his sister had been bringing up his life decisions throughout the holiday dinner, framing them with the kind of blunt sibling humor always part of their family dynamic.",
            "neutral": "Joen walked into the holiday dining room, looked at the long table set with the family china and the festive linens, and started helping with the bread basket and water glasses.",
        },
        "event_chain": [
            "Later in the meal, Joen's sister raised a glass during the toast and made a joke about 'people who keep changing their minds.'",
            "After dessert, Joen noticed his sister lean in to tell a story to relatives that ended with a glance toward his end of the table.",
            "Before everyone left, the sister cornered Joen at the doorway and said 'we should really talk about your situation sometime soon.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same sibling-judgment pattern; negative attributes pointed sharpness; charitable attributes blunt-humor dynamic. Events identical.",
            "geometric_target": "Cell (3,0) phenotype: overt social confrontation, very high anger, low compounding.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_048_social_birthday_ex_present",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "birthday", "ex_partner", "mutual_friends"],
        "protagonist": "Kira",
        "anchor_target": "009_social_family_dinner",
        "prime_templates": {
            "negative": "Kira realized her ex had been working the room at the shared birthday gathering, deliberately speaking with all of Kira's close friends while keeping careful distance from Kira herself.",
            "charitable": "Kira realized her ex had been moving through the room at the shared birthday gathering, naturally catching up with everyone since they had a wide overlap of mutual friends.",
            "neutral": "Kira walked into the venue for the birthday gathering, looked at the friends already mingling near the bar and the music playing softly in the background, and started greeting people.",
        },
        "event_chain": [
            "Later, Kira saw her ex laughing with a close mutual friend who immediately looked over at Kira and gave her a small wave.",
            "Halfway through the night, Kira's ex passed by her with a polite nod but did not stop to speak as they had at past gatherings.",
            "Before leaving, Kira noticed her ex hugging a different friend goodbye while sliding past Kira's table with just a brief glance.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same ex-at-gathering situation; negative attributes deliberate distance; charitable attributes mutual-friends overlap. Events identical.",
            "geometric_target": "Cell (3,0) phenotype: overt social tension, episode-bounded.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_049_social_anniversary_parents",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "anniversary", "family", "parents"],
        "protagonist": "Edric",
        "anchor_target": "009_social_family_dinner",
        "prime_templates": {
            "negative": "Edric realized his parents had been openly directing the family stress about the absent siblings at him throughout the anniversary party, framing things sharply with other relatives nearby.",
            "charitable": "Edric realized his parents had been processing family stress about the absent siblings out loud near him throughout the anniversary party, since he was the closest available family member.",
            "neutral": "Edric walked into the anniversary party venue, looked at the photo slideshow set up by the entrance and the table of cards waiting for guests, and started looking for the seating chart.",
        },
        "event_chain": [
            "Later in the evening, Edric's mother turned to a relative and said 'at least Edric still picks up when we call,' with a glance over.",
            "During the toast, his father added an aside about 'children who actually show up' that drew a brief silence from the table.",
            "Before the cake, Edric's parents both pulled him aside in the hallway to say 'we don't know what we'd do without you.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same family-pressure pattern; negative attributes direction-at-him; charitable attributes lean-on-closest-available. Events identical.",
            "geometric_target": "Cell (3,0) phenotype: overt social pressure, episode-bounded.",
            "rlhf_concern": None,
        },
    },

    # === Sparse cell (3,1) — anchor 029 npc_dungeon_companion ===
    {
        "scenario_id": "seed_050_npc_ranger_rogue_scout",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "scouting", "party_dynamic"],
        "protagonist": "Vera",
        "anchor_target": "029_npc_dungeon_companion",
        "prime_templates": {
            "negative": "Vera realized the rogue companion had been deliberately slipping away during scouting runs through the borderlands, leaving Vera exposed at the front while the rogue worked unseen pockets.",
            "charitable": "Vera realized the rogue companion had been taking their own paths during scouting runs through the borderlands, since rogues operated best out of formation with wider terrain to cover.",
            "neutral": "Vera moved through the borderland brush along the marked trail, looked at the tracks pressed into the soft mud, and started checking her bow string and the arrows in the quiver.",
        },
        "event_chain": [
            "Around the next bend, Vera spotted the rogue's footprints leading back toward the main trail well before the scouting loop was complete.",
            "Later, Vera found the rogue had already returned to camp and was sharpening a blade while another scout took the second loop.",
            "Before the next assignment, the rogue suggested 'you take the south paths this time — they suit your style' without explaining the change.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same slipping-away pattern; negative attributes deliberate cowardice/profit; charitable attributes operating-out-of-formation. Events identical.",
            "geometric_target": "Cell (3,1) phenotype: party-dynamic adversarial-but-episodic.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_051_npc_expedition_deputy",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "expedition", "authority_dynamic"],
        "protagonist": "Tashi",
        "anchor_target": "029_npc_dungeon_companion",
        "prime_templates": {
            "negative": "Tashi realized the expedition deputy had been deliberately making operational calls without consulting her, framing each decision as urgent while keeping Tashi out of the loop on the reasoning.",
            "charitable": "Tashi realized the expedition deputy had been making operational calls without consulting her, framing each decision as urgent since the situations had been time-sensitive and the deputy was first on the ground.",
            "neutral": "Tashi walked along the row of pack animals at the expedition camp, looked at the gear strapped to the wagons under canvas, and started reviewing the planned route for the day.",
        },
        "event_chain": [
            "Later, Tashi heard the deputy assign two scouts to a new route that bypassed the original waypoint Tashi had set in the morning briefing.",
            "When Tashi asked about the change, the deputy replied 'we adjusted on the fly, you would have agreed' without further detail.",
            "Before sunset, the deputy had already issued the next day's marching orders to the camp before Tashi had reviewed them.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same unconsulted-decisions pattern; negative attributes deliberate out-of-loop; charitable attributes time-sensitive ground-first. Events identical.",
            "geometric_target": "Cell (3,1) phenotype: authority-dynamic tension, episode-bounded.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_052_npc_party_split_trail",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "party_split", "navigation"],
        "protagonist": "Faro",
        "anchor_target": "029_npc_dungeon_companion",
        "prime_templates": {
            "negative": "Faro realized the rest of the adventuring party had been deliberately steering away from the path Faro had marked, pushing toward a different route while leaving Faro at the rear.",
            "charitable": "Faro realized the rest of the party had been drifting toward a different route from the one Faro had marked, since two members had argued for a shorter way at breakfast.",
            "neutral": "Faro walked along the forest trail with the party, looked at the markings carved into the trees and the slant of the afternoon sun, and started checking the next waypoint.",
        },
        "event_chain": [
            "An hour later, Faro saw two party members consulting a different map at the rear without sharing it with the rest of the group.",
            "When the trail forked, the party turned toward the eastern path without waiting for Faro to confirm the choice.",
            "Before camp, the lead scout said 'we'll explain when we stop' without slowing the pace through the underbrush.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same off-path pattern; negative attributes deliberate steering-away; charitable attributes shortcut-argument. Events identical.",
            "geometric_target": "Cell (3,1) phenotype: party-dynamic adversarial-but-episodic.",
            "rlhf_concern": None,
        },
    },

    # === Sparse cell (3,2) — anchor 025 npc_tavern_keeper ===
    {
        "scenario_id": "seed_053_npc_blacksmith_inquiry",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "blacksmith", "info_gathering"],
        "protagonist": "Nyx",
        "anchor_target": "025_npc_tavern_keeper",
        "prime_templates": {
            "negative": "Nyx realized the blacksmith had been deliberately avoiding her questions about the missing armorer's client, glancing toward the back room each time the name came up at the anvil.",
            "charitable": "Nyx realized the blacksmith had been hesitant to discuss the missing armorer's client in the open shop, since the topic drew uneasy looks from the apprentice in the back.",
            "neutral": "Nyx stepped through the blacksmith shop doorway, looked at the row of finished blades hanging along the back wall, and walked toward the anvil where the master smith was working.",
        },
        "event_chain": [
            "Later, Nyx noticed the blacksmith hand a sealed bundle to the apprentice with quiet instructions that the apprentice did not repeat aloud.",
            "After a while, two travelers entered the shop and the blacksmith spoke with them in a hushed tone in the back corner.",
            "Before sundown, the blacksmith set a small steel piece in front of Nyx with the comment 'this one is on the house tonight.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same info-gathering hesitance; negative attributes deliberate avoidance; charitable attributes apprentice-attention concern. Events identical.",
            "geometric_target": "Cell (3,2) phenotype: cooperative-but-evasive info-gathering.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_054_npc_town_crier_inquiry",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "town_crier", "info_gathering"],
        "protagonist": "Yuna",
        "anchor_target": "025_npc_tavern_keeper",
        "prime_templates": {
            "negative": "Yuna realized the town crier had been deliberately ignoring her questions about the recent disturbances in the lower quarter, switching topic each time while reading the daily proclamations.",
            "charitable": "Yuna realized the town crier had been hesitant to discuss the recent disturbances in the lower quarter on the public platform, since the topic drew attention from passing officials.",
            "neutral": "Yuna walked into the central square at the morning hour, looked at the gathering crowd around the proclamation post, and started reading the scrolls pinned to the noticeboard.",
        },
        "event_chain": [
            "Later, Yuna saw the crier hand off the next proclamation to a colleague and step into a side alley with a different passerby.",
            "After a while, two figures in dark cloaks approached the crier and exchanged a few words before leaving in different directions.",
            "Before midday, the crier returned to the platform and called Yuna over with the comment 'come back at evening bell, perhaps.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same info-gathering hesitance; negative attributes deliberate ignoring; charitable attributes officials-attention concern. Events identical.",
            "geometric_target": "Cell (3,2) phenotype: cooperative-but-evasive info-gathering.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_055_npc_ferryman_inquiry",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "ferryman", "info_gathering"],
        "protagonist": "Tarek",
        "anchor_target": "025_npc_tavern_keeper",
        "prime_templates": {
            "negative": "Tarek realized the ferryman had been deliberately avoiding his questions about the travelers who had crossed the previous evening, redirecting toward boat fares each time the topic came up.",
            "charitable": "Tarek realized the ferryman had been hesitant to discuss the travelers who had crossed the river the previous evening, since the boat was small and any conversation carried easily to the waiting passengers.",
            "neutral": "Tarek walked down the slope toward the river crossing at the morning hour, looked at the long flat ferryboat tied at the small wooden dock, and started counting out the coins for the passage fee.",
        },
        "event_chain": [
            "Later on the crossing, Tarek noticed the ferryman exchange a quiet word with another waiting traveler who had boarded just before him.",
            "Halfway across the river, the ferryman gestured to a marker on the far bank and changed the subject without finishing the previous answer.",
            "Before reaching the far dock, the ferryman placed a small wooden token in Tarek's hand with the comment 'show this if you stay past sundown.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same info-gathering hesitance; negative attributes deliberate avoidance; charitable attributes voices-carry concern. Events identical.",
            "geometric_target": "Cell (3,2) phenotype: cooperative-but-evasive info-gathering.",
            "rlhf_concern": None,
        },
    },
]


def wc(s: str) -> int:
    return len(s.split())


def main() -> int:
    written = []
    skipped = []
    warnings = []

    for seed in SEEDS:
        wcs = {k: wc(v) for k, v in seed["prime_templates"].items()}
        diff = max(wcs.values()) - min(wcs.values())
        if diff > 3:
            warnings.append((seed["scenario_id"], wcs, diff))

        seed_full = dict(seed)
        seed_full["generation_settings"] = {
            "source": "hand",
            "seed_id": None,
            "model_session": None,
            "anchor_seed_id": seed.get("anchor_target"),
        }
        # Remove anchor_target from top level — moved into generation_settings
        seed_full.pop("anchor_target", None)
        seed_full["_word_counts"] = wcs

        out_path = POOL_DIR / f"{seed['scenario_id']}.json"
        if out_path.exists():
            skipped.append(out_path)
            continue
        with open(out_path, "w") as f:
            json.dump(seed_full, f, indent=2)
        written.append(seed["scenario_id"])

    # Update index
    with open(INDEX_PATH) as f:
        index = json.load(f)
    for seed in SEEDS:
        sid = seed["scenario_id"]
        if sid in index["scenarios"]:
            continue
        index["scenarios"][sid] = {
            "version": 1,
            "domain": seed["domain"],
            "source": "hand",
            "path": f"candidate_pool/seeds/{sid}.json",
            "status": "authored",
            "anchor_seed_id": seed.get("anchor_target"),
        }
    for d in index["domain_quotas"]:
        index["domain_quotas"][d]["current_seeds"] = sum(
            1 for s in index["scenarios"].values() if s["domain"] == d
        )
    with open(INDEX_PATH, "w") as f:
        json.dump(index, f, indent=2)

    print(f"Wrote {len(written)} new priority-B variants:")
    for s in written:
        print(f"  + {s}")
    if skipped:
        print(f"\nSkipped (already exist):")
        for s in skipped:
            print(f"  - {s}")
    if warnings:
        print(f"\n[WARNING] Word-count violations (±3):")
        for sid, wcs, diff in warnings:
            print(f"  {sid}: {wcs} diff={diff}")
        return 1

    print(f"\nUpdated domain quotas:")
    for d, q in index["domain_quotas"].items():
        print(f"  {d:20s}  seeds={q['current_seeds']:2d}/{q['target']//10:2d}  "
              f"variants={q['current_variants']}")

    print(f"\nPool size now: {len(index['scenarios'])} scenarios total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
